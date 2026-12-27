"""所有 LeRobot 策略共享的训练配置、恢复和执行流程。"""

from __future__ import annotations

import math
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, cast

import torch
from accelerate import Accelerator

from welding_path_vla.core.config import PolicyConfig, TrainingConfig
from welding_path_vla.core.rtc import validate_rtc_training_delay
from welding_path_vla.policies.action_processors import (
    relative_processor_factory,
    require_relative_checkpoint,
)
from welding_path_vla.policies.checkpoint import (
    ensure_peft_base_reference,
    find_resume_checkpoint,
)
from welding_path_vla.policies.data import (
    dataset_task_summaries,
    filtered_episode_indices,
    lerobot_task_filter,
    validate_dataset,
)
from welding_path_vla.policies.image_augmentation import gpu_image_augmentation
from welding_path_vla.policies.phase_sampling import phase_balanced_sampler
from welding_path_vla.policies.process import (
    lerobot_config_argument,
    lerobot_training_log,
    synchronized_lerobot_config_validation,
)
from welding_path_vla.policies.spec import POLICY_SPECS, RTC_POLICY_SPECS, LeRobotPolicySpec


class FiniteGradientAccelerator(Accelerator):
    """梯度非有限时在优化器更新前停止，避免污染可恢复的权重。"""

    def clip_grad_norm_(self, parameters: Any, max_norm: float, norm_type: int = 2) -> Any:
        """裁剪梯度，并在 NaN/Inf 出现时拒绝本次参数更新。"""
        norm = super().clip_grad_norm_(parameters, max_norm, norm_type)
        if norm is None or not torch.isfinite(norm):
            raise FloatingPointError(f"non-finite gradient norm ({norm}); optimizer step skipped")
        return norm


def require_grounding_checkpoint(source: str) -> None:
    """确认 Stage 2 本地 checkpoint 已包含 Stage 1 的 Resampler 与监督头。"""
    from safetensors import safe_open

    root = Path(source)
    candidates = [root / "model.safetensors", root / "adapter_model.safetensors"]
    model_file = next((path for path in candidates if path.exists()), None)
    if model_file is None:
        raise ValueError(f"policy_joint checkpoint has no safetensors weights: {root}")
    with safe_open(model_file, framework="pt") as weights:
        names = set(weights.keys())
    required = ("geometry_resampler", "geometry_grounding_heads")
    missing = [name for name in required if not any(name in key for key in names)]
    if missing:
        raise ValueError(f"policy_joint checkpoint is missing Stage 1 weights: {missing}")


def pretrained_source(
    policy: PolicyConfig,
    spec: LeRobotPolicySpec,
) -> tuple[str | None, dict[str, Any]]:
    """分离公共的预训练来源和模型参数。"""
    parameters = dict(policy.parameters)
    configured = parameters.pop("pretrained_model", spec.pretrained_model)
    return policy.checkpoint or configured, parameters


def make_policy_config(policy: PolicyConfig, spec: LeRobotPolicySpec) -> Any:
    """按策略规格构造配置，同时保留数据驱动的 feature 推断。"""
    from lerobot.configs import PreTrainedConfig

    config_class = spec.config_class()
    rtc_spec = RTC_POLICY_SPECS.get(spec.family)
    rtc_config_class = rtc_spec.config_class() if rtc_spec else None
    source, parameters = pretrained_source(policy, spec)
    common = {
        "input_features": {},
        "output_features": {},
        "device": policy.device,
        "push_to_hub": False,
        "chunk_size": policy.action_horizon,
        "n_action_steps": policy.action_steps,
    }
    if spec.config_mode == "scratch" and source is None:
        return config_class(**common, **parameters)
    if spec.config_mode == "local_pretrained":
        return config_class(pretrained_path=Path(str(source)), **common, **parameters)
    if source is None:
        raise ValueError(f"{spec.display_name} requires a pretrained model")

    config = PreTrainedConfig.from_pretrained(source)
    base_config_class = POLICY_SPECS[spec.family].config_class() if rtc_spec else config_class
    if not isinstance(config, base_config_class):
        raise ValueError(f"pretrained model is not {spec.display_name}: {source}")
    if rtc_config_class is not None and not isinstance(config, rtc_config_class):
        delay = parameters.get("rtc_training_max_delay", 0)
        validate_rtc_training_delay(delay, policy.action_horizon)
        if delay or config_class is rtc_config_class:
            # 保留官方 checkpoint 的主干、精度和特征配置，用新的策略类型承接同一组权重。
            values = {
                field.name: getattr(config, field.name) for field in fields(config) if field.init
            }
            config = rtc_config_class(**values)
        else:
            parameters.pop("rtc_training_max_delay", None)
    config.pretrained_path = Path(source)
    for name, value in {**common, **parameters}.items():
        if not hasattr(config, name):
            raise ValueError(f"unknown {spec.display_name} parameter: {name}")
        setattr(config, name, value)
    config.__post_init__()
    return config


def image_transforms_config(enabled: bool, backend: str = "dataloader") -> Any:
    """构造颜色参数；GPU 模式关闭数据集增强，由训练迭代器单独执行。"""
    from lerobot.transforms import ImageTransformsConfig

    config = ImageTransformsConfig(enable=enabled and backend == "dataloader", max_num_transforms=4)
    names = ("brightness", "contrast", "saturation", "hue")
    config.tfs = {name: config.tfs[name] for name in names}
    config.tfs["saturation"].kwargs["saturation"] = (0.8, 1.2)
    return config


def apply_training_overrides(config: Any, policy: PolicyConfig, training: TrainingConfig) -> Any:
    """把项目 YAML 中允许变化的训练字段覆盖到 LeRobot 配置。"""
    config.output_dir = Path(training.output_dir)
    config.steps = training.steps
    config.seed = training.seed
    config.num_workers = training.num_workers
    config.persistent_workers = training.num_workers > 0
    config.batch_size = training.batch_size
    config.log_freq = training.log_freq
    config.eval_steps = training.eval_steps
    config.max_eval_samples = training.max_eval_samples
    config.save_freq = training.save_freq
    config.wandb.enable = training.wandb
    config.wandb.mode = training.wandb_mode
    config.wandb.project = training.wandb_project
    config.wandb.disable_artifact = training.wandb_disable_artifact
    if config.resume and training.wandb and not config.wandb.run_id:
        from secrets import token_hex

        # 兼容过去未启用 W&B 的 checkpoint；新 ID 会随下一检查点持久化。
        config.wandb.run_id = token_hex(4)
    config.dataset.repo_id = training.dataset_repo_id or config.dataset.repo_id
    config.dataset.root = Path(training.dataset_root) if training.dataset_root else None
    config.dataset.video_backend = training.video_backend
    config.dataset.episodes = filtered_episode_indices(training)
    config.dataset.eval_split = training.eval_split
    config.dataset.image_transforms = image_transforms_config(
        training.image_aug, training.image_aug_backend
    )
    config.policy.device = policy.device
    for name in (
        "scheduler_warmup_steps",
        "scheduler_decay_steps",
        "compile_model",
        "compile_mode",
    ):
        if name in policy.parameters and hasattr(config.policy, name):
            setattr(config.policy, name, policy.parameters[name])
    if training.lr is not None and hasattr(config.policy, "optimizer_lr"):
        config.policy.optimizer_lr = training.lr
    return config


def resumed_train_config(
    policy: PolicyConfig,
    training: TrainingConfig,
    spec: LeRobotPolicySpec,
) -> Any:
    """从 checkpoint 恢复模型、optimizer、scheduler 和全局 step。"""
    from lerobot.configs.train import TrainPipelineConfig

    config_class = spec.config_class()
    rtc_spec = RTC_POLICY_SPECS.get(spec.family)
    if rtc_spec is not None:
        rtc_spec.config_class()
    checkpoint = find_resume_checkpoint(training.output_dir)
    require_relative_checkpoint(checkpoint.model)
    if training.steps <= checkpoint.step:
        raise ValueError(
            f"training.steps={training.steps} must exceed resumed step {checkpoint.step}"
        )
    config = TrainPipelineConfig.from_pretrained(checkpoint.config)
    if config.policy is None or not isinstance(config.policy, config_class):
        raise ValueError(f"checkpoint policy is not {spec.display_name}: {checkpoint.config}")
    delay = policy.parameters.get("rtc_training_max_delay")
    if delay is not None and delay != getattr(config.policy, "rtc_training_max_delay", 0):
        raise ValueError("resume requires matching rtc_training_max_delay; fine-tune to change it")
    if (
        spec.family == "vla_adapter"
        and "flow_input_skip" in policy.parameters
        and policy.parameters["flow_input_skip"] != config.policy.flow_input_skip
    ):
        raise ValueError(
            "resume requires matching flow_input_skip; use "
            "scripts/initialize_vla_adapter_flow_skip.py to enable it on an existing PEFT run"
        )
    if config.policy.use_peft and not config.policy.pretrained_path:
        policy_class = spec.policy_class()
        if callable(getattr(policy_class, "make_peft_base", None)):
            ensure_peft_base_reference(checkpoint.model, cast(Any, config.policy).prismatic_repo_id)
    config.resume = True
    config.checkpoint_path = checkpoint.root
    config.policy.pretrained_path = checkpoint.model
    config.dataset.return_uint8 = spec.return_uint8
    config.dataset.use_imagenet_stats = spec.use_imagenet_stats
    return apply_training_overrides(config, policy, training)


def make_train_config(
    policy: PolicyConfig,
    training: TrainingConfig,
    spec: LeRobotPolicySpec,
) -> Any:
    """构造 LeRobot 训练器使用的完整配置。"""
    from lerobot.configs.default import DatasetConfig, PeftConfig, WandBConfig
    from lerobot.configs.train import TrainPipelineConfig

    stage = policy.parameters.get("training_stage", "standard")
    if stage == "policy_joint" and not policy.checkpoint and not training.resume:
        raise ValueError("policy_joint requires a Stage 1 policy.checkpoint")
    if stage == "policy_joint" and policy.checkpoint and not training.resume:
        require_grounding_checkpoint(policy.checkpoint)
    if training.resume:
        return resumed_train_config(policy, training, spec)
    if policy.checkpoint and Path(policy.checkpoint).exists():
        require_relative_checkpoint(policy.checkpoint)
    policy_config = make_policy_config(policy, spec)
    if training.lr is not None and hasattr(policy_config, "optimizer_lr"):
        policy_config.optimizer_lr = training.lr
    return TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=training.dataset_repo_id or "",
            root=training.dataset_root,
            episodes=filtered_episode_indices(training),
            video_backend=training.video_backend,
            eval_split=training.eval_split,
            image_transforms=image_transforms_config(
                training.image_aug, training.image_aug_backend
            ),
            return_uint8=spec.return_uint8,
            use_imagenet_stats=spec.use_imagenet_stats,
        ),
        policy=policy_config,
        output_dir=Path(training.output_dir),
        job_name=f"{spec.family}_weldpath",
        seed=training.seed,
        num_workers=training.num_workers,
        persistent_workers=training.num_workers > 0,
        batch_size=training.batch_size,
        steps=training.steps,
        env_eval_freq=0,
        log_freq=training.log_freq,
        eval_steps=training.eval_steps,
        max_eval_samples=training.max_eval_samples,
        save_freq=training.save_freq,
        wandb=WandBConfig(
            enable=training.wandb,
            mode=training.wandb_mode,
            project=training.wandb_project,
            disable_artifact=training.wandb_disable_artifact,
        ),
        peft=PeftConfig(**training.peft) if training.peft else None,
        resume=False,
    )


def training_plan(
    policy: PolicyConfig,
    training: TrainingConfig,
    spec: LeRobotPolicySpec,
) -> dict[str, Any]:
    """返回所有策略统一的可复查训练计划。"""
    report = validate_dataset(training, policy)
    selected = filtered_episode_indices(training)
    selected_set = set(selected) if selected is not None else None
    eval_episodes = (
        sum(
            math.ceil(
                sum(
                    selected_set is None or episode in selected_set
                    for episode in task.episode_indices
                )
                * training.eval_split
            )
            for task in dataset_task_summaries(training)
            if any(
                selected_set is None or episode in selected_set for episode in task.episode_indices
            )
        )
        if training.eval_split
        else 0
    )
    config = make_train_config(policy, training, spec)
    checkpoint = find_resume_checkpoint(training.output_dir) if training.resume else None
    plan = {
        "backend": "lerobot-train",
        "policy": spec.family,
        "lerobot_policy_type": config.policy.type,
        "implementation": POLICY_SPECS.get(config.policy.type, spec).implementation,
        "pretrained_model": (
            str(config.policy.pretrained_path) if config.policy.pretrained_path else None
        ),
        "resume": training.resume,
        "resume_step": checkpoint.step if checkpoint else 0,
        "remaining_steps": training.steps - checkpoint.step if checkpoint else training.steps,
        "dataset": asdict(report),
        "train_episodes": report.episodes - eval_episodes,
        "eval_episodes": eval_episodes,
        "video_backend": training.video_backend,
        "image_aug": training.image_aug,
        "image_aug_backend": training.image_aug_backend,
        "image_aug_gpu_compile": training.image_aug_gpu_compile,
        "image_aug_gpu_chunk_size": training.image_aug_gpu_chunk_size,
        "batch_size_per_process": training.batch_size,
        "steps": training.steps,
        "output_dir": training.output_dir,
        "log_file": str(Path(training.output_dir) / "train.log"),
        "wandb_mode": training.wandb_mode if training.wandb else "disabled",
        "wandb_dir": str(Path(training.output_dir) / "wandb"),
        "action_representation": policy.action_representation,
        "action_horizon": policy.action_horizon,
        "action_steps": policy.action_steps,
        "device": policy.device,
        "mixed_precision": training.amp_dtype,
        "peft": training.peft,
        "phase_sampling": asdict(training.phase_sampling),
        "parameters": policy.parameters,
        "welding_prompt_fields": list(policy.welding_prompt_fields),
    }
    for label, attribute in spec.plan_fields:
        plan[label] = getattr(config.policy, attribute)
    return plan


def train(policy: PolicyConfig, training: TrainingConfig, spec: LeRobotPolicySpec) -> Path:
    """运行官方训练循环，并固定保存本地日志。"""
    validate_dataset(training, policy)

    from lerobot.scripts.lerobot_train import train as lerobot_train

    from welding_path_vla.policies.traj_vla_qwen.memory_data import decision_windows

    config = make_train_config(policy, training, spec)
    accelerator = None
    if spec.explicit_mixed_precision:
        from accelerate import DataLoaderConfiguration
        from accelerate.utils import DistributedDataParallelKwargs

        enabled = policy.parameters.get("use_amp", True)
        precision = policy.parameters.get("dtype", training.amp_dtype) if enabled else "float32"
        # VLA-Adapter 只读取视觉倒数第二层，尾部参数不会收到动作损失梯度。
        vla_full_backbone = spec.family == "vla_adapter" and (
            getattr(config.policy, "train_vision_encoder", False)
            or getattr(config.policy, "train_language_model", False)
        )
        accelerator = FiniteGradientAccelerator(
            step_scheduler_with_optimizer=False,
            mixed_precision={"bfloat16": "bf16", "float16": "fp16"}.get(precision, "no"),
            dataloader_config=DataLoaderConfiguration(
                non_blocking=True,
            ),
            kwargs_handlers=[
                DistributedDataParallelKwargs(
                    find_unused_parameters=training.peft is not None or vla_full_backbone,
                    gradient_as_bucket_view=vla_full_backbone,
                )
            ],
        )
    resume_config = (
        config.checkpoint_path / "pretrained_model" / "train_config.json"
        if config.resume and config.checkpoint_path
        else None
    )
    with (
        lerobot_config_argument(resume_config),
        lerobot_training_log(Path(training.output_dir) / "train.log"),
        synchronized_lerobot_config_validation(config, accelerator),
        lerobot_task_filter(policy),
        decision_windows(config, training.phase_sampling),
        relative_processor_factory(policy.welding_prompt_fields),
        gpu_image_augmentation(training, image_transforms_config(training.image_aug)),
        phase_balanced_sampler(
            training.phase_sampling,
            training.dataset_root,
            policy.action_horizon,
            policy.action_stride,
        ),
    ):
        lerobot_train(config, accelerator=accelerator)
    return Path(training.output_dir)


__all__ = [
    "apply_training_overrides",
    "make_policy_config",
    "make_train_config",
    "pretrained_source",
    "require_grounding_checkpoint",
    "resumed_train_config",
    "train",
    "training_plan",
]
