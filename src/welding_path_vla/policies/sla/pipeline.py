"""SLA JAX 后端与项目公共命令之间的薄适配。"""

import os
from dataclasses import asdict
from pathlib import Path


class SLAPipeline:
    """保留项目训练、评估和部署入口的原生 JAX 策略管道。"""

    def command(self, policy, training):
        """返回可复现的公共入口命令及全部覆盖参数。"""
        from welding_path_vla.policies.training import cli_value

        values = {
            **{f"policy.{k}": v for k, v in asdict(policy).items()},
            **{f"training.{k}": v for k, v in asdict(training).items()},
        }
        return [
            "zsh",
            "scripts/sla_env.zsh",
            "scripts/train_policy.py",
            *(f"--{key}={cli_value(value)}" for key, value in values.items()),
        ]

    def training_plan(self, policy, training):
        """无需 JAX 或模型下载即可检查数据和训练计划。"""
        from welding_path_vla.policies.data import validate_dataset

        return {
            "backend": "jax",
            "policy": asdict(policy),
            "training": asdict(training),
            "log_file": str(Path(training.output_dir) / "train.log"),
            "metrics_file": str(Path(training.output_dir) / "metrics.jsonl"),
            "dataset": asdict(validate_dataset(training, policy)),
            "command": self.command(policy, training),
        }

    def train(self, policy, training):
        """调用原生 SLA 训练实现。"""
        from .training import train

        return train(policy, training)

    def load(self, checkpoint, device):
        """从自包含 checkpoint 加载运行时。"""
        from .runtime import SLARuntime

        return SLARuntime.from_pretrained(checkpoint, device)

    def load_runtime(
        self,
        config,
        checkpoint,
        *,
        device=None,
        action_steps=None,
        inference_steps=None,
        inference_dtype=None,
        flow_noise_scale=None,
        flow_num_samples=None,
        random_weights=False,
    ):
        """按统一部署配置加载原生 JAX SLA 运行时，支持推理精度覆盖与免 checkpoint 测速。"""
        del flow_noise_scale, flow_num_samples
        from .checkpoint import is_raw_pretrained_dir
        from .runtime import SLARuntime

        resolved_device = device or config.policy.device
        resolved_steps = (
            action_steps if action_steps is not None else config.deployment.action_steps
        )
        resolved_infer_steps = (
            inference_steps if inference_steps is not None else config.deployment.inference_steps
        )
        resolved_dtype = (
            inference_dtype if inference_dtype is not None else config.deployment.inference_dtype
        )
        if random_weights or (checkpoint is not None and is_raw_pretrained_dir(checkpoint)):
            return SLARuntime.from_untrained(
                asdict(config.policy),
                device=resolved_device,
                checkpoint=None if random_weights else checkpoint,
                action_steps=resolved_steps,
                inference_steps=resolved_infer_steps,
                inference_dtype=resolved_dtype or "bfloat16",
            )
        if checkpoint is None:
            raise ValueError("SLA checkpoint is required unless random_weights=True")
        return SLARuntime.from_pretrained(
            checkpoint,
            resolved_device,
            action_steps=resolved_steps,
            inference_steps=resolved_infer_steps,
            inference_dtype=resolved_dtype,
        )

    def evaluate(self, config, checkpoint):
        """使用现有留出帧与报告协议评价 JAX 模型。"""
        from .evaluation import evaluate_checkpoint

        return evaluate_checkpoint(config, checkpoint)

    def deploy_simulation(self, config, checkpoint):
        """复用固定场景、安全门和轨迹评价。"""
        # JAX 运行时已按 policy.device 选卡，无需限制整个进程的可见设备。
        # robosuite 的 EGL 会优先读取 CUDA_VISIBLE_DEVICES；设为 0 会隐藏
        # 配置中的渲染卡，使 JAX 与阴影渲染共卡并触发原始画面花屏。
        if config.camera.offscreen_backend == "egl" and config.camera.render_gpu_device_id >= 0:
            os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", str(config.camera.render_gpu_device_id))
        from welding_path_vla.policies.simulation_rollout import deploy_episodes

        runtime = self.load_runtime(config, checkpoint)
        return deploy_episodes(config, runtime)
