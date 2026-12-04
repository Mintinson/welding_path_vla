"""不同 LeRobot 模型共享的在线运行时。"""

from __future__ import annotations

import json
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from draccus.argparsing import parse
from draccus.options import config_type
from lerobot.configs import PreTrainedConfig
from lerobot.utils.device_utils import auto_select_torch_device, is_torch_device_available

from welding_path_vla.dataset.task_parameters import (
    DIRECTION_CODES,
    TASK_DIRECTION,
    TASK_PARAMETERS,
)
from welding_path_vla.policies.action_processors import (
    RelativeEEActionsProcessorStep,
    make_relative_pre_post_processors,
    reanchor_rtc_prefix,
)
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.checkpoint import resolve_checkpoint
from welding_path_vla.policies.rtc import make_trained_rtc_prefix, validate_trained_rtc
from welding_path_vla.policies.spec import POLICY_SPECS, RTC_POLICY_SPECS, LeRobotPolicySpec
from welding_path_vla.policies.state_history import RobotStateHistory


def load_policy_config(
    checkpoint: Path,
    config_class: type[PreTrainedConfig],
) -> PreTrainedConfig:
    """加载 checkpoint 配置，并恢复嵌套的 LeRobot 强类型字段。

    Args:
        checkpoint: 包含 ``config.json`` 的模型目录。
        config_class: 当前策略注册的具体配置类型。

    Returns:
        完整反序列化的策略配置。
    """
    config_path = checkpoint / "config.json"
    config_data = json.loads(config_path.read_text(encoding="utf-8"))
    if "type" in config_data:
        spec = POLICY_SPECS.get(config_data["type"])
        if spec is not None:
            spec.config_class()
        return PreTrainedConfig.from_pretrained(checkpoint)
    with config_type("json"):
        return parse(config_class, config_path, args=[])


def apply_inference_overrides(
    config: PreTrainedConfig,
    action_steps: int | None,
    inference_steps: int | None,
    flow_noise_scale: float | None = None,
    flow_num_samples: int | None = None,
) -> None:
    """覆盖只影响在线部署的动作复用、去噪步数与 Flow 采样平滑参数。

    Args:
        config: 从 checkpoint 恢复的 LeRobot 策略配置。
        action_steps: 每次预测后执行的动作数；``None`` 表示保留 checkpoint 值。
        inference_steps: Flow Matching 去噪步数；``None`` 表示保留 checkpoint 值。
        flow_noise_scale: 可选初始采样噪声缩放系数；``None`` 表示保留配置默认值。
        flow_num_samples: 可选多噪声样本平均份数；``None`` 表示保留配置默认值。

    Raises:
        ValueError: 覆盖值超出动作块长度，或策略不支持指定字段。
    """
    if action_steps is not None:
        if not hasattr(config, "n_action_steps"):
            raise ValueError("当前策略不支持 deployment.action_steps")
        chunk_size = int(config.chunk_size)
        if action_steps > chunk_size:
            raise ValueError(
                f"deployment.action_steps={action_steps} exceeds checkpoint chunk_size={chunk_size}"
            )
        config.n_action_steps = action_steps
    if inference_steps is not None:
        field = next(
            (
                name
                for name in ("num_steps", "num_inference_steps", "num_denoising_steps")
                if hasattr(config, name)
            ),
            None,
        )
        if field is None:
            raise ValueError("当前策略不支持 deployment.inference_steps")
        setattr(config, field, inference_steps)
    if flow_noise_scale is not None and flow_noise_scale != 1.0:
        if not hasattr(config, "flow_noise_scale"):
            raise ValueError("当前策略不支持 deployment.flow_noise_scale")
        config.flow_noise_scale = flow_noise_scale
    if flow_num_samples is not None and flow_num_samples != 1:
        if not hasattr(config, "flow_num_samples"):
            raise ValueError("当前策略不支持 deployment.flow_num_samples")
        config.flow_num_samples = flow_num_samples


@dataclass(slots=True)
class LeRobotRuntime:
    """把项目统一观测送入任意已注册 LeRobot 策略。

    Attributes:
        policy: 已加载并切到 eval 模式的模型。
        preprocessor: checkpoint 保存的输入处理器。
        postprocessor: checkpoint 保存的动作反归一化处理器。
        device: 实际推理设备。
        spec: 当前策略的输入和加载差异。
        action_queue: 同一 TCP 锚点解码后的待执行世界系目标。
        state_history: 可选的短时状态缓冲；每次收到观测都更新，reset 清空。
    """

    policy: Any
    preprocessor: Any
    postprocessor: Any
    device: str
    spec: LeRobotPolicySpec
    # 可选推理精度（None 保持默认，bfloat16 启用低显存混合精度前向）。
    inference_dtype: str | None = None
    action_queue: deque[np.ndarray] = field(default_factory=deque, init=False)
    state_history: RobotStateHistory | None = field(default=None, init=False)
    # 由部署选择硬前缀推理，训练覆盖范围始终从 checkpoint 读取。
    trained_rtc: bool = field(default=False, init=False)
    # 针对不自带 init_rtc_processor 的上游 Flow-Matching 策略（如原生 xVLA）保存引导配置。
    guided_rtc_config: Any | None = field(default=None, init=False)
    # 每条 episode 的真实预测次数和限幅清队列次数，用于解释动作块复用率。
    prediction_count: int = field(default=0, init=False)
    queue_clear_count: int = field(default=0, init=False)
    # 整次部署只加载一次模型；不在 episode reset 时清零。
    model_load_s: float = field(default=0.0, init=False)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path,
        device: str,
        spec: LeRobotPolicySpec,
        action_steps: int | None = None,
        inference_steps: int | None = None,
        inference_dtype: str | None = None,
        flow_noise_scale: float | None = None,
        flow_num_samples: int | None = None,
    ) -> LeRobotRuntime:
        """加载模型、processor 和可选 PEFT adapter，并应用部署推理覆盖。

        PEFT checkpoint 在 CPU 上先执行 ``merge_and_unload()`` 合并 LoRA 并释放
        ``modules_to_save`` 冗余副本后再搬运到推理设备，避免小显存 GPU 发生 OOM。
        """
        import torch

        load_started = perf_counter()
        path = resolve_checkpoint(checkpoint)
        selected = device if is_torch_device_available(device) else str(auto_select_torch_device())
        config_class = spec.config_class()
        config = load_policy_config(path, config_class)
        if not isinstance(config, config_class):
            raise ValueError(f"checkpoint policy is not {spec.display_name}: {path}")
        rtc_spec = RTC_POLICY_SPECS.get(spec.family)
        if rtc_spec is not None and config.type == rtc_spec.policy_type:
            spec = rtc_spec
        policy_class = spec.policy_class()
        config.device = selected
        apply_inference_overrides(
            config,
            action_steps,
            inference_steps,
            flow_noise_scale=flow_noise_scale,
            flow_num_samples=flow_num_samples,
        )

        if config.use_peft:
            from peft import PeftConfig, PeftModel

            adapter = PeftConfig.from_pretrained(path)
            if adapter.base_model_name_or_path:
                policy = policy_class.from_pretrained(
                    adapter.base_model_name_or_path, config=config
                )
            else:
                make_peft_base = getattr(policy_class, "make_peft_base", None)
                if not callable(make_peft_base):
                    raise ValueError(f"PEFT checkpoint does not identify its base model: {path}")
                policy = make_peft_base(config)
            policy = PeftModel.from_pretrained(policy, path, config=adapter)
            policy = policy.merge_and_unload()
        else:
            # 开启 bfloat16 推理时先在 CPU 加载 FP32 权重并降精度，再搬运到 GPU 避免小显存 OOM。
            if inference_dtype == "bfloat16":
                config.device = "cpu"
            try:
                policy = policy_class.from_pretrained(path, config=config)
            finally:
                config.device = selected
        if inference_dtype == "bfloat16":
            policy = policy.to(dtype=torch.bfloat16)
        policy = policy.to(selected).eval()
        prepare_for_inference = getattr(policy, "prepare_for_inference", None)
        if callable(prepare_for_inference):
            prepare_for_inference()
        preprocessor, postprocessor = make_relative_pre_post_processors(
            config,
            pretrained_path=str(path),
            require_saved=True,
            preprocessor_overrides={"device_processor": {"device": selected}},
        )
        runtime = cls(policy, preprocessor, postprocessor, selected, spec, inference_dtype)
        runtime.model_load_s = perf_counter() - load_started
        return runtime

    def seed_inference(self, seed: int) -> None:
        """设置仿真 episode 内 PyTorch 动作头使用的默认随机序列。"""
        import torch

        torch.manual_seed(seed)

    def autocast_context(self) -> Any:
        """按部署精度返回前向上下文；未启用 ``bfloat16`` 时保持默认精度。"""
        import torch

        if self.inference_dtype != "bfloat16":
            return nullcontext()
        return torch.autocast(device_type=torch.device(self.device).type, dtype=torch.bfloat16)

    def reset(self) -> None:
        """清空策略和 processor 的跨步状态。"""
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()
        self.action_queue.clear()
        self.prediction_count = 0
        self.queue_clear_count = 0
        if self.state_history is not None:
            self.state_history.samples.clear()

    def runtime_info(self) -> dict[str, Any]:
        """返回与远端服务和统一部署入口对齐的模型能力元数据。"""
        config = self.policy.config
        resize_shape = getattr(config, "resize_imgs_with_padding", None) or getattr(
            config, "image_resolution", None
        )
        image_max_side = (
            int(max(resize_shape))
            if resize_shape is not None and len(resize_shape) == 2
            else None
        )
        input_features = getattr(config, "input_features", None) or {}
        camera_names = [
            key.removeprefix("observation.images.")
            for key in input_features
            if key.startswith("observation.images.")
        ]
        state_feature = input_features.get("observation.state")
        state_dim = int(state_feature.shape[0]) if state_feature is not None else 13
        use_history = bool(getattr(config, "use_state_history", False))
        offsets = list(getattr(config, "state_history_offsets_s", ())) if use_history else None
        external_guided = (
            not callable(getattr(self.policy, "init_rtc_processor", None))
            and getattr(config, "type", self.spec.policy_type) == "xvla"
        )
        return {
            "policy_type": str(getattr(config, "type", self.spec.policy_type)),
            "device": self.device,
            "inference_dtype": self.inference_dtype,
            "chunk_size": int(getattr(config, "chunk_size", 30)),
            "n_action_steps": int(getattr(config, "n_action_steps", 8)),
            "rtc_supported": external_guided
            or (
                callable(getattr(self.policy, "init_rtc_processor", None))
                and getattr(config, "action_head", "flow_matching") != "l1"
            ),
            "rtc_training_max_delay": getattr(config, "rtc_training_max_delay", 0),
            "image_max_side": image_max_side,
            "camera_names": camera_names or ["global", "wrist"],
            "state_dim": state_dim,
            "state_history_offsets_s": offsets,
        }

    def replay_state_history(self, samples: list[tuple[float, np.ndarray]]) -> None:
        """按时间顺序补录远端客户端在动作块执行期间采集的中间状态。"""
        config = getattr(self.policy, "config", None)
        if not getattr(config, "use_state_history", False):
            return
        if self.state_history is None:
            self.state_history = RobotStateHistory(tuple(config.state_history_offsets_s))
        for timestamp, state in samples:
            self.state_history.record(float(timestamp), state)

    def record_state(self, observation: Observation) -> None:
        """只记录轻量机器人状态，动作复用期间不处理图像或调用模型。"""
        config = getattr(self.policy, "config", None)
        if not getattr(config, "use_state_history", False):
            return
        if self.state_history is None:
            self.state_history = RobotStateHistory(tuple(config.state_history_offsets_s))
        self.state_history.record(observation.timestamp, observation.state)

    def discard_pending_actions(self) -> None:
        """限幅后丢弃旧锚点的余下动作，下一步依据真实 TCP 重新预测。"""
        self.action_queue.clear()
        self.queue_clear_count += 1

    def observation_sample(self, observation: Observation) -> dict[str, Any]:
        """构造 processor 需要的状态、双相机和可选语言输入。"""
        import torch

        state = torch.as_tensor(observation.state, dtype=torch.float32)
        sample: dict[str, Any] = {"observation.state": state}
        self.record_state(observation)
        for name, image in observation.images.items():
            sample[f"observation.images.{name}"] = (
                torch.as_tensor(np.ascontiguousarray(image), dtype=torch.float32)
                .permute(2, 0, 1)
                .div(255)
            )
        if self.spec.language:
            sample["task"] = observation.instruction
        if observation.direction is not None:
            sample[TASK_DIRECTION] = torch.tensor(
                DIRECTION_CODES[observation.direction], dtype=torch.int64
            )
        parameter_values = (
            observation.welding_speed_mps,
            observation.work_angle_deg,
            observation.travel_angle_deg,
            observation.tool_roll_deg,
        )
        if all(value is not None for value in parameter_values):
            sample[TASK_PARAMETERS] = torch.tensor(parameter_values, dtype=torch.float32)
        if not self.spec.processor_adds_batch:
            sample = {
                key: value.unsqueeze(0) if hasattr(value, "unsqueeze") else [value]
                for key, value in sample.items()
            }
        if self.state_history is not None:
            # 缓冲始终返回 batch=1，避免 H 被当作 batch 或被重复补 batch 维。
            sample.update(self.state_history.observation())
        return sample

    def configure_rtc(self, rtc_config: Any | None) -> None:
        """按指定配置初始化或关闭策略的 RTC 处理器。

        Args:
            rtc_config: LeRobot ``RTCConfig`` 实例；传 ``None`` 表示关闭 RTC。

        Raises:
            ValueError: 启用 RTC 但当前策略不支持 ``rtc_processor``。
        """
        enabled = rtc_config is not None and rtc_config.enabled
        trained = enabled and getattr(rtc_config, "mode", "guided") == "trained"
        config = self.policy.config
        if trained:
            validate_trained_rtc(
                rtc_config.execution_horizon,
                config.chunk_size,
                getattr(config, "rtc_training_max_delay", 0),
            )
        init_rtc = getattr(self.policy, "init_rtc_processor", None)
        external_guided = (
            not callable(init_rtc) and getattr(config, "type", self.spec.policy_type) == "xvla"
        )
        self.guided_rtc_config = None
        if callable(init_rtc):
            config.rtc_config = None if trained else rtc_config
            init_rtc()
        elif external_guided and enabled and not trained:
            self.guided_rtc_config = rtc_config
        if (
            enabled
            and not trained
            and getattr(self.policy, "rtc_processor", None) is None
            and self.guided_rtc_config is None
        ):
            raise ValueError(f"当前策略 {config.type} 不支持 RTC 推理")
        self.trained_rtc = trained

    def predict_rtc_chunk(
        self,
        observation: Observation,
        prev_abs: Any | None = None,
        prev_orig: Any | None = None,
        inference_delay: int = 0,
        execution_horizon: int = 12,
        pad_to_horizon: bool = False,
    ) -> tuple[Any, Any]:
        """执行一次完整的 RTC 前缀重锚定、引导去噪与世界系解码。

        Args:
            observation: 本次推理的统一焊接观测。
            prev_abs: 上一动作块尚未执行的世界系绝对 9D 目标 ``(K, 9)``。
            prev_orig: 上一动作块尚未执行的策略归一化空间动作 ``(K, D)``，供无相对动作处理器时回退。
            inference_delay: 估计推理延迟步数。
            execution_horizon: RTC 前缀引导窗口步数。
            pad_to_horizon: 是否把前缀零填充到固定长度以稳定 ``torch.compile`` 形状。

        Returns:
            ``(original, absolute)`` 元组：``original`` 为策略输出空间动作 ``(T, D)``，
            ``absolute`` 为解码后的世界系绝对 9D 目标 ``(T, 9)``（CPU float64）。
        """
        import torch
        from lerobot.processor import NormalizerProcessorStep

        self.prediction_count += 1
        device = torch.device(self.device)
        processed = self.preprocessor(self.observation_sample(observation))
        relative_step = next(
            (
                step
                for step in self.preprocessor.steps
                if isinstance(step, RelativeEEActionsProcessorStep)
            ),
            None,
        )
        normalizer_step = next(
            (
                step
                for step in self.preprocessor.steps
                if isinstance(step, NormalizerProcessorStep)
            ),
            None,
        )
        prev_left_over = None
        if prev_abs is not None and prev_abs.numel() > 0 and relative_step is not None:
            prev_left_over = reanchor_rtc_prefix(
                prev_abs,
                relative_step,
                normalizer_step,
                device,
                execution_horizon,
                pad_to_horizon=pad_to_horizon and not self.trained_rtc,
            )
        elif prev_orig is not None and prev_orig.numel() > 0:
            prev_left_over = prev_orig[:execution_horizon].to(device)

        if self.trained_rtc:
            prefix = make_trained_rtc_prefix(
                prev_left_over,
                inference_delay,
                self.policy.config.rtc_training_max_delay,
                self.policy.config.chunk_size,
            )
            rtc_kwargs = {"rtc_prefix": prefix}
        else:
            rtc_kwargs = {
                "inference_delay": inference_delay,
                "prev_chunk_left_over": prev_left_over,
            }
        # 引导模式在 enable_grad 下计算梯度，外层使用 no_grad 保留其能力。
        with torch.no_grad():
            with self.autocast_context():
                if not self.trained_rtc and self.guided_rtc_config is not None:
                    from welding_path_vla.policies.xvla.modeling_xvla_rtc import (
                        predict_xvla_guided_chunk,
                    )

                    actions = predict_xvla_guided_chunk(
                        self.policy,
                        processed,
                        rtc_config=self.guided_rtc_config,
                        prev_chunk_left_over=prev_left_over,
                        inference_delay=inference_delay,
                        execution_horizon=execution_horizon,
                    )
                else:
                    actions = self.policy.predict_action_chunk(processed, **rtc_kwargs)
            original = actions[0].detach().to(torch.float32).cpu()
            absolute = self.postprocessor(actions)[0].detach().to(torch.float64).cpu()
        return original, absolute

    def predict_absolute_chunk(self, observation: Observation) -> np.ndarray:
        """预测相对动作块，用本次观测 TCP 一次解码为世界系目标。"""
        import torch

        self.prediction_count += 1
        processed = self.preprocessor(self.observation_sample(observation))
        with torch.inference_mode():
            with self.autocast_context():
                relative_chunk = self.policy.predict_action_chunk(processed)
            # 退出 autocast 后由 postprocessor 在 FP32 中反归一化并恢复世界系位姿。
            absolute_chunk: torch.Tensor = self.postprocessor(relative_chunk)
        count = min(self.policy.config.n_action_steps, absolute_chunk.shape[1])
        return absolute_chunk[0, :count].detach().to(torch.float64).cpu().numpy()

    def select_action(self, observation: Observation) -> np.ndarray:
        """返回一个世界系绝对 EE 目标，并按 `n_action_steps` 复用动作块。"""
        # 复用动作块时也保留每周期的实测状态，供下一次预测构造短时历史。
        self.record_state(observation)
        if not self.action_queue:
            self.action_queue.extend(self.predict_absolute_chunk(observation))
        return self.action_queue.popleft()


__all__ = ["LeRobotRuntime", "apply_inference_overrides", "load_policy_config"]
