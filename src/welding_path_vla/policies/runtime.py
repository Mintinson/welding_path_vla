"""不同 LeRobot 模型共享的在线运行时。"""

from __future__ import annotations

import json
import logging
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
from draccus.argparsing import parse
from draccus.options import config_type
from lerobot.configs import PreTrainedConfig
from lerobot.utils.device_utils import auto_select_torch_device, is_torch_device_available

from welding_path_vla.core.geometry import relative_ee_actions_from_absolute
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
from welding_path_vla.policies.rl_features import predict_with_features
from welding_path_vla.policies.rtc import make_trained_rtc_prefix, validate_trained_rtc
from welding_path_vla.policies.spec import POLICY_SPECS, RTC_POLICY_SPECS, LeRobotPolicySpec
from welding_path_vla.policies.state_history import RobotStateHistory

if TYPE_CHECKING:
    from torch import Tensor

logger = logging.getLogger(__name__)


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


@dataclass(frozen=True, slots=True)
class RLReferencePacket:
    """冻结 VLA 单帧推理产生的 FlexRLT 状态与参考动作包。

    Attributes:
        z_rl: 冻结基座池化得到的紧凑视觉-语言表征向量，形状 ``(z_dim,)``。
        proprio: 归一化本体状态与方向标量拼接向量，形状 ``(state_dim + 1,)``。
        ref_chunk: 归一化相对动作空间中的参考动作块，形状 ``(chunk_size, 9)``。
        anchor_position: 观测时刻世界系 TCP 位置锚点，形状 ``(3,)``。
        anchor_quaternion_wxyz: 观测时刻世界系 TCP 四元数锚点，形状 ``(4,)``。
    """

    z_rl: np.ndarray
    proprio: np.ndarray
    ref_chunk: np.ndarray
    anchor_position: np.ndarray
    anchor_quaternion_wxyz: np.ndarray


def direction_scalar(direction: str | None) -> float:
    """将焊接方向标签映射为对称标量，供轻量 RL 网络显式感知方向条件。"""
    if direction == "forward":
        return -1.0
    if direction == "reverse":
        return 1.0
    return 0.0


def collate_processed_batches(items: list[dict[str, Any]]) -> dict[str, Any]:
    """将逐帧预处理后的单样本字典沿 batch 维拼接为批量前向输入。"""
    import torch

    collated: dict[str, Any] = {}
    for key in items[0]:
        values = [item[key] for item in items]
        first = values[0]
        if isinstance(first, torch.Tensor):
            collated[key] = torch.cat(values, dim=0)
        elif isinstance(first, list):
            merged: list[Any] = []
            for value in values:
                merged.extend(value)
            collated[key] = merged
        else:
            collated[key] = values
    return collated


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
    # 持久状态只属于当前运行时，同帧 RTC 重算仅读取已提交的记忆。
    memory: Tensor | None = field(default=None, init=False)
    memory_timestamp: float | None = field(default=None, init=False)
    memory_task: tuple | None = field(default=None, init=False)
    last_prediction: Any = field(default=None, init=False)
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
        rtc_spec = RTC_POLICY_SPECS.get(getattr(spec, "family", None))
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
        self.memory = self.last_prediction = None
        self.memory_timestamp = self.memory_task = None
        self.clear_state_history()

    def clear_state_history(self) -> bool:
        """只丢弃短时运动样本，返回是否清除了历史，保留任务记忆。"""
        if self.state_history is None or not self.state_history.samples:
            return False
        self.state_history.samples.clear()
        return True

    def runtime_info(self) -> dict[str, Any]:
        """返回与远端服务和统一部署入口对齐的模型能力元数据。"""
        config = self.policy.config
        resize_shape = getattr(config, "resize_imgs_with_padding", None) or getattr(
            config, "image_resolution", None
        )
        image_max_side = (
            int(max(resize_shape)) if resize_shape is not None and len(resize_shape) == 2 else None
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

    @property
    def uses_memory(self) -> bool:
        """旧策略无任务记忆，保留原有批量前向。"""
        return getattr(getattr(self.policy, "config", None), "use_task_memory", False)

    def predict_processed(self, observation, processed, feature_mode=None, **options):
        """从实测观测提交一次记忆。重复推理复用已提交的快照，RTC 前缀不写入记忆。"""
        if not getattr(getattr(self.policy, "config", None), "use_ms_vla", False):
            if feature_mode is not None:
                return predict_with_features(
                    self.policy, processed, feature_mode=feature_mode, **options
                )
            return self.policy.predict_action_chunk(processed, **options), None
        repeated = self.uses_memory and self.memory_timestamp == observation.timestamp
        result = self.policy.predict_output(
            processed, previous=self.memory, reuse_memory=repeated, **options
        )
        features = result.rl_features
        if feature_mode == "action_chunk":
            features = result.action_chunk.flatten(1)
        elif feature_mode is not None and (
            features is None or feature_mode not in {"auto", "control", "query_mean"}
        ):
            raise ValueError("Use control with a trained MS-VLA readout or action_chunk")
        if self.uses_memory and not repeated:
            self.memory = result.next_memory
            self.memory_timestamp = observation.timestamp
        self.last_prediction = result
        return result.action_chunk, features

    def replay_rl_inputs(self, observations, indices, feature_mode):
        """按轨迹重建记忆，仅在请求位置生成动作。回放结束不保留离线状态。"""
        import torch

        self.reset()
        packets = {}
        try:
            with torch.no_grad(), self.autocast_context():
                for index, obs in enumerate(observations):
                    anchor = index % self.policy.config.n_action_steps == 0
                    if index in indices:
                        # 额外抽样点读取当前历史，但不改变原决策时钟。
                        memory, timestamp = self.memory, self.memory_timestamp
                        packets[index] = self.extract_rl_inputs(obs, feature_mode)
                        if not anchor:
                            self.memory, self.memory_timestamp = memory, timestamp
                    elif anchor:
                        processed = self.preprocessor(self.observation_sample(obs))
                        self.memory = self.policy.observe_memory(processed, self.memory)
                        self.memory_timestamp = obs.timestamp
                    else:
                        self.record_state(obs)
        finally:
            self.reset()
        return packets

    def record_state(self, observation: Observation) -> None:
        """只记录轻量机器人状态，动作复用期间不处理图像或调用模型。"""
        # 开环评估补喂的中间状态不携带指令或图像，不能触发任务切换。
        if self.uses_memory and (observation.instruction or observation.images):
            task = (
                observation.instruction,
                observation.direction,
                observation.welding_speed_mps,
                observation.work_angle_deg,
                observation.travel_angle_deg,
                observation.tool_roll_deg,
            )
            if task != self.memory_task:
                self.memory = self.last_prediction = None
                self.memory_timestamp = None
                self.memory_task = task
                self.action_queue.clear()
                self.clear_state_history()
            if self.memory_timestamp is not None and observation.timestamp < self.memory_timestamp:
                raise ValueError("Out-of-order observation: reset before replaying an episode")
        config = getattr(self.policy, "config", None)
        if not getattr(config, "use_state_history", False):
            return
        if self.state_history is None:
            self.state_history = RobotStateHistory(tuple(config.state_history_offsets_s))
        self.state_history.record(observation.timestamp, observation.state)

    def observe_warmup(self, observation: Observation, step_index: int = 0) -> None:
        """在专家因果预热期间推进状态历史与递归任务记忆，不产生或缓存动作。

        Args:
            observation: 预热步骤产生的真实环境观测。
            step_index: 预热阶段步序号，用于按 ``n_action_steps`` 节拍推进递归记忆。
        """
        self.record_state(observation)
        if not self.uses_memory:
            return
        stride = max(1, int(getattr(self.policy.config, "n_action_steps", 1)))
        if step_index % stride != 0:
            return
        import torch

        with torch.no_grad(), self.autocast_context():
            processed = self.preprocessor(self.observation_sample(observation))
            self.memory = self.policy.observe_memory(processed, self.memory)
            self.memory_timestamp = observation.timestamp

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

        self.prediction_count += 1
        processed = self.preprocessor(self.observation_sample(observation))
        prev_left_over = self.rtc_left_over(prev_abs, prev_orig, execution_horizon, pad_to_horizon)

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
                    actions, _ = self.predict_processed(observation, processed, **rtc_kwargs)
            original = actions[0].detach().to(torch.float32).cpu()
            absolute = self.postprocessor(actions)[0].detach().to(torch.float64).cpu()
        return original, absolute

    def rtc_left_over(
        self,
        prev_abs: Tensor | None,
        prev_orig: Tensor | None,
        execution_horizon: int,
        pad_to_horizon: bool = False,
    ) -> Tensor | None:
        """预处理更新当前锚点后，将未消费的世界系前缀重锚定并归一化。"""
        import torch

        relative_step, normalizer_step = self.relative_action_steps()
        device = torch.device(self.device)
        if prev_abs is not None and prev_abs.numel() > 0 and relative_step is not None:
            return reanchor_rtc_prefix(
                prev_abs,
                relative_step,
                normalizer_step,
                device,
                execution_horizon,
                pad_to_horizon=pad_to_horizon and not self.trained_rtc,
            )
        if prev_orig is not None and prev_orig.numel() > 0:
            return prev_orig[:execution_horizon].to(device)
        return None

    def extract_rtc_rl_inputs(
        self,
        observation: Observation,
        prev_abs: Tensor | None = None,
        prev_orig: Tensor | None = None,
        inference_delay: int = 0,
        execution_horizon: int = 16,
        feature_mode: str = "auto",
    ) -> tuple[RLReferencePacket, Tensor, Tensor]:
        """同一次 guided RTC 前向返回 RL 表征、归一化参考块和世界系参考动作。"""
        import torch

        self.prediction_count += 1
        processed = self.preprocessor(self.observation_sample(observation))
        prefix = self.rtc_left_over(prev_abs, prev_orig, execution_horizon)
        # 引导积分内部需要 enable_grad，不能包装在 inference_mode 中。
        with torch.no_grad():
            with self.autocast_context():
                if self.guided_rtc_config is not None:
                    # 外部引导策略必须沿用部署的专用积分器，不能退化为无引导采样。
                    from welding_path_vla.policies.xvla.modeling_xvla_rtc import (
                        predict_xvla_guided_chunk,
                    )

                    if feature_mode != "action_chunk":
                        raise ValueError("External guided RTC requires feature_mode=action_chunk")
                    actions = predict_xvla_guided_chunk(
                        self.policy,
                        processed,
                        rtc_config=self.guided_rtc_config,
                        prev_chunk_left_over=prefix,
                        inference_delay=inference_delay,
                        execution_horizon=execution_horizon,
                    )
                    features = actions.flatten(1)
                else:
                    actions, features = self.predict_processed(
                        observation,
                        processed,
                        feature_mode=feature_mode,
                        prev_chunk_left_over=prefix,
                        inference_delay=inference_delay,
                        execution_horizon=execution_horizon,
                    )
            original = actions.detach().to(device="cpu", dtype=torch.float32, copy=True)
            absolute = self.postprocessor(actions)[0].detach().to(torch.float64).cpu()
        packet = self.rl_reference_packets([observation], processed, original, features)[0]
        return packet, original[0], absolute

    def predict_absolute_chunk(self, observation: Observation) -> np.ndarray:
        """预测相对动作块，用本次观测 TCP 一次解码为世界系目标。"""
        import torch

        self.prediction_count += 1
        processed = self.preprocessor(self.observation_sample(observation))
        with torch.inference_mode():
            with self.autocast_context():
                relative_chunk, _ = self.predict_processed(observation, processed)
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

    def relative_action_steps(self) -> tuple[RelativeEEActionsProcessorStep | None, Any]:
        """查找预处理器中的相对动作锚点步与统计归一化步。"""
        from lerobot.processor import NormalizerProcessorStep

        relative_step = next(
            (
                step
                for step in self.preprocessor.steps
                if isinstance(step, RelativeEEActionsProcessorStep)
            ),
            None,
        )
        normalizer_step = next(
            (step for step in self.preprocessor.steps if isinstance(step, NormalizerProcessorStep)),
            None,
        )
        return relative_step, normalizer_step

    def extract_rl_inputs(
        self,
        observation: Observation,
        feature_mode: str = "auto",
    ) -> RLReferencePacket:
        """对单帧观测运行冻结基座，返回 FlexRLT 所需的表征与归一化参考块。"""
        return self.extract_rl_inputs_batch(
            [observation],
            batch_size=1,
            feature_mode=feature_mode,
        )[0]

    def extract_rl_inputs_batch(
        self,
        observations: list[Observation],
        batch_size: int = 32,
        feature_mode: str = "auto",
    ) -> list[RLReferencePacket]:
        """批量提取冻结基座表征与归一化参考块，供在线推理与回合末子采样复用。

        Args:
            observations: 待编码的统一观测列表。
            batch_size: GPU 批量前向大小。
            feature_mode: auto 按策略选特征，action_chunk 只使用动作块。

        Returns:
            与 ``observations`` 一一对应的 :class:`RLReferencePacket` 列表。

        Raises:
            ValueError: 当前加载的策略不支持特征提取接口。
            torch.cuda.OutOfMemoryError: 单帧提取仍超出 CUDA 显存容量。
        """
        import torch

        if not observations:
            return []
        packets: list[RLReferencePacket] = []
        if self.uses_memory:
            # 递归模型必须保留决策顺序，不能把时间维当作独立 batch。
            with torch.no_grad(), self.autocast_context():
                for obs in observations:
                    processed = self.preprocessor(self.observation_sample(obs))
                    actions, features = self.predict_processed(obs, processed, feature_mode)
                    packets.extend(self.rl_reference_packets([obs], processed, actions, features))
            return packets
        start, working_size = 0, max(1, batch_size)
        while start < len(observations):
            window = observations[start : start + working_size]
            window_size = len(window)
            processed_items = batched = ref_chunks = features = None
            try:
                processed_items = [
                    self.preprocessor(self.observation_sample(obs)) for obs in window
                ]
                batched = collate_processed_batches(processed_items)
                with torch.inference_mode(), self.autocast_context():
                    ref_chunks, features = predict_with_features(
                        self.policy, batched, feature_mode=feature_mode
                    )
                window_packets = self.rl_reference_packets(window, batched, ref_chunks, features)
            except torch.cuda.OutOfMemoryError:
                if window_size == 1:
                    raise
            else:
                packets.extend(window_packets)
                start += window_size
                continue
            finally:
                del processed_items, batched, ref_chunks, features

            # 退出异常处理后再清缓存，避免异常栈仍引用失败前向的张量。
            torch.cuda.empty_cache()
            working_size = window_size // 2
            logger.warning(
                "CUDA out of memory extracting RL features. Retrying with batch size %d (was %d).",
                working_size,
                window_size,
            )
        return packets

    @staticmethod
    def rl_reference_packets(
        observations: list[Observation],
        processed: dict[str, Any],
        actions: Tensor,
        features: Tensor,
    ) -> list[RLReferencePacket]:
        """同步批量入库与在线 RTC 共享特征、本体状态和 TCP 锚点表示。"""
        import torch

        ref_np = actions.detach().to(torch.float32).cpu().numpy()
        feat_np = features.detach().to(torch.float32).cpu().numpy()
        norm_states = processed["observation.state"].detach().to(torch.float32).cpu().numpy()
        if norm_states.ndim > 2:
            norm_states = norm_states[:, -1, :]
        packets = []
        for obs, reference, feature, norm_state in zip(
            observations,
            ref_np,
            feat_np,
            norm_states,
            strict=True,
        ):
            state = np.asarray(obs.state, dtype=np.float32)
            proprio = np.concatenate(
                (norm_state.reshape(-1), np.asarray([direction_scalar(obs.direction)], np.float32))
            )
            packets.append(
                RLReferencePacket(
                    feature.copy(),
                    proprio,
                    reference.copy(),
                    state[6:9].copy(),
                    state[9:13].copy(),
                )
            )
        return packets

    def decode_normalized_chunk(
        self,
        normalized_chunk: np.ndarray,
        anchor_position: np.ndarray,
        anchor_quaternion_wxyz: np.ndarray,
    ) -> np.ndarray:
        """将归一化相对动作块绑定到指定 TCP 锚点，解码为世界系绝对 9D 目标。

        Args:
            normalized_chunk: 形状 ``(C, 9)`` 的归一化相对动作块。
            anchor_position: 块首帧世界系 TCP 位置 ``(3,)``。
            anchor_quaternion_wxyz: 块首帧世界系 TCP 四元数 ``(4,)``。

        Returns:
            形状 ``(C, 9)`` 的世界系绝对末端目标（FP64）。
        """
        import torch

        relative_step, _ = self.relative_action_steps()
        if relative_step is None:
            raise RuntimeError("当前运行时缺少 RelativeEEActionsProcessorStep, 无法解码相对动作")
        device = torch.device(self.device)
        relative_step.anchor_positions = torch.as_tensor(
            anchor_position, dtype=torch.float32, device=device
        ).reshape(1, 3)
        relative_step.anchor_quaternions = torch.as_tensor(
            anchor_quaternion_wxyz, dtype=torch.float32, device=device
        ).reshape(1, 4)
        chunk_tensor = torch.as_tensor(
            normalized_chunk, dtype=torch.float32, device=device
        ).unsqueeze(0)
        with torch.inference_mode():
            absolute_chunk: torch.Tensor = self.postprocessor(chunk_tensor)
        return absolute_chunk[0].detach().to(torch.float64).cpu().numpy()

    def encode_absolute_chunk(
        self,
        absolute_chunk: np.ndarray,
        anchor_position: np.ndarray,
        anchor_quaternion_wxyz: np.ndarray,
    ) -> np.ndarray:
        """将世界系绝对 9D 轨迹重锚定到指定 TCP 并归一化，供跨步子采样复用。

        Args:
            absolute_chunk: 形状 ``(C, 9)`` 的世界系绝对末端目标序列。
            anchor_position: 目标子采样帧的世界系 TCP 位置 ``(3,)``。
            anchor_quaternion_wxyz: 目标子采样帧的世界系 TCP 四元数 ``(4,)``。

        Returns:
            与策略输出同尺度的归一化相对动作块 ``(C, 9)``（FP32）。
        """
        import torch
        from lerobot.processor.converters import TransitionKey, create_transition

        _, normalizer_step = self.relative_action_steps()
        device = torch.device(self.device)
        abs_tensor = torch.as_tensor(absolute_chunk, dtype=torch.float32, device=device).unsqueeze(
            0
        )
        anchor_pos = torch.as_tensor(anchor_position, dtype=torch.float32, device=device).reshape(
            1, 3
        )
        anchor_quat = torch.as_tensor(
            anchor_quaternion_wxyz, dtype=torch.float32, device=device
        ).reshape(1, 4)
        relative = relative_ee_actions_from_absolute(abs_tensor, anchor_pos, anchor_quat)[0]
        if normalizer_step is not None:
            relative = normalizer_step(create_transition(action=relative))[TransitionKey.ACTION]
        return relative.detach().to(torch.float32).cpu().numpy()


__all__ = [
    "LeRobotRuntime",
    "RLReferencePacket",
    "apply_inference_overrides",
    "direction_scalar",
    "load_policy_config",
]
