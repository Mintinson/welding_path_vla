"""焊接末端相对轨迹的 LeRobot processor。"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch
from lerobot.processor import (
    NormalizerProcessorStep,
    ProcessorStep,
    ProcessorStepRegistry,
    UnnormalizerProcessorStep,
)
from lerobot.processor.converters import EnvTransition, TransitionKey, create_transition
from lerobot.utils.constants import OBS_STATE

from welding_path_vla.core.geometry import (
    absolute_ee_actions_from_relative,
    relative_ee_actions_from_absolute,
)
from welding_path_vla.policies.welding_prompt import configure_welding_prompt_builder

RELATIVE_PROCESSOR = "welding_relative_ee_actions"
ABSOLUTE_PROCESSOR = "welding_absolute_ee_actions"
FLOAT32_ACTION_PROCESSOR = "welding_float32_action"


@ProcessorStepRegistry.register(RELATIVE_PROCESSOR)
@dataclass
class RelativeEEActionsProcessorStep(ProcessorStep):
    """训练前将绝对目标变为共享锚点 relative actions，并缓存当前 TCP。"""

    anchor_positions: torch.Tensor | None = field(default=None, init=False, repr=False)
    anchor_quaternions: torch.Tensor | None = field(default=None, init=False, repr=False)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """缓存观测 TCP；存在动作时在归一化之前转换整段动作。"""
        observation = transition.get(TransitionKey.OBSERVATION, {})
        state = observation.get(OBS_STATE) if observation else None
        if state is None:
            return transition
        anchor_positions = state[..., 6:9].detach().clone().to(dtype=torch.float32)
        anchor_quaternions = state[..., 9:13].detach().clone().to(dtype=torch.float32)
        self.anchor_positions = anchor_positions
        self.anchor_quaternions = anchor_quaternions
        action = transition.get(TransitionKey.ACTION)
        if action is None:
            return transition
        action = action.to(dtype=torch.float32)
        converted = transition.copy()
        cast(Any, converted)[TransitionKey.ACTION] = relative_ee_actions_from_absolute(
            action, anchor_positions, anchor_quaternions
        )
        return converted

    def reset(self) -> None:
        """清除上一轮推理使用的 TCP 锚点。"""
        self.anchor_positions = None
        self.anchor_quaternions = None

    def transform_features(self, features: dict[Any, Any]) -> dict[Any, Any]:
        """动作维数和类型不变。"""
        return features


@ProcessorStepRegistry.register(ABSOLUTE_PROCESSOR)
@dataclass
class AbsoluteEEActionsProcessorStep(ProcessorStep):
    """在 FP32 中将 relative action chunk 恢复为世界系绝对目标。"""

    relative_step: Any = field(default=None, repr=False)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """使用同一次预测缓存的 TCP 解码完整动作块。"""
        action = transition.get(TransitionKey.ACTION)
        if action is None:
            return transition
        step = self.relative_step
        if step is None or step.anchor_positions is None or step.anchor_quaternions is None:
            raise RuntimeError("relative action postprocessor 缺少当前 TCP 锚点")
        action = action.to(dtype=torch.float32)
        anchor_positions = step.anchor_positions.to(device=action.device, dtype=torch.float32)
        anchor_quaternions = step.anchor_quaternions.to(device=action.device, dtype=torch.float32)
        converted = transition.copy()
        cast(Any, converted)[TransitionKey.ACTION] = absolute_ee_actions_from_relative(
            action, anchor_positions, anchor_quaternions
        )
        return converted

    def transform_features(self, features: dict[Any, Any]) -> dict[Any, Any]:
        """动作维数和类型不变。"""
        return features


@ProcessorStepRegistry.register(FLOAT32_ACTION_PROCESSOR)
@dataclass
class Float32ActionProcessorStep(ProcessorStep):
    """在动作反归一化前把模型的低精度输出提升到 FP32。"""

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """保证统计量缩放和后续几何计算不会在 BF16 中进行。"""
        action = transition.get(TransitionKey.ACTION)
        if action is None or not isinstance(action, torch.Tensor):
            return transition
        converted = transition.copy()
        cast(Any, converted)[TransitionKey.ACTION] = action.to(dtype=torch.float32)
        return converted

    def transform_features(self, features: dict[Any, Any]) -> dict[Any, Any]:
        """只改变运行时精度，不改变特征结构。"""
        return features


def connect_relative_processors(preprocessor: Any, postprocessor: Any, require_saved: bool) -> None:
    """插入或连接焊接 relative action processor。"""
    relative = next(
        (step for step in preprocessor.steps if isinstance(step, RelativeEEActionsProcessorStep)),
        None,
    )
    absolute = next(
        (step for step in postprocessor.steps if isinstance(step, AbsoluteEEActionsProcessorStep)),
        None,
    )
    if require_saved and (relative is None or absolute is None):
        raise ValueError("checkpoint 不包含 relative_action processor, 请重新训练或转换 checkpoint")
    if relative is None:
        relative = RelativeEEActionsProcessorStep()
        index = next(
            (
                index
                for index, step in enumerate(preprocessor.steps)
                if isinstance(step, NormalizerProcessorStep)
            ),
            len(preprocessor.steps),
        )
        preprocessor.steps = [*preprocessor.steps[:index], relative, *preprocessor.steps[index:]]
    if absolute is None:
        absolute = AbsoluteEEActionsProcessorStep()
        index = next(
            (
                index + 1
                for index, step in enumerate(postprocessor.steps)
                if isinstance(step, UnnormalizerProcessorStep)
            ),
            0,
        )
        postprocessor.steps = [*postprocessor.steps[:index], absolute, *postprocessor.steps[index:]]

    float32_step = next(
        (step for step in postprocessor.steps if isinstance(step, Float32ActionProcessorStep)),
        None,
    )
    if float32_step is None:
        float32_step = Float32ActionProcessorStep()
    else:
        postprocessor.steps = [step for step in postprocessor.steps if step is not float32_step]
    unnormalizer_index = next(
        (
            index
            for index, step in enumerate(postprocessor.steps)
            if isinstance(step, UnnormalizerProcessorStep)
        ),
        next(
            (
                index
                for index, step in enumerate(postprocessor.steps)
                if isinstance(step, AbsoluteEEActionsProcessorStep)
            ),
            len(postprocessor.steps),
        ),
    )
    postprocessor.steps = [
        *postprocessor.steps[:unnormalizer_index],
        float32_step,
        *postprocessor.steps[unnormalizer_index:],
    ]
    absolute.relative_step = relative


def reanchor_rtc_prefix(
    prev_actions_absolute: torch.Tensor,
    relative_step: Any,
    normalizer_step: Any,
    device: torch.device,
    execution_horizon: int,
    pad_to_horizon: bool = False,
) -> torch.Tensor:
    """将上一块剩余的世界系绝对动作重锚定到当前 TCP 坐标系并归一化。

    RTC 在去噪时需要用上一块未执行前缀引导新动作块。由于焊接模型在当前观测 TCP
    坐标系下输出归一化 SE(3) 相对动作，因此必须先把旧块世界系目标转换到本次观测
    缓存的 TCP 锚点下，再经过训练统计量归一化，保证新旧块处于同一模型动作空间。

    Args:
        prev_actions_absolute: 上一块未执行的世界系 9D 绝对目标 ``[T, 9]``。
        relative_step: 已在当前观测上运行过的相对动作处理器，提供最新 TCP 锚点。
        normalizer_step: 模型前置归一化处理器；无归一化时为 ``None``。
        device: 策略推理所在设备。
        execution_horizon: RTC 前缀引导窗口长度（步数）。
        pad_to_horizon: 开启 ``torch.compile`` 时是否零填充到固定长度以避免重编译。

    Returns:
        对齐到当前 TCP 锚点且与模型输出同尺度的前缀张量 ``[T_prefix, 9]``。
    """
    if relative_step.anchor_positions is None or relative_step.anchor_quaternions is None:
        raise RuntimeError("RTC 重锚定缺少当前观测缓存的 TCP 锚点")
    anchor_pos = relative_step.anchor_positions.to(device=device, dtype=torch.float32)
    anchor_quat = relative_step.anchor_quaternions.to(device=device, dtype=torch.float32)
    prev_batch = prev_actions_absolute.detach().unsqueeze(0).to(device=device, dtype=torch.float32)
    relative = relative_ee_actions_from_absolute(prev_batch, anchor_pos, anchor_quat)[0]
    if normalizer_step is not None:
        relative = normalizer_step(create_transition(action=relative))[TransitionKey.ACTION]
    steps, action_dim = relative.shape
    if steps > execution_horizon:
        relative = relative[:execution_horizon]
    elif pad_to_horizon and steps < execution_horizon:
        padded = torch.zeros((execution_horizon, action_dim), dtype=relative.dtype, device=device)
        padded[:steps] = relative
        relative = padded
    return relative.to(device=device)


def require_relative_checkpoint(path: str | Path) -> None:
    """拒绝继续训练动作语义不明确的旧项目 checkpoint。"""
    root = Path(path)
    config = root / "policy_preprocessor.json"
    if not config.exists():
        raise ValueError(f"checkpoint 缺少 relative_action processor: {root}")
    steps = json.loads(config.read_text(encoding="utf-8")).get("steps", [])
    names = {step.get("registry_name") for step in steps}
    if RELATIVE_PROCESSOR not in names:
        raise ValueError(f"checkpoint 使用旧 delta action 语义, 不能恢复训练: {root}")


def make_relative_pre_post_processors(
    policy_cfg: Any,
    pretrained_path: str | None = None,
    require_saved: bool = False,
    welding_prompt_fields: tuple[str, ...] = (),
    **kwargs: Any,
) -> tuple[Any, Any]:
    """调用 LeRobot 官方工厂，再接入项目的 SE(3) relative action 语义。"""
    from lerobot.policies.factory import make_pre_post_processors

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg, pretrained_path=pretrained_path, **kwargs
    )
    connect_relative_processors(preprocessor, postprocessor, require_saved)
    configure_welding_prompt_builder(preprocessor, welding_prompt_fields)
    return preprocessor, postprocessor


@contextmanager
def relative_processor_factory(welding_prompt_fields: tuple[str, ...] = ()) -> Iterator[None]:
    """在官方训练期间接入 relative action 与 VLM 无关的焊接 prompt。"""
    import lerobot.scripts.lerobot_train as train_module

    original = train_module.make_pre_post_processors

    def factory(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        preprocessor, postprocessor = original(*args, **kwargs)
        connect_relative_processors(preprocessor, postprocessor, require_saved=False)
        configure_welding_prompt_builder(preprocessor, welding_prompt_fields)
        return preprocessor, postprocessor

    train_module.make_pre_post_processors = factory
    try:
        yield
    finally:
        train_module.make_pre_post_processors = original


__all__ = [
    "ABSOLUTE_PROCESSOR",
    "FLOAT32_ACTION_PROCESSOR",
    "RELATIVE_PROCESSOR",
    "AbsoluteEEActionsProcessorStep",
    "Float32ActionProcessorStep",
    "RelativeEEActionsProcessorStep",
    "connect_relative_processors",
    "make_relative_pre_post_processors",
    "reanchor_rtc_prefix",
    "relative_processor_factory",
    "require_relative_checkpoint",
]
