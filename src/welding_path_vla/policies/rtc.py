"""项目训练期 RTC 的配置与 PyTorch 动作前缀操作。"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from torch import Tensor

from welding_path_vla.core.rtc import (
    validate_rtc_training_delay as validate_rtc_training_delay,
)
from welding_path_vla.core.rtc import (
    validate_trained_rtc as validate_trained_rtc,
)
from welding_path_vla.core.rtc import (
    validate_trained_rtc_prefix,
)


@dataclass
class TrainedRTCConfig(RTCConfig):
    """在 LeRobot 0.6 的异步队列配置上标记硬前缀推理。"""

    mode: str = "trained"


def make_rtc_config(
    mode: str,
    execution_horizon: int,
    max_guidance_weight: float,
    prefix_attention_schedule: str,
) -> RTCConfig:
    """构造本地队列与远端请求共用的 RTC 配置。"""
    if mode not in {"guided", "trained"}:
        raise ValueError(f"Invalid RTC inference mode: {mode}")
    config_class = TrainedRTCConfig if mode == "trained" else RTCConfig
    return config_class(
        execution_horizon=execution_horizon,
        max_guidance_weight=max_guidance_weight,
        prefix_attention_schedule=RTCAttentionSchedule[prefix_attention_schedule.upper()],
    )


def rtc_training_time(
    time: Tensor,
    actions: Tensor,
    action_is_pad: Tensor | None,
    max_delay: int,
) -> tuple[Tensor, Tensor | None]:
    """随机保留干净前缀，返回逐步时间与合并前缀、尾帧 padding 后的损失掩码。

    Args:
        time: 每个样本的扩散时间 ``[B]``，0 表示干净动作。
        actions: 干净动作块 ``[B, H, D]``。
        action_is_pad: 无效尾帧掩码 ``[B, H]``。
        max_delay: 训练覆盖的最大延迟步数，0 时保留原整块时间条件。
    """
    if max_delay == 0:
        return time, action_is_pad
    batch_size, horizon = actions.shape[:2]
    delays = torch.randint(max_delay + 1, (batch_size,), device=actions.device)
    if action_is_pad is not None:
        # 短样本也至少留下一个真实后缀动作供监督。
        last_valid = ((~action_is_pad).sum(dim=1) - 1).clamp_min(0)
        delays = torch.minimum(delays, last_valid)
    prefix = torch.arange(horizon, device=actions.device) < delays[:, None]
    loss_mask = prefix if action_is_pad is None else prefix | action_is_pad
    return time[:, None].masked_fill(prefix, 0), loss_mask


@dataclass(slots=True)
class TrainedRTCPrefix:
    """模型归一化空间中的干净前缀及固定形状的动作步掩码。"""

    actions: Tensor
    mask: Tensor

    def freeze(self, actions: Tensor) -> Tensor:
        """覆盖动作块的已承诺部分，并补齐动作专家的隐藏动作维。"""
        prefix = F.pad(self.actions.to(actions), (0, actions.shape[-1] - self.actions.shape[-1]))
        return torch.where(self.mask[:, None], prefix, actions)

    def time(self, time: Tensor) -> Tensor:
        """保持前缀处于干净端点，后缀沿用当前积分时间。"""
        return time[:, None].masked_fill(self.mask, 0)


def make_trained_rtc_prefix(
    previous: Tensor | None,
    delay: int,
    max_delay: int,
    chunk_size: int,
) -> TrainedRTCPrefix | None:
    """校验实际前缀长度，再补到固定的模型预测长度供去噪循环复用。"""
    if delay == 0:
        return None
    available = 0 if previous is None else previous.shape[0]
    validate_trained_rtc_prefix(delay, max_delay, available)
    assert previous is not None
    actions = F.pad(previous[:delay], (0, 0, 0, chunk_size - delay))
    mask = torch.arange(chunk_size, device=previous.device) < delay
    return TrainedRTCPrefix(actions, mask)
