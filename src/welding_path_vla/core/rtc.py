"""PyTorch 与 JAX 共用的 RTC（TT-RTC 与 IT-RTC）纯数学工具与延迟约束。"""

import math

import numpy as np


def validate_rtc_training_delay(max_delay: int, chunk_size: int) -> None:
    """启用 TT-RTC 时至少保留一个待生成动作。"""
    if type(max_delay) is not int or not 0 <= max_delay < chunk_size:
        raise ValueError("rtc_training_max_delay must be an integer in [0, chunk_size)")


def validate_trained_rtc(
    execution_horizon: int,
    chunk_size: int,
    max_delay: int,
    queue_threshold: int | None = None,
) -> None:
    """校验训练覆盖范围、前缀容量与队列触发阈值。"""
    if max_delay <= 0:
        raise ValueError("Trained RTC requires a checkpoint with rtc_training_max_delay > 0")
    if not max_delay <= execution_horizon <= chunk_size - max_delay:
        raise ValueError(
            "Trained RTC requires max_delay <= execution_horizon <= chunk_size - max_delay"
        )
    if queue_threshold is not None and queue_threshold < max_delay:
        raise ValueError("Trained RTC requires queue_threshold >= rtc_training_max_delay")


def validate_trained_rtc_prefix(delay: int, max_delay: int, available: int) -> None:
    """根据实际可用动作数检查请求，避免把形状填充误当作已承诺动作。"""
    if not 0 <= delay <= max_delay:
        raise ValueError(
            f"RTC inference delay {delay} is outside the trained range [0, {max_delay}]"
        )
    if available < delay:
        raise ValueError(f"RTC prefix has {available} steps but inference_delay={delay}")


def rtc_prefix_weights(
    delay: int,
    execution_horizon: int,
    chunk_size: int,
    schedule: str = "EXP",
) -> np.ndarray:
    """构造与 LeRobot ``RTCProcessor`` 一致的 IT-RTC 前缀权重向量。

    前 ``min(delay, end)`` 步为已承诺延迟区间，权重固定为 1；``[start, end)`` 为
    平滑过渡区，按 ``schedule`` 衰减到 0；``[end, chunk_size)`` 权重为 0。

    Args:
        delay: 估计推理延迟步数 ``d``。
        execution_horizon: 前缀重叠引导窗口长度 ``s``。
        chunk_size: 动作块总长度 ``H``。
        schedule: 过渡区衰减策略（``EXP``、``LINEAR``、``ONES`` 或 ``ZEROS``）。

    Returns:
        长度为 ``chunk_size`` 的 ``float32`` 权重数组。
    """
    end = min(max(int(execution_horizon), 0), chunk_size)
    start = min(max(int(delay), 0), end)
    name = schedule.upper()
    weights = np.zeros(chunk_size, dtype=np.float32)
    if name == "ZEROS":
        weights[:start] = 1.0
        return weights
    if name == "ONES":
        weights[:end] = 1.0
        return weights
    if name not in {"LINEAR", "EXP"}:
        raise ValueError(f"Unsupported RTC prefix attention schedule: {schedule}")
    weights[:start] = 1.0
    decay_steps = end - start
    if decay_steps > 0:
        linear = np.linspace(1.0, 0.0, decay_steps + 2, dtype=np.float32)[1:-1]
        weights[start:end] = (
            linear if name == "LINEAR" else linear * np.expm1(linear) / (math.e - 1.0)
        )
    return weights


def rtc_guidance_scale(time: float, max_guidance_weight: float) -> float:
    """按论文与 LeRobot 公式计算当前去噪时刻的 IT-RTC 伪逆引导权重上限。

    项目内 Flow Matching 约定 ``time=1`` 为纯噪声、``time=0`` 为干净动作，对应论文
    中的 ``tau = 1 - time``。

    Args:
        time: 当前 Flow Matching 时间标量，取值在 ``[0, 1]``。
        max_guidance_weight: 引导权重裁剪上限 ``beta_max``。

    Returns:
        裁剪后的非负引导权重标量 ``beta(t)``。
    """
    tau = 1.0 - float(time)
    if tau <= 0.0:
        return float(max_guidance_weight)
    one_minus_tau = 1.0 - tau
    if one_minus_tau <= 0.0:
        return 0.0
    inv_r2 = (one_minus_tau**2 + tau**2) / (one_minus_tau**2)
    return float(min((one_minus_tau / tau) * inv_r2, max_guidance_weight))
