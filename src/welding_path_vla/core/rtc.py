"""PyTorch 与 JAX 共用的 TT-RTC 延迟及前缀约束。"""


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
