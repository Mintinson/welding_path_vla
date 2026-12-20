"""项目 RTC（TT-RTC 与 IT-RTC）统一方案解析、配置与 PyTorch 前缀引导工具。"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from torch import Tensor

from welding_path_vla.core.rtc import (
    rtc_guidance_scale as rtc_guidance_scale,
)
from welding_path_vla.core.rtc import (
    rtc_prefix_weights as rtc_prefix_weights,
)
from welding_path_vla.core.rtc import (
    validate_rtc_training_delay as validate_rtc_training_delay,
)
from welding_path_vla.core.rtc import (
    validate_trained_rtc as validate_trained_rtc,
)
from welding_path_vla.core.rtc import (
    validate_trained_rtc_prefix,
)

logger = logging.getLogger(__name__)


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
    schedule_name = prefix_attention_schedule.upper()
    if schedule_name not in RTCAttentionSchedule.__members__:
        raise ValueError(f"不支持的 RTC 衰减策略: {prefix_attention_schedule}")
    config_class = TrainedRTCConfig if mode == "trained" else RTCConfig
    return config_class(
        enabled=True,
        execution_horizon=execution_horizon,
        max_guidance_weight=max_guidance_weight,
        prefix_attention_schedule=RTCAttentionSchedule[schedule_name],
    )


@dataclass(frozen=True, slots=True)
class ResolvedRTCPlan:
    """统一解析后的 RTC 运行方案，供控制脚本、服务端与原生 rollout 共享。

    Attributes:
        mode: 生效模式（``off``、``guided`` 或 ``trained``）。
        rtc_config: 启用时对应的 ``RTCConfig`` / ``TrainedRTCConfig``，关闭时为 ``None``。
        queue_threshold: 触发下一次后台异步预测的动作队列余量阈值。
        explicit: 模式是否由 YAML ``deployment.rtc`` 或命令行显式指定。
    """

    mode: str
    rtc_config: RTCConfig | None
    queue_threshold: int
    explicit: bool = False

    @property
    def enabled(self) -> bool:
        """是否启用异步 RTC（含引导式 IT-RTC 与训练期硬前缀 TT-RTC）。"""
        return self.mode != "off" and self.rtc_config is not None

    @property
    def trained(self) -> bool:
        """是否启用训练期硬前缀 TT-RTC。"""
        return self.mode == "trained" and self.rtc_config is not None


def normalize_rtc_mode(mode: str | bool) -> str:
    """规范化 RTC 模式字符串，兼容 YAML/draccus 将无引号 ``off`` 解析为 ``False``。"""
    if isinstance(mode, bool):
        return "off" if not mode else "true"
    normalized = mode.strip().lower()
    return "off" if normalized == "false" else normalized


def resolve_rtc_plan(
    rtc_settings: Any | None = None,
    *,
    mode: str | None = None,
    rtc: bool = False,
    execution_horizon: int | None = None,
    queue_threshold: int | None = None,
    max_guidance_weight: float | None = None,
    prefix_attention_schedule: str | None = None,
    default_execution_horizon: int = 12,
    default_queue_threshold: int = 30,
    default_max_guidance_weight: float = 10.0,
    default_schedule: str = "EXP",
) -> ResolvedRTCPlan:
    """按“命令行覆盖 > YAML ``deployment.rtc`` > 默认值”解析统一 RTC 方案。

    Args:
        rtc_settings: 部署配置中的 ``deployment.rtc``（可为 ``None``）。
        mode: 命令行显式传入的 RTC 模式（``off``/``guided``/``trained``）。
        rtc: 兼容旧版布尔开关 ``--rtc=true``（未指定 ``mode`` 时启用 ``guided``）。
        execution_horizon: 命令行可选覆盖的前缀容量（步数）。
        queue_threshold: 命令行可选覆盖的队列触发阈值。
        max_guidance_weight: 命令行可选覆盖的引导梯度权重上限（仅 ``guided`` 生效）。
        prefix_attention_schedule: 命令行可选覆盖的衰减策略（仅 ``guided`` 生效）。
        default_execution_horizon: 均未指定时的默认前缀容量。
        default_queue_threshold: 均未指定时的默认队列阈值。
        default_max_guidance_weight: 均未指定时的默认引导权重上限。
        default_schedule: 均未指定时的默认衰减策略名称。

    Returns:
        已完成字段合法性检查的 :class:`ResolvedRTCPlan`。
    """
    explicit = mode is not None or rtc_settings is not None
    if mode is not None:
        resolved_mode = normalize_rtc_mode(mode)
    elif rtc_settings is not None:
        resolved_mode = normalize_rtc_mode(rtc_settings.mode)
        if resolved_mode == "off" and rtc:
            resolved_mode = "guided"
            explicit = True
    elif rtc:
        resolved_mode = "guided"
        explicit = True
    else:
        resolved_mode = "off"

    if resolved_mode not in {"off", "guided", "trained"}:
        raise ValueError(f"不支持的 RTC 模式: {resolved_mode} (可选 off/guided/trained)")

    horizon = (
        execution_horizon
        if execution_horizon is not None
        else (
            rtc_settings.execution_horizon
            if rtc_settings is not None
            else default_execution_horizon
        )
    )
    threshold = (
        queue_threshold
        if queue_threshold is not None
        else (
            rtc_settings.queue_threshold
            if rtc_settings is not None
            else default_queue_threshold
        )
    )
    weight = (
        max_guidance_weight
        if max_guidance_weight is not None
        else (
            rtc_settings.max_guidance_weight
            if rtc_settings is not None
            else default_max_guidance_weight
        )
    )
    schedule = (
        prefix_attention_schedule
        if prefix_attention_schedule is not None
        else (
            rtc_settings.prefix_attention_schedule
            if rtc_settings is not None
            else default_schedule
        )
    )
    if horizon < 1 or threshold < 1:
        raise ValueError("RTC execution_horizon 和 queue_threshold 必须为正整数")

    if resolved_mode == "off":
        return ResolvedRTCPlan("off", None, threshold, explicit=explicit)
    rtc_config = make_rtc_config(resolved_mode, horizon, weight, schedule)
    return ResolvedRTCPlan(resolved_mode, rtc_config, threshold, explicit=explicit)


def configure_runtime_rtc(
    runtime: Any,
    plan: ResolvedRTCPlan,
    *,
    allow_fallback: bool = False,
) -> bool:
    """按统一方案校验并配置任意 Flow-Matching 运行时（PyTorch、JAX SLA 或远端代理）。

    Args:
        runtime: 本地 ``LeRobotRuntime`` / ``SLARuntime`` 或远端 ``RemoteLeRobotRuntime``。
        plan: 由 :func:`resolve_rtc_plan` 生成的 RTC 方案。
        allow_fallback: 为 ``True`` 时，策略不支持所请求的非显式 RTC 模式则降级返回 ``False``。

    Returns:
        是否成功启用了 RTC。
    """
    if not plan.enabled or plan.rtc_config is None:
        return False

    info_fn = getattr(runtime, "runtime_info", None)
    info = info_fn() if callable(info_fn) else {}
    policy_config = getattr(getattr(runtime, "policy", None), "config", None)
    policy_type = info.get("policy_type", getattr(policy_config, "type", "unknown"))
    chunk_size = int(info.get("chunk_size", getattr(policy_config, "chunk_size", 0)))
    max_delay = int(
        info.get("rtc_training_max_delay", getattr(policy_config, "rtc_training_max_delay", 0))
    )

    if plan.trained:
        validate_trained_rtc(
            plan.rtc_config.execution_horizon,
            chunk_size,
            max_delay,
            plan.queue_threshold,
        )

    configure_rtc = getattr(runtime, "configure_rtc", None)
    if not callable(configure_rtc):
        if allow_fallback:
            return False
        raise ValueError(f"当前策略 {policy_type} 不支持 RTC 推理")

    try:
        configure_rtc(plan.rtc_config)
    except ValueError:
        if allow_fallback:
            return False
        raise
    return True


def warn_legacy_rtc_flag(
    plan: ResolvedRTCPlan,
    *,
    rtc: bool,
    mode: str | None = None,
    has_yaml_rtc: bool = False,
) -> str | None:
    """使用旧版 ``--rtc=true`` 时输出明确废弃告警，提示当前生效模式与推荐命令。

    Args:
        plan: 由 :func:`resolve_rtc_plan` 解析得到的生效方案。
        rtc: 用户是否显式传入了 ``--rtc=true``。
        mode: 用户显式传入的 ``--rtc_mode`` 值（未传为 ``None``）。
        has_yaml_rtc: YAML 配置中是否定义了 ``deployment.rtc``。

    Returns:
        已输出的告警文案；未触发告警时返回 ``None``。
    """
    if not rtc:
        return None
    if mode is not None:
        message = (
            f"--rtc=true is deprecated and ignored because --rtc_mode={plan.mode} is set. "
            f"Remove --rtc=true and use --rtc_mode={plan.mode} directly."
        )
    elif has_yaml_rtc and plan.mode == "trained":
        message = (
            "--rtc=true is deprecated; deployment.rtc.mode=trained from YAML took precedence "
            "(TT-RTC). Remove --rtc=true or pass --rtc_mode=trained explicitly."
        )
    else:
        message = (
            "--rtc=true is deprecated and defaulted to guided mode (IT-RTC, inference-time "
            "prefix guidance, not TT-RTC). Prefer --rtc_mode=guided for IT-RTC, "
            "--rtc_mode=trained for TT-RTC checkpoints, or set deployment.rtc in YAML."
        )
    logger.warning(message)
    return message


def init_guided_rtc_processor(policy: Any) -> RTCProcessor | None:
    """按策略配置中的 ``rtc_config`` 初始化或清空标准 LeRobot ``RTCProcessor``。"""
    rtc_config = getattr(policy.config, "rtc_config", None)
    processor = RTCProcessor(rtc_config) if rtc_config is not None and rtc_config.enabled else None
    policy.rtc_processor = processor
    return processor


def guided_flow_velocity(
    actions: Tensor,
    time: float | Tensor,
    velocity_fn: Callable[[Tensor], Tensor],
    rtc_config: RTCConfig | None,
    prev_chunk_left_over: Tensor | None,
    inference_delay: int | None,
    execution_horizon: int | None = None,
    rtc_processor: RTCProcessor | None = None,
) -> Tensor:
    """对任意 PyTorch Flow-Matching 速度场施加统一的 IT-RTC 伪逆引导。

    支持所有基于直线流 ``x_t = t * noise + (1 - t) * x_0`` 的策略（包括速度预测与
    ``x_0`` 预测转换后的速度场）。当未开启引导或无可用上一块前缀时，直接返回原始速度。

    Args:
        actions: 当前去噪时刻的动作张量 ``[B, H, D]``。
        time: 当前去噪时间标量或同值张量，``1`` 为纯噪声、``0`` 为干净动作。
        velocity_fn: 仅接收当前动作张量并返回速度场 ``v_t`` 的可调用对象。
        rtc_config: LeRobot ``RTCConfig``；为 ``None`` 或未启用时跳过引导。
        prev_chunk_left_over: 上一动作块尚未执行的重叠前缀 ``[K, A]`` 或 ``[B, K, A]``。
        inference_delay: 估计推理延迟步数 ``d``。
        execution_horizon: 可选覆盖的前缀重叠窗口长度 ``s``。
        rtc_processor: 可选 ``RTCProcessor``，启用调试追踪时同步记录每步引导诊断量。

    Returns:
        与 ``actions`` 同形状的引导后速度张量（已 detach）。
    """
    if (
        rtc_config is None
        or not rtc_config.enabled
        or prev_chunk_left_over is None
        or prev_chunk_left_over.numel() == 0
    ):
        return velocity_fn(actions)

    prefix_source = prev_chunk_left_over
    if prefix_source.ndim == 2:
        prefix_source = prefix_source.unsqueeze(0)
    _, chunk_size, action_dim = actions.shape
    prev_steps = min(prefix_source.shape[1], chunk_size)
    prev_dim = min(prefix_source.shape[2], action_dim)
    horizon = min(
        rtc_config.execution_horizon if execution_horizon is None else execution_horizon,
        prev_steps,
    )
    delay = 0 if inference_delay is None else int(inference_delay)

    prefix = torch.zeros_like(actions)
    prefix[:, :prev_steps, :prev_dim] = prefix_source[:, :prev_steps, :prev_dim].to(actions)
    weight_array = rtc_prefix_weights(
        delay,
        horizon,
        chunk_size,
        rtc_config.prefix_attention_schedule.name,
    )
    weights = torch.from_numpy(weight_array).to(actions)[None, :, None]
    time_scalar = (
        float(time.detach().reshape(-1)[0].item()) if isinstance(time, Tensor) else float(time)
    )
    guidance_weight = rtc_guidance_scale(time_scalar, rtc_config.max_guidance_weight)

    with torch.enable_grad():
        # 在调用速度网络前开启输入梯度，使 VJP 沿动作专家反向传播以平滑衔接后缀动作。
        guided_x = actions.detach().requires_grad_(True)
        velocity = velocity_fn(guided_x)
        clean_estimate = guided_x - time_scalar * velocity
        error = (prefix.to(clean_estimate) - clean_estimate) * weights.to(clean_estimate)
        if prev_dim < action_dim:
            error = error.clone()
            error[..., prev_dim:] = 0.0
        correction = torch.autograd.grad(
            clean_estimate,
            guided_x,
            grad_outputs=error.detach(),
            retain_graph=False,
        )[0]

    guided = (velocity - guidance_weight * correction).detach()
    if rtc_processor is not None and rtc_processor.is_debug_enabled():
        rtc_processor.track(
            time=time_scalar,
            v_t=velocity.detach(),
            x1_t=clean_estimate.detach(),
            correction=correction.detach(),
            err=error.detach(),
            weights=weights,
            guidance_weight=guidance_weight,
            inference_delay=delay,
            execution_horizon=horizon,
        )
    return guided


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
