"""在 LeRobot 原生 rollout 中复用焊接模型的整块推理、RTC 与 ServoP。"""

from __future__ import annotations

import logging
import math
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from threading import Event, Lock, Thread
from time import perf_counter, sleep
from typing import Any

import numpy as np
import torch
from lerobot.policies.rtc import ActionQueue, LatencyTracker
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.rollout import BaseStrategyConfig
from lerobot.rollout.inference import RTCInferenceConfig, SyncInferenceConfig
from lerobot.rollout.inference.base import InferenceEngine
from lerobot.scripts import lerobot_rollout
from lerobot.utils.feature_utils import build_dataset_frame
from scipy.spatial.transform import Rotation

# 导入项目自定义 processor 模块，确保 lerobot-rollout 反序列化 checkpoint 时完成注册。
from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.geometry import (
    quaternion_to_matrix,
    rotation_from_6d_rows,
    rotation_to_6d_rows,
)
from welding_path_vla.dataset.actions import ABSOLUTE_ACTION_NAMES
from welding_path_vla.policies.action_processors import (
    RelativeEEActionsProcessorStep,
    connect_relative_processors,
    reanchor_rtc_prefix,  # noqa: F401
)
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.remote import RemoteLeRobotRuntime
from welding_path_vla.policies.rtc import (
    resolve_rtc_plan,
    validate_trained_rtc,
)
from welding_path_vla.policies.runtime import LeRobotRuntime, apply_inference_overrides
from welding_path_vla.policies.smolvla import configuration_smolvla_rtc  # noqa: F401
from welding_path_vla.policies.spec import POLICY_SPECS, LeRobotPolicySpec
from welding_path_vla.policies.traj_vla_qwen import (  # noqa: F401
    geometry_grounding,
    processor_traj_vla_qwen,
)
from welding_path_vla.policies.traj_vla_qwen.configuration_traj_vla_qwen import TrajVLAQwenConfig
from welding_path_vla.policies.trajectory_vla.configuration_trajectory_vla import (
    TrajectoryVLAConfig,
)
from welding_path_vla.policies.vla_adapter import processor_vla_adapter  # noqa: F401
from welding_path_vla.policies.vla_adapter.configuration_vla_adapter import VLAAdapterConfig
from welding_path_vla.policies.welding_prompt import configure_welding_prompt_builder
from welding_path_vla.policies.xvla import configuration_xvla_rtc  # noqa: F401

from .adapter import ElfinWelding, ElfinWeldingConfig

logger = logging.getLogger(__name__)

# RTC 后台线程事件等待的兜底超时（秒）；正常运行时由 wakeup_event 即时唤醒。
RTC_IDLE_SLEEP_S = 0.01
# RTC 单次瞬时推理异常后的重试退避时间（秒）。
RTC_ERROR_RETRY_DELAY_S = 0.5
# RTC 允许连续出错的最大次数，达到后中止整次 rollout。
RTC_MAX_CONSECUTIVE_ERRORS = 10
# 退出时等待 RTC 后台线程结束的最长超时时间（秒）。
RTC_JOIN_TIMEOUT_S = 3.0
# 编译预热结束后等待各路物理相机重新输出新帧的超时时间（毫秒）。
CAMERA_REFRESH_TIMEOUT_MS = 2000.0
# TT-RTC 反发散交接熔断阈值：拦截因滞后 OOD 引发的异常回拉与大跳变，阻断正反馈震荡。
RTC_MAX_SEAM_POS_JUMP_MM = 5.0
RTC_MAX_SEAM_POS_PULLBACK_MM = 2.0
RTC_MAX_SEAM_ROT_JUMP_DEG = 1.5
RTC_MAX_SEAM_ROT_PULLBACK_DEG = 0.85

native_context_builder = lerobot_rollout.build_rollout_context


def refresh_cameras_after_warmup(robot: ElfinWelding) -> None:
    """编译预热结束后等待各路相机产出新帧，避免首帧触发陈旧帧超时。

    ``torch.compile`` 期间 TorchDynamo 与 Inductor 会长时间占用 Python GIL 和 CPU，
    导致 ``OpenCVCamera`` 后台取帧线程暂时饥饿、时间戳超过 500 ms 阈值。同步等待
    每路相机重新采集一帧后再进入控制循环，可确保 ``read_latest`` 首帧即为新鲜图像。

    Args:
        robot: 已连接的 Elfin 机器人实例。
    """
    for camera in robot.cameras.values():
        camera.async_read(timeout_ms=CAMERA_REFRESH_TIMEOUT_MS)


def policy_spec_for_type(policy_type: str) -> LeRobotPolicySpec:
    """按 LeRobot ``config.type`` 或项目 ``family`` 查找策略规格。

    Args:
        policy_type: 模型配置中的策略类型名（如 ``smolvla``、``pi05``）。

    Returns:
        匹配的策略规格对象。

    Raises:
        ValueError: 未注册对应的策略规格。
    """
    for spec in POLICY_SPECS.values():
        if policy_type in (spec.policy_type, spec.family):
            return spec
    raise ValueError(f"policy pipeline is not implemented: {policy_type}")


class WeldingInferenceEngine(InferenceEngine):
    """适配官方观测格式，逐点消费项目运行时的绝对动作队列。"""

    def __init__(
        self,
        runtime: LeRobotRuntime,
        task: str,
        robot: ElfinWelding,
        hw_features: dict[str, Any],
        keys: list[str],
    ):
        self.runtime, self.task, self.robot = runtime, task, robot
        self.hw_features = hw_features
        self.order = [ABSOLUTE_ACTION_NAMES.index(key.removesuffix(".pos")) for key in keys]

    def start(self) -> None:
        """推理在官方调用线程内运行。"""

    def stop(self) -> None:
        """ServoP 由机器人的断开流程停止；远端运行时在此关闭持久连接。"""
        close = getattr(self.runtime, "close", None)
        if callable(close):
            close()

    def reset(self) -> None:
        self.runtime.reset()

    def warmup_compile(self, raw_obs: dict[str, Any]) -> None:
        """进入控制循环前同步完成一次前向编译预热，避免首拍阻塞相机线程。

        Args:
            raw_obs: 预热使用的单帧原始硬件观测快照。
        """
        started = perf_counter()
        frame = build_dataset_frame(self.hw_features, raw_obs, prefix="observation")
        observation = Observation.from_state(
            perf_counter(),
            {name: frame[f"observation.images.{name}"] for name in self.robot.cameras},
            frame["observation.state"],
            self.robot.task,
            self.task,
        )
        logger.info("开始 Welding Sync 编译预热...")
        self.runtime.predict_absolute_chunk(observation)
        self.runtime.reset()
        logger.info("Welding Sync 编译预热完成 (%.1fs)", perf_counter() - started)

    def get_action(self, obs_frame: dict | None) -> torch.Tensor | None:
        if obs_frame is None:
            return None
        observation = Observation.from_state(
            perf_counter(),
            {name: obs_frame[f"observation.images.{name}"] for name in self.robot.cameras},
            obs_frame["observation.state"],
            self.robot.task,
            self.task,
        )
        return torch.from_numpy(self.runtime.select_action(observation)[self.order])


@dataclass(frozen=True, slots=True)
class RTCChunkTelemetry:
    """单次 RTC 动作块推理的伺服滞后、队列超前与交接连续性遥测。

    Attributes:
        index: 当前 rollout 中第几次正式推理（从 0 计）。
        delay: 送入策略条件的估计延迟步数。
        real_delay: 推理期间实际消费的队列步数。
        discarded: TT-RTC 因实际消耗超限或连续性检查丢弃本次预测块时为 ``True``。
        infer_ms: 单次推理耗时（毫秒）。
        servo_backlog: ``RolloutServo`` 内部尚未插值的排队目标数。
        servo_lag_mm: ``||r_sent - y_t||``（最近提交给伺服的目标与实测 TCP 距离，mm）。
        interp_lag_mm: ``||r_interp - y_t||``（100 Hz 插值器当前下发位姿与实测 TCP 距离，mm）。
        queue_gap_mm: ``||r_pending[0] - r_sent||``（队列下一目标与最近提交目标间距，mm）。
        prefix_lag_mm: ``||r_pending[0] - y_t||``（送入重锚定的前缀起点相对实测 TCP 偏移，mm）。
        seam_jump_mm: 交接处绝对位置跳变 ``||a[d] - a[d-1]||``（mm）。
        seam_signed_mm: 交接处沿前缀切向的有符号位移 ``J_parallel``（负值表示反向回拉，mm）。
        seam_vel_jump_mm: 交接处单步速度突变量 ``||(a[d]-a[d-1])-(a[d-1]-a[d-2])||``（mm）。
        rot_lag_deg: 前缀起点姿态相对当前实测 TCP 姿态的测地线角差（度）。
        rot_seam_jump_deg: 交接处姿态测地线跳变角（度）。
        rot_signed_deg: 交接处沿前缀旋转轴的有符号角步进（负值表示姿态反转回拉，度）。
        rot_vel_jump_deg: 交接处角速度单步突变量 ``|Δθ_d - Δθ_{d-1}|``（度）。
    """

    index: int
    delay: int
    real_delay: int
    discarded: bool
    infer_ms: float
    servo_backlog: int
    servo_lag_mm: float | None
    interp_lag_mm: float | None
    queue_gap_mm: float | None
    prefix_lag_mm: float | None
    seam_jump_mm: float | None
    seam_signed_mm: float | None
    seam_vel_jump_mm: float | None
    rot_lag_deg: float | None = None
    rot_seam_jump_deg: float | None = None
    rot_signed_deg: float | None = None
    rot_vel_jump_deg: float | None = None
    discard_reason: str | None = None


def check_trained_seam_guard(
    seam_jump_mm: float | None,
    seam_signed_mm: float | None,
    rot_seam_jump_deg: float | None,
    rot_signed_deg: float | None,
) -> str | None:
    """检查 TT-RTC 新块在交接处是否触发异常回拉或大跳变，命中时返回拒绝原因。

    真机实测表明：一旦 TT-RTC 因伺服滞后 OOD 在交接处产生显著反向回拉或大跳变，
    合并下发后会造成更大跟踪滞后并触发正反馈指数发散。拦截坏块可保留旧队列安全
    轨迹，让机械臂自然追平滞后再重新规划。
    """
    reasons: list[str] = []
    if seam_signed_mm is not None and seam_signed_mm < -RTC_MAX_SEAM_POS_PULLBACK_MM:
        reasons.append(f"pos_pullback={seam_signed_mm:+.2f}mm")
    if rot_signed_deg is not None and rot_signed_deg < -RTC_MAX_SEAM_ROT_PULLBACK_DEG:
        reasons.append(f"rot_pullback={rot_signed_deg:+.2f}deg")
    if seam_jump_mm is not None and seam_jump_mm > RTC_MAX_SEAM_POS_JUMP_MM:
        reasons.append(f"pos_jump={seam_jump_mm:.2f}mm")
    if rot_seam_jump_deg is not None and rot_seam_jump_deg > RTC_MAX_SEAM_ROT_JUMP_DEG:
        reasons.append(f"rot_jump={rot_seam_jump_deg:.2f}deg")
    return ",".join(reasons) if reasons else None


def valid_rot6d(rows: np.ndarray) -> bool:
    """检查 6D 旋转表示两行向量是否非退化，避免虚拟零测试张量触发归一化异常。"""
    if rows.shape[-1] < 6:
        return False
    first = np.linalg.norm(rows[..., :3], axis=-1)
    second = np.linalg.norm(rows[..., 3:6], axis=-1)
    return bool(np.all(first > 1e-6) and np.all(second > 1e-6))


def geodesic_angle_deg(first_rot: np.ndarray, second_rot: np.ndarray) -> float:
    """计算两个 3×3 旋转矩阵之间的 SO(3) 测地线夹角（度）。"""
    relative = first_rot.T @ second_rot
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def compute_seam_telemetry(
    absolute: torch.Tensor,
    delay: int,
) -> tuple[
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    """计算动作块交接点 ``delay - 1 -> delay`` 的平移与姿态连续性指标。"""
    if delay <= 0 or len(absolute) <= delay:
        return None, None, None, None, None, None
    chunk = absolute[: delay + 1].detach().cpu().numpy().astype(np.float64)
    pos = chunk[:, :3]
    step_vec = pos[delay] - pos[delay - 1]
    seam_jump_mm = float(np.linalg.norm(step_vec) * 1000.0)
    seam_signed_mm = None
    seam_vel_jump_mm: float | None = None
    if delay >= 2:
        prefix_dir = pos[delay - 1] - pos[0]
        prefix_norm = float(np.linalg.norm(prefix_dir))
        if prefix_norm > 1e-6:
            seam_signed_mm = float(np.dot(step_vec, prefix_dir / prefix_norm) * 1000.0)
        prev_step = pos[delay - 1] - pos[delay - 2]
        seam_vel_jump_mm = float(np.linalg.norm(step_vec - prev_step) * 1000.0)

    rot_seam_jump_deg = None
    rot_signed_deg = None
    rot_vel_jump_deg = None
    if chunk.shape[-1] >= 9 and valid_rot6d(chunk[:, 3:9]):
        rotations = rotation_from_6d_rows(chunk[:, 3:9])
        rot_seam_jump_deg = geodesic_angle_deg(rotations[delay - 1], rotations[delay])
        if delay >= 2:
            prev_rot_step = geodesic_angle_deg(rotations[delay - 2], rotations[delay - 1])
            rot_vel_jump_deg = abs(rot_seam_jump_deg - prev_rot_step)
            prefix_rv = Rotation.from_matrix(rotations[0].T @ rotations[delay - 1]).as_rotvec()
            prefix_rv_norm = float(np.linalg.norm(prefix_rv))
            if prefix_rv_norm > 1e-6:
                seam_rv = Rotation.from_matrix(
                    rotations[delay - 1].T @ rotations[delay]
                ).as_rotvec()
                rot_signed_deg = float(np.degrees(np.dot(seam_rv, prefix_rv / prefix_rv_norm)))
    return (
        seam_jump_mm,
        seam_signed_mm,
        seam_vel_jump_mm,
        rot_seam_jump_deg,
        rot_signed_deg,
        rot_vel_jump_deg,
    )


def check_trained_recovery_guard(
    actions: torch.Tensor, servo_target: np.ndarray | None, observation: Observation
) -> str | None:
    """用最后提交的伺服目标与最新实测 TCP 验收恢复首段。

    Args:
        actions: 跳过已消费步数后将要入队的世界系 9D 目标。
        servo_target: 最近提交给伺服的世界系 9D 目标。
        observation: 合并前可用的最新实测状态。

    Returns:
        拒绝原因，首段通过时返回 ``None``。
    """
    if servo_target is None:
        return "missing_servo_target"
    if len(actions) == 0:
        return "empty_chunk"

    first_steps = actions[:2].detach().to(device="cpu", dtype=torch.float64)
    tcp = np.asarray(observation.state[6:13], dtype=np.float64)
    held = torch.as_tensor(servo_target, dtype=torch.float64)
    try:
        tcp_rot = quaternion_to_matrix(tcp[3:])
        measured = torch.from_numpy(np.r_[tcp[:3], rotation_to_6d_rows(tcp_rot)])
        if not torch.isfinite(torch.vstack((measured, held, first_steps))).all():
            return "non_finite_pose"

        # 实测到持位目标的方向用于识别朝滞后位姿的回拉，两处衔接各自检查跳变。
        for source, segment, delay in (
            ("servo_target", torch.vstack((measured, held, first_steps[0])), 2),
            ("measured_tcp", torch.vstack((measured, first_steps[0])), 1),
            ("first_step", first_steps, 1),
        ):
            if len(segment) <= delay:
                continue
            jump, signed, _, rot_jump, rot_signed, _ = compute_seam_telemetry(segment, delay)
            if rot_jump is None:
                return f"{source}:invalid_orientation"
            reason = check_trained_seam_guard(jump, signed, rot_jump, rot_signed)
            if reason:
                return f"{source}:{reason}"
    except ValueError:
        return "invalid_orientation"
    return None


class WeldingRTCInferenceEngine(InferenceEngine):
    """适配焊接 SE(3) 相对动作与结构化提示词的异步 RTC 推理引擎。

    在后台线程中异步调用 ``predict_action_chunk``，并把 ``ActionQueue`` 中尚未执行
    的世界系绝对目标重锚定到当前 TCP 坐标系作为 RTC 引导前缀；主控循环通过
    ``notify_observation`` 投递最新观测，并通过 ``get_action`` 无阻塞取点下发。
    """

    # 允许交互式会话降低常规块日志级别，逐块遥测和异常警告始终保留。
    chunk_log_level = logging.INFO

    def __init__(
        self,
        runtime: LeRobotRuntime,
        task: str,
        robot: ElfinWelding,
        hw_features: dict[str, Any],
        keys: list[str],
        rtc_config: RTCConfig,
        fps: float,
        queue_threshold: int = 30,
        use_torch_compile: bool = False,
        compile_warmup_inferences: int = 2,
        shutdown_event: Event | None = None,
    ) -> None:
        self.runtime = runtime
        self.task = task
        self.robot = robot
        self.hw_features = hw_features
        self.rtc_config = rtc_config
        self.trained_rtc = getattr(rtc_config, "mode", "guided") == "trained"
        info_fn = getattr(runtime, "runtime_info", None)
        info = info_fn() if callable(info_fn) else {}
        policy_cfg = getattr(getattr(runtime, "policy", None), "config", None)
        self.rtc_training_max_delay = int(
            info.get("rtc_training_max_delay", getattr(policy_cfg, "rtc_training_max_delay", 0))
        )
        self.fps = fps
        self.queue_threshold = queue_threshold
        self.use_torch_compile = use_torch_compile
        self.compile_warmup_inferences = compile_warmup_inferences
        self.global_shutdown_event = shutdown_event
        # 从项目统一 9D 动作顺序重排到 LeRobot 期望的 ordered_action_keys 顺序。
        self.order = [ABSOLUTE_ACTION_NAMES.index(key.removesuffix(".pos")) for key in keys]

        # 线程间共享的动作队列、最新观测快照与生命周期状态。
        self.action_queue: ActionQueue | None = None
        self.latest_obs: dict[str, Any] | None = None
        self.inference_count = 0
        self.telemetry: list[RTCChunkTelemetry] = []
        self.obs_lock = Lock()
        self.inference_lock = Lock()
        # 使动作索引、前缀快照和合并在同一消费时钟上对齐。
        self.queue_lock = Lock()
        self.policy_active = Event()
        self.compile_warmup_done = Event()
        self.shutdown_event = Event()
        self.wakeup_event = Event()
        self.rtc_error = Event()
        self.worker_thread: Thread | None = None
        if not self.use_torch_compile:
            self.compile_warmup_done.set()

    @property
    def ready(self) -> bool:
        """``torch.compile`` 预热完成后返回 ``True``；未启用编译时始终为 ``True``。"""
        return self.compile_warmup_done.is_set()

    @property
    def failed(self) -> bool:
        """后台 RTC 推理线程发生不可恢复错误时返回 ``True``。"""
        return self.rtc_error.is_set()

    def start(self) -> None:
        """初始化动作队列并启动后台 RTC 推理线程。"""
        self.action_queue = ActionQueue(self.rtc_config)
        self.latest_obs = None
        self.telemetry.clear()
        self.shutdown_event.clear()
        self.wakeup_event.clear()
        self.rtc_error.clear()
        self.worker_thread = Thread(target=self.run_loop, daemon=True, name="WeldingRTCInference")
        self.worker_thread.start()

    def stop(self) -> None:
        """通知后台 RTC 线程退出并等待收尾，同时释放远端连接。"""
        self.shutdown_event.set()
        self.policy_active.clear()
        self.wakeup_event.set()
        if self.worker_thread is not None and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=RTC_JOIN_TIMEOUT_S)
            if self.worker_thread.is_alive():
                logger.warning("Welding RTC 线程在 %.1fs 内未退出", RTC_JOIN_TIMEOUT_S)
            self.worker_thread = None
        close = getattr(self.runtime, "close", None)
        if callable(close):
            close()

    def pause(self) -> None:
        """暂停后台推理。"""
        self.policy_active.clear()

    def resume(self) -> None:
        """恢复后台推理并立即唤醒后台线程。"""
        self.policy_active.set()
        self.wakeup_event.set()

    def reset(self) -> None:
        """重置策略、处理器状态及已缓存动作队列。"""
        with self.inference_lock:
            self.runtime.reset()
            self.telemetry.clear()
            if self.action_queue is not None:
                self.action_queue.clear()
        self.wakeup_event.set()

    def read_servo_snapshot(
        self,
        observation: Observation | None,
        prev_abs: torch.Tensor | None,
    ) -> tuple[int, float | None, float | None, float | None, float | None, float | None]:
        """读取推理开始瞬间的伺服排队深度、平移/姿态滞后与队列前缀偏移。"""
        servo = getattr(self.robot, "rollout_servo", None)
        backlog = (
            servo.pending_count() if servo is not None and hasattr(servo, "pending_count") else 0
        )
        tcp = (
            np.asarray(observation.state[6:9], dtype=np.float64)
            if observation is not None and len(observation.state) >= 9
            else None
        )
        tcp_quat = (
            np.asarray(observation.state[9:13], dtype=np.float64)
            if observation is not None and len(observation.state) >= 13
            else None
        )
        sent = getattr(servo, "last_submitted_target", None) if servo is not None else None
        interp = getattr(servo, "last_commanded_pose", None) if servo is not None else None
        pending_row = (
            prev_abs[0].detach().cpu().numpy().astype(np.float64)
            if prev_abs is not None and prev_abs.ndim >= 2 and prev_abs.shape[0] > 0
            else None
        )
        pending0 = pending_row[:3] if pending_row is not None and len(pending_row) >= 3 else None
        servo_lag_mm = (
            float(np.linalg.norm(sent[:3] - tcp) * 1000.0)
            if sent is not None and tcp is not None
            else None
        )
        interp_lag_mm = (
            float(np.linalg.norm(interp[:3] - tcp) * 1000.0)
            if interp is not None and tcp is not None
            else None
        )
        queue_gap_mm = (
            float(np.linalg.norm(pending0 - sent[:3]) * 1000.0)
            if pending0 is not None and sent is not None
            else None
        )
        prefix_lag_mm = (
            float(np.linalg.norm(pending0 - tcp) * 1000.0)
            if pending0 is not None and tcp is not None
            else None
        )
        rot_lag_deg = None
        if (
            pending_row is not None
            and len(pending_row) >= 9
            and tcp_quat is not None
            and float(np.linalg.norm(tcp_quat)) > 1e-6
            and valid_rot6d(pending_row[3:9])
        ):
            tcp_rot = quaternion_to_matrix(tcp_quat)
            pending_rot = rotation_from_6d_rows(pending_row[3:9])
            rot_lag_deg = geodesic_angle_deg(tcp_rot, pending_rot)
        return backlog, servo_lag_mm, interp_lag_mm, queue_gap_mm, prefix_lag_mm, rot_lag_deg

    def record_chunk_telemetry(self, entry: RTCChunkTelemetry) -> None:
        """保存单次块遥测并输出精简日志；出现回拉、姿态突变或伺服堆积时升级为 warning。"""
        self.telemetry.append(entry)
        summary = (
            f"RTC chunk#{entry.index}: infer={entry.infer_ms:.1f}ms "
            f"delay={entry.delay}/{entry.real_delay} backlog={entry.servo_backlog} "
            f"servo_lag={entry.servo_lag_mm if entry.servo_lag_mm is not None else -1:.2f}mm "
            f"prefix_lag={entry.prefix_lag_mm if entry.prefix_lag_mm is not None else -1:.2f}mm "
            f"rot_lag={entry.rot_lag_deg if entry.rot_lag_deg is not None else -1:.2f}deg "
            f"J_par={entry.seam_signed_mm if entry.seam_signed_mm is not None else 0.0:+.2f}mm "
            f"r_jump={entry.rot_seam_jump_deg if entry.rot_seam_jump_deg is not None else 0.0:.2f}"
            f"deg r_par={entry.rot_signed_deg if entry.rot_signed_deg is not None else 0.0:+.2f}deg"
        )
        if entry.discarded:
            tag = entry.discard_reason or "discarded"
            summary += f" [REJECTED:{tag}]"
        pos_pullback = entry.seam_signed_mm is not None and entry.seam_signed_mm < -0.5
        rot_pullback = entry.rot_signed_deg is not None and entry.rot_signed_deg < -0.3
        rot_spike = entry.rot_vel_jump_deg is not None and entry.rot_vel_jump_deg > 0.5
        if entry.discarded or pos_pullback or rot_pullback or rot_spike or entry.servo_backlog > 2:
            logger.warning(summary)
        else:
            logger.log(self.chunk_log_level, summary)

    def telemetry_summary(self) -> dict[str, Any]:
        """汇总整次 rollout 的平移/姿态滞后与交接回拉统计，便于直接输出到 JSON 报告。"""
        items = self.telemetry
        if not items:
            return {
                "chunks": 0,
                "discarded_chunks": 0,
                "seam_rejected_chunks": 0,
                "recovery_rejected_chunks": 0,
                "pullback_chunks": 0,
                "rot_pullback_chunks": 0,
            }

        def stats(values: list[float | None]) -> dict[str, float] | None:
            clean = [float(v) for v in values if v is not None]
            if not clean:
                return None
            arr = np.asarray(clean, dtype=np.float64)
            return {
                "p50": round(float(np.percentile(arr, 50)), 3),
                "p95": round(float(np.percentile(arr, 95)), 3),
                "max": round(float(np.max(arr)), 3),
                "min": round(float(np.min(arr)), 3),
            }

        pullbacks = sum(
            1 for item in items if item.seam_signed_mm is not None and item.seam_signed_mm < -0.5
        )
        rot_pullbacks = sum(
            1 for item in items if item.rot_signed_deg is not None and item.rot_signed_deg < -0.3
        )
        seam_rejected = sum(
            1
            for item in items
            if item.discard_reason is not None and item.discard_reason.startswith("seam_guard:")
        )
        return {
            "chunks": len(items),
            "discarded_chunks": sum(1 for item in items if item.discarded),
            "seam_rejected_chunks": seam_rejected,
            "recovery_rejected_chunks": sum(
                1 for item in items if (item.discard_reason or "").startswith("recovery_guard:")
            ),
            "pullback_chunks": pullbacks,
            "rot_pullback_chunks": rot_pullbacks,
            "infer_ms": stats([item.infer_ms for item in items]),
            "delay_steps": stats([float(item.delay) for item in items]),
            "real_delay_steps": stats([float(item.real_delay) for item in items]),
            "servo_backlog": stats([float(item.servo_backlog) for item in items]),
            "servo_lag_mm": stats([item.servo_lag_mm for item in items]),
            "interp_lag_mm": stats([item.interp_lag_mm for item in items]),
            "queue_gap_mm": stats([item.queue_gap_mm for item in items]),
            "prefix_lag_mm": stats([item.prefix_lag_mm for item in items]),
            "rot_lag_deg": stats([item.rot_lag_deg for item in items]),
            "seam_jump_mm": stats([item.seam_jump_mm for item in items]),
            "seam_signed_mm": stats([item.seam_signed_mm for item in items]),
            "seam_vel_jump_mm": stats([item.seam_vel_jump_mm for item in items]),
            "rot_seam_jump_deg": stats([item.rot_seam_jump_deg for item in items]),
            "rot_signed_deg": stats([item.rot_signed_deg for item in items]),
            "rot_vel_jump_deg": stats([item.rot_vel_jump_deg for item in items]),
        }

    def warmup_compile(self, raw_obs: dict[str, Any]) -> None:
        """在进入控制循环和启动 ServoP 前同步完成 RTC 算子/编译预热。

        无论是否开启 ``torch.compile``，都先执行无前缀与带前缀两轮前向，消除首次
        CUDA kernel 初始化、cuBLAS 寻优或显存分配冷启动耗时对延迟估计的污染；开启
        编译时按 ``compile_warmup_inferences`` 预热两条编译图。

        Args:
            raw_obs: 机器人连接后采样的一帧原始硬件观测快照。
        """
        # 至少跑 2 次：第 1 次覆盖无前缀首帧路径，第 2 次覆盖带前缀路径。
        warmup_runs = max(2, self.compile_warmup_inferences) if self.use_torch_compile else 2
        label = "编译预热" if self.use_torch_compile else "算子预热"
        temp_queue = ActionQueue(self.rtc_config)
        temp_tracker = LatencyTracker()
        step_period_s = 1.0 / self.fps
        total_started = perf_counter()
        logger.info("开始 Welding RTC 同步%s (共 %d 次推理)...", label, warmup_runs)
        for index in range(warmup_runs):
            elapsed = self.infer_once(raw_obs, temp_queue, temp_tracker, step_period_s, warmup=True)
            logger.info(
                "Welding RTC %s %d/%d 完成 (%.3fs)",
                label,
                index + 1,
                warmup_runs,
                elapsed,
            )
        self.runtime.reset()
        self.inference_count = 0
        self.compile_warmup_done.set()
        logger.info(
            "Welding RTC 同步%s全部完成 (总耗时 %.2fs)",
            label,
            perf_counter() - total_started,
        )

    def notify_observation(self, obs: dict) -> None:
        """缓存主控循环读取的最新硬件观测，并在条件满足时即时唤醒后台推理线程。"""
        with self.obs_lock:
            self.latest_obs = obs
        self.wakeup_event.set()

    def get_action(self, obs_frame: dict | None) -> torch.Tensor | None:
        """从动作队列无阻塞弹出下一帧世界系动作；余量跌破阈值时即时唤醒后台线程。"""
        if self.action_queue is None:
            return None
        with self.queue_lock:
            action = self.action_queue.get()
            should_wake = self.action_queue.qsize() <= self.queue_threshold
        if should_wake:
            self.wakeup_event.set()
        if action is None:
            return None
        return action[self.order]

    def build_observation(self, raw_obs: dict[str, Any]) -> Observation:
        """把官方原始硬件字典整理为包含焊接任务条件的项目 ``Observation``。"""
        frame = build_dataset_frame(self.hw_features, raw_obs, prefix="observation")
        return Observation.from_state(
            perf_counter(),
            {name: frame[f"observation.images.{name}"] for name in self.robot.cameras},
            frame["observation.state"],
            self.robot.task,
            self.task,
        )

    def check_recovery(
        self, actions: torch.Tensor, raw_obs: dict[str, Any], observation: Observation
    ) -> str | None:
        """在合并前取主线程最新观测与伺服目标，不发起额外硬件读取。"""
        servo = getattr(self.robot, "rollout_servo", None)
        if servo is None:
            return None
        with self.obs_lock:
            latest_obs = self.latest_obs
        if latest_obs is not None and latest_obs is not raw_obs:
            observation = self.build_observation(latest_obs)
        return check_trained_recovery_guard(actions, servo.last_submitted_target, observation)

    def propose_chunk(self, observation, **options):
        """允许派生引擎在同一次基座前向上精修动作，沿用统一调度与遥测。"""
        return self.runtime.predict_rtc_chunk(observation, **options)

    def accept_chunk(self, raw_obs, real_delay: int, length: int) -> bool:
        """在队列锁内核对决策版本，并同步维护逐点来源。"""
        return True

    def infer_once(
        self,
        raw_obs: dict[str, Any],
        queue: ActionQueue,
        latency_tracker: LatencyTracker,
        step_period_s: float,
        *,
        warmup: bool = False,
    ) -> float:
        """执行一次完整的 RTC 预测、SE(3) 解码和队列融合。

        Args:
            raw_obs: 本次推理使用的最新硬件观测快照。
            queue: 主控线程与推理线程共享的动作队列。
            latency_tracker: 历史推理延迟追踪器，用于估计 ``inference_delay``。
            step_period_s: 控制节拍周期 ``1 / fps``（秒）。
            warmup: 为带前缀的编译图提供一帧有效前缀，独立于实际推理延迟。

        Returns:
            本次推理从预处理到后处理完成的总耗时（秒）。
        """
        started = perf_counter()
        with self.inference_lock:
            with self.queue_lock:
                idx_before = queue.get_action_index()
                prev_abs = queue.get_processed_left_over()
                prev_orig = queue.get_left_over()
            has_prev = prev_abs is not None and prev_abs.numel() > 0
            # 使用滑动窗口 P95 而非终身最大值 max()，避免单次偶发抖动永久抬高延迟估计。
            estimated_latency = latency_tracker.p95() or 0.0
            delay = math.ceil(estimated_latency / step_period_s) if has_prev else 0
            if warmup and has_prev:
                delay = 1
            elif self.trained_rtc and has_prev and prev_abs is not None:
                available = min(int(prev_abs.shape[0]), self.rtc_config.execution_horizon)
                delay_cap = (
                    min(self.rtc_training_max_delay, available)
                    if self.rtc_training_max_delay > 0
                    else available
                )
                if delay > delay_cap:
                    logger.warning(
                        "Estimated RTC delay %d exceeds trained/available cap %d; clamping delay",
                        delay,
                        delay_cap,
                    )
                    delay = delay_cap
            observation = self.build_observation(raw_obs)
            backlog, servo_lag_mm, interp_lag_mm, queue_gap_mm, prefix_lag_mm, rot_lag_deg = (
                self.read_servo_snapshot(observation, prev_abs if has_prev else None)
            )
            original, absolute = self.propose_chunk(
                observation,
                prev_abs=prev_abs if has_prev else None,
                prev_orig=prev_orig if has_prev else None,
                inference_delay=delay,
                execution_horizon=self.rtc_config.execution_horizon,
                pad_to_horizon=self.use_torch_compile,
            )
            # 兼容 JAX（SLA）返回的只读 NumPy 数组，复制为可写 CPU Tensor 供队列与遥测使用。
            if not isinstance(original, torch.Tensor):
                original = torch.tensor(original, dtype=torch.float32)
            if not isinstance(absolute, torch.Tensor):
                absolute = torch.tensor(absolute, dtype=torch.float64)
            elapsed = perf_counter() - started
            if self.trained_rtc and delay > 0 and prev_abs is not None:
                # 在交接安全检查与合并前先还原已承诺的世界系前缀，消除重锚定往返舍入误差。
                absolute[:delay] = prev_abs[:delay]
            (
                seam_jump_mm,
                seam_signed_mm,
                seam_vel_jump_mm,
                rot_seam_jump_deg,
                rot_signed_deg,
                rot_vel_jump_deg,
            ) = compute_seam_telemetry(absolute, delay)
            guard_reason = (
                check_trained_seam_guard(
                    seam_jump_mm, seam_signed_mm, rot_seam_jump_deg, rot_signed_deg
                )
                if (not warmup and self.trained_rtc and has_prev and delay > 0)
                else None
            )
            discarded = False
            discard_reason: str | None = None
            with self.queue_lock:
                # 统一以推理期间队列实际消费步数对齐合并，避免 guided 估算差 1 步刷屏告警。
                real_delay = (queue.get_action_index() - idx_before) if has_prev else 0
                if self.trained_rtc and real_delay > delay:
                    discarded = True
                    discard_reason = "delay_exceeded"
                    logger.warning(
                        "Discarded RTC chunk: consumed %d actions, conditioned on %d",
                        real_delay,
                        delay,
                    )
                elif guard_reason is not None:
                    discarded = True
                    discard_reason = f"seam_guard:{guard_reason}"
                    logger.warning(
                        "Rejected TT-RTC chunk (%s): keeping leftover queue to avoid divergence",
                        guard_reason,
                    )
                elif (
                    not warmup
                    and self.trained_rtc
                    and idx_before + real_delay > 0
                    and queue.empty()
                ):
                    # 索引大于零表示队列已消费过，从持位恢复需要独立检查实际入队的首段。
                    recovery_reason = self.check_recovery(
                        absolute[real_delay:], raw_obs, observation
                    )
                    if recovery_reason is not None:
                        discarded = True
                        discard_reason = f"recovery_guard:{recovery_reason}"
                        logger.warning("Rejected TT-RTC recovery chunk (%s)", recovery_reason)
                if not discarded and not self.accept_chunk(raw_obs, real_delay, len(absolute)):
                    discarded, discard_reason = True, "stale_or_empty"
                if not discarded:
                    queue.merge(original, absolute, real_delay, idx_before)
                    self.inference_count += 1
            if not warmup:
                self.record_chunk_telemetry(
                    RTCChunkTelemetry(
                        index=len(self.telemetry),
                        delay=delay,
                        real_delay=real_delay,
                        discarded=discarded,
                        infer_ms=elapsed * 1000.0,
                        servo_backlog=backlog,
                        servo_lag_mm=servo_lag_mm,
                        interp_lag_mm=interp_lag_mm,
                        queue_gap_mm=queue_gap_mm,
                        prefix_lag_mm=prefix_lag_mm,
                        seam_jump_mm=seam_jump_mm,
                        seam_signed_mm=seam_signed_mm,
                        seam_vel_jump_mm=seam_vel_jump_mm,
                        rot_lag_deg=rot_lag_deg,
                        rot_seam_jump_deg=rot_seam_jump_deg,
                        rot_signed_deg=rot_signed_deg,
                        rot_vel_jump_deg=rot_vel_jump_deg,
                        discard_reason=discard_reason,
                    )
                )
        return elapsed

    def run_loop(self) -> None:
        """后台循环：队列余量低于阈值时异步预测新块并更新延迟估计。"""
        try:
            # 用 30 次滑动窗口追踪稳态 P95 延迟，偶发毛刺在滚出窗口后自动恢复。
            latency_tracker = LatencyTracker(maxlen=30)
            step_period_s = 1.0 / self.fps
            # 若进循环前已完成同步编译预热，则无需在正式控制阶段重复丢弃延迟样本。
            warmup_required = (
                0 if self.compile_warmup_done.is_set() else max(1, self.compile_warmup_inferences)
            )
            inference_count = 0
            consecutive_errors = 0

            while not self.shutdown_event.is_set():
                # 先清事件再检查条件，避免通知与 wait 交错造成丢唤醒（lost wakeup）。
                self.wakeup_event.clear()
                if not self.policy_active.is_set():
                    if not self.shutdown_event.is_set():
                        self.wakeup_event.wait(timeout=RTC_IDLE_SLEEP_S)
                    continue
                queue = self.action_queue
                with self.obs_lock:
                    raw_obs = self.latest_obs
                if queue is None or raw_obs is None or queue.qsize() > self.queue_threshold:
                    if not self.shutdown_event.is_set():
                        self.wakeup_event.wait(timeout=RTC_IDLE_SLEEP_S)
                    continue

                try:
                    elapsed = self.infer_once(raw_obs, queue, latency_tracker, step_period_s)
                    inference_count += 1
                    consecutive_errors = 0
                    is_warmup = self.use_torch_compile and inference_count <= warmup_required
                    if is_warmup:
                        latency_tracker.reset()
                    else:
                        latency_tracker.add(elapsed)
                    if (
                        is_warmup
                        and inference_count >= warmup_required
                        and not self.compile_warmup_done.is_set()
                    ):
                        self.compile_warmup_done.set()
                        logger.info("Welding RTC 编译预热完成 (%d 次推理)", inference_count)
                except Exception as error:
                    consecutive_errors += 1
                    logger.error(
                        "Welding RTC 推理出错 (%d/%d): %s",
                        consecutive_errors,
                        RTC_MAX_CONSECUTIVE_ERRORS,
                        error,
                    )
                    logger.debug(traceback.format_exc())
                    if consecutive_errors >= RTC_MAX_CONSECUTIVE_ERRORS:
                        raise
                    sleep(RTC_ERROR_RETRY_DELAY_S)
        except Exception as error:
            logger.error("Welding RTC 后台线程发生致命错误: %s", error)
            logger.error(traceback.format_exc())
            self.rtc_error.set()
            self.compile_warmup_done.set()
            if self.global_shutdown_event is not None:
                self.global_shutdown_event.set()


class RemoteStubPolicy(torch.nn.Module):
    """远端推理模式下跳过本地权重加载的轻量占位策略。"""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.type = getattr(config, "type", "remote")
        self.rtc_processor = None

    @classmethod
    def from_pretrained(cls, *args: Any, config: Any | None = None, **kwargs: Any) -> Any:
        del args, kwargs
        return cls(config)

    def init_rtc_processor(self) -> None:
        """远端模式由服务端执行真实 RTC 初始化，此处保持无操作。"""

    def reset(self) -> None:
        """远端模式由 ``RemoteLeRobotRuntime`` 负责重置。"""


@contextmanager
def elfin_policy_loading(
    inference_dtype: str | None,
    remote_mode: bool = False,
) -> Iterator[None]:
    """在官方 context 加载策略期间注入本地策略查找、CPU PEFT 合并和推理精度。

    LeRobot 原生 ``build_rollout_context`` 仅内置官方策略表，且加载 PEFT 模型后会
    直接把未合并的双份权重搬运到 GPU。此上下文在不修改 LeRobot 源码的前提下，
    回退到项目策略表、在 CPU 上完成 ``merge_and_unload()`` 并在上卡前转换目标精度；
    启用远端推理时直接返回轻量占位策略，避免控制端加载任何本地模型权重。

    Args:
        inference_dtype: 部署配置中的推理精度（``None``、``float32`` 或 ``bfloat16``）。
        remote_mode: 是否为远端推理模式（跳过本地权重与 PEFT 加载）。
    """
    import lerobot.rollout.context as rollout_context
    import peft

    original_get_policy_class = rollout_context.get_policy_class
    original_peft_descriptor = peft.PeftModel.__dict__["from_pretrained"]
    original_peft_loader = peft.PeftModel.from_pretrained

    def cast_for_inference(policy: Any) -> Any:
        if inference_dtype == "bfloat16":
            return policy.to(dtype=torch.bfloat16)
        return policy

    def resolve_policy_class(name: str) -> Any:
        if remote_mode:
            return RemoteStubPolicy
        try:
            policy_class = original_get_policy_class(name)
        except ValueError:
            policy_class = policy_spec_for_type(name).policy_class()
        if inference_dtype != "bfloat16":
            return policy_class

        class PrecisionPolicyLoader:
            """在搬运到推理设备前按部署配置在 CPU 上转换非 PEFT 权重精度。"""

            @staticmethod
            def from_pretrained(*args: Any, **kwargs: Any) -> Any:
                cfg = kwargs.get("config")
                is_peft = cfg is not None and getattr(cfg, "use_peft", False)
                original_device = (
                    getattr(cfg, "device", None) if (cfg is not None and not is_peft) else None
                )
                if original_device is not None:
                    cfg.device = "cpu"
                try:
                    policy = policy_class.from_pretrained(*args, **kwargs)
                finally:
                    if original_device is not None:
                        cfg.device = original_device
                if is_peft:
                    return policy
                return cast_for_inference(policy)

        return PrecisionPolicyLoader

    def load_and_merge_peft(*args: Any, **kwargs: Any) -> Any:
        if remote_mode:
            return args[0]
        merged = original_peft_loader(*args, **kwargs).merge_and_unload()
        return cast_for_inference(merged)

    rollout_context.get_policy_class = resolve_policy_class
    peft.PeftModel.from_pretrained = staticmethod(load_and_merge_peft)
    try:
        yield
    finally:
        rollout_context.get_policy_class = original_get_policy_class
        peft.PeftModel.from_pretrained = original_peft_descriptor


def build_elfin_rollout_context(config, shutdown_event):
    """沿用官方 context，为 Elfin 接好整块解码、RTC、远端推理与高频伺服。"""
    if not isinstance(config.robot, ElfinWeldingConfig):
        return native_context_builder(config, shutdown_event)
    if not config.robot.active:
        raise ValueError("Elfin rollout 需要 --robot.active=true")
    if not isinstance(config.strategy, BaseStrategyConfig) or not isinstance(
        config.inference, (SyncInferenceConfig, RTCInferenceConfig)
    ):
        raise ValueError("Elfin rollout 请使用 --strategy.type=base 且 --inference.type=sync|rtc")
    if config.interpolation_multiplier != 1:
        raise ValueError("Elfin 已在 ServoP 线程插值, 请使用 --interpolation_multiplier=1")

    app_config = AppConfig.load(config.robot.scene_config)
    deployment = app_config.deployment
    inference_dtype = deployment.inference_dtype
    remote_mode = bool(deployment.remote_url)
    inference = config.inference
    rtc_settings = deployment.rtc
    if rtc_settings is not None:
        rtc_plan = resolve_rtc_plan(rtc_settings)
        inference = (
            RTCInferenceConfig(rtc=rtc_plan.rtc_config, queue_threshold=rtc_plan.queue_threshold)
            if rtc_plan.enabled and rtc_plan.rtc_config is not None
            else SyncInferenceConfig()
        )
    trained_rtc = (
        isinstance(inference, RTCInferenceConfig)
        and getattr(inference.rtc, "mode", "guided") == "trained"
    )
    native_config = copy(config)
    # 硬前缀由项目引擎提供，沿用原生同步 context 完成模型与硬件加载。
    native_config.inference = SyncInferenceConfig() if trained_rtc else inference
    if trained_rtc and not remote_mode:
        validate_trained_rtc(
            inference.rtc.execution_horizon,
            getattr(config.policy, "chunk_size", 0),
            getattr(config.policy, "rtc_training_max_delay", 0),
            inference.queue_threshold,
        )
    with elfin_policy_loading(inference_dtype, remote_mode=remote_mode):
        ctx = native_context_builder(native_config, shutdown_event)
    robot = ctx.hardware.robot_wrapper.inner
    remote_runtime: RemoteLeRobotRuntime | None = None
    try:
        if remote_mode:
            assert deployment.remote_url is not None
            remote_runtime = RemoteLeRobotRuntime(
                base_url=deployment.remote_url,
                timeout_s=deployment.remote_timeout_s,
                jpeg_quality=deployment.remote_jpeg_quality,
                image_size=deployment.remote_image_size,
                action_steps=deployment.action_steps or app_config.policy.action_steps,
            )
            if isinstance(inference, RTCInferenceConfig):
                if trained_rtc:
                    validate_trained_rtc(
                        inference.rtc.execution_horizon,
                        remote_runtime.chunk_size,
                        remote_runtime.rtc_training_max_delay,
                        inference.queue_threshold,
                    )
                remote_runtime.configure_rtc(inference.rtc)
                ctx.policy.inference = WeldingRTCInferenceEngine(
                    runtime=remote_runtime,
                    task=config.task,
                    robot=robot,
                    hw_features=ctx.data.hw_features,
                    keys=ctx.data.ordered_action_keys,
                    rtc_config=inference.rtc,
                    fps=config.fps,
                    queue_threshold=inference.queue_threshold,
                    use_torch_compile=False,
                    compile_warmup_inferences=0,
                    shutdown_event=shutdown_event,
                )
            else:
                ctx.policy.inference = WeldingInferenceEngine(
                    remote_runtime,
                    config.task,
                    robot,
                    ctx.data.hw_features,
                    ctx.data.ordered_action_keys,
                )
        else:
            policy = ctx.policy.policy
            apply_inference_overrides(
                policy.config,
                action_steps=None,
                inference_steps=deployment.inference_steps,
                flow_noise_scale=deployment.flow_noise_scale,
                flow_num_samples=deployment.flow_num_samples,
            )
            preprocessor, postprocessor = ctx.policy.preprocessor, ctx.policy.postprocessor
            uses_welding_pipeline = isinstance(
                policy.config, (TrajectoryVLAConfig, TrajVLAQwenConfig, VLAAdapterConfig)
            ) or any(
                isinstance(step, RelativeEEActionsProcessorStep) for step in preprocessor.steps
            )
            if uses_welding_pipeline:
                connect_relative_processors(preprocessor, postprocessor, require_saved=True)
                configure_welding_prompt_builder(preprocessor)
                prepare = getattr(policy, "prepare_for_inference", None)
                if callable(prepare):
                    prepare()
                spec = policy_spec_for_type(policy.config.type)
                runtime = LeRobotRuntime(
                    policy,
                    preprocessor,
                    postprocessor,
                    config.device,
                    spec,
                    inference_dtype=inference_dtype,
                )
                if isinstance(inference, RTCInferenceConfig):
                    if trained_rtc:
                        runtime.configure_rtc(inference.rtc)
                    elif inference.rtc.enabled and getattr(policy, "rtc_processor", None) is None:
                        raise ValueError(f"当前策略 {policy.config.type} 不支持 RTC 推理")
                    ctx.policy.inference = WeldingRTCInferenceEngine(
                        runtime=runtime,
                        task=config.task,
                        robot=robot,
                        hw_features=ctx.data.hw_features,
                        keys=ctx.data.ordered_action_keys,
                        rtc_config=inference.rtc,
                        fps=config.fps,
                        queue_threshold=inference.queue_threshold,
                        use_torch_compile=config.use_torch_compile,
                        compile_warmup_inferences=config.compile_warmup_inferences,
                        shutdown_event=shutdown_event,
                    )
                else:
                    ctx.policy.inference = WeldingInferenceEngine(
                        runtime,
                        config.task,
                        robot,
                        ctx.data.hw_features,
                        ctx.data.ordered_action_keys,
                    )
                if config.use_torch_compile or isinstance(
                    ctx.policy.inference, WeldingRTCInferenceEngine
                ):
                    ctx.policy.inference.warmup_compile(robot.get_observation())
                    refresh_cameras_after_warmup(robot)
        # 官方回初始位按同名关节键构造动作，Elfin 的观测和 TCP 动作键不同。
        ctx.hardware.initial_position = None
        robot.start_servo(config.fps)
        return ctx
    except BaseException:
        if remote_runtime is not None:
            remote_runtime.close()
        robot.disconnect()
        raise


def install_rollout_support() -> None:
    """让 LeRobot 0.6.0 的原生 CLI 采用 Elfin 兼容入口。"""
    lerobot_rollout.build_rollout_context = build_elfin_rollout_context
