"""Elfin5-Pro 自主沿缝、示教接管与回合末安全复位。"""

from __future__ import annotations

import json
import logging
import os
import sys
import termios
import tty
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from queue import SimpleQueue
from select import select
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from time import perf_counter, sleep
from typing import TYPE_CHECKING, TextIO

import numpy as np

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.domain import Pose
from welding_path_vla.core.geometry import (
    absolute_ee_action_to_pose,
    pose_to_absolute_action,
    rotation_error,
)
from welding_path_vla.dataset.video import VideoRecorder
from welding_path_vla.policies.base import Observation
from welding_path_vla.rl.buffer import EpisodeFrame
from welding_path_vla.rl.config import FlexRLTRealConfig
from welding_path_vla.rl.reference_seam import RealReferenceSeam, SeamProjection
from welding_path_vla.rl.reward import StepRewardInput, WeldingRewardFunction
from welding_path_vla.robot.box_do_monitor import BoxDOMonitor
from welding_path_vla.robot.cps_servo import (
    CPSServo,
    RolloutServo,
    is_within_base_fence,
    pose_to_base_mm_euler,
)

if TYPE_CHECKING:
    from lerobot_robot_welding import ElfinWelding

logger = logging.getLogger(__name__)
PASSIVE_HZ = 30
# 允许 ServoP 启动和插值出现短暂延迟，同时限制控制器变慢时的待执行目标。
MAX_PENDING_TARGETS = 3


def even_video_images(images: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """仅对奇数尺寸补齐末行或末列，满足 H.264 yuv420p 编码要求。"""
    return {
        name: np.pad(image, ((0, image.shape[0] % 2), (0, image.shape[1] % 2), (0, 0)), mode="edge")
        if image.shape[0] % 2 or image.shape[1] % 2
        else image
        for name, image in images.items()
    }


class RealPhase(StrEnum):
    """主动接近、沿缝精修与不可逆的示教器接管。"""

    APPROACH = "approach"
    ALIGNMENT = "alignment"
    TRACKING = "tracking"
    PASSIVE = "passive"


class TerminalKeyMonitor:
    """后台监听单键，离开上下文时恢复终端；非 TTY 不读取输入。"""

    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = sys.stdin if stream is None else stream
        self.enabled = self.stream.isatty()
        self.keys: SimpleQueue[str] = SimpleQueue()
        self.ending = Event()
        self.quit = Event()
        self.intervention = Event()
        self.on_halt: Callable[[], None] | None = None
        self.thread = Thread(target=self.run, name="elfin-terminal", daemon=True)

    def __enter__(self) -> TerminalKeyMonitor:
        if self.enabled:
            self.fd = self.stream.fileno()
            self.settings = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
            self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.ending.set()
        if self.enabled:
            self.thread.join()
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.settings)

    def run(self) -> None:
        """在推理阻塞期间仍能通知伺服线程停止。"""
        while not self.ending.is_set():
            if select([self.fd], [], [], 0.05)[0]:
                key = os.read(self.fd, 1).decode("ascii", errors="ignore")
                if not key:
                    self.feed("q")
                    return
                self.feed(key)

    def feed(self, key: str) -> None:
        """登记一个有效键，供回合线程处理阶段和奖励。"""
        if len(key) != 1 or key not in "gasicrq\r\n":
            return
        if key == "q":
            self.quit.set()
        elif key == "i":
            self.intervention.set()
        self.keys.put(key)
        if key in "icrq" and self.on_halt is not None:
            self.on_halt()
        logger.info("[KEY %s] received", "Enter" if key in "\r\n" else key)

    def drain(self) -> set[str]:
        """取走本拍收到的全部键；退出标志在整个会话中保持。"""
        pending = set()
        while not self.keys.empty():
            pending.add(self.keys.get_nowait())
        return pending


@dataclass(frozen=True, slots=True)
class HILSample:
    """相邻两拍实测配对与两端原始 DO，动作取自后继 TCP。"""

    frame: EpisodeFrame
    successor: Observation
    do: bool
    next_do: bool


@dataclass(frozen=True, slots=True)
class PendingTarget:
    """待确认发送完成的世界系动作，以及提交时的训练阶段。"""

    action: np.ndarray
    completion: Future[None]
    phase: RealPhase
    in_rl_phase: bool
    source: tuple[int, int]
    submitted: float


class RealWeldingChunkEnv:
    """复用 Elfin 观测与 100 Hz 伺服，按回合管理控制权和离线入库数据。"""

    def __init__(
        self,
        robot: ElfinWelding,
        app: AppConfig,
        config: FlexRLTRealConfig,
        do_monitor: BoxDOMonitor,
        keys: TerminalKeyMonitor,
        instruction: str,
        action_hz: float,
    ) -> None:
        self.robot, self.app, self.config = robot, app, config
        self.servo = robot.servo if robot.servo is not None else CPSServo(robot.reader)
        self.do_monitor, self.keys = do_monitor, keys
        self.instruction, self.action_hz = instruction, action_hz
        self.reward_fn = WeldingRewardFunction(config.reward, continuous=True)
        self.reference: RealReferenceSeam | None = None
        self.phase = RealPhase.APPROACH
        self.progress = self.coverage = 0.0
        self.reason = "running"
        self.failed = False
        self.observation: Observation | None = None
        self.prior_position: np.ndarray | None = None
        self.workcell = None
        self.source = (-1, -1)
        self.events = []
        self.error = ""
        self.phase_version = 0
        self.decisions = []
        self.telemetry = []
        self.empty_ticks = 0
        self.scores = {}
        self.last_rejected_target = None
        self.frames: list[EpisodeFrame] = []
        self.hil_samples: list[HILSample] = []
        self.pending: deque[PendingTarget] = deque()
        self.last_target: np.ndarray | None = None
        self.next_action_time = 0.0
        self.on_autonomy_stop: Callable[[], None] | None = None
        self.halt_requested = Event()
        self.keys.on_halt = self.request_stop

    @property
    def done(self) -> bool:
        """人工接管结束前仍属于原回合。"""
        return self.reason != "running"

    @property
    def in_rl_phase(self) -> bool:
        """对准与跟踪按配置共用 RL 头。"""
        return self.phase.value in self.config.rl_phases

    def change_phase(self, phase: RealPhase) -> None:
        """按操作员事件更新版本，已提交动作继续使用原阶段。"""
        self.phase = phase
        self.phase_version += 1
        self.events.append((perf_counter(), phase.value, len(self.frames)))
        self.motion_sample = None

    def calibration(self) -> dict:
        """固定工位的身份和数值标定，独立于参考焊缝。"""
        reader = self.robot.reader
        return dict(
            task=self.app.task.task_id,
            direction=self.app.task.direction,
            host=self.do_monitor.host,
            tcp=reader.tcp.tolist(),
            ucs=reader.ucs.tolist(),
            base_rotation=reader.base_rotation.tolist(),
            base_position=reader.base_position.tolist(),
        )

    def initial_joints(self) -> np.ndarray:
        """每次启动和复位都重新核对标定与独立工位记录。"""
        if self.workcell is None:
            raise RuntimeError("Missing workcell calibration")
        if self.workcell["calibration"] != self.calibration():
            raise RuntimeError("Workcell calibration mismatch")
        joints = np.asarray(self.workcell["initial_joints_deg"], float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("Invalid workcell initial joints")
        return joints

    def request_stop(self) -> None:
        """从键盘线程发出停止信号，由伺服线程结束输出并发送 GrpStop。"""
        if self.phase != RealPhase.PASSIVE:
            self.halt_requested.set()
            rollout = self.robot.rollout_servo
            if rollout is not None:
                rollout.ending.set()
            if self.on_autonomy_stop is not None:
                self.on_autonomy_stop()

    def stop_autonomy(self, *, force: bool = False) -> None:
        """等待伺服线程结束，未启动伺服时可显式停组。"""
        rollout = self.robot.rollout_servo
        self.robot.rollout_servo = None
        self.last_target = None
        if rollout is not None and rollout.thread.ident is not None:
            rollout.close()
        elif force:
            self.servo.stop(force=True)

    def observe(self) -> Observation:
        """统一读取双相机与实测 TCP；自动回合与被动采样使用同一格式。"""
        return self.robot.policy_observation(self.instruction)

    def passive_observations(self) -> Iterator[tuple[Observation, bool]]:
        """按 30 Hz 获取世界系状态、图像及独立 Box 的最新电平。"""
        tick = perf_counter()
        while not self.keys.quit.is_set():
            sleep(max(0.0, tick - perf_counter()))
            tick = perf_counter() + 1 / PASSIVE_HZ
            yield self.observe(), self.do_monitor.read()

    def record_reference_seam(self) -> RealReferenceSeam:
        """固定初始位姿下录制示教脚本，从一次完整 DO 脉冲提取参考。"""
        joints = np.rad2deg(self.robot.reader.read().values[:6])
        if self.do_monitor.read() or self.servo.read_robot_state().moving:
            raise RuntimeError("Reference recording must start at rest with DO low")
        logger.info(
            "[READY] Run the pendant reference script, then press c when it finishes (q to quit)"
        )
        states, flags = [], []
        tick = perf_counter()
        while not self.keys.quit.is_set():
            sleep(max(0.0, tick - perf_counter()))
            tick = perf_counter() + 1 / PASSIVE_HZ
            states.append(self.robot.reader.read().values)
            flags.append(self.do_monitor.read())
            if "c" in self.keys.drain():
                if not flags[-1] and not self.servo.read_robot_state().moving:
                    return RealReferenceSeam.from_recorded_trajectory(
                        np.asarray(states),
                        np.asarray(flags),
                        initial_joints_deg=joints,
                        projection_window_m=self.config.projection_window_mm / 1000,
                    )
                logger.warning(
                    "[KEY c] ignored. Wait for the reference script to finish with DO low"
                )
        raise InterruptedError("Reference recording cancelled")

    def at_initial(self) -> bool:
        """检查当前关节是否已达到复位到位容差（0.1 度）。"""
        joints = np.rad2deg(self.robot.reader.read().values[:6])
        return bool(np.max(np.abs(joints - self.initial_joints())) <= 0.1)

    def start_episode(self) -> Observation:
        """检查固定初始位姿并重置回合记录，等待首个动作块。"""
        if not self.can_reset:
            raise RuntimeError("New episode requires completed pendant handover")
        if not self.at_initial():
            raise RuntimeError("Robot is not at the recorded initial joints")
        state = self.servo.read_robot_state()
        state.ensure_ready()
        if state.moving or self.do_monitor.read():
            raise RuntimeError("Episode requires an idle robot and a low pendant DO")
        self.halt_requested.clear()
        self.keys.intervention.clear()
        self.phase, self.reason, self.failed = RealPhase.APPROACH, "running", False
        self.progress, self.prior_position = 0.0, None
        self.source, self.error = (-1, -1), ""
        self.events.clear()
        self.decisions.clear()
        self.telemetry.clear()
        self.empty_ticks = 0
        self.scores.clear()
        self.last_rejected_target = None
        self.frames.clear()
        self.change_phase(RealPhase.APPROACH)
        self.hil_samples.clear()
        self.pending.clear()
        self.last_target = None
        self.next_action_time = 0.0
        self.observation = self.observe()
        logger.info("[PHASE] APPROACH: a to align, i for pendant control, r to reset, q to quit")
        return self.observation

    def reset_to_initial(self) -> None:
        """回合间停组、垂直抬枪、回到初始关节角；任一阶段异常均停止后续运动。"""
        if not self.can_reset:
            raise RuntimeError("Automatic reset requires completed pendant handover")
        self.stop_autonomy()
        state = self.servo.read_robot_state()
        state.ensure_ready()
        self.robot.reader.read()
        joints = self.initial_joints()
        if state.moving or self.do_monitor.read():
            raise RuntimeError("Pendant motion must end before automatic reset")
        if self.keys.quit.is_set():
            raise InterruptedError("Reset cancelled")
        cfg = self.config

        def cancelled() -> bool:
            return self.keys.quit.is_set() or self.keys.intervention.is_set()

        try:
            self.servo.stop(force=True)
            self.servo.wait_motion_done(cfg.reset_timeout_s, cancelled=cancelled)
            self.servo.lift_z_safe(cfg.lift_mm, cfg.lift_speed_mm_s, cfg.reset_timeout_s, cancelled)
            self.servo.move_to_joints(
                joints,
                cfg.reset_speed_deg_s,
                cfg.reset_timeout_s,
                cancelled,
            )
        except (OSError, RuntimeError, ValueError, KeyboardInterrupt):
            self.servo.stop(force=True)
            raise

    @property
    def can_reset(self) -> bool:
        """接管一旦请求，只有操作员确认示教脚本停稳才能解除复位锁定。"""
        return not (self.failed or self.keys.intervention.is_set() or self.keys.quit.is_set())

    def apply_intervention_penalty(self) -> None:
        """扣减最后一条自主动作回报并切断跨控制权 bootstrap。"""
        if self.frames:
            last = self.frames[-1]
            self.frames[-1] = replace(
                last,
                reward=last.reward - self.config.intervention_penalty,
                terminated=True,
                truncated=False,
            )

    def handle_keys(self) -> bool:
        """处理阶段切换或停止，返回是否应当丢弃当前块的剩余动作。"""
        keys = self.keys.drain()
        if self.keys.quit.is_set() or keys.intersection("icr"):
            self.request_stop()
            rollout = self.robot.rollout_servo
            self.stop_autonomy(force=True)
            interrupted = rollout.current_target if rollout is not None and "i" in keys else None
            self.collect_targets(interrupted)
            self.pending.clear()
            if self.keys.quit.is_set():
                self.reason = "quit"
                logger.warning("[KEY q] Autonomy stopped. Quitting without reset")
            elif "i" in keys:
                self.keys.intervention.set()
                self.change_phase(RealPhase.PASSIVE)
                self.apply_intervention_penalty()
                logger.warning("[KEY i] Autonomy stopped. PASSIVE pendant control")
            else:
                self.reason = "operator_reset" if "r" in keys else "operator_end"
                logger.info(
                    "[KEY %s] Autonomy stopped (%s)", "r" if "r" in keys else "c", self.reason
                )
            return True
        if "a" in keys and self.phase == RealPhase.APPROACH:
            self.change_phase(RealPhase.ALIGNMENT)
            logger.info(
                "[PHASE] a accepted | APPROACH -> ALIGNMENT: s to track, i for pendant control"
            )
            return True
        if "s" in keys and self.phase == RealPhase.ALIGNMENT:
            self.change_phase(RealPhase.TRACKING)
            logger.info(
                "[PHASE] s accepted | ALIGNMENT -> TRACKING: seam tracking active "
                "(c to finish, i for pendant control)"
            )
            return True
        if keys:
            logger.warning("Input ignored in %s", self.phase.name)
        return False

    def check_controller(self) -> None:
        """查询 CPS 控制器保护状态；供主动步和伺服持位线程共用。"""
        self.servo.read_robot_state().ensure_ready()

    def check_target(self, target: np.ndarray, observation: Observation) -> None:
        """检查相邻目标的单步位移及目标和实测 TCP 的 Base 系软围栏。"""
        if not np.isfinite(target).all():
            raise ValueError("Non-finite TCP target")
        # 首步以静止实测位姿为锚点，后续按相邻指令检查步长，排除伺服跟随滞后。
        previous = observation.state[6:9] if self.last_target is None else self.last_target[:3]
        distance_mm = 1000 * np.linalg.norm(target[:3] - previous)
        if distance_mm > self.config.max_step_mm:
            raise ValueError(f"TCP target increment {distance_mm:.2f} mm exceeds step limit")
        pose = absolute_ee_action_to_pose(target)
        previous_q = (
            observation.state[9:13]
            if self.last_target is None
            else absolute_ee_action_to_pose(self.last_target).quaternion_wxyz
        )
        angle = np.rad2deg(np.linalg.norm(rotation_error(pose.quaternion_wxyz, previous_q)))
        lag = 1000 * np.linalg.norm(target[:3] - observation.state[6:9])
        if (
            not np.isfinite(angle)
            or angle > self.config.max_step_deg
            or lag > self.config.max_follow_mm
        ):
            raise ValueError(
                f"TCP rotation or following error exceeds limit: {angle:.3f} deg, {lag:.3f} mm"
            )
        target_mm = pose_to_base_mm_euler(pose, self.robot.reader)
        if not is_within_base_fence(target_mm[:3]):
            raise ValueError(f"Target outside Base TCP fence: {target_mm[:3].tolist()} mm")
        source = Pose(observation.state[6:9], observation.state[9:13])
        if not is_within_base_fence(pose_to_base_mm_euler(source, self.robot.reader)[:3]):
            raise ValueError("Measured TCP is outside Base TCP fence")

    def tracking_reward(
        self,
        before: Observation,
        after: Observation,
        *,
        projection: SeamProjection,
        progress: float,
        completed: bool,
        prior_coverage: float | None = None,
    ) -> float:
        """几何误差使用实际投影，进度奖励只计算新覆盖的有效弧长。"""
        position = after.state[6:9]
        previous = before.state[6:9]
        distance = projection.distance_m
        acceleration = (
            0.0
            if self.prior_position is None
            else float(np.linalg.norm(position - 2 * previous + self.prior_position))
        )
        speed = np.linalg.norm(position - previous) / max(after.timestamp - before.timestamp, 1e-6)
        reward, terms = self.reward_fn.compute(
            StepRewardInput(
                self.progress if prior_coverage is None else prior_coverage,
                progress if prior_coverage is None else self.coverage,
                distance,
                distance <= self.app.evaluation.tracking_band_m,
                after.state[9:13],
                self.reference.target_quaternion_for_progress(projection.progress),
                float(speed),
                self.app.task.speed_mps,
                acceleration,
                False,
                completed,
                False,
            )
        )
        self.progress, self.prior_position = progress, previous
        logger.debug(
            "Tracking progress=%.4f cte_mm=%.2f reward_terms=%s",
            self.progress,
            1000 * distance,
            terms,
        )
        return reward

    def fail(self, error: Exception) -> None:
        """平滑停止自主输出，把控制器错误转化为可持久化的失败回合。"""
        logger.error("Episode stopped: %s", error)
        self.request_stop()
        self.pending.clear()
        self.error = str(error)
        self.failed = True
        self.reason = "intervention_error" if self.keys.intervention.is_set() else "safety_stop"
        if self.reason == "intervention_error":
            self.apply_intervention_penalty()
        try:
            self.stop_autonomy(force=True)
        except (OSError, RuntimeError, ValueError) as stop_error:
            self.error += f" | GrpStop: {stop_error}"
            logger.error("Failed to confirm GrpStop: %s", stop_error)

    @property
    def max_steps(self) -> int:
        """回合允许的动作总数，包含尚在 ServoP 队列中插值的目标。"""
        return self.config.max_steps_per_episode or self.app.deployment.max_steps

    def step_chunk(
        self,
        targets: Iterable[np.ndarray | None | Callable[[], np.ndarray | None]],
        *,
        wait_at_end: bool = True,
    ) -> tuple[Observation, list[EpisodeFrame], bool]:
        """按动作节拍投递并采样，同步重锚定只在整块末尾等待一次。

        Args:
            targets: 世界系动作列表，或在当前节拍采样后读取 RTC 队列的回调。
                队列首次推理或暂时为空时传入 None，继续采样已提交的目标。
            wait_at_end: 同步模式等待已提交目标完成；RTC 模式保持队列流水。
        """
        start = len(self.frames)
        if self.done or self.phase == RealPhase.PASSIVE:
            return self.observation, [], self.done
        try:
            if not self.handle_keys():
                active_rollout = self.robot.rollout_servo
                if active_rollout is not None:
                    active_rollout.check_error()
                for target in targets:
                    if not self.pace_actions():
                        break
                    action = target() if callable(target) else target
                    if action is not None and len(self.frames) + len(self.pending) < self.max_steps:
                        self.step_target(action)
                    if self.handle_keys() or self.done:
                        break

            rollout = self.robot.rollout_servo
            if wait_at_end and rollout is not None and self.pending and not self.done:
                while len(self.pending) > 1 and self.pace_actions():
                    pass
                if not self.done and not self.halt_requested.is_set():
                    try:
                        rollout.wait()
                    except RuntimeError:
                        if not self.halt_requested.is_set() or rollout.error is not None:
                            raise
                    if not self.handle_keys():
                        self.collect_targets()
        except (OSError, RuntimeError, ValueError) as error:
            self.fail(error)
        return self.observation, self.frames[start:], self.done

    def pace_actions(self) -> bool:
        """等待下一个主控节拍，并限制滞后的伺服待播队列长度。"""
        period = 1 / self.action_hz
        while not self.done:
            self.halt_requested.wait(max(0.0, self.next_action_time - perf_counter()))
            now = perf_counter()
            tick = self.next_action_time if now - self.next_action_time < period else now
            if self.handle_keys():
                return False
            self.next_action_time = tick + period
            rollout = self.robot.rollout_servo
            if rollout is not None:
                rollout.check_error()
            self.collect_targets()
            self.report_motion(now)
            # 推理异常也会置停机信号，及时把控制权交给 RTC 回调抛出异常。
            if len(self.pending) < MAX_PENDING_TARGETS or self.halt_requested.is_set():
                return not self.done
        return False

    def report_motion(self, now: float) -> None:
        """每两秒对比目标与实测 TCP 的净变化；无回执时不把旧观测解释为静止。"""
        previous = self.motion_sample
        if previous and now - previous[0] < 2.0:
            return
        self.motion_sample = now, len(self.frames), self.last_target, self.observation
        if previous is None:
            return
        started, count, target, observation = previous
        if count == len(self.frames):
            logger.warning(
                "[NO RECEIPTS] %s %.1fs | empty_ticks=%d",
                self.phase.name,
                now - started,
                self.empty_ticks,
            )
            return
        if target is None:
            target = pose_to_absolute_action(observation.state[6:9], observation.state[9:13])
        command = self.last_target
        if command is None:
            return
        cmd_rotation = rotation_error(
            absolute_ee_action_to_pose(command).quaternion_wxyz,
            absolute_ee_action_to_pose(target).quaternion_wxyz,
        )
        tcp_rotation = rotation_error(self.observation.state[9:13], observation.state[9:13])
        moving = self.moved(observation, self.observation)
        logger.log(
            logging.INFO if moving else logging.WARNING,
            "[%s] %s %.1fs | cmd=%.2fmm/%.2fdeg tcp=%.2fmm/%.2fdeg receipts=%d empty_ticks=%d",
            "MOTION" if moving else "LOW TCP MOTION",
            self.phase.name,
            now - started,
            1000 * np.linalg.norm(command[:3] - target[:3]),
            np.rad2deg(np.linalg.norm(cmd_rotation)),
            1000 * np.linalg.norm(self.observation.state[6:9] - observation.state[6:9]),
            np.rad2deg(np.linalg.norm(tcp_rotation)),
            len(self.frames) - count,
            self.empty_ticks,
        )

    def step_target(self, target: np.ndarray) -> None:
        """仅做软限位并提交目标，控制器状态由伺服线程检查。"""
        self.last_rejected_target = np.asarray(target).tolist()
        self.check_target(target, self.observation)
        if self.robot.rollout_servo is None:
            self.robot.rollout_servo = RolloutServo(
                self.servo, self.action_hz, self.check_controller
            )
        if self.halt_requested.is_set() or not self.can_reset or self.keys.quit.is_set():
            return
        completion = self.robot.rollout_servo.submit(target)
        self.last_rejected_target = None
        self.last_target = np.asarray(target, dtype=np.float64).copy()
        self.pending.append(
            PendingTarget(
                target, completion, self.phase, self.in_rl_phase, self.source, perf_counter()
            )
        )

    def collect_targets(self, interrupted: Future[None] | None = None) -> None:
        """记录已播动作，介入时用停稳后的实测位姿记录被截断的最后一步。"""
        while self.pending and not self.done:
            target = self.pending[0]
            completion = target.completion
            finished = completion.done() and completion.exception() is None
            if not finished and completion is not interrupted:
                break
            self.pending.popleft()
            self.record_target(target, partial=not finished)

    def record_target(self, target: PendingTarget, *, partial: bool) -> None:
        """保留伺服回执与提交时阶段，奖励在运动结束后计算。"""
        before, after = self.observation, self.observe()
        self.observation = after
        stopping = self.halt_requested.is_set()
        truncated = len(self.frames) + 1 >= self.max_steps and not stopping
        executed = (
            pose_to_absolute_action(after.state[6:9], after.state[9:13])
            if partial
            else target.action
        )
        self.frames.append(
            EpisodeFrame(
                before,
                executed,
                0.0,
                False,
                truncated,
                target.in_rl_phase,
                phase=target.phase.value,
                decision_id=target.source[0],
                slot=target.source[1],
                submitted=target.submitted,
                completed=perf_counter(),
                partial=partial,
            )
        )
        if truncated:
            self.reason = "step_limit"
            self.request_stop()

    def record_human_intervention(self, path: str | Path, episode: int) -> None:
        """接管后只读采样，保存所有通过运动门控的示教器阶段。"""
        if self.phase != RealPhase.PASSIVE:
            raise RuntimeError("Human recording requires passive control")
        logger.info("[PASSIVE] Run the pendant script, then press c (q to quit)")
        path = Path(path)
        video_dir = path.with_name(f"{path.stem}_videos")
        recorder = None
        self.prior_position = None
        previous = None
        try:
            for captured in self.passive_observations():
                after, next_do = captured
                if previous is not None:
                    before, do = previous
                    if self.moved(before, after):
                        # 边沿跨越帧仍存盘；两个端点都为高才属于纯沿缝动作。
                        in_rl_phase = do and next_do
                        action = pose_to_absolute_action(after.state[6:9], after.state[9:13])
                        frame = EpisodeFrame(before, action, 0.0, False, False, in_rl_phase, True)
                        self.hil_samples.append(HILSample(frame, after, do, next_do))
                        if recorder is None:
                            recorder = VideoRecorder.start(
                                video_dir, tuple(before.images), PASSIVE_HZ
                            )
                        recorder.append(even_video_images(before.images))
                self.observation = after
                previous = captured
                keys = self.keys.drain()
                if keys.intersection("cr"):
                    state = self.servo.read_robot_state()
                    state.ensure_ready()
                    if not state.moving and not next_do:
                        self.reason = "operator_reset" if "r" in keys else "human_end"
                        self.keys.intervention.clear()
                        logger.info("[PASSIVE] Capture ended (%s)", self.reason)
                        break
                    logger.warning(
                        "[PASSIVE] Input ignored. Wait for standstill and DO low, then press c"
                    )
                elif keys and not self.keys.quit.is_set():
                    logger.warning("[PASSIVE] Input ignored. Press c when finished or q to quit")
        except (OSError, RuntimeError, ValueError) as error:
            logger.error("Passive capture stopped: %s", error)
            self.failed, self.reason = True, "passive_capture_error"
        finally:
            if self.keys.quit.is_set():
                self.reason = "quit"
            started = perf_counter()
            logger.info(
                "HIL capture finished (reason=%s, frames=%d, seam_frames=%d), finalizing files...",
                self.reason,
                len(self.hil_samples),
                sum(sample.frame.in_rl_phase for sample in self.hil_samples),
            )
            videos = ()
            if recorder is not None:
                try:
                    videos = recorder.finish()
                except (OSError, RuntimeError, ValueError) as error:
                    logger.error("HIL video finalization failed: %s", error)
                    self.failed, self.reason = True, "passive_capture_error"
            self.save_hil(path, episode, videos)
            logger.info(
                "Saved HIL trajectory %s with %d videos in %.2fs",
                path,
                len(videos),
                perf_counter() - started,
            )

    def moved(self, before: Observation, after: Observation) -> bool:
        """相邻原始帧平移或旋转超过门限时保留，静止等待不进入轨迹。"""
        distance = np.linalg.norm(after.state[6:9] - before.state[6:9]) * 1000
        angle = np.rad2deg(np.linalg.norm(rotation_error(before.state[9:13], after.state[9:13])))
        return bool(distance > self.config.motion_gate_mm or angle > self.config.motion_gate_deg)

    def save_hil(self, path: str | Path, episode: int, videos: tuple[str, ...] = ()) -> None:
        """存储后继配对、DO、视频路径和任务元信息，供后续 DAgger/SFT。"""
        samples = self.hil_samples
        sources = [sample.frame.observation for sample in samples]
        successors = [sample.successor for sample in samples]
        path = Path(path)
        metadata = dict(
            episode=episode,
            sampling_hz=PASSIVE_HZ,
            timestamp_clock="host_monotonic_seconds",
            action_format="world_xyz_m_rotation_6d",
            task_id=self.app.task.task_id,
            instruction=self.instruction,
            direction=self.app.task.direction,
            reason=self.reason,
            do_box_id=self.do_monitor.box_id,
            do_bit=self.do_monitor.bit,
            videos={
                Path(video).stem: str(Path(video).relative_to(path.parent)) for video in videos
            },
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        # 轨迹只写数值，视频单独编码。原子替换避免中断留下截断的 NPZ。
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                np.savez_compressed(
                    handle,
                    states=np.asarray([obs.state for obs in sources]).reshape(-1, 13),
                    actions=np.asarray(
                        [sample.frame.executed_abs_action for sample in samples]
                    ).reshape(-1, 9),
                    next_states=np.asarray([obs.state for obs in successors]).reshape(-1, 13),
                    timestamps=np.asarray([obs.timestamp for obs in sources]),
                    next_timestamps=np.asarray([obs.timestamp for obs in successors]),
                    do_flags=np.asarray([sample.do for sample in samples], dtype=bool),
                    next_do_flags=np.asarray([sample.next_do for sample in samples], dtype=bool),
                    in_rl_phase=np.asarray(
                        [sample.frame.in_rl_phase for sample in samples], dtype=bool
                    ),
                    is_intervention=np.ones(len(samples), dtype=bool),
                    metadata=json.dumps(metadata),
                )
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
