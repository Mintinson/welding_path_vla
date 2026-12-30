"""通过华沿 CPS SDK 下发世界系 TCP 目标。"""

from collections.abc import Callable
from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass
from inspect import getattr_static
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import perf_counter, sleep

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from welding_path_vla.core.domain import Pose
from welding_path_vla.core.geometry import (
    absolute_ee_action_to_pose,
    quaternion_to_matrix,
    rotation_from_6d_rows,
    rotation_to_6d_rows,
)
from welding_path_vla.robot.cps_reader import CPSStateReader

SERVO_HZ = 100
SERVO_LOOKAHEAD_S = 0.05
# CPS 状态机中的运动、长点动、运动停止中、脚本运行、脚本停止中及制动状态。
BUSY_FSM_STATES = frozenset({25, 26, 27, 34, 37, 42})


def pose_to_base_mm_euler(target: Pose, reader: CPSStateReader) -> np.ndarray:
    """将世界系 TCP 转成 Base 系 XYZ（mm）与固定轴 XYZ 欧拉角（度）。"""
    base_from_world = reader.base_rotation.T
    # 去掉边界处浮点尾差，围栏检查和下发使用同一数值。
    position = (1000 * (base_from_world @ (target.position - reader.base_position))).round(9)
    rotation = base_from_world @ quaternion_to_matrix(target.quaternion_wxyz)
    return np.r_[position, Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)]


def is_within_base_fence(position_mm: np.ndarray) -> bool:
    """判断 Base 系 TCP 位置是否处于工作区软围栏内。"""
    x, y, z = position_mm
    return bool(
        np.isfinite(position_mm).all() and -400 <= x <= 300 and 200 <= y <= 600 and z >= -13
    )


@dataclass(frozen=True, slots=True)
class RobotControllerState:
    """CPS 运动状态与允许继续下发指令的安全条件。

    Attributes:
        moving: 控制器仍报告组运动。
        enabled: 机器人已使能，允许接收运动指令。
        error: 控制器错误标志。
        error_code: 控制器原始错误码。
        paused: 控制器暂停标志。
        emergency_stop: 急停标志。
        safety_guard: 安全保护触发标志。
        in_position: 控制器报告实测已到位。
    """

    moving: bool
    enabled: bool
    error: bool
    error_code: int
    paused: bool
    emergency_stop: bool
    safety_guard: bool
    in_position: bool

    def ensure_ready(self) -> None:
        """控制器上报故障、保护或暂停时中止本次运动。"""
        if (
            self.error
            or self.error_code
            or self.emergency_stop
            or self.safety_guard
            or self.paused
            or not self.enabled
        ):
            raise RuntimeError(f"Robot controller not ready: {self}")


class TCPInterpolation:
    """在同一时间轴上对位置线性插值，对姿态做球面插值。"""

    def __init__(self, actions: np.ndarray, action_hz: float) -> None:
        self.positions = actions[:, :3]
        self.times = np.arange(len(actions)) / action_hz
        self.orientation = Slerp(
            self.times, Rotation.from_matrix(rotation_from_6d_rows(actions[:, 3:]))
        )
        self.duration = float(self.times[-1])

    def sample(self, elapsed: float) -> np.ndarray:
        time = min(max(0.0, elapsed), self.duration)
        xyz = [np.interp(time, self.times, axis) for axis in self.positions.T]
        return np.r_[xyz, rotation_to_6d_rows(self.orientation(time).as_matrix())]


class CPSServo:
    """独立控制会话，复用采集端的基座外参与当前工具标定。"""

    def __init__(
        self,
        reader: CPSStateReader,
        lookahead_s: float = SERVO_LOOKAHEAD_S,
        servo_param: float | None = None,
    ) -> None:
        self.reader = reader
        self.lookahead_s = float(lookahead_s)
        # HR6.5.19+ 中 HRIF_StartServo 第 3 参在 0~1 为更新周期(s)，>=1 为刚度增益系数(推荐 8000)。
        self.servo_param = 1 / SERVO_HZ if servo_param is None else float(servo_param)
        self.active = False
        self.last_euler: np.ndarray | None = None

    def start(self) -> None:
        """启动 ServoP，按不超过前瞻时间一半且上限 12 ms 的短等待完成初始化。"""
        reader = self.reader
        reader.check(
            reader.client.HRIF_StartServo(
                reader.box_id, reader.rbt_id, self.servo_param, self.lookahead_s
            ),
            "HRIF_StartServo",
        )
        self.last_euler = None
        self.active = True
        # 避免固定 25 ms 等待超过短前瞻时间或 2 个周期，导致首拍前掉出伺服态报 40071。
        sleep(max(0.0, min(0.012, 0.5 * self.lookahead_s)))

    def send_pose(self, target: Pose) -> None:
        """转换为示教器 Base 坐标，在 PushServoP 前检查目标 XYZ。"""
        if not self.active:
            raise RuntimeError("请先启动 ServoP 会话")
        reader = self.reader
        base_pose = pose_to_base_mm_euler(target, reader)
        position_mm, euler = base_pose[:3], base_pose[3:]
        if self.last_euler is not None:
            # 选择离上一指令最近的等价角，避免在 ±180° 处跳变。
            euler[:] = self.last_euler + (euler - self.last_euler + 180) % 360 - 180
        if not is_within_base_fence(position_mm):
            self.stop()
            raise ValueError(f"ServoP 目标超出 Base TCP 边界 {position_mm.tolist()} mm")
        reader.check(
            reader.client.HRIF_PushServoP(
                reader.box_id,
                reader.rbt_id,
                base_pose.tolist(),
                reader.tcp,
                [0.0] * 6,
            ),
            "HRIF_PushServoP",
        )
        self.last_euler = euler

    def read_robot_state(self) -> RobotControllerState:
        """按 SDK ReadRobotState 返回字段顺序解析运动和保护状态。"""
        reader = self.reader
        result: list[str] = []
        reader.check(
            reader.client.HRIF_ReadRobotState(reader.box_id, reader.rbt_id, result),
            "HRIF_ReadRobotState",
        )
        if len(result) < 13:
            raise ValueError(f"Incomplete HRIF_ReadRobotState response: {result}")
        flags = [int(value) for value in result[:13]]
        return RobotControllerState(
            bool(flags[0]),
            bool(flags[1]),
            bool(flags[2]),
            flags[3],
            bool(flags[6]),
            bool(flags[7]),
            bool(flags[8]),
            bool(flags[12]),
        )

    def wait_motion_done(
        self,
        timeout_s: float,
        at_target: Callable[[], bool] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        """等待控制器停止运动并确认实测到位，错误和取消会中止等待。"""
        reader = self.reader
        has_fsm = getattr_static(reader.client, "HRIF_ReadCurFSM", None) is not None
        deadline = perf_counter() + timeout_s
        while True:
            if cancelled is not None and cancelled():
                raise RuntimeError("Reset cancelled")
            state = self.read_robot_state()
            state.ensure_ready()
            fsm_busy = False
            if has_fsm:
                # 运动标志可能在状态机退出 RobotStopping 前清零。
                fsm_result: list[str] = []
                reader.check(
                    reader.client.HRIF_ReadCurFSM(reader.box_id, reader.rbt_id, fsm_result),
                    "HRIF_ReadCurFSM",
                )
                if not fsm_result:
                    raise ValueError("Incomplete HRIF_ReadCurFSM response")
                fsm_busy = int(fsm_result[0]) in BUSY_FSM_STATES
            if not (state.moving or fsm_busy) and (
                at_target is None or (state.in_position and at_target())
            ):
                return
            if perf_counter() >= deadline:
                raise TimeoutError("Timed out waiting for robot motion")
            sleep(0.02)

    def lift_z_safe(
        self,
        lift_mm: float,
        speed_mm_s: float,
        timeout_s: float,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        """在 Base 系沿 +Z 执行低速 MoveL，保持实测 TCP 姿态与工具标定。"""
        if cancelled is not None and cancelled():
            raise RuntimeError("Reset cancelled")
        self.read_robot_state().ensure_ready()
        reader = self.reader
        values = reader.read().values
        target = pose_to_base_mm_euler(Pose(values[6:9], values[9:13]), reader)
        if not is_within_base_fence(target[:3]):
            raise ValueError(f"Lift start outside Base TCP fence: {target[:3].tolist()} mm")
        target[2] += lift_mm
        target_world = reader.base_rotation @ (target[:3] / 1000) + reader.base_position
        # SDK Python 形参先 tcp 后 ucs；WayPointEx 在报文内自行按 ucs、tcp 拼接。
        reader.check(
            reader.client.HRIF_WayPointEx(
                reader.box_id,
                reader.rbt_id,
                type=1,
                points=target.tolist(),
                RawACSpoints=np.rad2deg(values[:6]).tolist(),
                tcp=reader.tcp.tolist(),
                ucs=[0.0] * 6,
                speed=speed_mm_s,
                # 华沿 SDK 要求路点加速度严格大于速度，否则控制器返回参数错误 20073。
                acc=max(speed_mm_s * 2.0, speed_mm_s + 10.0),
                radius=0,
                isJoint=0,
                isSeek=0,
                bit=0,
                state=0,
                cmdID="reset_lift",
            ),
            "HRIF_WayPointEx",
        )
        self.wait_motion_done(
            timeout_s,
            lambda: np.linalg.norm(reader.read().values[6:9] - target_world) <= 0.001,
            cancelled,
        )

    def move_to_joints(
        self,
        joints_deg: np.ndarray,
        speed_deg_s: float,
        timeout_s: float,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        """保留当前 TCP/UCS，以关节角模式低速返回固定初始位姿。"""
        if cancelled is not None and cancelled():
            raise RuntimeError("Reset cancelled")
        self.read_robot_state().ensure_ready()
        reader = self.reader
        if reader.tcp is None or reader.ucs is None:
            reader.read()
        # 数值标定保留当前工具和用户坐标系。SDK 形参先 tcp 后 ucs，报文顺序相反。
        reader.check(
            reader.client.HRIF_WayPointEx(
                reader.box_id,
                reader.rbt_id,
                type=0,
                points=[0.0] * 6,
                RawACSpoints=list(joints_deg),
                tcp=reader.tcp.tolist(),
                ucs=reader.ucs.tolist(),
                speed=speed_deg_s,
                # 华沿 SDK 要求关节运动加速度严格大于速度，否则控制器返回参数错误。
                acc=max(speed_deg_s * 2.0, speed_deg_s + 10.0),
                radius=0,
                isJoint=1,
                isSeek=0,
                bit=0,
                state=0,
                cmdID="reset_initial",
            ),
            "HRIF_WayPointEx",
        )
        self.wait_motion_done(
            timeout_s,
            lambda: np.max(np.abs(np.rad2deg(reader.read().values[:6]) - joints_deg)) <= 0.1,
            cancelled,
        )

    def stop(self, *, force: bool = False) -> None:
        """结束本会话的伺服；显式请求时也停止尚未启动伺服的组运动。"""
        if self.active or force:
            self.active = False
            reader = self.reader
            reader.check(reader.client.HRIF_GrpStop(reader.box_id, reader.rbt_id), "HRIF_GrpStop")


class RolloutServo:
    """测试和官方 rollout 共用的单点目标插值与 ServoP 下发线程。"""

    def __init__(
        self,
        servo: CPSServo,
        action_hz: float,
        check_motion: Callable[[], None] | None = None,
    ) -> None:
        self.servo = servo
        self.action_hz = action_hz
        self.check_motion = check_motion
        self.targets: SimpleQueue[tuple[np.ndarray, Future[None]]] = SimpleQueue()
        self.completion: Future[None] | None = None
        # 接管时区分已经开始插值的目标与尚未执行的排队目标。
        self.current_target: Future[None] | None = None
        # 记录最近提交的 30 Hz 目标与 100 Hz 插值端实际下发的位姿，供 RTC 滞后遥测拆分。
        self.last_submitted_target: np.ndarray | None = None
        self.last_commanded_pose: np.ndarray | None = None
        self.error: Exception | None = None
        self.ready = Event()
        self.ending = Event()
        self.thread = Thread(target=self.run, name="elfin-rollout-servo")

    def start(self) -> None:
        """预先启动 100 Hz 伺服线程并等待 HRIF_StartServo 就绪，避免首拍积压排队。"""
        if self.thread.ident is None:
            self.thread.start()
        self.ready.wait()
        self.check_error()

    def pending_count(self) -> int:
        """返回尚未被 100 Hz 插值线程消费的排队目标数量。"""
        return int(self.targets.qsize())

    def submit(self, target: np.ndarray) -> Future[None]:
        """按接收顺序提交目标；若尚未显式调用 start() 则在首拍时惰性启动线程。"""
        self.check_error()
        self.last_submitted_target = np.asarray(target, dtype=np.float64).copy()
        self.completion = Future()
        self.targets.put((target, self.completion))
        if self.thread.ident is None:
            self.thread.start()
        return self.completion

    def check_error(self) -> None:
        if self.error is not None:
            raise self.error

    def wait(self) -> None:
        """等待最后一个已提交目标完成，并传播线程下发错误。"""
        completion = self.completion
        while completion is not None:
            self.check_error()
            try:
                completion.result(timeout=0.05)
                return
            except TimeoutError:
                continue

    def run(self) -> None:
        """从当前实测 TCP 开始插值，推理期间保持最后一个目标。"""
        started_servo = False
        try:
            values = self.servo.reader.read().values
            last = np.r_[values[6:9], rotation_to_6d_rows(quaternion_to_matrix(values[9:13]))]
            if self.check_motion is not None:
                self.check_motion()
            if self.ending.is_set():
                return
            self.servo.start()
            started_servo = True
            self.ready.set()
            segment = None
            completion = None
            started = perf_counter()
            period = 1 / SERVO_HZ
            # 使用绝对截止时间锁相下发 100 Hz，消除 Linux 睡眠过冲导致的 ~98.4 Hz 拍频漂移。
            next_tick = started
            next_check = started
            while not self.ending.is_set():
                tick = perf_counter()
                if self.check_motion is not None and tick >= next_check:
                    # 按动作节拍读状态，推理持位期间同样检查保护状态。
                    self.check_motion()
                    next_check = tick + 1 / self.action_hz
                if self.ending.is_set():
                    break
                finished = None
                # 1 ms 容差可避免 100 Hz 定时微小提前导致 50 ms 段多延 1 拍（+10 ms）。
                if segment is None or tick - started >= segment.duration - 1e-3:
                    if segment is not None:
                        last = segment.sample(segment.duration)
                        finished = completion
                        # 保留正常周期的余量，超时后从当前周期继续。
                        started = max(started + segment.duration, tick - period)
                    else:
                        started = tick
                    try:
                        target, completion = self.targets.get_nowait()
                    except Empty:
                        segment = None
                    else:
                        self.current_target = completion
                        segment = TCPInterpolation(np.vstack((last, target)), self.action_hz)
                if segment is not None:
                    last = segment.sample(tick - started)
                self.last_commanded_pose = last.copy()
                self.servo.send_pose(absolute_ee_action_to_pose(last))
                if finished is not None:
                    finished.set_result(None)
                next_tick += period
                now = perf_counter()
                if next_tick < now - period:
                    # 单拍异常卡顿超过 1 个周期时重新锚定，避免连续追赶爆发连发。
                    next_tick = now
                self.ending.wait(max(0.0, next_tick - now))
        except Exception as error:
            self.error = error
        finally:
            self.ready.set()
            try:
                self.servo.stop(force=self.check_motion is not None and not started_servo)
            except Exception as error:
                self.error = self.error or error
            if self.completion is not None and not self.completion.done():
                self.completion.set_exception(self.error or RuntimeError("ServoP 会话已结束"))

    def close(self) -> None:
        """停止下发线程，确保它退出后才断开 CPS。"""
        self.ending.set()
        if self.thread.ident is not None:
            self.thread.join()
        self.check_error()
