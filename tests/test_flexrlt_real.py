"""以双 Box 模拟控制器验证真机 FlexRLT 的只读、伺服与 HIL 链路。"""

import io
import json
import sys
from dataclasses import replace
from importlib import import_module
from threading import Event
from time import perf_counter

import av
import numpy as np
import pytest
import torch
from draccus import parse
from lerobot_robot_welding import adapter
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig, SceneConfig
from welding_path_vla.core.geometry import pose_to_absolute_action
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.runtime import RLReferencePacket
from welding_path_vla.rl import (
    ChunkReplayBuffer,
    FlexRLTAgent,
    FlexRLTRealConfig,
    RealPhase,
    RealReferenceSeam,
    RealWeldingChunkEnv,
    TerminalKeyMonitor,
)
from welding_path_vla.robot.box_do_monitor import BoxDOMonitor
from welding_path_vla.robot.cps_reader import CPSStateReader
from welding_path_vla.robot.cps_servo import CPSServo, RolloutServo

REAL_CONFIG = "configs/flexrlt_vla_adapter_real_pipe_top.yaml"
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


class MockCPS:
    """模拟同步到位的控制器；每次调用验证 Box 路由及 SDK 参数。"""

    def __init__(self, box: int = 0):
        self.box = box
        self.calls = []
        self.pose = np.array([-100.0, 300.0, 40.0, 0.0, 0.0, 0.0])
        self.initial = self.pose.copy()
        self.joints = np.arange(6, dtype=float)
        self.tcp = [2, 3, 4, 0, 0, 0]
        self.ucs = [10, 0, 0, 0, 0, 0]
        self.state = [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
        self.level = 0
        self.do_lists = []
        self.high = Event()
        self.fault_after_lift = None
        self.on_push = None
        self.state_error = 0

    def HRIF_Connect(self, box, host, port):
        assert box == self.box
        self.calls.append(("connect", box, host, port))
        return 0

    def HRIF_DisConnect(self, box):
        assert box == self.box
        self.calls.append(("disconnect", box))
        return 0

    def HRIF_ReadBoxDO(self, box, bit, result):
        assert box == self.box == 1 and bit == 0 and result == []
        assert all(result is not previous for previous in self.do_lists)
        self.do_lists.append(result)
        result.append(str(self.level))
        if self.level:
            self.high.set()
        return 0

    def HRIF_ReadActPos(self, box, robot, result):
        assert (box, robot) == (self.box, 0)
        result.extend(map(str, [*self.joints, *self.pose, *self.tcp, *self.ucs]))
        return 0

    def HRIF_ReadRobotState(self, box, robot, result):
        assert (box, robot) == (self.box, 0)
        self.calls.append(("state",))
        result.extend(map(str, self.state))
        return self.state_error

    def HRIF_GrpStop(self, box, robot):
        assert (box, robot) == (self.box, 0)
        self.calls.append(("stop",))
        return 0

    def HRIF_StartServo(self, box, robot, period, lookahead):
        assert (box, robot, period, lookahead) == (0, 0, 0.01, 0.05)
        self.calls.append(("start",))
        return 0

    def HRIF_PushServoP(self, box, robot, target, tcp, ucs):
        assert (box, robot) == (0, 0)
        self.calls.append(("push", target))
        self.pose = np.array(target)
        if self.on_push:
            self.on_push()
        return 0

    def HRIF_WayPointEx(self, box, robot, **command):
        assert (box, robot) == (0, 0)
        if command["type"] == 0:
            assert command["isJoint"] == 1
            self.calls.append(("movej", command))
            self.joints = np.array(command["RawACSpoints"])
            self.pose = self.initial.copy()
            # 模拟关节路点使用指令中的数值标定，错误的值会被状态读取器检出。
            self.tcp, self.ucs = list(command["tcp"]), list(command["ucs"])
        else:
            assert (command["type"], command["isJoint"]) == (1, 0)
            self.calls.append(("lift", command))
            self.pose = np.array(command["points"])
            if self.fault_after_lift is not None:
                self.state[self.fault_after_lift] = 1
        return 0


class MockCamera:
    """模拟两路真实相机接口。"""

    is_connected = False

    def connect(self):
        self.is_connected = True

    def read_latest(self):
        return np.zeros((4, 6, 3), dtype=np.uint8)

    def disconnect(self):
        self.is_connected = False


class MockRobot:
    """保留真实 CPSStateReader/CPSServo 与策略观测契约。"""

    def __init__(self, main: MockCPS, app: AppConfig):
        self.reader = CPSStateReader(main, SceneConfig(robot_base_yaw_deg=0))
        self.servo = CPSServo(self.reader)
        self.rollout_servo = None
        self.task = app.task
        self.images = {name: np.zeros((3, 4, 3), dtype=np.uint8) for name in ("global", "wrist")}

    def policy_observation(self, instruction):
        captured = self.reader.read()
        return Observation.from_state(
            captured.receive_time,
            self.images,
            captured.values,
            self.task,
            instruction,
        )


class MockRuntime:
    """用归一化零参考与简单重锚定替代模型，保留真实 Buffer 写入流程。"""

    device = "cpu"
    inference_dtype = "bfloat16"

    def __init__(self, chunk_len):
        self.chunk_len = chunk_len
        self.policy = self
        self.options = []

    def requires_grad_(self, enabled):
        assert not enabled
        return self

    def eval(self):
        return self

    def configure_rtc(self, config):
        assert config is None

    def seed_inference(self, seed):
        self.options.append(seed)

    def reset(self):
        pass

    def extract_rl_inputs(self, observation, feature_mode):
        assert feature_mode in {"auto", "query_mean"}
        return RLReferencePacket(
            np.ones(4, dtype=np.float32),
            observation.state.astype(np.float32),
            np.zeros((self.chunk_len, 9), dtype=np.float32),
            observation.state[6:9],
            observation.state[9:13],
        )

    def extract_rl_inputs_batch(self, observations, batch_size, feature_mode):
        assert batch_size > 0
        return [self.extract_rl_inputs(obs, feature_mode) for obs in observations]

    def encode_absolute_chunk(self, actions, position, quaternion):
        result = actions.copy()
        result[:, :3] -= position
        result[:, 3:] -= pose_to_absolute_action(position, quaternion)[3:]
        return result

    def decode_normalized_chunk(self, chosen, position, quaternion):
        action = pose_to_absolute_action(position, quaternion)
        return np.repeat(action[None], self.chunk_len, axis=0)


@pytest.fixture
def commands(monkeypatch):
    """导入真实 Draccus CLI 入口。"""
    monkeypatch.syspath_prepend("scripts")
    return import_module("train_flexrlt_real"), import_module("test_elfin_control")


@pytest.fixture
def rig():
    """提供独立 Box 0/1 与可直接注入键盘事件的真机环境。"""
    config = FlexRLTRealConfig(
        device="cpu", chunk_len=3, subsample_stride=1, max_step_mm=10, motion_gate_mm=0.5
    )
    app = AppConfig.load(config.app_config)
    main, box = MockCPS(), MockCPS(1)
    robot = MockRobot(main, app)
    keys = TerminalKeyMonitor(io.StringIO())
    with BoxDOMonitor("mock", 10003, client=box) as monitor:
        env = RealWeldingChunkEnv(robot, app, config, monitor, keys, app.task.instruction, 30)
        start = robot.policy_observation(app.task.instruction).state[6:9]
        positions = start + np.array([[0.0, 0.0, 0.0], [0.050, 0.0, 0.0]])
        env.reference = RealReferenceSeam(positions, np.tile(IDENTITY, (2, 1)), main.joints.copy())
        env.workcell = dict(calibration=env.calibration(), initial_joints_deg=main.joints.tolist())
        env.start_episode()
        yield env, main, box
        env.stop_autonomy()


def test_box_do_monitor_uses_independent_box_and_fresh_results():
    """主控仅读 Box 0，DO 后台线程只访问 Box 1。"""
    main, box = MockCPS(), MockCPS(1)
    reader = CPSStateReader(main, SceneConfig())
    reader.connect("mock", 10003)
    try:
        with BoxDOMonitor("mock", 10003, client=box) as monitor:
            assert monitor.thread.daemon
            assert monitor.read() is False
            assert reader.read().values.size == 13
            box.level = 1
            assert box.high.wait(1)
            # SDK 返回与监控线程发布之间可能有一个调度间隔。
            deadline = perf_counter() + 1
            while not monitor.read() and perf_counter() < deadline:
                Event().wait(0.001)
            assert monitor.read() is True
        assert len(box.do_lists) >= 2
        assert box.calls == [("connect", 1, "mock", 10003), ("disconnect", 1)]
        assert main.calls == [("connect", 0, "mock", 10003)]
    finally:
        reader.close()


def test_box_do_error_propagates(monkeypatch):
    """DO 通信失败不能被误解为低电平。"""
    box = MockCPS(1)
    monkeypatch.setattr(box, "HRIF_ReadBoxDO", lambda *args: 42)
    with (
        pytest.raises(RuntimeError, match=r"ReadBoxDO.*42"),
        BoxDOMonitor(
            "mock",
            10003,
            client=box,
        ),
    ):
        pytest.fail("read failure must abort startup")
    assert box.calls[-1] == ("disconnect", 1)


def test_reference_seam_projects_closed_circle_and_persists(tmp_path):
    """闭合首尾同点时，用局部进度区分 0 和 1，逆向抖动不回退。"""
    angles = np.linspace(0, 2 * np.pi, 101)
    points = 0.05 * np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
    states = np.zeros((103, 13))
    states[1:-1, 6:9] = points
    states[1:-1, 9:13] = Rotation.from_euler("z", angles[:, None]).as_quat()[:, [3, 0, 1, 2]]
    flags = np.r_[False, np.ones(101, dtype=bool), False]
    seam = RealReferenceSeam.from_recorded_trajectory(
        states,
        flags,
        initial_joints_deg=np.arange(6),
        projection_window_m=0.02,
    )
    assert seam.project(points[-1]).progress == pytest.approx(0)
    assert seam.project(points[0], 0.98).progress == pytest.approx(1)
    assert seam.project(points[14], 0.15).progress == pytest.approx(0.15)
    for index in range(100):
        assert seam.project(points[index + 1], index / 100).progress == pytest.approx(
            (index + 1) / 100,
        )
    path = tmp_path / "reference_seam.npz"
    seam.save(path)
    restored = RealReferenceSeam.load(path)
    assert restored.length_m == pytest.approx(seam.length_m)
    np.testing.assert_array_equal(restored.initial_joints_deg, np.arange(6))
    np.testing.assert_allclose(
        restored.target_quaternion_for_progress(0.25), [2**-0.5, 0, 0, 2**-0.5], atol=1e-6
    )


@pytest.mark.parametrize("fault", [None, 2, 7, 8])
def test_reset_sequence_and_fault_abort(rig, fault):
    """停组、Base +Z MoveL、MoveJ 顺序固定，保护发生后不能执行下一段。"""
    env, main, box = rig
    active_tcp, active_ucs = main.tcp.copy(), main.ucs.copy()
    main.fault_after_lift = fault
    main.joints += 3
    if fault is None:
        env.reset_to_initial()
    else:
        with pytest.raises(RuntimeError, match="not ready"):
            env.reset_to_initial()
    sequence = [entry[0] for entry in main.calls if entry[0] in ("stop", "lift", "movej")]
    assert sequence == ["stop", "lift", "movej" if fault is None else "stop"]
    lift = next(entry[1] for entry in main.calls if entry[0] == "lift")
    assert lift["type"] == 1 and lift["isJoint"] == 0 and lift["radius"] == 0
    assert lift["acc"] > lift["speed"]
    np.testing.assert_allclose(
        lift["points"], main.initial + np.array([0, 0, 60, 0, 0, 0]), atol=1e-4
    )
    assert lift["tcp"] == main.tcp and lift["ucs"] == [0.0] * 6
    if fault is None:
        movej = next(entry[1] for entry in main.calls if entry[0] == "movej")
        assert (movej["type"], movej["isJoint"]) == (0, 1)
        assert movej["RawACSpoints"] == list(np.arange(6))
        assert movej["acc"] > movej["speed"]
        assert movej["tcp"] == main.tcp == active_tcp
        assert movej["ucs"] == main.ucs == active_ucs
        assert env.at_initial()
    assert all(entry[0] in ("connect",) for entry in box.calls)


@pytest.mark.parametrize("missing", ["tcp", "ucs"])
def test_move_to_joints_reads_missing_calibration(rig, missing):
    """任一标定未缓存时，关节复位先读取真机当前的 TCP/UCS。"""
    env, main = rig[:2]
    active_tcp, active_ucs = main.tcp.copy(), main.ucs.copy()
    setattr(env.robot.reader, missing, None)
    env.servo.move_to_joints(np.arange(6, dtype=float) + 3, speed_deg_s=8.0, timeout_s=1.0)
    assert (main.tcp, main.ucs) == (active_tcp, active_ucs)
    np.testing.assert_allclose(np.rad2deg(env.robot.reader.read().values[:6]), np.arange(6) + 3)


def test_reset_waits_for_robot_stopping_fsm(rig, monkeypatch):
    """运动标志提前清零时，仍等控制器进入 StandBy 才允许抬枪。"""
    env, main = rig[:2]
    states = iter([27, 33, 33, 33])

    def read_fsm(box, robot, result):
        assert (box, robot, result) == (0, 0, [])
        fsm = next(states)
        main.calls.append(("fsm", fsm))
        result.append(str(fsm))
        return 0

    monkeypatch.setattr(main, "HRIF_ReadCurFSM", read_fsm, raising=False)
    env.reset_to_initial()
    lift_index = next(index for index, entry in enumerate(main.calls) if entry[0] == "lift")
    assert [entry for entry in main.calls[:lift_index] if entry[0] == "fsm"] == [
        ("fsm", 27),
        ("fsm", 33),
    ]


def test_target_step_limit_uses_last_command_with_servo_lag(rig):
    """已播队列清空后，ServoP 滞后仍不计入相邻目标间的步长。"""
    env, main = rig[:2]
    env.config = replace(env.config, max_step_mm=5.0)
    initial = env.observation.state[6:9]
    first = pose_to_absolute_action(initial + np.array([0.0045, 0, 0]), IDENTITY)
    following = pose_to_absolute_action(initial + np.array([0.0059, 0, 0]), IDENTITY)

    def hold_measured_pose():
        main.pose[:] = main.initial

    main.on_push = hold_measured_pose
    env.step_chunk([first])
    assert not env.pending
    _, frames, done = env.step_chunk([following])
    assert len(frames) == 1 and not done
    np.testing.assert_array_equal(env.last_target, following)
    assert not np.shares_memory(env.last_target, following)
    env.stop_autonomy()
    assert env.last_target is None


@pytest.mark.parametrize("reason", ["fence", "step", "fault", "sdk_error"])
def test_unsafe_targets_stop_without_fake_transition(rig, reason):
    """围栏、单步限位和控制器故障都停组，不虚构动作。"""
    env, main, box = rig
    position = env.observation.state[6:9].copy()
    if reason == "fence":
        main.pose[1] = 449
        env.observation = env.observe()
        position = env.observation.state[6:9] + np.array([0.0, 0.002, 0.0])
    elif reason == "step":
        position[0] += 0.020
    elif reason == "fault":
        main.state[2:4] = [1, 123]
    else:
        main.state_error = 39503
    action = pose_to_absolute_action(position, IDENTITY)
    observation, frames, done = env.step_chunk([action])
    assert observation.state.shape == (13,)
    assert done and env.failed and not frames and env.error
    assert not env.can_reset
    assert "stop" in [entry[0] for entry in main.calls]
    assert not any(entry[0] in {"push", "lift", "movej"} for entry in main.calls)
    assert box.box == 1


def test_hil_stop_penalty_motion_gate_and_phase_safe_ingestion(rig, commands, tmp_path, caplog):
    """介入时马上停伺服，完整落盘，但回放只包含连续纯沿缝的人工动作。"""
    env, main, box = rig
    train_script, control_script = commands
    initial = env.observation
    action = pose_to_absolute_action(initial.state[6:9], IDENTITY)
    env.step_chunk([action])
    assert len(env.frames) == 1 and not env.frames[-1].in_rl_phase
    env.keys.feed("s")
    env.handle_keys()
    assert env.phase == RealPhase.APPROACH
    env.keys.feed("a")
    assert env.handle_keys() and env.in_rl_phase
    env.keys.feed("s")
    with caplog.at_level("INFO", logger="welding_path_vla.rl.real_env"):
        env.step_chunk([action])
    assert env.phase == RealPhase.TRACKING and len(env.frames) == 1
    assert "TRACKING: seam tracking active" in caplog.text
    assert env.frames[-1].reward == 0
    env.step_chunk([action])
    before_penalty = env.frames[-1].reward
    env.keys.feed("i")
    # 停止信号在主线程处理按键前就送到 100 Hz 伺服线程。
    assert env.robot.rollout_servo.ending.is_set()
    env.step_chunk([action, action])
    assert env.phase == RealPhase.PASSIVE and env.robot.rollout_servo is None
    assert env.frames[-1].terminated and env.frames[-1].in_rl_phase
    assert env.frames[-1].reward == pytest.approx(before_penalty - 2.0)

    def samples():
        """第二对静止舍弃；纯转动也保留，DO 边沿仍存盘。"""
        start = env.observation
        for index, (dx, dz, angle, level) in enumerate(
            [
                (0, 0, 0, 0),
                (0, 0, 0, 0),
                (1, 0, 0, 1),
                (2, 0, 0, 1),
                (2, 0, 2, 1),
                (2, 2, 2, 0),
                (2, 4, 2, 0),
            ],
        ):
            state = start.state.copy()
            state[6:9] += np.array([dx, 0, dz]) / 1000
            state[9:13] = Rotation.from_euler("z", angle, degrees=True).as_quat()[[3, 0, 1, 2]]
            if index == 6:
                env.keys.feed("c")
            obs = replace(start, state=state, timestamp=start.timestamp + index / 30)
            yield obs, bool(level)

    env.passive_observations = samples
    path = tmp_path / "hil_episodes" / "episode_0001.npz"
    with caplog.at_level("INFO", logger="welding_path_vla.rl.real_env"):
        env.record_human_intervention(path, 1)
    assert "HIL capture finished (reason=human_end, frames=5, seam_frames=2)" in caplog.text
    assert "Saved HIL trajectory" in caplog.text
    assert env.done and env.reason == "human_end"
    assert len(env.hil_samples) == 5
    assert not any(entry[0] in {"lift", "movej"} for entry in main.calls)
    assert [sample.frame.in_rl_phase for sample in env.hil_samples] == [
        False,
        True,
        True,
        False,
        False,
    ]
    with np.load(path) as data:
        assert data["states"].shape == (5, 13)
        assert "global" not in data and "wrist" not in data
        np.testing.assert_allclose(data["actions"][:, :3], data["next_states"][:, 6:9])
        np.testing.assert_allclose(data["next_timestamps"] - data["timestamps"], 1 / 30)
        assert data["do_flags"].tolist() == [False, True, True, True, False]
        assert data["next_do_flags"].tolist() == [True, True, True, False, False]
        metadata = json.loads(data["metadata"].item())
        assert (metadata["task_id"], metadata["reason"], metadata["sampling_hz"]) == (
            "pipe_top",
            "human_end",
            30,
        )
    assert path.stat().st_size < 200_000
    assert set(metadata["videos"]) == {"global", "wrist"}
    for name, video in metadata["videos"].items():
        assert video == f"episode_0001_videos/{name}.mp4"
        with av.open(str(path.parent / video)) as reader:
            frames = list(reader.decode(video=0))
        assert len(frames) == 5 and (frames[0].width, frames[0].height) == (4, 4)

    runtime = MockRuntime(env.config.chunk_len)
    buffer = ChunkReplayBuffer(10, 4, 15, 27)
    # 未提供在线决策的帧不能补造自主 TD，只有两个有效示范窗口。
    env.decisions, env.empty_ticks = [], 0
    added = train_script.ingest_episode(env, buffer, runtime, initial, [])
    assert added == 2
    assert env.scores["bc_points"] == env.scores["demo_points"] == {"alignment": 0, "tracking": 3}
    assert buffer.is_intervention[:added].all()
    assert buffer.effective_steps[:added].tolist() == [2, 1]
    assert buffer.point_mask[:added].sum(1).tolist() == [2, 1]
    assert buffer.terminated[:added].all()
    assert np.allclose(buffer.action_chunk[:added, 2::9], 0)
    assert control_script.ElfinControlConfig().flexrlt_checkpoint is None and box.box == 1


def test_chunk_waits_only_after_streaming_all_targets(rig, monkeypatch):
    """整块目标先连续投递，末尾只等待一次实测重锚定。"""
    env = rig[0]
    action = pose_to_absolute_action(env.observation.state[6:9], IDENTITY)
    submit, wait = RolloutServo.submit, RolloutServo.wait
    events = []

    def record_submit(rollout, target):
        events.append("submit")
        return submit(rollout, target)

    def record_wait(rollout):
        events.append("wait")
        return wait(rollout)

    monkeypatch.setattr(RolloutServo, "submit", record_submit)
    monkeypatch.setattr(RolloutServo, "wait", record_wait)
    env.step_chunk([action] * 3)
    assert events == ["submit", "submit", "submit", "wait"]


def test_intervention_stops_during_servo_tick(rig):
    """在推理主线程等待动作时按 i，伺服停止后直接进入被动状态。"""
    env, main, box = rig
    main.on_push = lambda: env.keys.feed("i")
    action = pose_to_absolute_action(env.observation.state[6:9], IDENTITY)
    env.step_chunk([action, action])
    names = [entry[0] for entry in main.calls]
    assert names.count("push") == 1
    assert names[-1] == "stop"
    assert env.phase == RealPhase.PASSIVE and not env.done
    assert env.frames[-1].reward == -env.config.intervention_penalty
    assert box.box == 1


def test_terminal_non_tty_and_reference_recording(rig, monkeypatch):
    """非 TTY 稳定降级，参考录制按完整 DO 脉冲自动截取。"""
    env, main, box = rig
    with env.keys:
        assert not env.keys.enabled and env.keys.thread.ident is None
    flags = iter([False, False, True, True, False])
    monkeypatch.setattr("welding_path_vla.rl.real_env.sleep", lambda duration: None)

    def read_do():
        flag = next(flags)
        main.pose[0] += 1
        if main.pose[0] == -95:
            env.keys.feed("c")
        return flag

    monkeypatch.setattr(env.do_monitor, "read", read_do)
    seam = env.record_reference_seam()
    assert seam.length_m == pytest.approx(0.001, abs=1e-7)
    np.testing.assert_allclose(seam.initial_joints_deg, main.joints)
    assert box.box == 1


def test_prepare_reference_logs_existing_seam(rig, commands, tmp_path, caplog):
    """复用文件时显示参考路径、点数、长度和重新录制方式。"""
    env = rig[0]
    path = tmp_path / "reference_seam.npz"
    env.reference.save(path)
    command = commands[0]
    with caplog.at_level("INFO", logger=command.__name__):
        command.prepare_reference(env, path)
    assert f"Loaded existing reference seam {path} (2 points, 50.0 mm; delete it" in caplog.text


@pytest.mark.parametrize("key", ["g", "\r", "\n", "q"])
def test_wait_episode_start_requires_fresh_confirmation(rig, commands, monkeypatch, caplog, key):
    """丢弃提示前的启动键，提示后仅接受确认或退出。"""
    env = rig[0]
    env.config = replace(env.config, confirm_before_episode=True)
    env.keys.feed("g")
    inputs = iter(["s", key])
    monkeypatch.setattr(env.keys.quit, "wait", lambda timeout: env.keys.feed(next(inputs)))
    command = commands[0]
    with caplog.at_level("INFO", logger="welding_path_vla.rl.real_run"):
        assert command.wait_episode_start(env, 2, 4, "warmup") is (key != "q")
    assert next(inputs, None) is None
    assert "Episode 2/4 (warmup) ready at initial pose. Press g or Enter to start" in caplog.text


@pytest.mark.parametrize("count", [0, 2, 7])
def test_replay_roundtrip_preserves_ring(tmp_path, count):
    """空、未满和绕回的 Buffer 续训后仍可直接覆盖下一槽。"""
    buffer = ChunkReplayBuffer(3, 4, 13, 27)
    rng = np.random.default_rng(2)
    payload = dict(
        z_rl=rng.random(4),
        proprio=rng.random(13),
        ref_chunk=rng.random(27),
        action_chunk=rng.random(27),
        next_z_rl=rng.random(4),
        next_proprio=rng.random(13),
        next_ref_chunk=rng.random(27),
        terminated=True,
        effective_steps=2,
        is_intervention=True,
    )
    for index in range(count):
        buffer.add(reward=index, **payload)
    path = tmp_path / "buffer.npz"
    buffer.save(path, snapshot_id=42)
    restored = ChunkReplayBuffer.load(path)
    assert (restored.cursor, len(restored), restored.snapshot_id) == (count % 3, min(count, 3), 42)
    assert restored.z_rl.dtype == np.float16
    restored.add(reward=42, **payload)
    buffer.add(reward=42, **payload)
    for name, value in vars(buffer).items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(getattr(restored, name), value)


def test_config_and_deploy_checkpoint(commands, monkeypatch, tmp_path, capsys):
    """验证 Draccus CLI 覆盖、真机 Agent 权重加载和公开推理包的 RTC 绑定。"""
    control = commands[1]
    cfg = parse(
        FlexRLTRealConfig,
        config_path=REAL_CONFIG,
        args=["--max_step_mm=4.5", "--device=cpu", "--chunk_len=2"],
    )
    assert (cfg.execute, cfg.critical_phase_only, cfg.max_step_mm) == (False, True, 4.5)
    assert cfg.feature_batch_size == 4
    preset = parse(FlexRLTRealConfig, config_path=REAL_CONFIG, args=[])
    assert preset.max_step_mm == 10.0 and preset.confirm_before_episode is True
    assert (cfg.inference_dtype, cfg.flow_noise_scale, cfg.max_delta_std, cfg.explore_sigma) == (
        "bfloat16",
        1.0,
        0.35,
        0.05,
    )
    assert (cfg.rtc_mode, cfg.rtc_execution_horizon, cfg.rtc_queue_threshold) == ("guided", 16, 24)
    overrides = parse(FlexRLTRealConfig, args=["--rtc_mode=off", "--flow_noise_scale=0.0"])
    assert (overrides.rtc_mode, overrides.flow_noise_scale) == ("off", 0.0)
    trained = FlexRLTAgent(4, 13, 9, replace(cfg, hidden_dims=(8,), z_proj_dim=4))
    checkpoint = trained.save(tmp_path / "latest_flexrlt.pt")
    restored = FlexRLTAgent.load(checkpoint, device="cpu")[0]
    assert isinstance(restored.config, FlexRLTRealConfig)
    assert next(restored.actor.parameters()).dtype == torch.float32
    from welding_path_vla.rl import real_run

    with pytest.raises(ValueError, match="flexrlt-actor-v1"):
        FlexRLTAgent.load_actor(checkpoint, "cpu")
    export = tmp_path / "actor.pt"
    restored.export_actor(export)
    calls = []
    monkeypatch.setattr(
        real_run, "run_inference", lambda config, agent: calls.append((config, agent))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["test_elfin_control.py", f"--flexrlt_checkpoint={export}", "--rtc=true", "--device=cpu"],
    )
    control.main()
    config, loaded = calls[0]
    assert config.rtc_mode == "guided" and not config.execute
    assert not hasattr(loaded, "critic") and not hasattr(loaded, "actor_optimizer")
    assert loaded.config.base_checkpoint == cfg.base_checkpoint
    monkeypatch.setattr(
        sys, "argv", ["test_elfin_control.py", f"--flexrlt_checkpoint={export}", "--rtc_mode=off"]
    )
    with pytest.raises(ValueError, match="RTC mode"):
        control.main()


def test_default_cli_self_check_is_read_only(commands, monkeypatch, tmp_path, capsys):
    """走完整 CLI 只读路径，验证双设备通道、推理参数与锁定标定的日志。"""
    command, control = commands
    main, box = MockCPS(), MockCPS(1)
    main.tcp[0], main.ucs[0] = 2.12345, 10.98765
    # 摘要校验读取本地文件；模型前向由测试替身接管。
    checkpoint_path = tmp_path / "040000" / "pretrained_model"
    checkpoint_path.mkdir(parents=True)
    (checkpoint_path / "config.json").write_text("{}", encoding="utf-8")

    def load_runtime(checkpoint, device, spec, **options):
        assert checkpoint == str(checkpoint_path)
        assert device == "cpu" and spec.family == "vla_adapter"
        assert options["inference_dtype"] == "bfloat16" and options["flow_noise_scale"] == 1.0
        return MockRuntime(options["action_steps"])

    monkeypatch.setattr(adapter, "CPSClient", lambda: main)
    monkeypatch.setattr(
        adapter,
        "make_cameras_from_configs",
        lambda configs: {name: MockCamera() for name in configs},
    )
    monkeypatch.setattr("welding_path_vla.robot.box_do_monitor.CPSClient", lambda: box)
    monkeypatch.setattr(command.LeRobotRuntime, "from_pretrained", load_runtime)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_flexrlt_real.py",
            f"--config_path={REAL_CONFIG}",
            f"--base_checkpoint={checkpoint_path}",
            "--rtc_mode=off",
            "--device=cpu",
            f"--output_dir={tmp_path / 'run'}",
        ],
    )
    command.main()
    log_lines = capsys.readouterr().err.splitlines()
    self_check = next(line for line in log_lines if "Self-check:" in line)
    assert "tcp=[2.123, 3.0, 4.0, 0.0, 0.0, 0.0]" in self_check
    assert "ucs=[10.988, 0.0, 0.0, 0.0, 0.0, 0.0]" in self_check
    assert [entry[0] for entry in main.calls] == ["connect", "state", "disconnect"]
    assert [entry[0] for entry in box.calls] == ["connect", "disconnect"]
    assert not (tmp_path / "run").exists() and not control.ElfinControlConfig().execute


def test_episode_end_training_and_resume(rig, commands, monkeypatch, tmp_path):
    """使用真实回放和 Agent 跑完基座预热、Critic 预热、UTD 训练和续训。"""
    env, main, box = rig
    command, control = commands
    env.config = replace(
        env.config,
        rtc_mode="off",
        confirm_before_episode=True,
        warmup_episodes=1,
        total_episodes=1,
        warmup_critic_steps=2,
        max_steps_per_episode=1,
        chunk_len=1,
        bc_steps=1,
        batch_size=1,
        buffer_capacity=8,
        utd_ratio=1,
        hidden_dims=(8,),
        z_proj_dim=4,
    )
    runtime = MockRuntime(env.config.chunk_len)
    probe = runtime.extract_rl_inputs(env.observation, env.config.feature_mode)
    start_episode = env.start_episode
    events = []
    confirmations = []
    update_step = FlexRLTAgent.update_step
    select_action = FlexRLTAgent.select_action

    def start_with_tracking():
        obs = start_episode()
        env.keys.feed("a")
        # 在测试采集中额外提供同一工位的示范，首轮先完成 BC。
        from welding_path_vla.rl.buffer import EpisodeFrame
        from welding_path_vla.rl.real_env import HILSample

        frame = EpisodeFrame(
            obs, pose_to_absolute_action(obs.state[6:9], IDENTITY), 0.0, False, False, True, True
        )
        env.hil_samples.append(
            HILSample(frame, replace(obs, timestamp=obs.timestamp + 1 / 30), True, True)
        )
        return obs

    def confirm_episode(timeout):
        assert env.robot.rollout_servo is None and env.at_initial()
        confirmations.append(sum(entry[0] == "movej" for entry in main.calls))
        env.keys.feed("g")

    def update(agent, batch, update_actor=True, demos=None):
        assert env.robot.rollout_servo is None
        assert main.calls[-1][0] == "state"
        move_count = sum(entry[0] == "movej" for entry in main.calls)
        events.append(("update", update_actor, move_count))
        return update_step(agent, batch, update_actor=update_actor, demos=demos)

    def select_action_logged(agent, *args, **kwargs):
        events.append(("actor", kwargs["explore"]))
        return select_action(agent, *args, **kwargs)

    monkeypatch.setattr(env, "start_episode", start_with_tracking)
    monkeypatch.setattr(env.keys.quit, "wait", confirm_episode)
    monkeypatch.setattr(FlexRLTAgent, "update_step", update)
    monkeypatch.setattr(FlexRLTAgent, "select_action", select_action_logged)
    command.train(env, runtime, probe, tmp_path, tmp_path / "hil_episodes")
    assert events == [
        ("update", False, 1),
        ("update", False, 1),
        ("actor", True),
        ("update", True, 2),
    ]
    env.config = replace(env.config, total_episodes=2, resume=True)
    command.train(env, runtime, probe, tmp_path, tmp_path / "hil_episodes")
    assert events[-2:] == [("actor", True), ("update", True, 3)]
    assert confirmations == [0, 1, 2]
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [(row["episode"], row["stage"], row["updates"]) for row in records] == [
        (1, "warmup", 2),
        (2, "online", 1),
        (3, "online", 1),
    ]
    buffer = ChunkReplayBuffer.load(tmp_path / "buffer.npz")
    assert (len(buffer), buffer.snapshot_id) == (6, 3)
    assert (tmp_path / "latest_flexrlt.pt").is_file() and (tmp_path / "hil_episodes").is_dir()
    assert box.box == 1 and control.ElfinControlConfig().flexrlt_checkpoint is None


def test_operator_reset_skips_replay_ingestion(rig, commands, monkeypatch, tmp_path):
    """自主回合已有可入库动作时，按 r 仍应丢弃整条回放轨迹。"""
    env = rig[0]
    command = commands[0]
    env.config = replace(
        env.config,
        rtc_mode="off",
        warmup_episodes=0,
        total_episodes=1,
        chunk_len=1,
        hidden_dims=(8,),
        z_proj_dim=4,
        buffer_capacity=8,
    )
    runtime = MockRuntime(env.config.chunk_len)
    probe = runtime.extract_rl_inputs(env.observation, env.config.feature_mode)
    record_target = env.record_target

    def abandon_after_step(target, *, partial):
        record_target(target, partial=partial)
        env.keys.feed("r")

    monkeypatch.setattr(env, "record_target", abandon_after_step)
    monkeypatch.setattr(command, "wait_episode_start", lambda *args: not env.frames)
    command.train(env, runtime, probe, tmp_path, tmp_path / "hil_episodes")
    record = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert (record["reason"], record["steps"], record["transitions"]) == ("operator_reset", 1, 0)
    assert not (tmp_path / "buffer.npz").exists()


def test_reset_waypoints_serialize_ucs_before_tcp(rig, monkeypatch):
    """通过随仓 SDK 验证抬枪和关节复位报文中的标定、速度和运动模式。"""
    from cps_client import CPSClient

    env, main = rig[:2]
    wire = []
    sdk = object.__new__(CPSClient)
    waypoint = main.HRIF_WayPointEx
    active_tcp, active_ucs = main.tcp.copy(), main.ucs.copy()

    class Wire:
        """截获由正式 SDK 拼接的报文。"""

        def sendAndRecv(self, command, result):
            wire.append(command.split(","))
            return 0

    sdk.g_clients = [Wire()]

    def waypoint_with_sdk(box_id, robot, **options):
        assert sdk.HRIF_WayPointEx(box_id, robot, **options) == 0
        return waypoint(box_id, robot, **options)

    monkeypatch.setattr(main, "HRIF_WayPointEx", waypoint_with_sdk)
    env.reset_to_initial()
    lift, movej = wire
    for fields in wire:
        assert fields[:2] == ["WayPointEx", "0"]
        assert [float(value) for value in fields[20:26]] == active_tcp
        speed, acc = map(float, fields[26:28])
        assert acc == max(speed * 2.0, speed + 10.0) > speed
        assert fields[28] == "0" and fields[31:34] == ["0", "0", "0"]
    assert [float(value) for value in lift[14:20]] == [0.0] * 6
    assert lift[29:31] == ["1", "0"] and lift[34:] == ["reset_lift", ";"]
    assert [float(value) for value in movej[2:8]] == [0.0] * 6
    assert [float(value) for value in movej[8:14]] == list(env.reference.initial_joints_deg)
    assert [float(value) for value in movej[14:20]] == active_ucs
    assert movej[29:31] == ["0", "1"] and movej[34:] == ["reset_initial", ";"]


def test_intervention_keeps_reset_locked_after_observation_error(rig, monkeypatch):
    """停伺服后即使相机读取失败，也不能自动抬枪或切回自主控制。"""
    env, main, box = rig
    action = pose_to_absolute_action(env.observation.state[6:9], IDENTITY)
    env.step_chunk([action])
    original_reward = env.frames[-1].reward

    rollout = env.robot.rollout_servo
    wait = rollout.wait

    def broken_camera():
        raise OSError("camera disconnected")

    def intervene_after_wait():
        wait()
        env.keys.feed("i")
        monkeypatch.setattr(env, "observe", broken_camera)

    monkeypatch.setattr(rollout, "wait", intervene_after_wait)
    env.step_chunk([action])
    assert env.reason == "intervention_error" and env.failed and not env.can_reset
    assert env.frames[0].reward == original_reward - env.config.intervention_penalty
    with pytest.raises(RuntimeError, match="pendant handover"):
        env.reset_to_initial()
    assert all(entry[0] not in {"lift", "movej"} for entry in main.calls)
    assert box.box == 1


def test_guided_rtc_warmup_tracking_and_intervention(rig, commands, monkeypatch, tmp_path):
    """RTC 异步消费参考与精修块，介入先停伺服再回收正在推理的线程。"""
    env, main = rig[:2]
    command = commands[0]
    anchor_x = float(env.observation.state[6])
    env.config = replace(env.config, rtc_mode="guided", max_steps_per_episode=4)
    predictions = []
    workers = []
    refined_target = Event()
    inflight = Event()
    stopped = Event()

    class MockGuidedRuntime(MockRuntime):
        """返回可对齐的连续参考块，精修动作入队后模拟尚未结束的推理。"""

        def configure_rtc(self, config):
            self.rtc = config

        def extract_rtc_rl_inputs(
            self,
            observation,
            *,
            prev_abs,
            prev_orig,
            inference_delay,
            execution_horizon,
            feature_mode,
        ):
            assert self.rtc.enabled and execution_horizon == 16
            assert 0 <= inference_delay <= execution_horizon
            assert (prev_abs is None) == (prev_orig is None)
            predictions.append(prev_abs is not None and len(prev_abs) > 0)
            if refined_target.is_set() and not inflight.is_set():
                inflight.set()
                assert stopped.wait(2), "servo must stop before waiting for in-flight inference"
            packet = self.extract_rl_inputs(observation, feature_mode)
            absolute = self.decode_normalized_chunk(
                packet.ref_chunk,
                packet.anchor_position,
                packet.anchor_quaternion_wxyz,
            )
            return packet, torch.from_numpy(packet.ref_chunk.copy()), torch.from_numpy(absolute)

        def decode_normalized_chunk(self, chosen, position, quaternion):
            action = pose_to_absolute_action(position, quaternion)
            targets = np.repeat(action[None], len(chosen), axis=0)
            targets[:, :3] += chosen[:, :3]
            return targets

    class Refiner:
        """沿 X 施加可从实际提交动作识别的 1 mm 精修。"""

        chunk_len = env.config.chunk_len

        def select_action(self, z_rl, proprio, reference, *, explore):
            assert explore and env.in_rl_phase
            if env.phase == RealPhase.ALIGNMENT:
                return reference.copy()
            chosen = reference[: self.chunk_len].copy()
            chosen[:, 0] = 0.001
            return chosen

    from welding_path_vla.rl import session

    worker_type = session.GuidedSession
    record_target = env.record_target
    stop = main.HRIF_GrpStop

    def capture_worker(*args):
        worker = worker_type(*args)
        workers.append(worker)
        return worker

    def reject_wait(rollout):
        pytest.fail("guided RTC must never wait for the servo queue to finish")

    monkeypatch.setattr(session, "GuidedSession", capture_worker)
    monkeypatch.setattr(RolloutServo, "wait", reject_wait)
    runtime = MockGuidedRuntime(12)
    command.run_episode(env, runtime, None, tmp_path, 1)
    assert env.reason == "step_limit"
    assert not any(frame.in_rl_phase for frame in env.frames)
    assert any(predictions) and not workers[0].thread.is_alive()

    def record_and_switch(target, *, partial):
        record_target(target, partial=partial)
        if env.phase == RealPhase.APPROACH:
            env.keys.feed("a")
        elif env.phase == RealPhase.ALIGNMENT:
            env.keys.feed("s")
        if target.phase == RealPhase.TRACKING and target.action[0] > anchor_x + 0.0005:
            refined_target.set()

    def intervene_during_push():
        if inflight.is_set() and not env.keys.intervention.is_set():
            env.keys.feed("i")
            assert workers[-1].ending.is_set()

    def stop_and_release(box, robot):
        result = stop(box, robot)
        stopped.set()
        return result

    def finish_hil(path, episode):
        assert not workers[-1].thread.is_alive()
        assert env.robot.rollout_servo is None and env.phase == RealPhase.PASSIVE
        assert env.frames[-1].terminated
        env.reason = "human_end"

    env.config = replace(env.config, max_steps_per_episode=40)
    monkeypatch.setattr(env, "record_target", record_and_switch)
    monkeypatch.setattr(main, "HRIF_GrpStop", stop_and_release)
    monkeypatch.setattr(env, "record_human_intervention", finish_hil)
    main.on_push = intervene_during_push
    command.run_episode(env, runtime, Refiner(), tmp_path, 2, explore=True)
    assert all(signal.is_set() for signal in (refined_target, inflight, stopped))
    assert env.reason == "human_end" and runtime.rtc is None
    assert not any(entry[0] in {"lift", "movej"} for entry in main.calls)


def test_rtc_feature_extraction_reanchors_prefix_and_allows_guidance_gradients(rig):
    """真实运行时和 VLA 特征入口共享 RTC 重锚定、引导参数和绝对动作解码。"""
    from types import SimpleNamespace

    from lerobot.processor.converters import TransitionKey, create_transition

    from welding_path_vla.policies.action_processors import (
        AbsoluteEEActionsProcessorStep,
        RelativeEEActionsProcessorStep,
    )
    from welding_path_vla.policies.runtime import LeRobotRuntime
    from welding_path_vla.policies.spec import VLA_ADAPTER
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy

    observation = rig[0].observation
    state = observation.state.copy()
    state[9:13] = [2**-0.5, 0, 0, 2**-0.5]
    observation = replace(observation, state=state)
    relative_step = RelativeEEActionsProcessorStep()
    absolute_step = AbsoluteEEActionsProcessorStep(relative_step=relative_step)

    class Preprocessor:
        """缓存当前旋转后的锚点，模拟保存的处理器流水线。"""

        steps = (relative_step,)

        def __call__(self, sample):
            state = sample["observation.state"].reshape(1, 13)
            relative_step.anchor_positions = state[:, 6:9]
            relative_step.anchor_quaternions = state[:, 9:13]
            return {"observation.state": state}

    class GuidedFlow:
        """探测前向参数，并真实执行一次需梯度的引导计算。"""

        def sample_flow(
            self,
            context,
            noise,
            *,
            rtc_processor,
            inference_delay,
            prev_chunk_left_over,
            execution_horizon,
        ):
            assert (noise, rtc_processor, inference_delay, execution_horizon) == (
                None,
                "guided",
                1,
                2,
            )
            np.testing.assert_allclose(prev_chunk_left_over[0, :3], [0, -0.002, 0], atol=1e-6)
            with torch.enable_grad():
                value = torch.tensor(2.0, requires_grad=True)
                assert torch.autograd.grad(value.square(), value)[0].item() == 4
            return prev_chunk_left_over.unsqueeze(0)

    class Policy:
        """调用真实 VLA 特征入口，只替换视觉上下文和 Flow 主干。"""

        config = SimpleNamespace(action_head="flow_matching")
        model = GuidedFlow()
        rtc_processor = "guided"
        predict_action_chunk_with_features = VLAAdapterPolicy.predict_action_chunk_with_features

        def eval(self):
            return self

        def encode_context(self, batch):
            return SimpleNamespace(query_layers=[torch.ones(1, 2, 4)])

    def postprocessor(actions):
        return absolute_step(create_transition(action=actions))[TransitionKey.ACTION]

    runtime = LeRobotRuntime(
        Policy(),
        Preprocessor(),
        postprocessor,
        "cpu",
        VLA_ADAPTER,
    )
    target = pose_to_absolute_action(state[6:9], state[9:13])
    target[0] += 0.002
    previous = torch.as_tensor(np.tile(target, (3, 1)))
    packet, original, absolute = runtime.extract_rtc_rl_inputs(
        observation,
        prev_abs=previous,
        inference_delay=1,
        execution_horizon=2,
    )
    np.testing.assert_allclose(absolute.numpy(), previous[:2].numpy(), atol=1e-6)
    np.testing.assert_array_equal(packet.ref_chunk, original.numpy())
    np.testing.assert_array_equal(packet.z_rl, np.ones(4))


def test_real_zero_residual_actor_and_privileged_td(rig, tmp_path):
    """同一头用于两阶段。初始恒等、噪声同界，几何仅进入 Q，人工样本仅进入 BC。"""
    from welding_path_vla.rl.session import phase_state

    cfg = replace(rig[0].config, hidden_dims=(16, 16), z_proj_dim=8, critic_actor_ratio=1)
    agent = FlexRLTAgent(4, 15, 9, cfg)
    packet = MockRuntime(3).extract_rl_inputs(rig[0].observation, "auto")
    base = packet.ref_chunk + 2.5
    buffer = ChunkReplayBuffer(8, 4, 15, 27)
    for phase in ("alignment", "tracking"):
        state = phase_state(packet.proprio, phase)
        assert np.array_equal(agent.select_action(packet.z_rl, state, base, False), base)
        for demo in (True, False):
            buffer.add(
                z_rl=packet.z_rl,
                proprio=state,
                ref_chunk=base,
                action_chunk=base + 0.1,
                next_z_rl=packet.z_rl,
                next_proprio=state,
                next_ref_chunk=base,
                reward=1.0,
                terminated=False,
                effective_steps=2,
                is_intervention=demo,
                point_mask=[True, False, True],
                geometry=np.ones(8),
                next_geometry=np.zeros(8),
            )
    rng = np.random.default_rng(4)
    demos = buffer.sample(8, rng, demos=True)
    autonomous = buffer.sample(8, rng, demos=False)
    with pytest.raises(ValueError, match="autonomous"):
        agent.update_step(demos)
    loss = agent.expert_loss(demos)
    demos["action_chunk"][:, 9:18] += 999
    assert torch.equal(agent.expert_loss(demos), loss)
    agent.bc_step(demos)
    assert agent.actor.mlp[-1].weight.grad.norm() > 0
    autonomous["geometry"].requires_grad_()
    metrics = agent.update_step(autonomous, demos=demos)
    assert autonomous["geometry"].grad.norm() > 0 and np.isfinite(metrics["actor_loss"])
    z, state, b = (autonomous[key] for key in ("z_rl", "proprio", "ref_chunk"))
    for head in (agent.actor, agent.actor_target):
        delta = head(z, state, b, noise=torch.full_like(b, 100.0)) - b
        torch.testing.assert_close(delta, torch.full_like(b, cfg.max_delta_std))
    agent.export_actor(tmp_path / "actor.pt")
    loaded = FlexRLTAgent.load_actor(tmp_path / "actor.pt", "cpu")
    assert not loaded.config.execute and loaded.config.reference_seam_path is None
    torch.testing.assert_close(loaded.actor(z, state, b), agent.actor(z, state, b), rtol=0, atol=0)


@pytest.mark.parametrize("key,agent", [("a", None), ("s", None), ("a", object())])
def test_guided_phase_continuity(rig, key, agent):
    """在带前缀的前向中切阶段，验证消费索引、原来源和实际合并结果。"""
    from lerobot.policies.rtc.latency_tracker import LatencyTracker

    from welding_path_vla.rl.session import Decision, GuidedSession

    env = rig[0]
    if key == "s":
        env.change_phase(RealPhase.ALIGNMENT)
    runtime = MockRuntime(7)
    worker = GuidedSession(env, runtime, agent, False)
    packet = runtime.extract_rl_inputs(env.observation, "auto")
    actions = torch.from_numpy(
        runtime.decode_normalized_chunk(packet.ref_chunk, env.observation.state[6:9], IDENTITY)
    )
    actions[:, 0] += torch.arange(7) * 0.001
    worker.queue.merge(actions, actions, 0, 0)
    env.decisions.append(Decision(0, env.phase.value, packet, packet.ref_chunk[:3], 0))
    worker.origins.extend((0, i) for i in range(7))
    worker.get_action()
    worker.get_action()

    def infer(observation, **options):
        torch.testing.assert_close(options["prev_abs"], actions[2:])
        env.keys.feed(key)
        assert env.handle_keys()
        target = worker.get_action()
        assert target is not None
        np.testing.assert_array_equal(target, actions[2].numpy())
        assert env.source == (0, 2)
        return packet, torch.from_numpy(packet.ref_chunk), actions.clone()

    runtime.extract_rtc_rl_inputs = infer
    latency = LatencyTracker(maxlen=30)
    latency.add(0.06)
    worker.infer_once(worker.latest, worker.queue, latency, 1 / 30)
    entry = worker.telemetry[-1]
    assert not entry.discarded and (entry.delay, entry.real_delay) == (2, 1)
    assert len(env.decisions) == 2 and env.decisions[-1].phase == env.decisions[0].phase
    np.testing.assert_array_equal(worker.get_action(), actions[3].numpy())
    assert env.source == (0, 3) and env.empty_ticks == 0
    assert len(worker.origins) == worker.queue.qsize()


def test_operator_feedback_and_motion(rig, caplog):
    """键盘回显与阶段结果分开，静止与无回执可区分，纯文本日志不带 ANSI。"""
    import logging

    from welding_path_vla.rl.real_run import OperatorFormatter

    env = rig[0]
    caplog.set_level(logging.INFO)
    env.keys.feed("s")
    assert not env.handle_keys() and "ignored in APPROACH" in caplog.text
    env.keys.feed("a")
    assert env.handle_keys()
    assert "[KEY a] received" in caplog.text and "APPROACH -> ALIGNMENT" in caplog.text
    assert "\033" not in caplog.text
    formatter = OperatorFormatter(logging.Formatter())
    assert formatter.format(caplog.records[-1]).startswith("\033[1;32m[PHASE]")
    env.report_motion(0)
    env.report_motion(2)
    assert "[NO RECEIPTS]" in caplog.text
    env.step_chunk([pose_to_absolute_action(env.observation.state[6:9], IDENTITY)])
    env.report_motion(perf_counter() + 3)
    assert "[LOW TCP MOTION]" in caplog.text and "receipts=1" in caplog.text


def test_interrupt_quits_without_reset(rig, tmp_path):
    """Ctrl+C 结束回合，允许训练入口保存现场，禁止自动复位。"""
    from welding_path_vla.rl.session import run_episode

    env, main, _ = rig
    env.config = replace(env.config, rtc_mode="off")
    runtime = MockRuntime(3)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    runtime.extract_rl_inputs = interrupt
    final, decisions = run_episode(env, runtime, None, tmp_path, 1)
    assert final is env.observation and not decisions
    assert env.reason == "quit" and not env.can_reset and env.halt_requested.is_set()
    assert not any(entry[0] in {"lift", "movej"} for entry in main.calls)


@pytest.mark.parametrize("consumed", [1, 2, 4])
def test_guided_origins_and_stale_phase(rig, consumed):
    """确认 k 小于、等于、大于 d 三种来源映射，失效版本与停止后的候选均拒绝。"""
    from collections import deque

    from welding_path_vla.rl.session import Decision, GuidedSession

    env = rig[0]
    env.decisions = []
    env.change_phase(RealPhase.ALIGNMENT)
    runtime = MockRuntime(7)
    worker = GuidedSession(env, runtime, object(), False)
    pkt = runtime.extract_rl_inputs(env.observation, "auto")
    worker.candidate = Decision(0, "alignment", pkt, pkt.ref_chunk[2:5], 2)
    worker.origins = deque((99, i) for i in range(consumed, 7))
    snap = (env.observation, "alignment", 0, env.phase_version)
    assert worker.accept_chunk(snap, consumed, 7)
    assert list(worker.origins) == [(99, i) if i < 2 else (0, i - 2) for i in range(consumed, 7)]
    assert not worker.accept_chunk(snap, 7, 7)
    worker.latest = snap
    actions = torch.zeros(7, 9)
    worker.queue.merge(actions, actions, consumed)
    old_queue = worker.queue
    worker.get_action()
    env.change_phase(RealPhase.TRACKING)
    assert worker.get_action() is None and not worker.origins
    assert old_queue.get_action_index() == 1
    assert not worker.accept_chunk(snap, 0, 7)
    worker.request_stop()
    assert not worker.accept_chunk((env.observation, "tracking", 1, env.phase_version), 0, 7)
    assert len(env.decisions) == 1


def test_alignment_tracking_td_cut_and_geometry(rig):
    """按真实提案聚合，不跨阶段、空决策或接管 bootstrap。"""
    from welding_path_vla.rl.buffer import EpisodeFrame
    from welding_path_vla.rl.real_replay import ingest_episode
    from welding_path_vla.rl.session import Decision

    env = rig[0]
    env.empty_ticks = 0
    env.reason = "human_end"
    runtime = MockRuntime(5)
    initial = env.observation

    def observation(i):
        state = initial.state.copy()
        state[6] += (i - 2) * 0.001
        return replace(initial, state=state, timestamp=initial.timestamp + i / 30)

    env.decisions = []
    for i, phase in enumerate(("alignment", "alignment", "tracking", "tracking")):
        obs = observation(i)
        packet = runtime.extract_rl_inputs(obs, "auto")
        packet.ref_chunk[1:4] = i + 1
        env.decisions.append(Decision(i, phase, packet, packet.ref_chunk[1:4] + 0.1, 1))
        env.frames.append(
            EpisodeFrame(obs, np.zeros(9), 0.0, False, False, phase=phase, decision_id=i, slot=1)
        )
    env.apply_intervention_penalty()
    buf = ChunkReplayBuffer(6, 4, 15, 27)
    assert ingest_episode(env, buf, runtime, observation(4), env.decisions) == 4
    assert buf.terminated[:4].tolist() == [False, True, False, True]
    assert np.allclose(buf.ref_chunk[:4, 0], [1, 2, 3, 4])
    assert np.allclose(buf.action_chunk[:4, 0], [1.1, 2.1, 3.1, 4.1])
    assert np.array_equal(buf.proprio[:4, -2:], [[1, 0], [1, 0], [0, 1], [0, 1]])
    assert np.allclose(buf.next_geometry[0], buf.geometry[1])
    assert buf.geometry[0, 5] == 0 and buf.geometry[3, 5] > 0
    assert buf.geometry[:4, 7].all() and not buf.anchor[3]
    assert env.scores["aligned"] and not env.scores["completed"]

    # 切阶段后仍播放了对准段的最后一个基座点，不能回填到对准段的动作掩码。
    env.frames[2] = replace(env.frames[2], decision_id=1, slot=2)
    buf = ChunkReplayBuffer(6, 4, 15, 27)
    ingest_episode(env, buf, runtime, observation(4), env.decisions)
    assert buf.point_mask[1].tolist() == [False, True, False]


def test_local_recovery_windows_do_not_leak_to_tracking(rig):
    """恢复只学近起点低电平，扔掉大跨度回程、边沿与离开段。"""
    from welding_path_vla.rl.buffer import EpisodeFrame
    from welding_path_vla.rl.real_env import HILSample
    from welding_path_vla.rl.real_replay import demo_windows

    env = rig[0]
    env.decisions = []
    obs = env.observation
    for a, b, offset in [
        (0, 0, 30),
        (0, 0, 3),
        (0, 0, 2),
        (0, 1, 1),
        (1, 1, 0),
        (1, 0, 0),
        (0, 0, 0),
    ]:
        state = obs.state.copy()
        state[6] = env.reference.positions[0, 0] + offset / 1000
        successor = replace(obs, state=state, timestamp=obs.timestamp + 1 / 30)
        frame = EpisodeFrame(obs, np.zeros(9), 0.0, False, False, bool(a and b), True)
        env.hil_samples.append(HILSample(frame, successor, bool(a), bool(b)))
        obs = successor
    assert [(p, len(a)) for p, _, _, a in demo_windows(env)] == [("alignment", 1), ("tracking", 1)]


def test_no_reference_three_phase_session_and_calibration_lock(rig):
    """部署可在缺参考时切换阶段，标定不一致必须拒绝启动与复位。"""
    env, main, _ = rig
    env.reference = None
    env.start_episode()
    for key, phase in [("a", RealPhase.ALIGNMENT), ("s", RealPhase.TRACKING)]:
        env.keys.feed(key)
        assert env.handle_keys() and env.phase == phase and env.in_rl_phase
        env.step_chunk([pose_to_absolute_action(env.observation.state[6:9], IDENTITY)])
    assert [f.phase for f in env.frames] == ["alignment", "tracking"]
    env.keys.feed("c")
    assert env.handle_keys() and env.reason == "operator_end"
    env.workcell["calibration"]["tcp"][0] += 1
    with pytest.raises(RuntimeError, match="calibration mismatch"):
        env.start_episode()
    with pytest.raises(RuntimeError, match="calibration mismatch"):
        env.reset_to_initial()
    assert not any(entry[0] in {"lift", "movej"} for entry in main.calls)


def test_feature_dispatch_supports_new_policy_without_model_import():
    """通用动作表征显式开启。未知策略不能默默丢弃视觉条件。"""
    from welding_path_vla.policies.rl_features import predict_with_features

    class NewPolicy:
        def predict_action_chunk(self, batch, **rtc):
            assert rtc["inference_delay"] == 2
            return batch["actions"]

    policy = NewPolicy()
    batch = {"actions": torch.rand(2, 10, 9)}
    with pytest.raises(ValueError, match="adapter"):
        predict_with_features(policy, batch, feature_mode="auto")
    actions, features = predict_with_features(
        policy, batch, feature_mode="action_chunk", inference_delay=2
    )
    assert features.shape == (2, 90) and torch.equal(features, actions.flatten(1))


def test_three_entrypoints_share_deterministic_episode(rig, commands, tmp_path, monkeypatch):
    """用相同的动作时钟和按键序列比较训练无探索、独立评测和部署目标。"""
    from contextlib import contextmanager

    from welding_path_vla.rl import real_run

    env = rig[0]
    env.reference = None
    cfg = replace(
        env.config,
        rtc_mode="off",
        chunk_len=1,
        confirm_before_episode=False,
        output_dir=str(tmp_path),
        eval_episodes=1,
        execute=True,
    )
    env.config = cfg
    runtime = MockRuntime(1)
    probe = runtime.extract_rl_inputs(env.observation, "auto")
    agent = FlexRLTAgent(4, 15, 9, cfg)
    with torch.no_grad():
        agent.actor.mlp[-1].bias[0] = 0.001
    agent.export_actor(tmp_path / "actor.pt")
    loaded = FlexRLTAgent.load_actor(tmp_path / "actor.pt", "cpu")

    def decode(chosen, position, quaternion):
        target = pose_to_absolute_action(position, quaternion)
        target[0] += chosen[0, 0]
        return target[None]

    runtime.decode_normalized_chunk = decode
    record = env.record_target

    def switch(target, *, partial):
        record(target, partial=partial)
        env.keys.feed({"approach": "a", "alignment": "s", "tracking": "c"}[target.phase])

    monkeypatch.setattr(env, "record_target", switch)

    @contextmanager
    def hardware(config):
        yield env, runtime, probe

    monkeypatch.setattr(real_run, "real_hardware", hardware)

    def sequence():
        return [
            (f.phase, f.decision_id, f.slot, f.executed_abs_action.tolist()) for f in env.frames
        ]

    initial = rig[1].pose.copy()
    commands[0].run_episode(env, runtime, agent, tmp_path, 1, explore=False)
    expected = sequence()
    assert [item[0] for item in expected] == ["approach", "alignment", "tracking"]
    assert expected[1][3][0] > expected[0][3][0]
    for evaluate in (True, False):
        rig[1].pose[:] = initial
        real_run.run_inference(cfg, loaded, evaluate=evaluate)
        assert sequence() == expected
    assert json.loads((tmp_path / "evaluation.jsonl").read_text())["success"] is None
    assert not (tmp_path / "latest_flexrlt.pt").exists()


@pytest.mark.parametrize("steps", [100, 120, -100])
def test_closed_local_scoring(rig, steps):
    """从四分之一圈处入缝，验证过零、超圈和反转时的几何与有效覆盖。"""
    from welding_path_vla.rl.buffer import EpisodeFrame
    from welding_path_vla.rl.real_replay import score_episode

    env = rig[0]
    angles = np.linspace(0, 2 * np.pi, 101)
    points = 0.03 * np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
    env.reference = RealReferenceSeam(points, np.tile(IDENTITY, (101, 1)))
    env.reason = "operator_end"

    def obs(i):
        state = env.observation.state.copy()
        state[6:9] = points[(25 + i * np.sign(steps)) % 100]
        state[9:13] = IDENTITY
        return replace(env.observation, state=state, timestamp=i / 30)

    frames = [
        EpisodeFrame(
            obs(i), np.zeros(9), 0, False, False, phase="tracking" if i >= 0 else "alignment"
        )
        for i in range(-1, abs(steps))
    ]
    env.frames = frames.copy()
    score_episode(env, obs(abs(steps)))
    assert env.scores["distance_mm"][1] < 1e-4
    assert env.scores["aligned"] == (steps > 0)
    assert env.scores["completed"] == (steps == 100)
    assert env.scores["coverage"] == pytest.approx(float(steps > 0), abs=1e-5)
    assert env.scores["laps"] == pytest.approx(steps / 100, abs=1e-5)
    env.config = replace(env.config, seam_mode="closed_fixed")
    env.frames = frames.copy()
    score_episode(env, obs(abs(steps)))
    assert not env.scores["aligned"] and not env.scores["completed"]


def test_terminal_before_unplayed_tail(rig):
    """最后一个提案没有回执时，上一个动作应得到本阶段终奖，不能跨阶段。"""
    from welding_path_vla.rl.buffer import EpisodeFrame
    from welding_path_vla.rl.real_replay import ingest_decisions
    from welding_path_vla.rl.session import Decision

    env = rig[0]
    packet = MockRuntime(3).extract_rl_inputs(env.observation, "auto")
    phases = ["alignment", "alignment", "tracking", "tracking"]
    decisions = [Decision(i, phase, packet, packet.ref_chunk, 0) for i, phase in enumerate(phases)]
    env.frames = [
        EpisodeFrame(
            env.observation,
            np.zeros(9),
            i + 1,
            bool(i % 2),
            False,
            phase=phase,
            decision_id=i - i % 2,
            slot=i % 2,
        )
        for i, phase in enumerate(phases)
    ]
    buf = ChunkReplayBuffer(6, 4, 15, 27)
    labels = {i: np.zeros(8) for i in range(4)}
    assert ingest_decisions(env, buf, decisions, labels) == 2
    assert buf.terminated[:2].all()
    np.testing.assert_allclose(buf.reward[:2], [1 + 2 * env.config.gamma, 3 + 4 * env.config.gamma])
    assert list(buf.effective_steps[:2]) == [2, 2]


def test_terminal_after_pending_rtc_prefix(rig):
    """末次前向期间先收到更早决策的回执，真实末动作仍归最后播出的决策。"""
    from welding_path_vla.rl.buffer import EpisodeFrame
    from welding_path_vla.rl.real_replay import ingest_decisions
    from welding_path_vla.rl.session import Decision

    env = rig[0]
    packet = MockRuntime(3).extract_rl_inputs(env.observation, "auto")
    decisions = [Decision(i, "alignment", packet, packet.ref_chunk, 0) for i in range(3)]
    env.frames = [
        EpisodeFrame(
            env.observation,
            np.zeros(9),
            float(i == 3),
            i == 3,
            False,
            phase="alignment",
            decision_id=owner,
            slot=i % 3,
        )
        for i, owner in enumerate([0, 0, 0, 1])
    ]
    buf = ChunkReplayBuffer(4, 4, 15, 27)
    labels = {i: np.zeros(8) for i in range(4)}
    assert ingest_decisions(env, buf, decisions, labels) == 2
    assert buf.terminated[:2].tolist() == [False, True]
    assert buf.reward[1] == pytest.approx(env.config.gamma**2)


def test_closed_coverage_excludes_skips_and_backtracking(rig):
    """离带跳过的弧段和反复经过同一区间的运动不能重复增加覆盖。"""
    from welding_path_vla.rl.buffer import EpisodeFrame
    from welding_path_vla.rl.real_replay import score_episode

    env = rig[0]
    angles = np.linspace(0, 2 * np.pi, 101)
    points = 0.03 * np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
    env.reference = RealReferenceSeam(points, np.tile(IDENTITY, (101, 1)))
    env.reason = "operator_end"
    path = [0, 5, 0, 5, 10, 15, 20, 25, 30]
    for i, index in enumerate(path):
        state = env.observation.state.copy()
        state[6:9] = points[index]
        if index == 15:
            state[8] += 0.02
        obs = replace(env.observation, state=state, timestamp=i / 30)
        env.frames.append(EpisodeFrame(obs, np.zeros(9), 0, False, False, phase="tracking"))
    score_episode(env, env.frames.pop().observation)
    assert env.scores["laps"] == pytest.approx(0.3)
    assert env.scores["coverage"] == pytest.approx(0.2)
    assert not env.scores["completed"]


def test_rebuild_labels_and_bc_preserved(rig, commands, tmp_path, monkeypatch):
    """从保存的提案重建一个预热快照，校验 BC、终止标志及新版续训摘要。"""
    from welding_path_vla.rl.buffer import EpisodeFrame
    from welding_path_vla.rl.real_replay import save_episode
    from welding_path_vla.rl.session import Decision

    rebuild = import_module("rebuild_flexrlt_real")
    train = commands[0]
    env = rig[0]
    env.config = replace(
        env.config,
        buffer_capacity=8,
        warmup_episodes=1,
        warmup_critic_steps=2,
        batch_size=2,
        hidden_dims=(8,),
        z_proj_dim=4,
    )
    monkeypatch.setattr(rebuild, "base_digest", lambda *args: env.config.base_digest)
    source, output = tmp_path / "old", tmp_path / "new"
    (source / "hil_episodes").mkdir(parents=True)
    env.reference.save(source / "reference_seam.npz")
    (source / "workcell.json").write_text(json.dumps(env.workcell))
    packet = MockRuntime(3).extract_rl_inputs(env.observation, "auto")
    env.decisions.append(Decision(0, "alignment", packet, packet.ref_chunk, 0))
    env.frames.append(
        EpisodeFrame(
            env.observation, np.zeros(9), 0, False, False, phase="alignment", decision_id=0, slot=0
        )
    )
    env.reason = "operator_end"
    save_episode(env, env.observation, source / "episodes", 1)
    agent = FlexRLTAgent(4, 15, 9, env.config)
    agent.export_actor(source / "actor_bc.pt")
    buf = ChunkReplayBuffer(8, 4, 15, 27)
    buf.add(
        z_rl=packet.z_rl,
        proprio=np.ones(15),
        ref_chunk=packet.ref_chunk,
        action_chunk=packet.ref_chunk,
        reward=0,
        next_z_rl=packet.z_rl,
        next_proprio=np.ones(15),
        next_ref_chunk=packet.ref_chunk,
        terminated=True,
        effective_steps=1,
        is_intervention=True,
    )
    train.write_metrics(
        source,
        episode=1,
        steps=1,
        stage="warmup",
        reason=env.reason,
        transitions=1,
        bc_windows={"alignment": 0, "tracking": 1},
    )
    train.save_training_state(
        source,
        agent,
        buf,
        1,
        True,
        np.random.default_rng(1),
        train.training_label_digest(env, legacy=True),
    )
    rebuild.rebuild(source, output, "open")
    result = ChunkReplayBuffer.load(output / "buffer.npz")
    assert len(result) == 2 and result.terminated[:2].all()
    assert result.is_intervention[:2].tolist() == [False, True]
    loaded, meta = FlexRLTAgent.load(output / "latest_flexrlt.pt", "cpu")
    assert meta["label_digest"] == train.training_label_digest(env)
    assert loaded.total_updates == 2 and not loaded.config.execute
    assert all(
        torch.equal(v, agent.actor.state_dict()[k]) for k, v in loaded.actor.state_dict().items()
    )
    with pytest.raises(ValueError, match="new output"):
        rebuild.rebuild(source, output, "open")


def test_rebuild_filters_to_tracking_only_and_exports_matching_actors(
    rig, commands, tmp_path, monkeypatch
):
    """切换为仅 tracking 重建时，排除 alignment TD/BC 并同步更新推理包阶段配置。"""
    from welding_path_vla.rl.buffer import EpisodeFrame
    from welding_path_vla.rl.real_replay import save_episode
    from welding_path_vla.rl.session import Decision, phase_state

    rebuild = import_module("rebuild_flexrlt_real")
    train = commands[0]
    env = rig[0]
    env.config = replace(
        env.config,
        rl_phases=("alignment", "tracking"),
        buffer_capacity=16,
        warmup_episodes=1,
        warmup_critic_steps=2,
        batch_size=2,
        hidden_dims=(8,),
        z_proj_dim=4,
    )
    monkeypatch.setattr(rebuild, "base_digest", lambda *args: env.config.base_digest)
    source, output = tmp_path / "dual_phase", tmp_path / "tracking_only"
    (source / "hil_episodes").mkdir(parents=True)
    env.reference.save(source / "reference_seam.npz")
    (source / "workcell.json").write_text(json.dumps(env.workcell))
    packet = MockRuntime(3).extract_rl_inputs(env.observation, "auto")
    env.decisions.extend(
        [
            Decision(0, "alignment", packet, packet.ref_chunk, 0),
            Decision(1, "tracking", packet, packet.ref_chunk, 0),
        ]
    )
    env.frames.extend(
        [
            EpisodeFrame(
                env.observation,
                np.zeros(9),
                0,
                False,
                False,
                phase="alignment",
                decision_id=0,
                slot=0,
            ),
            EpisodeFrame(
                env.observation,
                np.zeros(9),
                0,
                False,
                False,
                phase="tracking",
                decision_id=1,
                slot=0,
            ),
        ]
    )
    env.reason = "operator_end"
    save_episode(env, env.observation, source / "episodes", 1)
    agent = FlexRLTAgent(4, 15, 9, env.config)
    agent.export_actor(source / "actor_bc.pt")
    buf = ChunkReplayBuffer(16, 4, 15, 27)
    for phase in ("alignment", "tracking"):
        encoded = phase_state(packet.proprio, phase)
        buf.add(
            z_rl=packet.z_rl,
            proprio=encoded,
            ref_chunk=packet.ref_chunk,
            action_chunk=packet.ref_chunk,
            reward=0,
            next_z_rl=packet.z_rl,
            next_proprio=encoded,
            next_ref_chunk=packet.ref_chunk,
            terminated=True,
            effective_steps=1,
            is_intervention=True,
        )
    train.write_metrics(
        source,
        episode=1,
        steps=2,
        stage="warmup",
        reason=env.reason,
        transitions=2,
        bc_windows={"alignment": 1, "tracking": 1},
    )
    train.save_training_state(
        source,
        agent,
        buf,
        1,
        True,
        np.random.default_rng(1),
        train.training_label_digest(env),
    )

    rebuild.rebuild(source, output, "open", ("tracking",))
    result = ChunkReplayBuffer.load(output / "buffer.npz")
    assert len(result) == 2
    assert result.is_intervention[:2].tolist() == [False, True]
    assert np.all(result.proprio[:2, -2:] == np.array([0.0, 1.0], dtype=np.float32))
    loaded, meta = FlexRLTAgent.load(output / "latest_flexrlt.pt", "cpu")
    actor_pkg = FlexRLTAgent.load_actor(output / "actor.pt", "cpu")
    bc_pkg = FlexRLTAgent.load_actor(output / "actor_bc.pt", "cpu")
    assert loaded.config.rl_phases == ("tracking",)
    assert actor_pkg.config.rl_phases == ("tracking",)
    assert bc_pkg.config.rl_phases == ("tracking",)
    assert meta["label_digest"] == train.training_label_digest(env)
    row = json.loads((output / "metrics.jsonl").read_text().strip())
    assert row["bc_windows"] == {"alignment": 0, "tracking": 1}
    assert row["td_terminals"] == {"alignment": 0, "tracking": 1}
