"""验证八字入口、相机回退及 ServoP 下发边界。"""

import json
import sys
from importlib import import_module
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from lerobot_robot_welding import (
    BlackCamera,
    BlackCameraConfig,
    ElfinWelding,
    ElfinWeldingConfig,
    adapter,
)
from scipy.spatial.transform import Rotation

from welding_path_vla.core.geometry import quaternion_to_matrix, rotation_to_6d_rows
from welding_path_vla.dataset.actions import ABSOLUTE_ACTION_NAMES


class FakeCPS:
    """只实现连接、观测和实际用到的伺服指令。"""

    def __init__(self):
        self.pose = [-191.673, 365.479, 164.605, 0.0, 0.0, 0.0]
        self.tcp = [1.242, 0.833, 113.804, 0.0, 0.0, -158.159]
        self.host = None
        self.calls = []
        self.targets = []

    def HRIF_Connect(self, box, host, port):
        self.host = host
        return 0

    def HRIF_DisConnect(self, box):
        self.calls.append("disconnect")
        return 0

    def HRIF_ReadActPos(self, box, robot, result):
        result.extend([0.0] * 6 + self.pose + self.tcp + [0.0] * 6)
        return 0

    def HRIF_StartServo(self, box, robot, period, lookahead):
        self.calls.append("start")
        assert period == 0.01
        return 0

    def HRIF_PushServoP(self, box, robot, target, tcp, ucs):
        self.calls.append("push")
        self.targets.append(target)
        self.pose = target
        return 0

    def HRIF_GrpStop(self, box, robot):
        self.calls.append("stop")
        return 0


@pytest.fixture
def devices(monkeypatch):
    """保留一路图像，另一相机连接失败后交给适配器回退。"""

    class Camera(BlackCamera):
        def read_latest(self, max_age_ms=500):
            return np.full_like(super().read_latest(), 123)

    class UnavailableCamera(BlackCamera):
        def connect(self, warmup=True):
            raise OSError("camera unavailable")

    cps = FakeCPS()
    cameras = {
        "global": Camera(BlackCameraConfig()),
        "wrist": UnavailableCamera(BlackCameraConfig()),
    }
    monkeypatch.setattr(adapter, "CPSClient", lambda: cps)
    monkeypatch.setattr(adapter, "make_cameras_from_configs", lambda configs: dict(cameras))
    return cps, cameras


@pytest.fixture
def reverse_pipe_top_config(tmp_path):
    """只为 RTC 测试设置圆管顶部的反向提示条件。"""
    config = tmp_path / "reverse_pipe_top.yaml"
    config.write_text(
        f"includes: [{Path('configs/deploy/smolvla_pipe_top.yaml').resolve()}]\n"
        "task: {direction: reverse}\n"
    )
    return config


@pytest.mark.parametrize("execute", [False, True])
def test_figure_eight_cli(monkeypatch, capsys, devices, tmp_path, execute):
    """使用录制设备配置及项目策略字段执行八字。"""
    monkeypatch.syspath_prepend("scripts")
    command = import_module("test_elfin_control")
    cps, _ = devices
    if not execute:
        cps.pose[1] = 490.0  # 只读演练不会在观测或规划时判定越界。
    profile = tmp_path / "policy.yaml"
    profile.write_text(
        f"includes: [{Path('configs/base.yaml').resolve()}]\n"
        "policy: {action_horizon: 5, action_steps: 3, action_stride: 2}\n"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test_elfin_control.py",
            "--host=192.168.56.101",
            f"--app_config={profile}",
            "--duration_s=0.4",
            f"--execute={str(execute).lower()}",
        ],
    )
    command.main()
    report = json.loads(capsys.readouterr().out)
    assert cps.host == "192.168.56.101"
    assert (report["state_size"], report["chunks"]) == (13, 2)
    assert (report["action_hz"], report["action_horizon"], report["action_steps"]) == (15, 5, 3)
    assert report["cameras"]["wrist"] == "black"
    if execute:
        assert cps.calls[0] == "start" and cps.calls[-2:] == ["stop", "disconnect"]
        assert len(cps.targets) > 12
    else:
        assert cps.calls == ["disconnect"]


@pytest.mark.parametrize("outside", [False, True])
def test_checkpoint_cli_uses_same_servo_and_interpolates_orientation(
    monkeypatch, capsys, devices, outside
):
    """换成 checkpoint 后，ServoP 链路仍执行策略输出的平移和旋转。"""
    monkeypatch.syspath_prepend("scripts")
    command = import_module("test_elfin_control")
    runtime_module = import_module("welding_path_vla.policies.runtime")
    cps, _ = devices
    predictions = []
    rotation = rotation_to_6d_rows(Rotation.from_euler("z", -60, degrees=True).as_matrix())

    def predict(observation):
        predictions.append(observation)
        action = np.r_[observation.state[6:9], rotation]
        if outside:
            action[0] += 1.0
        return np.broadcast_to(action, (8, 9))

    def load(checkpoint, device, spec, **options):
        assert checkpoint == "checkpoint" and options["action_steps"] == 8
        return SimpleNamespace(
            reset=lambda: None,
            policy=SimpleNamespace(config=SimpleNamespace(chunk_size=30)),
            predict_absolute_chunk=predict,
        )

    monkeypatch.setattr(runtime_module.LeRobotRuntime, "from_pretrained", load)
    monkeypatch.setattr(
        sys,
        "argv",
        ["test_elfin_control.py", "--checkpoint=checkpoint", "--duration_s=0.4", "--execute=true"],
    )
    if outside:
        with pytest.raises(ValueError, match="ServoP 目标超出 Base TCP 边界"):
            command.main()
        assert all(target[1] <= 450 for target in cps.targets)
    else:
        command.main()
        report = json.loads(capsys.readouterr().out)
        assert report["chunks"] == len(predictions) == 2
        assert predictions[0].instruction and set(predictions[0].images) == {"global", "wrist"}
        assert any(0.1 < target[5] < 29.9 for target in cps.targets)
        assert cps.targets[-1][5] == pytest.approx(30)
    assert cps.calls[-2:] == ["stop", "disconnect"]


def test_checkpoint_chunks_observe_after_previous_prefix_finishes(monkeypatch, devices):
    """恒定向前的相对动作不能因过早采集下一块锚点而在交接时回退。"""
    monkeypatch.syspath_prepend("scripts")
    command = import_module("test_elfin_control")
    runtime_module = import_module("welding_path_vla.policies.runtime")
    cps, _ = devices
    anchors = []

    def predict(observation):
        anchors.append(observation.state[6])
        rotation = rotation_to_6d_rows(quaternion_to_matrix(observation.state[9:13]))
        targets = np.tile(np.r_[observation.state[6:9], rotation], (8, 1))
        targets[:, 0] += np.arange(1, 9) * 0.001
        return targets

    monkeypatch.setattr(
        runtime_module.LeRobotRuntime,
        "from_pretrained",
        lambda *args, **kwargs: SimpleNamespace(
            reset=lambda: None,
            policy=SimpleNamespace(config=SimpleNamespace(chunk_size=30)),
            predict_absolute_chunk=predict,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["test_elfin_control.py", "--checkpoint=fake", "--duration_s=0.8", "--execute=true"],
    )
    command.main()
    # 当前 world 的 X 正向对应 Base 的 Y 正向；假控制器立即跟随所有下发目标。
    assert np.diff(np.array(cps.targets)[:, 1]).min() >= -0.01
    assert np.diff(anchors) == pytest.approx([0.008, 0.008], abs=0.00001)


@pytest.mark.parametrize("outside", [False, True])
def test_native_rollout_preserves_chunk_anchor_and_stops_servo(
    monkeypatch, devices, tmp_path, outside
):
    """经过官方参数解析和 BaseStrategy，用同一 TCP 锚点解码块内两点。"""
    import torch
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        DeviceProcessorStep,
        PolicyProcessorPipeline,
        RenameObservationsProcessorStep,
    )
    from lerobot.rollout import context
    from lerobot.scripts import lerobot_rollout

    from welding_path_vla.policies.action_processors import (
        AbsoluteEEActionsProcessorStep,
        RelativeEEActionsProcessorStep,
    )
    from welding_path_vla.policies.trajectory_vla.configuration_trajectory_vla import (
        TrajectoryVLAConfig,
    )

    cps, _ = devices
    TrajectoryVLAConfig(device="cpu", chunk_size=3, n_action_steps=2).save_pretrained(tmp_path)
    PolicyProcessorPipeline(
        steps=[
            RenameObservationsProcessorStep(),
            AddBatchDimensionProcessorStep(),
            DeviceProcessorStep(device="cpu"),
            RelativeEEActionsProcessorStep(),
        ]
    ).save_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    PolicyProcessorPipeline(steps=[AbsoluteEEActionsProcessorStep()]).save_pretrained(
        tmp_path, config_filename="policy_postprocessor.json"
    )

    def load(checkpoint, config):
        def predict(observation):
            assert observation["observation.state"].shape == (1, 13)
            actions = torch.tensor([0.0, 0, 0, 1, 0, 0, 0, 1, 0]).repeat(1, 3, 1)
            actions[0, :, 0] = torch.tensor([1.0 if outside else 0.001, 0.003, 1.0])
            return actions

        policy = SimpleNamespace(config=config, predict_action_chunk=predict, reset=lambda: None)
        policy.to = lambda device: policy
        policy.eval = lambda: policy
        return policy

    sent = []
    send_action = ElfinWelding.send_action

    def capture_action(robot, action):
        sent.append(action)
        return send_action(robot, action)

    monkeypatch.setattr(ElfinWelding, "send_action", capture_action)
    monkeypatch.setattr(
        context, "get_policy_class", lambda name: SimpleNamespace(from_pretrained=load)
    )
    monkeypatch.setattr(
        lerobot_rollout,
        "ProcessSignalHandler",
        lambda **_: SimpleNamespace(shutdown_event=Event()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-rollout",
            "--strategy.type=base",
            "--robot.type=elfin_welding",
            "--robot.active=true",
            f"--policy.path={tmp_path}",
            "--device=cpu",
            "--duration=0.35",
            "--play_sounds=false",
            "--return_to_initial_position=false",
            "--task=Weld along the seam.",
        ],
    )
    if outside:
        with pytest.raises(ValueError, match="ServoP 目标超出 Base TCP 边界"):
            lerobot_rollout.main()
        assert all(-400 <= target[0] <= 200 for target in cps.targets)
    else:
        lerobot_rollout.main()
        assert len(sent) >= 2
        assert sent[0]["y.pos"] - sent[1]["y.pos"] == pytest.approx(0.002, abs=1e-6)
        assert len(cps.targets) > len(sent)
    assert cps.calls[:2] == ["start", "push"] and cps.calls[-2:] == ["stop", "disconnect"]


@pytest.mark.parametrize("outside", [(-400.1, 300, 100), (0, 450.1, 100), (0, 300, -15.1)])
def test_active_robot_rejects_only_out_of_bounds_send(devices, outside):
    """读取越界反馈不会中止，越界目标在 PushServoP 前停止会话。"""
    cps, cameras = devices
    cps.pose[0] = -500
    robot = ElfinWelding(ElfinWeldingConfig(active=True))
    with robot:
        observation = robot.get_observation()
        assert observation["global"][0, 0, 0] == 123
        assert robot.cameras["global"] is cameras["global"]
        assert not observation["wrist"].any() and cps.calls == []

        def action(position_mm):
            position = robot.reader.base_rotation @ (np.array(position_mm) / 1000)
            position += robot.reader.base_position
            return dict(zip(ABSOLUTE_ACTION_NAMES, (*position, 1, 0, 0, 0, 1, 0), strict=True))

        robot.start_servo()
        robot.send_action(action((-250, 320, 200)))
        robot.send_action(action((-400, 200, -15)))
        with pytest.raises(ValueError, match="ServoP 目标超出 Base TCP 边界"):
            robot.send_action(action(outside))
        assert cps.calls == ["start", "push", "push", "stop"]
        with pytest.raises(RuntimeError, match="请先启动 ServoP"):
            robot.send_action(action((-250, 320, 200)))
        np.testing.assert_allclose(cps.targets[0][:3], [-250, 320, 200])
        assert cps.targets[1][:3] == [-400, 200, -15]
    assert cps.calls == ["start", "push", "push", "stop", "disconnect"]


def test_reanchor_rtc_prefix_transforms_se3_and_normalizes():
    """RTC 重锚定把旧块世界系目标转换到新 TCP 局部系并应用归一化。"""
    import torch
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.processor import NormalizerProcessorStep
    from lerobot_robot_welding.rollout import reanchor_rtc_prefix

    from welding_path_vla.core.geometry import absolute_ee_actions_from_relative
    from welding_path_vla.policies.action_processors import RelativeEEActionsProcessorStep

    relative_step = RelativeEEActionsProcessorStep()
    # 新 TCP 相对世界系平移 (+0.1, +0.2, +0.3) 并绕 Z 轴旋转 90°。
    quat_z90 = torch.tensor([[np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)]], dtype=torch.float32)
    anchor_pos = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32)
    relative_step.anchor_positions = anchor_pos
    relative_step.anchor_quaternions = quat_z90

    expected_rel = torch.tensor(
        [
            [0.01, -0.02, 0.03, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.02, -0.04, 0.06, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.03, -0.06, 0.09, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    prev_abs = absolute_ee_actions_from_relative(expected_rel.unsqueeze(0), anchor_pos, quat_z90)[0]

    mean = torch.full((9,), 0.5, dtype=torch.float32)
    std = torch.full((9,), 2.0, dtype=torch.float32)
    normalizer = NormalizerProcessorStep(
        features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(9,))},
        norm_map={FeatureType.ACTION: NormalizationMode.MEAN_STD},
        stats={"action": {"mean": mean, "std": std}},
    )

    reanchored = reanchor_rtc_prefix(
        prev_abs,
        relative_step,
        normalizer,
        torch.device("cpu"),
        execution_horizon=2,
        pad_to_horizon=False,
    )
    assert reanchored.shape == (2, 9)
    torch.testing.assert_close(reanchored, (expected_rel[:2] - 0.5) / 2.0, atol=1e-5, rtol=1e-5)

    padded = reanchor_rtc_prefix(
        prev_abs[:2],
        relative_step,
        None,
        torch.device("cpu"),
        execution_horizon=4,
        pad_to_horizon=True,
    )
    assert padded.shape == (4, 9)
    torch.testing.assert_close(padded[:2], expected_rel[:2], atol=1e-5, rtol=1e-5)
    assert torch.all(padded[2:] == 0)


@pytest.mark.parametrize("trained", [False, True])
def test_native_rollout_rtc_reanchors_prefix_and_injects_welding_prompt(
    monkeypatch, devices, tmp_path, reverse_pipe_top_config, trained
):
    """官方 lerobot-rollout 开启 RTC 时，后台线程重锚定 SE(3) 前缀并携带方向提示。"""
    import torch
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        DeviceProcessorStep,
        PolicyProcessorPipeline,
        RenameObservationsProcessorStep,
    )
    from lerobot.rollout import context
    from lerobot.scripts import lerobot_rollout

    from welding_path_vla.policies.action_processors import (
        AbsoluteEEActionsProcessorStep,
        RelativeEEActionsProcessorStep,
    )
    from welding_path_vla.policies.trajectory_vla.configuration_trajectory_vla import (
        TrajectoryVLAConfig,
    )
    from welding_path_vla.policies.welding_prompt import WeldingPromptBuilder

    cps, _ = devices
    TrajectoryVLAConfig(
        device="cpu", chunk_size=10, n_action_steps=8, rtc_training_max_delay=3 if trained else 0
    ).save_pretrained(tmp_path)
    if trained:
        with reverse_pipe_top_config.open("a") as profile:
            profile.write(
                "deployment: {rtc: {mode: trained, execution_horizon: 5, queue_threshold: 6}}\n"
            )
    PolicyProcessorPipeline(
        steps=[
            RenameObservationsProcessorStep(),
            AddBatchDimensionProcessorStep(),
            WeldingPromptBuilder(fields=("direction",)),
            DeviceProcessorStep(device="cpu"),
            RelativeEEActionsProcessorStep(),
        ]
    ).save_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    PolicyProcessorPipeline(steps=[AbsoluteEEActionsProcessorStep()]).save_pretrained(
        tmp_path, config_filename="policy_postprocessor.json"
    )

    calls = []

    def load(checkpoint, config):
        def predict(observation, inference_delay=0, prev_chunk_left_over=None, rtc_prefix=None):
            if rtc_prefix is not None:
                inference_delay = int(rtc_prefix.mask.sum())
                prev_chunk_left_over = rtc_prefix.actions[rtc_prefix.mask]
            calls.append(
                {
                    "task": observation["task"],
                    "delay": inference_delay,
                    "prefix": (
                        None if prev_chunk_left_over is None else prev_chunk_left_over.clone()
                    ),
                }
            )
            actions = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(1, 10, 1)
            actions[0, :, 0] = torch.arange(1, 11, dtype=torch.float32) * 0.001
            return actions if rtc_prefix is None else rtc_prefix.freeze(actions)

        policy = SimpleNamespace(
            config=config,
            rtc_processor=None,
            predict_action_chunk=predict,
            reset=lambda: None,
        )
        policy.init_rtc_processor = lambda: setattr(policy, "rtc_processor", object())
        policy.to = lambda device: policy
        policy.eval = lambda: policy
        return policy

    monkeypatch.setattr(
        context, "get_policy_class", lambda name: SimpleNamespace(from_pretrained=load)
    )
    monkeypatch.setattr(
        lerobot_rollout,
        "ProcessSignalHandler",
        lambda **_: SimpleNamespace(shutdown_event=Event()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-rollout",
            "--strategy.type=base",
            "--inference.type=rtc",
            "--inference.rtc.execution_horizon=5",
            "--inference.queue_threshold=10",
            "--robot.type=elfin_welding",
            "--robot.active=true",
            f"--robot.scene_config={reverse_pipe_top_config}",
            f"--policy.path={tmp_path}",
            "--device=cpu",
            "--fps=30",
            "--duration=0.35",
            "--play_sounds=false",
            "--return_to_initial_position=false",
            "--task=Weld along the seam.",
        ],
    )

    lerobot_rollout.main()

    assert len(calls) >= 2
    assert calls[0]["prefix"] is None and calls[0]["delay"] == 0
    assert "Move in the reverse direction." in calls[0]["task"][0]
    guided = [item for item in calls[1:] if item["prefix"] is not None]
    assert guided and guided[0]["prefix"].shape[-1] == 9
    assert guided[0]["prefix"].shape[0] <= 5
    assert cps.calls[:2] == ["start", "push"] and cps.calls[-2:] == ["stop", "disconnect"]


def test_trained_rtc_discards_chunk_if_consumption_exceeds_conditioned_delay(monkeypatch):
    """超过硬前缀的实际消费后保留旧队列，避免拼接未经条件化的后续动作。"""
    import torch
    from lerobot.policies.rtc import ActionQueue, LatencyTracker
    from lerobot_robot_welding.rollout import WeldingRTCInferenceEngine

    from welding_path_vla.policies.rtc import TrainedRTCConfig

    rtc = TrainedRTCConfig(execution_horizon=3)
    queue = ActionQueue(rtc)
    old_chunk = torch.arange(6.0)[:, None]
    queue.merge(old_chunk, old_chunk, 0)
    tracker = LatencyTracker()
    tracker.add(0.02)

    def predict(observation, *, inference_delay, **kwargs):
        assert inference_delay == 1
        queue.get()
        queue.get()
        return old_chunk + 100, old_chunk + 100

    engine = WeldingRTCInferenceEngine(
        SimpleNamespace(predict_rtc_chunk=predict), "", None, {}, [], rtc, fps=30
    )
    monkeypatch.setattr(engine, "build_observation", lambda raw_obs: None)
    engine.infer_once({}, queue, tracker, 1 / 30)
    assert engine.inference_count == 0
    assert torch.equal(queue.get_processed_left_over(), old_chunk[2:])


def test_native_rollout_rtc_rejects_policy_without_rtc_processor(monkeypatch, devices, tmp_path):
    """不支持 RTC 的策略在 context 构建阶段即失败并断开机器人连接。"""
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        DeviceProcessorStep,
        PolicyProcessorPipeline,
        RenameObservationsProcessorStep,
    )
    from lerobot.rollout import context
    from lerobot.scripts import lerobot_rollout

    from welding_path_vla.policies.action_processors import (
        AbsoluteEEActionsProcessorStep,
        RelativeEEActionsProcessorStep,
    )
    from welding_path_vla.policies.trajectory_vla.configuration_trajectory_vla import (
        TrajectoryVLAConfig,
    )

    cps, _ = devices
    TrajectoryVLAConfig(device="cpu", chunk_size=10, n_action_steps=8).save_pretrained(tmp_path)
    PolicyProcessorPipeline(
        steps=[
            RenameObservationsProcessorStep(),
            AddBatchDimensionProcessorStep(),
            DeviceProcessorStep(device="cpu"),
            RelativeEEActionsProcessorStep(),
        ]
    ).save_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    PolicyProcessorPipeline(steps=[AbsoluteEEActionsProcessorStep()]).save_pretrained(
        tmp_path, config_filename="policy_postprocessor.json"
    )

    def load(checkpoint, config):
        policy = SimpleNamespace(config=config, reset=lambda: None)
        policy.to = lambda device: policy
        policy.eval = lambda: policy
        return policy

    monkeypatch.setattr(
        context, "get_policy_class", lambda name: SimpleNamespace(from_pretrained=load)
    )
    monkeypatch.setattr(
        lerobot_rollout,
        "ProcessSignalHandler",
        lambda **_: SimpleNamespace(shutdown_event=Event()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-rollout",
            "--strategy.type=base",
            "--inference.type=rtc",
            "--robot.type=elfin_welding",
            "--robot.active=true",
            f"--policy.path={tmp_path}",
            "--device=cpu",
            "--duration=0.2",
            "--play_sounds=false",
            "--return_to_initial_position=false",
            "--task=Weld along the seam.",
        ],
    )

    with pytest.raises(ValueError, match="不支持 RTC 推理"):
        lerobot_rollout.main()
    assert cps.calls == ["disconnect"]


def test_native_rollout_rtc_warmup_compile_runs_before_servo_and_refreshes_cameras(
    monkeypatch, devices, tmp_path
):
    """开启 torch.compile 时，先在启动 ServoP 前同步完成无前缀与带前缀编译预热并刷新相机。"""
    import torch
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        DeviceProcessorStep,
        PolicyProcessorPipeline,
        RenameObservationsProcessorStep,
    )
    from lerobot.rollout import context
    from lerobot.scripts import lerobot_rollout

    from welding_path_vla.policies.action_processors import (
        AbsoluteEEActionsProcessorStep,
        RelativeEEActionsProcessorStep,
    )
    from welding_path_vla.policies.trajectory_vla.configuration_trajectory_vla import (
        TrajectoryVLAConfig,
    )

    cps, cameras = devices
    TrajectoryVLAConfig(device="cpu", chunk_size=10, n_action_steps=8).save_pretrained(tmp_path)
    PolicyProcessorPipeline(
        steps=[
            RenameObservationsProcessorStep(),
            AddBatchDimensionProcessorStep(),
            DeviceProcessorStep(device="cpu"),
            RelativeEEActionsProcessorStep(),
        ]
    ).save_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    PolicyProcessorPipeline(steps=[AbsoluteEEActionsProcessorStep()]).save_pretrained(
        tmp_path, config_filename="policy_postprocessor.json"
    )

    events = []
    orig_start_servo = cps.HRIF_StartServo

    def track_start_servo(box, robot, period, lookahead):
        events.append("servo_start")
        return orig_start_servo(box, robot, period, lookahead)

    monkeypatch.setattr(cps, "HRIF_StartServo", track_start_servo)

    orig_async_read = cameras["global"].async_read

    def track_async_read(timeout_ms=200):
        events.append("camera_refresh")
        return orig_async_read(timeout_ms=timeout_ms)

    monkeypatch.setattr(cameras["global"], "async_read", track_async_read)

    def load(checkpoint, config):
        def predict(observation, inference_delay=None, prev_chunk_left_over=None):
            tag = "predict_no_prefix" if prev_chunk_left_over is None else "predict_with_prefix"
            events.append(tag)
            actions = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(1, 10, 1)
            actions[0, :, 0] = torch.arange(1, 11, dtype=torch.float32) * 0.001
            return actions

        policy = SimpleNamespace(
            config=config,
            type="trajectory_vla",
            rtc_processor=None,
            predict_action_chunk=predict,
            reset=lambda: None,
        )
        policy.init_rtc_processor = lambda: setattr(policy, "rtc_processor", object())
        policy.to = lambda device: policy
        policy.eval = lambda: policy
        return policy

    monkeypatch.setattr(
        context, "get_policy_class", lambda name: SimpleNamespace(from_pretrained=load)
    )
    monkeypatch.setattr(
        lerobot_rollout,
        "ProcessSignalHandler",
        lambda **_: SimpleNamespace(shutdown_event=Event()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-rollout",
            "--strategy.type=base",
            "--inference.type=rtc",
            "--inference.rtc.execution_horizon=5",
            "--inference.queue_threshold=10",
            "--use_torch_compile=true",
            "--compile_warmup_inferences=2",
            "--robot.type=elfin_welding",
            "--robot.active=true",
            f"--policy.path={tmp_path}",
            "--device=cpu",
            "--fps=30",
            "--duration=0.25",
            "--play_sounds=false",
            "--return_to_initial_position=false",
            "--task=Weld along the seam.",
        ],
    )

    lerobot_rollout.main()

    servo_idx = events.index("servo_start")
    refresh_idx = events.index("camera_refresh")
    no_prefix_idx = events.index("predict_no_prefix")
    with_prefix_idx = events.index("predict_with_prefix")
    # 两条编译路径必须在相机刷新和启动 ServoP 之前完成。
    assert no_prefix_idx < with_prefix_idx < refresh_idx < servo_idx
    assert cps.calls[:2] == ["start", "push"] and cps.calls[-2:] == ["stop", "disconnect"]


@pytest.mark.parametrize("execute", [False, True])
def test_checkpoint_cli_rtc_mode(monkeypatch, capsys, devices, reverse_pipe_top_config, execute):
    """test_elfin_control.py 支持 --rtc=true，复用焊接 RTC 引擎并保留只读演练能力。"""
    import torch
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        DeviceProcessorStep,
        PolicyProcessorPipeline,
        RenameObservationsProcessorStep,
    )
    from lerobot.processor.converters import (
        policy_action_to_transition,
        transition_to_policy_action,
    )

    from welding_path_vla.policies.action_processors import (
        AbsoluteEEActionsProcessorStep,
        RelativeEEActionsProcessorStep,
        connect_relative_processors,
    )
    from welding_path_vla.policies.runtime import LeRobotRuntime
    from welding_path_vla.policies.spec import SMOLVLA
    from welding_path_vla.policies.welding_prompt import (
        WeldingPromptBuilder,
        configure_welding_prompt_builder,
    )

    monkeypatch.syspath_prepend("scripts")
    command = import_module("test_elfin_control")
    runtime_module = import_module("welding_path_vla.policies.runtime")
    cps, _ = devices

    preprocessor = PolicyProcessorPipeline(
        steps=[
            RenameObservationsProcessorStep(),
            AddBatchDimensionProcessorStep(),
            WeldingPromptBuilder(fields=("direction",)),
            DeviceProcessorStep(device="cpu"),
            RelativeEEActionsProcessorStep(),
        ]
    )
    postprocessor = PolicyProcessorPipeline(
        steps=[AbsoluteEEActionsProcessorStep()],
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    connect_relative_processors(preprocessor, postprocessor, require_saved=True)
    configure_welding_prompt_builder(preprocessor)

    calls = []

    def predict(observation, inference_delay=None, prev_chunk_left_over=None):
        calls.append(
            {
                "task": observation["task"],
                "prefix": None if prev_chunk_left_over is None else prev_chunk_left_over.clone(),
            }
        )
        actions = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(1, 10, 1)
        actions[0, :, 0] = torch.arange(1, 11, dtype=torch.float32) * 0.001
        return actions

    policy = SimpleNamespace(
        config=SimpleNamespace(type="smolvla", chunk_size=10, n_action_steps=8, rtc_config=None),
        rtc_processor=None,
        predict_action_chunk=predict,
        reset=lambda: None,
    )
    policy.init_rtc_processor = lambda: setattr(policy, "rtc_processor", object())
    fake_runtime = LeRobotRuntime(policy, preprocessor, postprocessor, "cpu", SMOLVLA)

    monkeypatch.setattr(
        runtime_module.LeRobotRuntime,
        "from_pretrained",
        lambda *args, **kwargs: fake_runtime,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test_elfin_control.py",
            "--record_config=configs/real_record.yaml",
            f"--app_config={reverse_pipe_top_config}",
            "--checkpoint=fake",
            "--rtc=true",
            "--execution_horizon=5",
            "--queue_threshold=10",
            "--duration_s=0.3",
            f"--execute={str(execute).lower()}",
        ],
    )

    command.main()
    report = json.loads(capsys.readouterr().out)
    assert report["rtc"] is True
    assert report["execution_horizon"] == 5
    assert report["chunks"] >= 2
    assert calls[0]["prefix"] is None
    assert "Move in the reverse direction." in calls[0]["task"][0]
    assert any(item["prefix"] is not None and item["prefix"].shape[-1] == 9 for item in calls[1:])
    if execute:
        assert cps.calls[:2] == ["start", "push"] and cps.calls[-2:] == ["stop", "disconnect"]
    else:
        assert cps.calls == ["disconnect"]


def test_checkpoint_cli_rtc_requires_checkpoint(monkeypatch, devices):
    """八字模式未配置 checkpoint 时，开启 --rtc=true 应立即报错。"""
    monkeypatch.syspath_prepend("scripts")
    command = import_module("test_elfin_control")
    monkeypatch.setattr(
        sys,
        "argv",
        ["test_elfin_control.py", "--rtc=true", "--duration_s=0.2"],
    )
    with pytest.raises(ValueError, match="RTC 模式需要提供"):
        command.main()


def test_native_rollout_vla_adapter_peft_merges_and_runs_rtc_bf16(monkeypatch, devices, tmp_path):
    """lerobot-rollout 应能直接加载 PEFT VLA-Adapter、CPU 合并权重并以 bfloat16 跑 RTC。"""
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        DeviceProcessorStep,
        PolicyProcessorPipeline,
        RenameObservationsProcessorStep,
    )
    from lerobot.scripts import lerobot_rollout
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from peft import PeftModel

    from welding_path_vla.policies.action_processors import (
        AbsoluteEEActionsProcessorStep,
        RelativeEEActionsProcessorStep,
    )
    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter
    from welding_path_vla.policies.vla_adapter.configuration_vla_adapter import VLAAdapterConfig
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy
    from welding_path_vla.policies.vla_adapter.processor_vla_adapter import (
        VLAAdapterActionPromptProcessorStep,
    )
    from welding_path_vla.policies.welding_prompt import WeldingPromptBuilder

    class TinyBackbone(torch.nn.Module):
        def __init__(self, config: VLAAdapterConfig) -> None:
            super().__init__()
            self.hidden_size = 32
            self.config = config
            self.projector = torch.nn.Linear(32, 32)
            self.vision_encoder = torch.nn.Sequential(torch.nn.Linear(32, 32))
            self.qwen = torch.nn.Module()
            self.qwen.model = torch.nn.Module()
            self.qwen.model.layers = torch.nn.ModuleList()
            for _ in range(config.num_bridge_layers):
                layer = torch.nn.Module()
                layer.self_attn = torch.nn.Module()
                layer.self_attn.q_proj = torch.nn.Linear(32, 32)
                self.qwen.model.layers.append(layer)

        def forward(self, images, image_masks, language_tokens, language_mask, action_queries):
            batch = language_tokens.shape[0]
            dtype = next(self.projector.parameters()).dtype
            visual = self.projector(
                self.vision_encoder(
                    images[0].to(dtype).flatten(1).mean(1, keepdim=True).expand(-1, 32)
                )
            )
            raw = visual[:, None].expand(-1, 4, -1)
            query = action_queries[None].expand(batch, -1, -1).to(dtype)
            mask = torch.ones(batch, 4, dtype=torch.bool, device=language_tokens.device)
            return (
                tuple(raw for _ in range(self.config.num_bridge_layers)),
                tuple(query for _ in range(self.config.num_bridge_layers)),
                mask,
            )

    cps, _ = devices
    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = VLAAdapterConfig(
        input_features={
            "observation.images.global": PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
            "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
            "observation.state": PolicyFeature(FeatureType.STATE, (13,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (9,))},
        action_head="flow_matching",
        chunk_size=10,
        n_action_steps=8,
        num_action_queries=4,
        num_bridge_layers=2,
        bridge_num_heads=4,
        num_steps=2,
        resize_imgs_with_padding=(32, 32),
        device="cpu",
        load_prismatic_weights=True,
        load_base_weights=False,
    )
    policy = VLAAdapterPolicy(config)
    wrapped = policy.wrap_with_peft(
        peft_cli_overrides={"method_type": "LORA", "r": 2, "lora_alpha": 4}
    )
    config.use_peft = True
    config.save_pretrained(tmp_path)
    wrapped.save_pretrained(tmp_path)

    PolicyProcessorPipeline(
        steps=[
            RenameObservationsProcessorStep(),
            AddBatchDimensionProcessorStep(),
            WeldingPromptBuilder(fields=("direction",)),
            VLAAdapterActionPromptProcessorStep(),
            DeviceProcessorStep(device="cpu"),
            RelativeEEActionsProcessorStep(),
        ]
    ).save_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    PolicyProcessorPipeline(steps=[AbsoluteEEActionsProcessorStep()]).save_pretrained(
        tmp_path, config_filename="policy_postprocessor.json"
    )

    loaded_policies = []
    orig_predict = VLAAdapterPolicy.predict_action_chunk

    def predict_with_tokens(self, batch, **kwargs):
        loaded_policies.append(self)
        batch[OBS_LANGUAGE_TOKENS] = torch.ones(1, 6, dtype=torch.long)
        batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.ones(1, 6, dtype=torch.bool)
        # 缩小模拟输出幅值，避免随机权重目标越出机械臂安全边界。
        return orig_predict(self, batch, **kwargs) * 0.001

    scene_yaml = tmp_path / "deploy_bf16.yaml"
    scene_yaml.write_text(
        f"includes: [{Path('configs/deploy/vla_adapter_pipe_top.yaml').resolve()}]\n"
        "deployment: {inference_dtype: bfloat16}\n"
        "task: {direction: reverse}\n"
    )

    monkeypatch.setattr(VLAAdapterPolicy, "predict_action_chunk", predict_with_tokens)
    monkeypatch.setattr(
        VLAAdapterPolicy,
        "from_pretrained",
        classmethod(lambda cls, pretrained_name_or_path=None, config=None, **kwargs: cls(config)),
    )
    monkeypatch.setattr(
        lerobot_rollout,
        "ProcessSignalHandler",
        lambda **_: SimpleNamespace(shutdown_event=Event()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-rollout",
            "--strategy.type=base",
            "--inference.type=rtc",
            "--inference.rtc.execution_horizon=5",
            "--inference.queue_threshold=10",
            "--robot.type=elfin_welding",
            "--robot.active=true",
            f"--robot.scene_config={scene_yaml}",
            f"--policy.path={tmp_path}",
            "--device=cpu",
            "--fps=30",
            "--duration=0.35",
            "--play_sounds=false",
            "--return_to_initial_position=false",
            "--task=Weld along the seam.",
        ],
    )

    lerobot_rollout.main()

    assert loaded_policies
    active_policy = loaded_policies[0]
    assert not isinstance(active_policy, PeftModel)
    assert active_policy.rtc_processor is not None
    assert next(active_policy.parameters()).dtype == torch.bfloat16
    assert cps.calls[:2] == ["start", "push"] and cps.calls[-2:] == ["stop", "disconnect"]


def test_elfin_policy_loading_bf16_loads_full_checkpoint_on_cpu_first(monkeypatch):
    """非 PEFT 全量权重开启 bfloat16 推理时应先在 CPU 加载降精度，再恢复目标设备。"""
    import lerobot.rollout.context as rollout_context
    import lerobot_robot_welding.rollout as rollout_mod
    import torch

    observed_devices: list[str] = []

    class DummyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float32))

        @classmethod
        def from_pretrained(cls, *args, config=None, **kwargs):
            del args, kwargs
            observed_devices.append(config.device)
            return cls()

    monkeypatch.setattr(rollout_context, "get_policy_class", lambda name: DummyPolicy)
    cfg = SimpleNamespace(use_peft=False, device="cuda")

    with rollout_mod.elfin_policy_loading("bfloat16"):
        loader = rollout_context.get_policy_class("vla_adapter")
        policy = loader.from_pretrained("dummy", config=cfg)

    assert observed_devices == ["cpu"]
    assert cfg.device == "cuda"
    assert policy.weight.dtype == torch.bfloat16


def test_resolve_rtc_plan_unifies_yaml_and_cli_overrides():
    """统一 RTC 解析器应遵循 CLI > YAML deployment.rtc > 默认值，并兼容 --rtc=true。"""
    from welding_path_vla.core.config import RTCDeploymentConfig
    from welding_path_vla.policies.rtc import TrainedRTCConfig, resolve_rtc_plan

    yaml_trained = RTCDeploymentConfig(mode="trained", execution_horizon=10, queue_threshold=12)
    plan_from_yaml = resolve_rtc_plan(yaml_trained)
    assert plan_from_yaml.mode == "trained"
    assert isinstance(plan_from_yaml.rtc_config, TrainedRTCConfig)
    assert plan_from_yaml.rtc_config.execution_horizon == 10
    assert plan_from_yaml.queue_threshold == 12

    plan_cli_override = resolve_rtc_plan(
        yaml_trained,
        mode="guided",
        execution_horizon=15,
        queue_threshold=24,
        prefix_attention_schedule="EXP",
    )
    assert plan_cli_override.mode == "guided"
    assert not isinstance(plan_cli_override.rtc_config, TrainedRTCConfig)
    assert plan_cli_override.rtc_config is not None
    assert plan_cli_override.rtc_config.execution_horizon == 15
    assert plan_cli_override.queue_threshold == 24

    plan_off = resolve_rtc_plan(yaml_trained, mode="off")
    assert not plan_off.enabled and plan_off.rtc_config is None

    plan_legacy_bool = resolve_rtc_plan(None, rtc=True)
    assert plan_legacy_bool.mode == "guided" and plan_legacy_bool.enabled


def test_legacy_rtc_flag_emits_clear_deprecation_warning(caplog):
    """使用旧版 --rtc=true 时应输出清晰警告并指明推荐命令。"""
    import logging

    from welding_path_vla.core.config import RTCDeploymentConfig
    from welding_path_vla.policies.rtc import resolve_rtc_plan, warn_legacy_rtc_flag

    with caplog.at_level(logging.WARNING, logger="welding_path_vla.policies.rtc"):
        plan_default = resolve_rtc_plan(None, rtc=True)
        msg1 = warn_legacy_rtc_flag(plan_default, rtc=True, mode=None, has_yaml_rtc=False)
        assert msg1 is not None and "deprecated" in msg1 and "--rtc_mode=guided" in msg1
        assert "--rtc_mode=trained" in msg1

        yaml_trained = RTCDeploymentConfig(mode="trained", execution_horizon=10, queue_threshold=12)
        plan_yaml = resolve_rtc_plan(yaml_trained, rtc=True)
        msg2 = warn_legacy_rtc_flag(plan_yaml, rtc=True, mode=None, has_yaml_rtc=True)
        assert msg2 is not None and "deployment.rtc.mode=trained" in msg2

        plan_explicit = resolve_rtc_plan(None, mode="trained", rtc=True)
        msg3 = warn_legacy_rtc_flag(plan_explicit, rtc=True, mode="trained", has_yaml_rtc=False)
        assert msg3 is not None and "--rtc_mode=trained" in msg3

        assert warn_legacy_rtc_flag(plan_explicit, rtc=False, mode="trained") is None
    assert len(caplog.records) == 3


@pytest.mark.parametrize("via_yaml", [True, False])
def test_checkpoint_cli_supports_trained_rtc_without_guided_processor(
    monkeypatch, capsys, devices, tmp_path, via_yaml
):
    """test_elfin_control 应支持通过 YAML 或 --rtc_mode=trained 跑通 TT-RTC 硬前缀策略。"""
    import torch

    from welding_path_vla.policies.rtc import TrainedRTCConfig

    monkeypatch.syspath_prepend("scripts")
    command = import_module("test_elfin_control")
    factory_module = import_module("welding_path_vla.policies.factory")
    cps, _ = devices

    configured = []
    predict_calls = []

    class FakeTrainedRTCRuntime:
        """模拟无 guided rtc_processor、仅支持 TT-RTC 硬前缀的策略（如 SLA/xVLA/TrajVLA）。"""

        def runtime_info(self):
            return {
                "policy_type": "sla",
                "device": "cpu",
                "inference_dtype": None,
                "chunk_size": 30,
                "n_action_steps": 8,
                "rtc_supported": False,
                "rtc_training_max_delay": 6,
                "image_max_side": 224,
                "camera_names": ["global", "wrist"],
                "state_dim": 13,
                "state_history_offsets_s": None,
            }

        def reset(self):
            pass

        def configure_rtc(self, rtc_config):
            assert isinstance(rtc_config, TrainedRTCConfig)
            configured.append(rtc_config)

        def predict_rtc_chunk(
            self,
            observation,
            prev_abs=None,
            prev_orig=None,
            inference_delay=0,
            execution_horizon=12,
            pad_to_horizon=False,
        ):
            del observation, prev_orig, pad_to_horizon
            predict_calls.append(
                {
                    "delay": inference_delay,
                    "horizon": execution_horizon,
                    "has_prev": prev_abs is not None,
                }
            )
            original = torch.zeros((30, 9), dtype=torch.float32)
            absolute = torch.tensor([0.3, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(30, 1)
            return original, absolute.to(torch.float64)

    monkeypatch.setattr(
        factory_module,
        "get_policy_pipeline",
        lambda family: SimpleNamespace(load_runtime=lambda *a, **kw: FakeTrainedRTCRuntime()),
    )

    rtc_yaml = (
        "deployment:\n"
        "  rtc:\n"
        "    mode: trained\n"
        "    execution_horizon: 10\n"
        "    queue_threshold: 12\n"
        if via_yaml
        else ""
    )
    app_yaml = tmp_path / "trained_rtc.yaml"
    app_yaml.write_text(
        f"includes: [{Path('configs/base.yaml').resolve()}]\n"
        f"policy: {{family: sla, checkpoint: fake_sla_ckpt, action_steps: 8}}\n"
        f"{rtc_yaml}"
        "task: {direction: reverse}\n",
        encoding="utf-8",
    )

    argv = [
        "test_elfin_control.py",
        "--record_config=configs/real_record_vm_smoke.yaml",
        f"--app_config={app_yaml}",
        "--duration_s=0.12",
        "--execute=false",
    ]
    if not via_yaml:
        argv.extend(["--rtc_mode=trained", "--execution_horizon=10", "--queue_threshold=12"])
    monkeypatch.setattr(sys, "argv", argv)

    command.main()
    report = json.loads(capsys.readouterr().out)
    assert report["rtc"] is True
    assert report["rtc_mode"] == "trained"
    assert report["execution_horizon"] == 10
    assert report["queue_threshold"] == 12
    assert len(configured) == 1
    assert len(predict_calls) >= 1
    assert cps.calls == ["disconnect"]


def test_trained_rtc_clamps_spike_delay_and_uses_sliding_p95(monkeypatch, caplog):
    """单次冷启动或毛刺不应永久锁死延迟估计，超限时应封顶到 max_delay 并安全融合。"""
    import logging

    import torch
    from lerobot.policies.rtc import ActionQueue, LatencyTracker
    from lerobot_robot_welding.rollout import WeldingRTCInferenceEngine

    from welding_path_vla.policies.rtc import TrainedRTCConfig

    rtc = TrainedRTCConfig(execution_horizon=10)
    queue = ActionQueue(rtc)
    chunk = torch.arange(30.0)[:, None].repeat(1, 9)
    queue.merge(chunk, chunk, 0)

    seen_delays: list[int] = []

    def predict(observation, *, inference_delay, **kwargs):
        del observation, kwargs
        seen_delays.append(inference_delay)
        return chunk.clone(), chunk.clone()

    runtime = SimpleNamespace(
        predict_rtc_chunk=predict,
        runtime_info=lambda: {"rtc_training_max_delay": 10},
        reset=lambda: None,
    )
    engine = WeldingRTCInferenceEngine(runtime, "", None, {}, [], rtc, fps=30.0)
    monkeypatch.setattr(engine, "build_observation", lambda raw_obs: None)

    # 1. 仅存在 0.86s (26 步) 尖刺时，TT-RTC 应封顶到 max_delay=10 而不是抛出越界异常。
    tracker = LatencyTracker(maxlen=30)
    tracker.add(0.86)
    with caplog.at_level(logging.WARNING, logger="lerobot_robot_welding.rollout"):
        engine.infer_once({}, queue, tracker, 1.0 / 30.0)
    assert seen_delays[-1] == 10
    assert any("clamping delay" in rec.message for rec in caplog.records)

    # 2. 注入 25 次稳态 0.16s (5 步) 样本后，滑动 P95 应回落到稳态而非被 0.86s 锁死。
    for _ in range(25):
        tracker.add(0.16)
    engine.infer_once({}, queue, tracker, 1.0 / 30.0)
    assert seen_delays[-1] == 5

    # 3. 无编译模式下 warmup_compile 也应执行 2 次预热并重置计数。
    seen_delays.clear()
    engine.warmup_compile({})
    assert seen_delays == [0, 1]
    assert engine.inference_count == 0


def test_rtc_telemetry_splits_servo_lag_queue_gap_and_detects_pullback(monkeypatch, caplog):
    """RTC 遥测应准确拆分伺服滞后、插值滞后、队列超前与反向回拉 J_parallel。"""
    import logging

    import torch
    from lerobot.policies.rtc import ActionQueue, LatencyTracker
    from lerobot_robot_welding.rollout import WeldingRTCInferenceEngine, compute_seam_telemetry

    from welding_path_vla.policies.base import Observation
    from welding_path_vla.policies.rtc import TrainedRTCConfig

    # 1. 构造前 3 步平移前进 (+2 mm/step) 且绕 Z 轴正转 (+2 deg/step)，第 3 步同时反向回拉。
    pullback_chunk = torch.zeros((10, 9), dtype=torch.float64)
    pullback_chunk[:3, 0] = torch.tensor([0.000, 0.002, 0.004])
    pullback_chunk[3, 0] = 0.000  # J_parallel = -4 mm, prev_step = +2 mm -> J_v = 6 mm
    for idx, deg in enumerate((0.0, 2.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)):
        rot = Rotation.from_euler("z", deg, degrees=True).as_matrix()
        pullback_chunk[idx, 3:9] = torch.from_numpy(rotation_to_6d_rows(rot))
    jump, signed, vel_jump, r_jump, r_signed, r_vel = compute_seam_telemetry(
        pullback_chunk, delay=3
    )
    assert jump == pytest.approx(4.0, abs=1e-4)
    assert signed == pytest.approx(-4.0, abs=1e-4)
    assert vel_jump == pytest.approx(6.0, abs=1e-4)
    assert r_jump == pytest.approx(3.0, abs=1e-3)
    assert r_signed == pytest.approx(-3.0, abs=1e-3)
    assert r_vel == pytest.approx(1.0, abs=1e-3)

    # 2. 模拟伺服跟踪滞后（含 2.5 deg 姿态滞后）与 RolloutServo 排队深度。
    rtc = TrainedRTCConfig(execution_horizon=10)
    queue = ActionQueue(rtc)
    old_chunk = torch.zeros((10, 9), dtype=torch.float64)
    old_chunk[:, 0] = torch.arange(10, dtype=torch.float64) * 0.002 + 0.010  # 起点在 +10 mm
    for idx in range(10):
        rot = Rotation.from_euler("z", 2.5 + idx * 1.0, degrees=True).as_matrix()
        old_chunk[idx, 3:9] = torch.from_numpy(rotation_to_6d_rows(rot))
    queue.merge(old_chunk, old_chunk, 0)

    fake_servo = SimpleNamespace(
        pending_count=lambda: 3,
        last_submitted_target=np.array([0.008, 0.0, 0.0, 1, 0, 0, 0, 1, 0], dtype=np.float64),
        last_commanded_pose=np.array([0.003, 0.0, 0.0, 1, 0, 0, 0, 1, 0], dtype=np.float64),
    )
    fake_robot = SimpleNamespace(rollout_servo=fake_servo)
    runtime = SimpleNamespace(
        predict_rtc_chunk=lambda *a, **kw: (pullback_chunk.float(), pullback_chunk.clone()),
        runtime_info=lambda: {"rtc_training_max_delay": 10},
        reset=lambda: None,
    )
    engine = WeldingRTCInferenceEngine(runtime, "", fake_robot, {}, [], rtc, fps=30.0)
    state = np.zeros(13, dtype=np.float64)
    state[9] = 1.0  # 单位四元数，实测姿态 0 deg
    obs = Observation(timestamp=0.0, images={}, state=state, instruction="weld")
    monkeypatch.setattr(engine, "build_observation", lambda raw_obs: obs)

    tracker = LatencyTracker(maxlen=30)
    tracker.add(0.10)  # 3 步延迟
    with caplog.at_level(logging.WARNING, logger="lerobot_robot_welding.rollout"):
        engine.infer_once({}, queue, tracker, 1.0 / 30.0)

    summary = engine.telemetry_summary()
    assert summary["chunks"] == 1
    assert summary["discarded_chunks"] == 1
    assert summary["seam_rejected_chunks"] == 1
    assert summary["pullback_chunks"] == 1
    assert summary["rot_pullback_chunks"] == 1
    # 反发散熔断应拦截异常回拉块，原队列安全轨迹保持不变。
    assert engine.inference_count == 0
    assert torch.equal(queue.get_processed_left_over(), old_chunk)
    assert summary["servo_backlog"]["max"] == 3.0
    assert summary["servo_lag_mm"]["p50"] == pytest.approx(8.0, abs=1e-3)
    assert summary["interp_lag_mm"]["p50"] == pytest.approx(3.0, abs=1e-3)
    assert summary["queue_gap_mm"]["p50"] == pytest.approx(2.0, abs=1e-3)
    assert summary["prefix_lag_mm"]["p50"] == pytest.approx(10.0, abs=1e-3)
    assert summary["rot_lag_deg"]["p50"] == pytest.approx(2.5, abs=1e-2)
    assert summary["rot_signed_deg"]["min"] < -0.3
    assert summary["seam_signed_mm"]["min"] < -0.5
    assert any("r_par=" in rec.message for rec in caplog.records)
    assert any("Rejected TT-RTC chunk" in rec.message for rec in caplog.records)

    # 3. 平滑延续的健康新块应通过熔断校验并正常合并进队列。
    smooth_chunk = old_chunk.clone()
    smooth_chunk[4:, 0] += 0.001
    runtime.predict_rtc_chunk = lambda *a, **kw: (smooth_chunk.float(), smooth_chunk.clone())
    engine.infer_once({}, queue, tracker, 1.0 / 30.0)
    assert engine.inference_count == 1
    assert engine.telemetry_summary()["seam_rejected_chunks"] == 1
    torch.testing.assert_close(queue.get_processed_left_over(), smooth_chunk)


def test_trained_rtc_checks_recovery_after_rejecting_last_three_queued_actions():
    """复现 #15 的耗尽路径，并验证 TT-RTC 只接受连续的恢复首段。"""
    import torch
    from lerobot.policies.rtc import ActionQueue, LatencyTracker
    from lerobot.utils.feature_utils import hw_to_dataset_features
    from lerobot_robot_welding.rollout import WeldingRTCInferenceEngine

    from welding_path_vla.core.config import TaskConfig
    from welding_path_vla.dataset.export_lerobot import OBSERVATION_STATE_NAMES
    from welding_path_vla.policies.rtc import TrainedRTCConfig

    def pose(x_mm, yaw_deg=3.0):
        rotation = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix()
        return torch.from_numpy(np.r_[x_mm / 1000, 0, 0, rotation_to_6d_rows(rotation)])

    def raw_observation(x_mm, yaw_deg=3.0):
        quaternion = Rotation.from_euler("z", yaw_deg, degrees=True).as_quat(scalar_first=True)
        state = np.r_[np.zeros(6), x_mm / 1000, 0, 0, quaternion]
        return dict(zip(state_keys, state, strict=True))

    rtc = TrainedRTCConfig(execution_horizon=10)
    queue = ActionQueue(rtc)
    tracker = LatencyTracker()
    tracker.add(0.1756)
    state_keys = [f"{name}.pos" for name in OBSERVATION_STATE_NAMES]
    servo = SimpleNamespace(pending_count=lambda: 0, last_submitted_target=None)
    robot = SimpleNamespace(rollout_servo=servo, cameras={}, task=TaskConfig())
    runtime = SimpleNamespace(runtime_info=lambda: {"rtc_training_max_delay": 10})
    engine = WeldingRTCInferenceEngine(
        runtime,
        "",
        robot,
        hw_to_dataset_features(dict.fromkeys(state_keys, float), "observation"),
        list(ABSOLUTE_ACTION_NAMES),
        rtc,
        fps=30,
    )
    engine.action_queue = queue
    old_chunk = torch.stack([pose(x) for x in (28, 29, 30)])
    queue.merge(old_chunk, old_chunk, 0)

    def predict_while_draining(observation, *, inference_delay, **kwargs):
        assert inference_delay == 3
        for _ in range(3):
            servo.last_submitted_target = engine.get_action(None).numpy()
        candidate = torch.cat((old_chunk, pose(20.36)[None]))
        return candidate.float(), candidate

    runtime.predict_rtc_chunk = predict_while_draining
    engine.infer_once(raw_observation(20), queue, tracker, 1 / 30)
    assert queue.empty()
    entry = engine.telemetry[-1]
    assert (entry.delay, entry.real_delay) == (3, 3)
    assert entry.discard_reason.startswith("seam_guard:pos_pullback=-9.64mm")

    def attempt_recovery(first, second, latest):
        candidate = torch.stack((first, second))

        def predict(observation, *, inference_delay, prev_abs, **kwargs):
            assert inference_delay == 0 and prev_abs is None
            engine.notify_observation(latest)
            return candidate.float(), candidate

        runtime.predict_rtc_chunk = predict
        # 用推理期间到达的实测状态验收，推理入参中的旧状态始终靠近持位目标。
        engine.infer_once(raw_observation(30), queue, tracker, 1 / 30)

    for first, second, latest, reason in (
        (pose(3), pose(4), raw_observation(3), "servo_target"),
        (pose(30), pose(31), raw_observation(29, 6), "measured_tcp"),
        (pose(27), pose(28), raw_observation(27), "pos_pullback"),
        (pose(30), pose(40), raw_observation(30), "first_step"),
    ):
        attempt_recovery(first, second, latest)
        assert queue.empty()
        assert engine.get_action(None) is None
        rejection = engine.telemetry[-1].discard_reason
        assert rejection.startswith("recovery_guard:") and reason in rejection

    attempt_recovery(pose(31, 3.2), pose(32, 3.4), raw_observation(29.5))
    assert engine.inference_count == 1
    torch.testing.assert_close(engine.get_action(None), pose(31, 3.2))
    assert engine.telemetry_summary()["recovery_rejected_chunks"] == 4

    def predict_as_queue_empties(observation, *, inference_delay, prev_abs, **kwargs):
        assert inference_delay == 1
        servo.last_submitted_target = engine.get_action(None).numpy()
        engine.notify_observation(raw_observation(20, 3.4))
        candidate = torch.cat((prev_abs, pose(33, 3.4)[None]))
        return candidate.float(), candidate

    # 旧块恰好在推理期间取完时，即使前缀衔接连续，也要和最新实测 TCP 比较。
    runtime.predict_rtc_chunk = predict_as_queue_empties
    engine.infer_once(raw_observation(32, 3.4), queue, tracker, 1 / 30)
    assert queue.empty()
    assert engine.telemetry[-1].discard_reason.startswith("recovery_guard:measured_tcp:")


def test_rtc_engine_accepts_numpy_chunks_from_sla_runtime():
    """本地 SLA(JAX) 返回 NumPy 动作块时，RTC 预热与队列合并应自动转为 Tensor。"""
    import numpy as np
    from lerobot.policies.rtc import ActionQueue, LatencyTracker
    from lerobot_robot_welding.rollout import WeldingRTCInferenceEngine

    from welding_path_vla.core.config import AppConfig
    from welding_path_vla.policies.rtc import make_rtc_config

    # 同时校验 real_deploy_sla_pipe_top.yaml 已正确指向 pipe_top 任务与 bfloat16 推理。
    app = AppConfig.load("configs/real_deploy_sla_pipe_top.yaml")
    assert app.policy.family == "sla"
    assert app.deployment.inference_dtype == "bfloat16"
    assert app.task.task_id == "pipe_top"
    assert app.task.direction == "reverse"

    rtc = make_rtc_config(
        "guided", execution_horizon=15, max_guidance_weight=10.0, prefix_attention_schedule="EXP"
    )
    seen_prev: list[bool] = []

    class NumpySLARuntime:
        def runtime_info(self):
            return {"policy_type": "sla", "chunk_size": 30, "rtc_training_max_delay": 0}

        def reset(self):
            pass

        def predict_rtc_chunk(self, observation, *, prev_abs=None, prev_orig=None, **kwargs):
            del observation, prev_orig, kwargs
            seen_prev.append(prev_abs is not None)
            orig = np.zeros((30, 9), dtype=np.float32)
            abs_chunk = np.tile(
                np.array([0.3, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64),
                (30, 1),
            )
            orig.setflags(write=False)
            abs_chunk.setflags(write=False)
            return orig, abs_chunk

    robot = SimpleNamespace(cameras={}, task=app.task, servo=None)
    keys = [f"{name}.pos" for name in ABSOLUTE_ACTION_NAMES]
    hw_features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (13,),
            "names": [f"s{i}" for i in range(13)],
        }
    }
    raw_obs = {f"s{i}": 0.0 for i in range(13)}
    raw_obs["s9"] = 1.0

    engine = WeldingRTCInferenceEngine(
        runtime=NumpySLARuntime(),
        task=app.task.instruction,
        robot=robot,
        hw_features=hw_features,
        keys=keys,
        rtc_config=rtc,
        fps=30.0,
        queue_threshold=22,
    )
    engine.warmup_compile(raw_obs)
    assert seen_prev == [False, True]

    queue = ActionQueue(rtc)
    engine.action_queue = queue
    tracker = LatencyTracker()
    engine.infer_once(raw_obs, queue, tracker, 1.0 / 30.0)
    action = engine.get_action(None)
    assert action is not None and action.shape == (9,)


def test_rollout_servo_eager_start_avoids_initial_backlog(devices, monkeypatch):
    """start_servo(fps) 应预先完成 HRIF_StartServo 就绪，避免首拍初始化耗时造成常驻 backlog=1。"""
    from time import sleep

    from lerobot_robot_welding import ElfinWelding, ElfinWeldingConfig

    cps, _ = devices
    robot = ElfinWelding(ElfinWeldingConfig(active=True, fps=20))
    with robot:
        robot.start_servo(20)
        # 在首次 send_action 之前，ServoP 已完成初始化并进入 100 Hz 保持循环。
        assert robot.rollout_servo is not None
        assert robot.rollout_servo.ready.is_set()
        assert cps.calls and cps.calls[0] == "start"

        def pose_action(dx_mm: float):
            pos = robot.reader.base_rotation @ (np.array([-250.0 + dx_mm, 320.0, 200.0]) / 1000.0)
            pos += robot.reader.base_position
            return dict(zip(ABSOLUTE_ACTION_NAMES, (*pos, 1, 0, 0, 0, 1, 0), strict=True))

        backlogs: list[int] = []
        for idx in range(4):
            robot.send_action(pose_action(float(idx)))
            sleep(0.05)
            backlogs.append(robot.rollout_servo.pending_count())
        assert max(backlogs) == 0

    # 启动阶段控制器报错时，start_servo() 应立即抛出而非阻塞或推迟到 submit()。
    cps_err = ElfinWelding(ElfinWeldingConfig(active=True, fps=20))
    monkeypatch.setattr(cps, "HRIF_StartServo", lambda *a, **kw: 20001)
    with cps_err, pytest.raises(RuntimeError, match="HRIF_StartServo failed"):
        cps_err.start_servo(20)


def test_rtc_engine_event_wakeup_without_polling_delay(monkeypatch):
    """RTC 后台线程应由 wakeup_event 即时唤醒，而不受兜底超时 RTC_IDLE_SLEEP_S 拖慢。"""
    from threading import Event
    from time import perf_counter, sleep

    import lerobot_robot_welding.rollout as rollout_mod
    import torch
    from lerobot_robot_welding.rollout import WeldingRTCInferenceEngine

    from welding_path_vla.core.config import TaskConfig
    from welding_path_vla.policies.rtc import make_rtc_config

    # 将兜底等待超时放大到 5 秒；若仍依赖轮询休眠，下列断言会立即超时失败。
    monkeypatch.setattr(rollout_mod, "RTC_IDLE_SLEEP_S", 5.0)
    first_done = Event()
    second_done = Event()
    call_count = 0

    class FastRTCRuntime:
        def runtime_info(self):
            return {"policy_type": "smolvla", "chunk_size": 10, "rtc_training_max_delay": 0}

        def reset(self):
            pass

        def predict_rtc_chunk(self, observation, *, prev_abs=None, prev_orig=None, **kwargs):
            nonlocal call_count
            del observation, prev_abs, prev_orig, kwargs
            call_count += 1
            chunk = torch.tensor([0.3, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).repeat(10, 1)
            if call_count == 1:
                first_done.set()
            elif call_count >= 2:
                second_done.set()
            return chunk.float(), chunk.double()

    rtc = make_rtc_config(
        "guided", execution_horizon=5, max_guidance_weight=10.0, prefix_attention_schedule="EXP"
    )
    robot = SimpleNamespace(cameras={}, task=TaskConfig(), servo=None)
    keys = [f"{name}.pos" for name in ABSOLUTE_ACTION_NAMES]
    hw_features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (13,),
            "names": [f"s{i}" for i in range(13)],
        }
    }
    raw_obs = {f"s{i}": 0.0 for i in range(13)}
    raw_obs["s9"] = 1.0

    engine = WeldingRTCInferenceEngine(
        runtime=FastRTCRuntime(),
        task="weld",
        robot=robot,
        hw_features=hw_features,
        keys=keys,
        rtc_config=rtc,
        fps=20.0,
        queue_threshold=5,
    )
    engine.start()
    try:
        engine.resume()
        sleep(0.02)  # 确保工作线程已进入 wakeup_event.wait(5.0) 阻塞态。

        t0 = perf_counter()
        engine.notify_observation(raw_obs)
        assert first_done.wait(timeout=0.5)
        assert perf_counter() - t0 < 0.5

        # 等待队列合并完成（长度 10 > 阈值 5），再消费 5 步触发下一次即时唤醒。
        assert engine.action_queue is not None
        deadline = perf_counter() + 0.5
        while engine.action_queue.qsize() < 10 and perf_counter() < deadline:
            sleep(0.002)
        t1 = perf_counter()
        for _ in range(5):
            assert engine.get_action(None) is not None
        assert second_done.wait(timeout=0.5)
        assert perf_counter() - t1 < 0.5
    finally:
        t2 = perf_counter()
        engine.stop()
        assert perf_counter() - t2 < 0.5
