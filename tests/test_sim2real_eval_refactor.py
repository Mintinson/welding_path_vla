"""校验 v3 固定场景库像素级复现、因果预热接管、Sim-RTC 延迟/伺服滞后与真机 TCP 守卫。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from welding_path_vla.core.config import AppConfig, DeploymentConfig, RTCDeploymentConfig
from welding_path_vla.core.domain import Pose
from welding_path_vla.core.geometry import quaternion_to_matrix, rotation_to_6d_rows
from welding_path_vla.dataset.video import video_codec_settings
from welding_path_vla.evaluation.rollout_visualizer import reconstruct_rollout_visualizations
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.sim_rtc import (
    ServoLagFilter,
    SimRTCDriver,
    apply_remote_jpeg_compression,
    pose_within_real_base_fence,
)
from welding_path_vla.policies.simulation_rollout import rollout_episode
from welding_path_vla.policies.state_history import RobotStateHistory
from welding_path_vla.robot.cps_reader import CPSStateReader
from welding_path_vla.simulation import WeldingEnv
from welding_path_vla.simulation.evaluation_scenes import (
    config_for_scene,
    load_scene_bank,
    replay_scene,
)


def test_v3_scene_bank_structure_and_stratification() -> None:
    """evaluation_scenes_v3.json 应含 4 任务×12 条分层场景（8 T0 + 4 T1，正反 50/50）。"""
    bank = load_scene_bank("configs/evaluation_scenes_v3.json")
    scenes = bank["scenes"]
    assert len(scenes) == 48
    by_task: dict[str, list[dict]] = {}
    for scene in scenes:
        by_task.setdefault(scene["task"]["task_id"], []).append(scene)
    assert set(by_task) == {"pipe_top", "path_plate", "trihedral_vertical", "square_tube_corner"}
    for task_id, items in by_task.items():
        assert len(items) == 12, task_id
        tiers = [item["metadata"]["tier"] for item in items]
        dirs = [item["task"]["direction"] for item in items]
        assert tiers.count("T0") == 8 and tiers.count("T1") == 4
        assert dirs.count("forward") == 6 and dirs.count("reverse") == 6
        assert "delay" in items[0]["scene"]["camera"]
        assert "effects" in items[0]["scene"]["camera"]
        assert "table_lighting_scale" in items[0]["scene"]["background"]


def test_v3_scene_replay_is_pixel_deterministic() -> None:
    """固定场景连续两次回放应精确复现台面反光、光学退化与双相机像素。"""
    bank = load_scene_bank("configs/evaluation_scenes_v3.json")
    scene = next(item for item in bank["scenes"] if item["task"]["task_id"] == "pipe_top")
    model_cfg = AppConfig.load("configs/deploy/smolvla_v3_pipe_top.yaml")
    cfg = config_for_scene(model_cfg, scene)
    renders = []
    for _ in range(2):
        env = WeldingEnv(cfg, seed=123, camera_observations=True)
        try:
            replay_scene(env, scene)
            obs = env.observe()
            renders.append(
                (obs["global_image"].copy(), obs["wrist_image"].copy())
            )
        finally:
            env.close()
    np.testing.assert_array_equal(renders[0][0], renders[1][0])
    np.testing.assert_array_equal(renders[0][1], renders[1][1])


@pytest.mark.parametrize("clear,mm,deg", [(False, 4, 2), (True, 4, 0), (True, 0, 2), (True, 0, 0)])
def test_track_handoff_warms_up_memory_and_state_history(tmp_path: Path, clear, mm, deg) -> None:
    """预热记忆始终保留，只有成功施加偏置且启用清空时才丢弃运动历史。"""
    bank = load_scene_bank("configs/evaluation_scenes_v3.json")
    scene = next(item for item in bank["scenes"] if item["task"]["task_id"] == "path_plate")
    cfg = config_for_scene(AppConfig.load("configs/deploy/smolvla_v3_path_plate.yaml"), scene)
    cfg.deployment.protocol = "track_handoff"
    cfg.deployment.handoff_clear_state_history = clear
    cfg.deployment.handoff_position_offset_m = mm / 1000
    cfg.deployment.handoff_rotation_offset_deg = deg
    cfg.deployment.max_steps = 5
    cfg.deployment.record_video = False

    class WarmupProbeRuntime:
        def __init__(self) -> None:
            self.history = RobotStateHistory((-0.25, -0.10, 0.0))
            self.warmup_calls = 0
            self.memory_steps = 0
            self.prediction_count = 0
            self.first_policy_pad: np.ndarray | None = None

        def reset(self) -> None:
            self.history.samples.clear()
            self.warmup_calls = 0
            self.memory_steps = 0

        def clear_state_history(self) -> bool:
            self.history.samples.clear()
            return True

        def observe_warmup(self, observation: Observation, step_index: int = 0) -> None:
            self.history.record(observation.timestamp, observation.state)
            self.warmup_calls += 1
            if step_index % 8 == 0:
                self.memory_steps += 1

        def select_action(self, observation: Observation) -> np.ndarray:
            self.history.record(observation.timestamp, observation.state)
            if self.first_policy_pad is None:
                hist_obs = self.history.observation()
                self.first_policy_pad = hist_obs["observation.state_is_pad"].numpy()
            self.prediction_count += 1
            rot6d = rotation_to_6d_rows(quaternion_to_matrix(observation.state[9:13]))
            return np.r_[observation.state[6:9], rot6d]

    probe = WarmupProbeRuntime()
    report = rollout_episode(cfg, probe, episode=0, output=tmp_path / "ep0", scene=scene)
    assert probe.warmup_calls > 15
    assert probe.memory_steps >= 2
    assert probe.first_policy_pad is not None
    cleared = clear and (mm > 0 or deg > 0)
    assert probe.first_policy_pad.tolist() == [[cleared, cleared, False]]
    assert report.diagnostics["protocol"] == "track_handoff"
    assert report.diagnostics["handoff"]["warmup_steps"] == probe.warmup_calls
    assert report.diagnostics["handoff"]["position_offset_mm"] == pytest.approx(mm, abs=0.2)
    assert report.diagnostics["handoff"]["rotation_offset_deg"] == pytest.approx(deg)
    assert report.diagnostics["handoff"]["state_history_cleared"] is cleared


def test_sim_rtc_delay_and_servo_lag_and_remote_jpeg() -> None:
    """Sim-RTC 固定延迟应消耗旧队列后再合并；ServoLagFilter 应复现 50 ms 斜坡滞后。"""
    calls: list[dict] = []

    class FakeRuntime:
        def __init__(self) -> None:
            self.policy = SimpleNamespace(
                config=SimpleNamespace(chunk_size=10, n_action_steps=8, rtc_training_max_delay=0),
                rtc_processor=object(),
            )
            self.prediction_count = 0

        def record_state(self, obs: Observation) -> None:
            del obs

        def configure_rtc(self, rtc_config) -> None:
            self.rtc_config = rtc_config

        def predict_rtc_chunk(
            self,
            obs: Observation,
            *,
            prev_abs=None,
            prev_orig=None,
            inference_delay: int = 0,
            execution_horizon: int = 10,
        ):
            del prev_orig, execution_horizon
            self.prediction_count += 1
            calls.append({"delay": inference_delay, "has_prev": prev_abs is not None})
            base = obs.state[6:9]
            chunk = np.zeros((10, 9), dtype=np.float64)
            chunk[:, :3] = base[None, :] + np.arange(1, 11)[:, None] * np.array([0.001, 0.0, 0.0])
            chunk[:, 3:9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            tensor = torch.from_numpy(chunk)
            return tensor.to(torch.float32), tensor

    dep = DeploymentConfig(
        sim_delay_mode="fixed",
        sim_delay_steps=2,
        rtc=RTCDeploymentConfig(mode="guided", execution_horizon=5, queue_threshold=6),
        simulate_remote_jpeg=True,
        remote_image_size=128,
    )
    driver = SimRTCDriver(FakeRuntime(), dep, fps=20.0, seed=7)
    img = np.full((64, 96, 3), 140, dtype=np.uint8)
    state = np.array([0, 0, 0, 0, 0, 0, 0.35, 0.0, 0.40, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    obs = Observation(0.0, {"global": img, "wrist": img}, state, "test", "forward")
    comp = apply_remote_jpeg_compression(obs, max_side=64, quality=90)
    assert comp.images["global"].shape == (43, 64, 3)

    actions = [driver.select_action(obs) for _ in range(12)]
    assert len(actions) == 12
    assert len(calls) >= 2
    assert calls[0] == {"delay": 0, "has_prev": False}
    assert calls[1] == {"delay": 2, "has_prev": True}
    summary = driver.telemetry_summary()
    assert summary["chunks"] >= 2 and summary["delay_steps_max"] == 2

    # 50 ms ServoLagFilter 在 40 mm/s 匀速斜坡下稳态滞后趋近 2.0 mm（20 Hz => 2 mm/step）。
    lag = ServoLagFilter(lookahead_s=0.05, step_dt_s=0.05)
    lag.reset(Pose(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])))
    out = Pose(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
    for k in range(1, 25):
        target = Pose(np.array([0.002 * k, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))
        out = lag.apply(target)
    # 离散一阶零阶保持近似斜坡滞后约 1.16 mm（远大于零滞后，稳定在 1~2 mm 实机区间）。
    assert 0.0008 < (0.002 * 24 - out.position[0]) < 0.0025

    # Base 软围栏检测：界内通过、界外拦截。
    eye = np.eye(3)
    assert pose_within_real_base_fence(
        Pose(np.array([0.0, 0.35, 0.20]), np.array([1.0, 0.0, 0.0, 0.0])), eye, np.zeros(3)
    )
    assert not pose_within_real_base_fence(
        Pose(np.array([0.0, 0.60, 0.20]), np.array([1.0, 0.0, 0.0, 0.0])), eye, np.zeros(3)
    )


def test_startup_tcp_guard_rejects_mismatched_controller_tcp() -> None:
    """控制器激活旧焊枪 TCP 时，CPSStateReader 读取首帧即应报错拦截。"""

    class OldTorchCPS:
        def HRIF_Connect(self, box, host, port):
            return 0

        def HRIF_DisConnect(self, box):
            return 0

        def HRIF_ReadActPos(self, box, rbt, result):
            old_tcp = [68.265, -33.558, 219.026, 156.277, 37.049, -62.233]
            result.extend([0.0] * 12 + old_tcp + [0.0] * 6)
            return 0

    scene = AppConfig.load("configs/base.yaml").scene
    reader = CPSStateReader(
        OldTorchCPS(),
        scene,
        expected_tcp_mm_deg=[1.242, 0.833, 113.804, 0.0, 0.0, -158.159],
    )
    reader.connect("127.0.0.1", 10003)
    with pytest.raises(RuntimeError, match="控制器当前激活的 TCP 与配置预期不符"):
        reader.read()
    reader.close()


def test_online_preview_video_and_offline_rollout_reconstruction(tmp_path: Path) -> None:
    """验证极速 side_by_side 在线录制与从无视频 rollout.npz 离线还原视频及轨迹图。"""
    assert video_codec_settings("dataset")["g"] == 2
    assert video_codec_settings("preview")["preset"] == "ultrafast"

    bank = load_scene_bank("configs/evaluation_scenes_v3.json")
    scene = next(item for item in bank["scenes"] if item["task"]["task_id"] == "pipe_top")
    base_cfg = config_for_scene(AppConfig.load("configs/deploy/smolvla_v3_pipe_top.yaml"), scene)

    class HoldRuntime:
        def reset(self) -> None:
            pass

        def select_action(self, observation: Observation) -> np.ndarray:
            rot6d = rotation_to_6d_rows(quaternion_to_matrix(observation.state[9:13]))
            return np.r_[observation.state[6:9], rot6d]

    # 1. 在线 side_by_side + stride=2 录制。
    online_cfg = AppConfig.from_dict(base_cfg.as_dict())
    online_cfg.deployment.max_steps = 6
    online_cfg.deployment.record_video = True
    online_cfg.deployment.video_layout = "side_by_side"
    online_cfg.deployment.video_stride = 2
    online_dir = tmp_path / "online_ep0"
    online_report = rollout_episode(
        online_cfg, HoldRuntime(), episode=0, output=online_dir, scene=scene
    )
    assert len(online_report.videos) == 1
    online_mp4 = Path(online_report.videos[0])
    assert online_mp4.name == "preview.mp4" and online_mp4.is_file()
    cap = cv2.VideoCapture(str(online_mp4))
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1280
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 528
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4  # step 0, 2, 4 + terminal frame
    cap.release()

    # 2. 先跑无视频 rollout，再从 rollout.npz 离线还原 preview.mp4 与轨迹诊断图。
    offline_cfg = AppConfig.from_dict(base_cfg.as_dict())
    offline_cfg.deployment.max_steps = 6
    offline_cfg.deployment.record_video = False
    offline_dir = tmp_path / "offline_root" / "pipe_top" / "episode_000000"
    rollout_episode(offline_cfg, HoldRuntime(), episode=0, output=offline_dir, scene=scene)
    assert not (offline_dir / "preview.mp4").exists()

    vis = reconstruct_rollout_visualizations(
        tmp_path / "offline_root",
        layout="side_by_side",
        stride=2,
        show_progress=False,
    )
    assert vis.videos_rendered == 1
    assert len(vis.overview_plots) == 1 and Path(vis.overview_plots[0]).is_file()
    reconstructed = offline_dir / "preview.mp4"
    assert reconstructed.is_file()
    cap2 = cv2.VideoCapture(str(reconstructed))
    assert int(cap2.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1280
    assert int(cap2.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 528
    assert int(cap2.get(cv2.CAP_PROP_FRAME_COUNT)) >= 4
    cap2.release()
