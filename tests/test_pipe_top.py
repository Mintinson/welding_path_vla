"""校验真机 pipe_top 工位及示范恢复逻辑，无需安装 3 GB 视频数据。"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.simulation import ExpertTrajectory, WeldingEnv
from welding_path_vla.simulation.pipe_top_replay import fit_track, replay_config


def test_capture_tcp_and_tool() -> None:
    """第 0 段首帧的六轴正解、负载和焊丝端点应与示教器一致。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    env = WeldingEnv(config, camera_observations=False)
    try:
        pose = env.tcp_pose()
        np.testing.assert_allclose(pose.position, [0.345659, -0.144362, 0.453727], atol=2e-5)
        np.testing.assert_allclose(
            pose.quaternion_wxyz, [0.85322964, 0.11932065, -0.14041847, -0.48789793], atol=2e-5
        )
        payload = env.mj_model.body("tool_payload")
        assert payload.mass[0] == pytest.approx(0.197)
        np.testing.assert_allclose(payload.pos, [0.155870, -0.050634, 0.481077])
        tip = env.mj_data.geom("torch_tip")
        half = env.mj_model.geom("torch_tip").size[1]
        axis = tip.xmat.reshape(3, 3)[:, 2]
        assert (
            min(np.linalg.norm(tip.xpos + sign * half * axis - pose.position) for sign in [-1, 1])
            < 1e-8
        )
        assert not env.workpiece.weld_visual_names
        assert config.policy.action_source == "executed"
    finally:
        env.close()


@pytest.mark.parametrize(("direction", "sign"), [("forward", -1), ("reverse", 1)])
def test_capture_track(direction: str, sign: int) -> None:
    """实测方向与世界起点不应因方板摆角改变，固定工具姿态全程一致。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    config.task.direction = direction
    env = WeldingEnv(config, camera_observations=False)
    try:
        env.randomize_workpiece(np.random.default_rng(23))
        seam = env.active_seam()
        np.testing.assert_allclose(env.site_position("seam_start"), seam.start.position, atol=1e-9)
        assert seam.sweep_rad == pytest.approx(sign * 2 * np.pi)
        assert seam.effective_radius_m == pytest.approx(0.02825)
        assert seam.start.position[2] == pytest.approx(0.3538)
        assert seam.start.position[1] - seam.center[1] > 0.028
        expert = ExpertTrajectory(config, env.tcp_pose(), seam, build_frames=False)
        track = expert.track_frames()
        assert len(track) == 533
        expected = Rotation.from_euler("z", -47.41, degrees=True).as_quat(scalar_first=True)
        np.testing.assert_allclose(track[-1].pose.quaternion_wxyz, expected)
        np.testing.assert_allclose(track[0].pose.quaternion_wxyz, expected)
    finally:
        env.close()


def test_fit_tilted_circle() -> None:
    """跟踪段高度变化 5 mm 时，拟合仍应覆盖完整圆并排除进出段。"""
    angle = np.linspace(np.pi / 2, -3 * np.pi / 2, 534)
    states = np.zeros((len(angle) + 240, 13))
    states[:, 9] = 1
    states[:, 8] = 0.4
    states[200:-40, 6:9] = np.column_stack(
        (
            0.35 + 0.02825 * np.cos(angle),
            0.1 + 0.02825 * np.sin(angle),
            0.354 + 0.0025 * np.cos(angle),
        )
    )
    track = fit_track(states, 30)
    assert track.sweep_deg == pytest.approx(-360)
    assert track.speed_mps == pytest.approx(0.01, abs=1e-5)
    assert (track.first, track.last) == (200, 733)
    base = AppConfig.load("configs/pipe_top.yaml")
    late = replay_config(base, track, 99, states[0])
    assert late.camera.wrist_up_link6 != base.camera.wrist_up_link6
    np.testing.assert_allclose(late.scene.workpiece_position_m[:2], [0.35, 0.1])


def test_pipe_top_motion_profile() -> None:
    """模拟采集必须具有首尾停留、可复现的巡航波动和低速退出。"""
    from welding_path_vla.simulation.task_sampling import (
        sample_episode_task_config,
        sample_feasible_trajectory,
    )

    config = sample_episode_task_config(AppConfig.load("configs/pipe_top.yaml"), 0)
    seed = config.collection.seed
    env = WeldingEnv(config, seed, camera_observations=False, ignore_done=True)
    try:
        sample = sample_feasible_trajectory(env, config, np.random.default_rng(seed))
        np.testing.assert_allclose(env.last_joint_command, env.state().joint_position)
        assert (
            env.mj_model.geom("elfin_link1_visual").matid[0] == env.mj_model.material("enamel").id
        )
        assert env.mj_model.geom("torch_flange").matid[0] == env.mj_model.material("machined").id

        positions = [env.tcp_pose().position]
        for frame in sample.expert.frames:
            _, _, _, info = env.step(np.r_[frame.pose.position, frame.pose.quaternion_wxyz])
            assert not info["collision_pairs"]
            positions.append(env.tcp_pose().position)
        speed = np.linalg.norm(np.diff(positions, axis=0), axis=1) * config.timing.policy_hz * 1000
        assert max(speed[:6]) < 2 and max(speed[-3:]) < 2
        assert 39 < max(speed) < 48
        phase = np.array([frame.phase.value for frame in sample.expert.frames])
        cruise = speed[phase == "track"][20:-20]
        assert np.median(cruise) == pytest.approx(10.04, abs=0.15)
        assert 0.3 < cruise.std() < 0.55
        assert 28 < np.percentile(speed[phase == "retreat"], 95) < 33
    finally:
        env.close()


def test_pipe_top_steel_reflection_follows_camera() -> None:
    """灯带随观察点移动，台面孔阵不随相机移动；重放同一视角时纹理可复现。"""
    from welding_path_vla.simulation.models.steel_table import SteelTable

    config = AppConfig.load("configs/pipe_top.yaml")
    env = WeldingEnv(config, camera_observations=False)
    try:
        table = SteelTable(env.mj_model)
        eye = env.mj_data.camera("global").xpos.copy()
        assert table.update(env.mj_data, eye)
        first = table.pixels[:, :, 0].copy()
        assert not table.update(env.mj_data, eye)
        assert table.update(env.mj_data, eye + np.array([0.12, 0, 0]))
        second = table.pixels[:, :, 0]

        # 观察点沿 +X 移动 120 mm，按镜像光路主灯带移动约 82 mm，暗孔仍留在原地。
        def peak(gray: np.ndarray) -> int:
            return int(np.argmax(gray[len(gray) // 4 : len(gray) // 3].mean(axis=0)))

        shift = (peak(second) - peak(first)) * 2 * table.half[0] / first.shape[1]
        assert shift == pytest.approx(0.082, abs=0.012)
        holes = table.surface < 45
        assert holes.mean() > 0.015
        assert max(first[holes].max(), second[holes].max()) < 70
        assert table.update(env.mj_data, eye)
        np.testing.assert_array_equal(table.pixels[:, :, 0], first)
    finally:
        env.close()
