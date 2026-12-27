"""校验 v3 20 Hz pipe_top 工位标定、探针末端与示范恢复逻辑，无需安装视频数据。"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.simulation import ExpertTrajectory, WeldingEnv
from welding_path_vla.simulation.models.steel_table import SteelTable
from welding_path_vla.simulation.pipe_top_replay import fit_track, replay_config
from welding_path_vla.simulation.task_sampling import (
    sample_episode_task_config,
    sample_feasible_trajectory,
)


def test_capture_tcp_and_tool() -> None:
    """v3 标称初态 (90,0,90,0,90,25)° 的正解、负载、探针尖端与 20 Hz 配置应准确无误。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    assert config.timing.policy_hz == 20
    assert config.policy.action_source == "executed"
    env = WeldingEnv(config, camera_observations=False)
    try:
        pose = env.tcp_pose()
        np.testing.assert_allclose(pose.position, [0.419286, 0.001280, 0.601136], atol=2e-5)
        expected_quat = np.array([0.0, -0.917614, 0.397473, 0.0])
        assert abs(float(pose.quaternion_wxyz @ expected_quat)) > 0.999999
        payload = env.mj_model.body("tool_payload")
        assert payload.mass[0] == pytest.approx(0.212)
        np.testing.assert_allclose(payload.pos, [0.050535, -0.041689, 0.408310])
        tip = env.mj_data.geom("torch_tip")
        half = env.mj_model.geom("torch_tip").size[1]
        axis = tip.xmat.reshape(3, 3)[:, 2]
        assert (
            min(np.linalg.norm(tip.xpos + sign * half * axis - pose.position) for sign in [-1, 1])
            < 1e-8
        )
        # 校验全局相机支架不锈钢底座与可选示教器刚体均已装配。
        assert env.mj_model.body("global_camera_base").id >= 0
        assert env.mj_model.body("teach_pendant").id >= 0
    finally:
        env.close()


@pytest.mark.parametrize(("direction", "sign"), [("forward", -1), ("reverse", 1)])
def test_capture_track(direction: str, sign: int) -> None:
    """正反向 20 Hz 上圆跟踪应保持固定探针姿态与 357.3 mm 标称高度。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    config.task.direction = direction
    env = WeldingEnv(config, camera_observations=False)
    try:
        env.randomize_workpiece(np.random.default_rng(23))
        seam = env.active_seam()
        np.testing.assert_allclose(env.site_position("seam_start"), seam.start.position, atol=1e-9)
        assert seam.sweep_rad == pytest.approx(sign * 2 * np.pi)
        assert seam.effective_radius_m == pytest.approx(0.02825)
        assert seam.start.position[2] == pytest.approx(0.3573, abs=0.0015)
        assert seam.start.position[1] - seam.center[1] > 0.027
        expert = ExpertTrajectory(config, env.tcp_pose(), seam, build_frames=False)
        track = expert.track_frames()
        assert len(track) == 356
        expected = Rotation.from_euler("xyz", [180.0, 0.0, -5.47], degrees=True).as_quat(
            scalar_first=True
        )
        assert abs(float(track[0].pose.quaternion_wxyz @ expected)) > 0.999999
        assert abs(float(track[-1].pose.quaternion_wxyz @ expected)) > 0.999999
    finally:
        env.close()


def test_fit_tilted_circle() -> None:
    """20 Hz 跟踪段高度变化 5 mm 时，拟合仍应覆盖完整圆并排除进出段。"""
    angle = np.linspace(np.pi / 2, -3 * np.pi / 2, 356)
    states = np.zeros((len(angle) + 160, 13))
    states[:, 9] = 1
    states[:, 8] = 0.42
    states[120:-40, 6:9] = np.column_stack(
        (
            0.35 + 0.02825 * np.cos(angle),
            0.1 + 0.02825 * np.sin(angle),
            0.3573 + 0.0025 * np.cos(angle),
        )
    )
    track = fit_track(states, 20)
    assert track.sweep_deg == pytest.approx(-360)
    assert track.speed_mps == pytest.approx(0.01, abs=5e-5)
    assert (track.first, track.last) == (120, 475)
    base = AppConfig.load("configs/pipe_top.yaml")
    replayed = replay_config(base, track, 14, states[0])
    np.testing.assert_allclose(replayed.scene.workpiece_position_m[:2], [0.35, 0.1])


def test_pipe_top_direction_balance_and_motion_profile() -> None:
    """v3 采集应严格 50/50 平衡正反向，初态落在 ±10° 内并匹配 20 Hz 速度分布。"""
    base = AppConfig.load("configs/pipe_top.yaml")
    directions = [sample_episode_task_config(base, idx).task.direction for idx in range(10)]
    assert directions.count("forward") == 5
    assert directions.count("reverse") == 5

    config = sample_episode_task_config(base, 0)
    seed = config.collection.seed
    env = WeldingEnv(config, seed, camera_observations=False, ignore_done=True)
    try:
        sample = sample_feasible_trajectory(env, config, np.random.default_rng(seed))
        # 初始关节角应严格围绕 (90, 0, 90, 0, 90, 25)° 在 ±10° 范围内变化。
        init_deg = np.degrees(env.state().joint_position)
        nominal_deg = np.array([90.0, 0.0, 90.0, 0.0, 90.0, 25.0])
        assert np.all(np.abs(init_deg - nominal_deg) <= 10.0 + 1e-6)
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
        # 短暂起止静止（≤0.25 s）且在首段执行窗口内必须启动，避免首帧静止陷阱。
        assert speed[0] < 2 and speed[-1] < 2 and max(speed[:8]) > 5.0
        assert 38 < max(speed) < 46
        phase = np.array([frame.phase.value for frame in sample.expert.frames])
        cruise = speed[phase == "track"][15:-15]
        assert np.median(cruise) == pytest.approx(10.03, abs=0.15)
        assert 0.20 < cruise.std() < 0.45
        # v3 退出速度为 40 mm/s。
        assert 36 < np.percentile(speed[phase == "retreat"], 95) < 44
    finally:
        env.close()


def test_pipe_top_steel_reflection_follows_camera() -> None:
    """灯带随观察点移动，台面孔阵不随相机移动；光照扰动与重放均可复现。"""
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
        assert shift == pytest.approx(0.082, abs=0.015)
        holes = table.surface < 45
        assert holes.mean() > 0.015
        assert max(first[holes].max(), second[holes].max()) < 75
        assert table.update(env.mj_data, eye)
        np.testing.assert_array_equal(table.pixels[:, :, 0], first)

        # 验证光照尺度与示教器显隐切换会触发台面重绘。
        table.set_lighting_variation(0.92, np.array([1.01, 1.0, 0.99]), has_pendant=False)
        assert table.update(env.mj_data, eye)
        assert float(table.pixels.mean()) < float(first.mean())
    finally:
        env.close()
