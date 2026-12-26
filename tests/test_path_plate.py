"""校验 v3 20 Hz path_plate 对接平板几何、腕部相机垂直定向与四点直线轨迹。"""

import mujoco
import numpy as np
import pytest

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.domain import Pose
from welding_path_vla.simulation import ExpertTrajectory, WeldingEnv
from welding_path_vla.simulation.models.steel_table import SteelTable
from welding_path_vla.simulation.task_sampling import (
    sample_episode_task_config,
    sample_feasible_trajectory,
)


def test_path_plate_geometry_and_seam() -> None:
    """130 × 101 × 4.2 mm 对接平板、焊道余高与 277.6 mm 跟踪高度应准确无误。"""
    config = AppConfig.load("configs/path_plate.yaml")
    assert config.timing.policy_hz == 20
    assert config.policy.action_source == "executed"
    assert config.task.instruction == (
        "Weld along the straight butt seam between the two flat plates."
    )
    env = WeldingEnv(config, camera_observations=False)
    try:
        plate_size = env.mj_model.geom("flat_butt_plate_visual").size * 2.0
        np.testing.assert_allclose(plate_size, [0.101, 0.130, 0.0042], atol=1e-6)
        seam = env.active_seam()
        assert seam.length_m == pytest.approx(0.114, abs=1e-6)
        assert seam.start.position[2] == pytest.approx(0.2776, abs=1e-6)
        assert seam.end.position[2] == pytest.approx(0.2776, abs=1e-6)
        assert not env.workpiece.weld_visual_names
        # SteelTable 应正确识别对接平板尺寸并生成桌面接触暗影。
        table = SteelTable(env.mj_model)
        np.testing.assert_allclose(table.plate, [0.0505, 0.065], atol=1e-6)
    finally:
        env.close()


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_path_plate_wrist_camera_perpendicular_to_long_edge(direction: str) -> None:
    """正反向及大范围偏航下，跟踪段腕部相机水平视向应垂直于平板长边并朝向底座 (-X)。"""
    base = AppConfig.load("configs/path_plate.yaml")
    base.task.direction = direction
    base.task.tool_roll_deg = 0.0
    env = WeldingEnv(base, camera_observations=False)
    try:
        wrist_id = env.mj_model.camera("wrist").id
        for yaw_deg in (-55.0, 0.0, 55.0):
            yaw = np.radians(yaw_deg)
            env.mj_model.body_quat[env.workpiece_id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            env.robosuite_sim.forward()
            seam = env.active_seam()
            expert = ExpertTrajectory(base, env.tcp_pose(), seam, build_frames=False)
            sol, res = env.solve_ik(Pose(seam.sample(0.5).position, expert.welding_quaternion))
            assert res < 1e-4
            env.set_joint_position(sol)
            mujoco.mj_fwdPosition(env.mj_model, env.mj_data)
            cam_look = -env.mj_data.cam_xmat[wrist_id].reshape(3, 3)[:, 2]
            cam_xy = cam_look[:2] / np.linalg.norm(cam_look[:2])
            u_long = seam.end.position[:2] - seam.start.position[:2]
            u_long /= np.linalg.norm(u_long)
            angle_deg = float(np.degrees(np.arccos(np.clip(abs(float(cam_xy @ u_long)), 0.0, 1.0))))
            assert angle_deg == pytest.approx(90.0, abs=1.0)
            assert cam_xy[0] < 0.0
    finally:
        env.close()


def test_path_plate_balance_four_point_motion_and_bounds() -> None:
    """path_plate 采集应保持 50/50 方向平衡、±10° 初态与无碰撞四点 20 Hz 运动分布。"""
    base = AppConfig.load("configs/path_plate.yaml")
    directions = [sample_episode_task_config(base, idx).task.direction for idx in range(10)]
    assert directions.count("forward") == 5
    assert directions.count("reverse") == 5

    for ep_idx in (0, 1):
        config = sample_episode_task_config(base, ep_idx)
        seed = config.collection.seed + ep_idx
        env = WeldingEnv(config, seed, camera_observations=False, ignore_done=True)
        try:
            sample = sample_feasible_trajectory(env, config, np.random.default_rng(seed))
            init_deg = np.degrees(env.state().joint_position)
            nominal_deg = np.array([90.0, 0.0, 90.0, 0.0, 90.0, 25.0])
            assert np.all(np.abs(init_deg - nominal_deg) <= 10.0 + 1e-6)

            positions = [env.tcp_pose().position]
            for frame in sample.expert.frames:
                _, _, _, info = env.step(np.r_[frame.pose.position, frame.pose.quaternion_wxyz])
                assert not info["collision_pairs"]
                positions.append(env.tcp_pose().position)
            positions_arr = np.asarray(positions)
            speed = np.linalg.norm(np.diff(positions_arr, axis=0), axis=1) * 20.0 * 1000.0
            phase = np.array([frame.phase.value for frame in sample.expert.frames])
            assert max(speed[:6]) < 2.0 and max(speed[-3:]) < 2.0
            cruise = speed[phase == "track"][10:-10]
            assert np.median(cruise) == pytest.approx(10.0, abs=0.25)
            assert 36.0 < np.percentile(speed[phase == "retreat"], 95) < 44.0
            # 抬起终点相对焊缝结束点存在非零水平偏置（不要求正上方）且高度抬升 34–60 mm。
            retreat_delta = positions_arr[-1] - sample.seam.end.position
            assert 0.034 < retreat_delta[2] < 0.062
            assert float(np.linalg.norm(retreat_delta[:2])) > 0.005
        finally:
            env.close()
