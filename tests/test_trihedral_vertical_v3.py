"""校验 v3 20 Hz trihedral_vertical 工件几何、全局面选择、45° 角平分线定向与正反向运动分布。"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.domain import Pose
from welding_path_vla.core.geometry import quaternion_to_matrix
from welding_path_vla.simulation import ExpertTrajectory, WeldingEnv
from welding_path_vla.simulation.models.steel_table import SteelTable
from welding_path_vla.simulation.task_sampling import (
    sample_episode_task_config,
    sample_feasible_trajectory,
)


def angle_diff_deg(a_deg: float, b_deg: float) -> float:
    """计算两个角度（度）在 [-180, 180) 内的最小有符号差值。"""
    return float((a_deg - b_deg + 180.0) % 360.0 - 180.0)


def test_t_gusset_geometry_and_global_side_selection() -> None:
    """T 形双面三角加强筋几何尺寸、桌面暗影识别与面向全局相机选面逻辑应准确。"""
    config = AppConfig.load("configs/trihedral_vertical_v3.yaml")
    assert config.timing.policy_hz == 20
    assert config.policy.action_source == "executed"
    assert config.task.instruction == (
        "Weld along the vertical inner corner seam of the three-plate workpiece."
    )
    env = WeldingEnv(config, camera_observations=False)
    try:
        floor_size = env.mj_model.geom("t_gusset_floor_visual").size * 2.0
        wall_size = env.mj_model.geom("t_gusset_back_wall_visual").size * 2.0
        np.testing.assert_allclose(floor_size, [0.064, 0.100, 0.005], atol=1e-6)
        np.testing.assert_allclose(wall_size, [0.005, 0.100, 0.070], atol=1e-6)
        # 加强筋立板凸包 mesh 视觉几何体必须成功注册。
        assert env.mj_model.geom("t_gusset_fin_visual").dataid >= 0

        # SteelTable 应正确识别底板半尺寸并生成桌面接触暗影。
        table = SteelTable(env.mj_model)
        assert table.plate_geom_name == "t_gusset_floor_visual"
        np.testing.assert_allclose(table.plate, [0.032, 0.050], atol=1e-6)

        # 验证不同偏航角下，seam() 始终自动选择面向全局相机的一侧内角（+Y 或 -Y）。
        cam_world = np.asarray(config.scene.table_center_m) + np.asarray(
            config.scene.global_camera_position_table_m
        )
        for yaw_deg, expected_side in ((-45.0, 1.0), (45.0, -1.0)):
            yaw = np.radians(yaw_deg)
            env.mj_model.body_quat[env.workpiece_id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            env.robosuite_sim.forward()
            seam = env.active_seam()
            wp_pos = env.mj_data.xpos[env.workpiece_id]
            wp_rot = env.mj_data.xmat[env.workpiece_id].reshape(3, 3)
            to_cam = cam_world[:2] - wp_pos[:2]
            expected_normal = (wp_rot @ np.array([1.0, expected_side, 0.0])) / np.sqrt(2.0)
            other_normal = (wp_rot @ np.array([1.0, -expected_side, 0.0])) / np.sqrt(2.0)
            np.testing.assert_allclose(seam.start.normal, expected_normal, atol=1e-6)
            assert float(seam.start.normal[:2] @ to_cam) > float(other_normal[:2] @ to_cam)
    finally:
        env.close()


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_t_gusset_direction_and_bisector_orientation(direction: str) -> None:
    """正反向须严格对应由上往下/由下往上，跟踪 rz 对齐两垂直立板 45° 角平分线。"""
    base = AppConfig.load("configs/trihedral_vertical_v3.yaml")
    base.task.direction = direction
    base.task.tool_roll_deg = 0.0
    base.task.travel_angle_deg = 0.0
    env = WeldingEnv(base, camera_observations=False)
    try:
        for yaw_deg in (-70.0, -45.0, 45.0, 70.0):
            yaw = np.radians(yaw_deg)
            env.mj_model.body_quat[env.workpiece_id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            env.robosuite_sim.forward()
            seam = env.active_seam()
            assert seam.length_m == pytest.approx(0.049, abs=1e-6)
            if direction == "forward":
                assert seam.start.position[2] > seam.end.position[2]
                assert seam.start.position[2] == pytest.approx(0.3335, abs=1e-4)
                assert seam.end.position[2] == pytest.approx(0.2845, abs=1e-4)
            else:
                assert seam.start.position[2] < seam.end.position[2]
                assert seam.start.position[2] == pytest.approx(0.2845, abs=1e-4)
                assert seam.end.position[2] == pytest.approx(0.3335, abs=1e-4)

            expert = ExpertTrajectory(base, env.tcp_pose(), seam, build_frames=False)
            rot = quaternion_to_matrix(expert.welding_quaternion)
            rpy_deg = Rotation.from_matrix(rot).as_euler("xyz", degrees=True)
            bisect_deg = float(np.degrees(np.arctan2(seam.start.normal[1], seam.start.normal[0])))
            assert abs(angle_diff_deg(float(rpy_deg[0]), 180.0)) < 0.1
            assert float(rpy_deg[1]) == pytest.approx(30.6, abs=0.1)
            assert abs(angle_diff_deg(float(rpy_deg[2]), bisect_deg)) < 0.1

            _, res_start = env.solve_ik(Pose(seam.start.position, expert.welding_quaternion))
            _, res_end = env.solve_ik(Pose(seam.end.position, expert.welding_quaternion))
            assert max(res_start, res_end) < 1e-4
    finally:
        env.close()


def test_t_gusset_balance_motion_and_collision_free() -> None:
    """采集应保持 50/50 正反向平衡、±10° 初态、±7° rz 波动及无碰撞 20 Hz 运动分布。"""
    base = AppConfig.load("configs/trihedral_vertical_v3.yaml")
    directions = [sample_episode_task_config(base, idx).task.direction for idx in range(10)]
    assert directions.count("forward") == 5
    assert directions.count("reverse") == 5

    cam_world = np.asarray(base.scene.table_center_m) + np.asarray(
        base.scene.global_camera_position_table_m
    )
    nominal_deg = np.array([90.0, 0.0, 90.0, 0.0, 90.0, 25.0])

    for ep_idx in (0, 1):
        config = sample_episode_task_config(base, ep_idx)
        seed = config.collection.seed + ep_idx
        env = WeldingEnv(config, seed, camera_observations=False, ignore_done=True)
        try:
            sample = sample_feasible_trajectory(env, config, np.random.default_rng(seed))
            init_deg = np.degrees(env.state().joint_position)
            assert np.all(np.abs(init_deg - nominal_deg) <= 10.0 + 1e-6)

            # 校验选中的内角确实朝向全局相机，且方向与 Z 起止一致。
            wp_pos = env.mj_data.xpos[env.workpiece_id]
            to_cam = cam_world[:2] - wp_pos[:2]
            assert float(sample.seam.start.normal[:2] @ to_cam) > 0.0
            if config.task.direction == "forward":
                assert sample.seam.start.position[2] > sample.seam.end.position[2]
            else:
                assert sample.seam.start.position[2] < sample.seam.end.position[2]

            # 校验跟踪姿态 rz 位于 45° 角平分线 ±7° 内，前倾角位于 30.6° ± 1.5° 内。
            rot = quaternion_to_matrix(sample.expert.welding_quaternion)
            rpy_deg = Rotation.from_matrix(rot).as_euler("xyz", degrees=True)
            bisect_deg = float(
                np.degrees(np.arctan2(sample.seam.start.normal[1], sample.seam.start.normal[0]))
            )
            assert abs(angle_diff_deg(float(rpy_deg[2]), bisect_deg)) <= 7.05
            assert abs(float(rpy_deg[1]) - 30.6) <= 1.55

            # 全程 20 Hz 物理仿真回放：零碰撞、起止静止、跟踪巡航 12 mm/s、退刀 ~30 mm/s。
            positions = [env.tcp_pose().position]
            for frame in sample.expert.frames:
                _, _, _, info = env.step(np.r_[frame.pose.position, frame.pose.quaternion_wxyz])
                assert not info["collision_pairs"]
                positions.append(env.tcp_pose().position)
            positions_arr = np.asarray(positions)
            speed = np.linalg.norm(np.diff(positions_arr, axis=0), axis=1) * 20.0 * 1000.0
            phase = np.array([frame.phase.value for frame in sample.expert.frames])
            assert speed[0] < 2.0 and speed[-1] < 2.0 and max(speed[:8]) > 5.0
            cruise = speed[phase == "track"][10:-10]
            assert np.median(cruise) == pytest.approx(12.0, abs=0.3)
            assert 27.0 < np.percentile(speed[phase == "retreat"], 95) < 33.5
        finally:
            env.close()
