"""从真实控制入口检查姿态参考插值、限速与执行器滞后。"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.domain import Pose
from welding_path_vla.core.geometry import quaternion_to_matrix, rotation_error
from welding_path_vla.simulation.welding_env import WeldingEnv


@pytest.fixture
def simulation():
    """建立不渲染的真实仿真，测试不连接真机。"""
    env = WeldingEnv(AppConfig.load("configs/pipe_top.yaml"), camera_observations=False)
    try:
        yield env
    finally:
        env.close()


def rotated_pose(current, degrees, axis=(0.0, 0.0, 1.0)):
    """绕世界系给定单位轴旋转，位置保持不变。"""
    rotation = Rotation.from_rotvec(np.deg2rad(degrees) * np.asarray(axis))
    rotation = rotation * Rotation.from_matrix(quaternion_to_matrix(current.quaternion_wxyz))
    return Pose(current.position.copy(), np.roll(rotation.as_quat(), 1))


def test_large_rotation_is_rate_limited_at_control_ticks(simulation, monkeypatch):
    """理想跟踪时按控制频率分步旋转，首个周期不再直接送完整 12° 目标。"""
    initial = simulation.tcp_pose()
    measured = [initial]
    targets = []
    monkeypatch.setattr(simulation, "tcp_pose", lambda: measured[0])

    def inspect_ik(target, seed):
        targets.append(target)
        measured[0] = target  # 此用例模拟理想跟踪，单独检查参考轨迹时序。
        return simulation.mj_data.qpos[simulation.qpos_ids].copy(), 0.0

    monkeypatch.setattr(simulation, "solve_ik", inspect_ik)
    target = rotated_pose(initial, 12.0)
    action = np.r_[target.position + np.array([0.012, 0.0, 0.0]), target.quaternion_wxyz]
    for tick in range(simulation.config.timing.physics_hz // simulation.config.timing.policy_hz):
        simulation._pre_action(action, policy_step=tick == 0)
    angles = [
        np.rad2deg(np.linalg.norm(rotation_error(t.quaternion_wxyz, initial.quaternion_wxyz)))
        for t in targets
    ]
    increment_deg = np.rad2deg(
        simulation.config.robot.tcp_angular_speed_limit_rad_s / simulation.config.timing.control_hz
    )
    n_controls = simulation.config.timing.controls_per_policy
    np.testing.assert_allclose(angles, increment_deg * np.arange(1, n_controls + 1), atol=1e-8)
    positions = [t.position - initial.position for t in targets]
    np.testing.assert_allclose(
        np.asarray(positions)[:, 0],
        np.linspace(0.012 / n_controls, 0.012, n_controls),
        atol=1e-10,
    )


def test_small_rotation_arrives_without_extra_policy_period_lag(simulation, monkeypatch):
    """角速度预算内的小误差直接到达，不叠加四等分插值造成的额外滞后。"""
    initial = simulation.tcp_pose()
    target = rotated_pose(initial, 0.4)
    captured = []

    def inspect_ik(pose, seed):
        captured.append(pose)
        return simulation.mj_data.qpos[simulation.qpos_ids].copy(), 0.0

    monkeypatch.setattr(simulation, "solve_ik", inspect_ik)
    simulation._pre_action(np.r_[target.position, target.quaternion_wxyz], policy_step=True)
    np.testing.assert_allclose(
        quaternion_to_matrix(captured[0].quaternion_wxyz),
        quaternion_to_matrix(target.quaternion_wxyz),
        atol=1e-10,
    )


@pytest.mark.parametrize("control_hz", [60, 120])
@pytest.mark.parametrize("degrees,sign", [(0.0, 1), (0.0, -1), (0.4, 1), (12.0, 1), (179.999, -1)])
def test_rotation_limit_survives_tracking_lag(simulation, monkeypatch, control_hz, degrees, sign):
    """实测姿态不动时，每次参考增量都受限，包括周期末次、近半周和等价四元数。"""
    simulation.config.timing.control_hz = control_hz
    simulation.config.robot.tcp_angular_speed_limit_rad_s = np.deg2rad(60.0)
    initial = simulation.tcp_pose()
    target = rotated_pose(initial, degrees, axis=(1.0, 0.0, 0.0))
    action = np.r_[target.position, sign * target.quaternion_wxyz]
    targets = []

    def inspect_ik(pose, seed):
        targets.append(pose)
        # 故意返回过大的关节目标，同时确认原有关节限幅仍生效。
        return simulation.mj_data.qpos[simulation.qpos_ids] + 1.0, 0.0

    monkeypatch.setattr(simulation, "solve_ik", inspect_ik)
    for tick in range(simulation.config.timing.physics_hz // simulation.config.timing.policy_hz):
        simulation._pre_action(action, policy_step=tick == 0)
        delta = simulation.last_joint_command - simulation.mj_data.qpos[simulation.qpos_ids]
        assert (
            np.max(np.abs(delta))
            <= simulation.config.robot.joint_velocity_limit / control_hz + 1e-12
        )
    max_angle = simulation.config.robot.tcp_angular_speed_limit_rad_s / control_hz
    angles = [
        np.linalg.norm(rotation_error(p.quaternion_wxyz, initial.quaternion_wxyz)) for p in targets
    ]
    expected = min(np.deg2rad(degrees), max_angle)
    assert angles[0] == pytest.approx(expected, abs=1e-10)
    assert len(targets) == simulation.config.timing.controls_per_policy
    assert max(angles) <= max_angle + 1e-10
    assert all(np.isfinite(p.quaternion_wxyz).all() for p in targets)


def test_new_policy_target_reanchors_to_measured_orientation(simulation, monkeypatch):
    """下一周期反向目标以新的实测姿态为起点，不沿用上一周期未完成的参考。"""
    initial = simulation.tcp_pose()
    measured = [initial]
    captured = []
    monkeypatch.setattr(simulation, "tcp_pose", lambda: measured[0])

    def inspect_ik(target, seed):
        captured.append(target)
        return simulation.mj_data.qpos[simulation.qpos_ids].copy(), 0.0

    monkeypatch.setattr(simulation, "solve_ik", inspect_ik)
    target = rotated_pose(initial, 12.0)
    action = np.r_[target.position, target.quaternion_wxyz]
    for tick in range(simulation.config.timing.physics_hz // simulation.config.timing.policy_hz):
        simulation._pre_action(action, policy_step=tick == 0)
    measured[0] = rotated_pose(initial, -4.0, axis=(1.0, 0.0, 0.0))
    target = rotated_pose(measured[0], -12.0)
    simulation._pre_action(np.r_[target.position, target.quaternion_wxyz], policy_step=True)
    actual_step = rotation_error(captured[-1].quaternion_wxyz, measured[0].quaternion_wxyz)
    desired_step = rotation_error(target.quaternion_wxyz, measured[0].quaternion_wxyz)
    max_angle = (
        simulation.config.robot.tcp_angular_speed_limit_rad_s / simulation.config.timing.control_hz
    )
    np.testing.assert_allclose(
        actual_step, desired_step / np.linalg.norm(desired_step) * max_angle, atol=1e-10
    )
    assert simulation.control_index == 1


def test_bounded_orientation_reference_converges_with_real_ik(simulation, monkeypatch):
    """保留真实 IK 和 MuJoCo 动力学时，受限参考仍能收敛到可达姿态。"""
    # 从关节限位内的已知构型生成可达目标，避免固定 XYZ 的任意旋转超出工作空间。
    joints = simulation.mj_data.qpos[simulation.qpos_ids].copy()
    joints[-1] += np.deg2rad(10.0)
    assert np.all(joints > simulation.joint_ranges[:, 0])
    assert np.all(joints < simulation.joint_ranges[:, 1])
    target = simulation.pose_for_joint_position(joints)
    assert simulation.solve_ik(target)[1] < simulation.config.robot.ik_tolerance
    increments = []
    solve = simulation.solve_ik

    def observe_ik(pose, seed):
        current = simulation.tcp_pose()
        increments.append(
            np.linalg.norm(rotation_error(pose.quaternion_wxyz, current.quaternion_wxyz))
        )
        return solve(pose, seed)

    monkeypatch.setattr(simulation, "solve_ik", observe_ik)
    action = np.r_[target.position, target.quaternion_wxyz]
    for _ in range(30):
        simulation.step(action)
    actual = simulation.tcp_pose()
    assert np.isfinite(actual.quaternion_wxyz).all()
    assert (
        np.rad2deg(np.linalg.norm(rotation_error(target.quaternion_wxyz, actual.quaternion_wxyz)))
        < 1.0
    )
    assert np.linalg.norm(actual.position - target.position) < 0.002
    limit = (
        simulation.config.robot.tcp_angular_speed_limit_rad_s / simulation.config.timing.control_hz
    )
    assert max(increments) <= limit + 1e-10
