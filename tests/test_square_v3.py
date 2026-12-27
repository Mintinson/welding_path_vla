"""校验 v3 20 Hz square_tube_channel 工件几何、前角选面、正交腕相机、圆角过渡与正反向平衡。"""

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


def test_square_tube_channel_geometry_and_front_corner_selection() -> None:
    """方管+倒扣槽钢尺寸、网格、纹理及四个朝向下自动选择面向全局前角的逻辑应准确。"""
    config = AppConfig.load("configs/square_v3.yaml")
    assert config.timing.policy_hz == 20
    assert config.policy.action_source == "executed"
    assert config.camera.effects_enabled is True
    assert config.camera.global_delay_ms_range == [30.0, 62.0]
    assert config.camera.wrist_delay_ms_range == [10.0, 30.0]

    env = WeldingEnv(config, camera_observations=False)
    try:
        top_size = env.mj_model.geom("u_channel_top_visual").size * 2.0
        np.testing.assert_allclose(top_size, [0.115, 0.118, 0.004], atol=1e-6)
        for mesh_geom in (
            "u_channel_shell_visual",
            "square_tube_outer_visual",
            "square_tube_inner_visual",
            "square_tube_rim_visual",
            "square_weld_collar_visual",
        ):
            assert env.mj_model.geom(mesh_geom).dataid >= 0

        # 槽钢支腿网格经 MuJoCo 主轴变换还原到工件本体坐标系后，顶部须严格低于顶板底面（46 mm）。
        shell_geom = env.mj_model.geom("u_channel_shell_visual")
        shell_mesh_id = int(shell_geom.dataid[0])
        vadr = int(env.mj_model.mesh_vertadr[shell_mesh_id])
        vnum = int(env.mj_model.mesh_vertnum[shell_mesh_id])
        rot = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot, shell_geom.quat)
        verts_body = (
            env.mj_model.mesh_vert[vadr : vadr + vnum] @ rot.reshape(3, 3).T + shell_geom.pos
        )
        shell_max_z = float(verts_body[:, 2].max())
        top_min_z = float(
            env.mj_model.geom("u_channel_top_visual").pos[2]
            - env.mj_model.geom("u_channel_top_visual").size[2]
        )
        assert shell_max_z < top_min_z
        assert (
            mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "u_channel_end_web_neg") == -1
        )

        # SteelTable 应自动识别倒扣槽钢底面投影尺寸。
        table = SteelTable(env.mj_model)
        assert table.plate_geom_name == "u_channel_top_visual"
        np.testing.assert_allclose(table.plate, [0.0575, 0.059], atol=1e-6)

        # 四个 90° 工件朝向下，seam() 均应选择最面向全局相机的前拐角，且正向从左到右 (+Y)。
        cam_world = np.asarray(config.scene.table_center_m) + np.asarray(
            config.scene.global_camera_position_table_m
        )
        for yaw_deg in (-45.0, 45.0, 135.0, -135.0):
            yaw = np.radians(yaw_deg)
            env.mj_model.body_quat[env.workpiece_id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
            env.robosuite_sim.forward()
            seam = env.active_seam()
            wp_pos = env.mj_data.xpos[env.workpiece_id]
            mid = seam.sample(0.5)
            to_cam = cam_world[:2] - wp_pos[:2]
            assert float(mid.normal[:2] @ to_cam) > 0.0
            assert seam.end.position[1] > seam.start.position[1]
    finally:
        env.close()


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_square_wrist_orthogonal_and_rounded_corner_transition(direction: str) -> None:
    """正反向跟踪两直边时腕部相机水平视向应与直边正交，圆角中点平滑过渡且 IK 可解。"""
    base = AppConfig.load("configs/square_v3.yaml")
    base.task.direction = direction
    base.task.tool_roll_deg = 0.0
    base.task.travel_angle_deg = 0.0
    env = WeldingEnv(base, camera_observations=False)
    try:
        wrist_id = env.mj_model.camera("wrist").id
        yaw = np.radians(-45.0)
        env.mj_model.body_quat[env.workpiece_id] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        env.robosuite_sim.forward()
        seam = env.active_seam()
        if direction == "forward":
            assert seam.end.position[1] > seam.start.position[1]
        else:
            assert seam.end.position[1] < seam.start.position[1]

        expert = ExpertTrajectory(base, env.tcp_pose(), seam, build_frames=False)
        for prog in (0.18, 0.50, 0.82):
            sf = seam.sample(prog)
            quat = expert.geometric_welding_orientation(sf)
            sol, res = env.solve_ik(Pose(sf.position, quat))
            assert res < 1e-4
            env.set_joint_position(sol)
            mujoco.mj_kinematics(env.mj_model, env.mj_data)
            mujoco.mj_camlight(env.mj_model, env.mj_data)
            cam_look = -env.mj_data.cam_xmat[wrist_id].reshape(3, 3)[:, 2]
            cam_xy = cam_look[:2] / np.linalg.norm(cam_look[:2])
            tan_xy = sf.tangent[:2] / np.linalg.norm(sf.tangent[:2])
            angle_deg = float(np.degrees(np.arccos(np.clip(abs(float(cam_xy @ tan_xy)), 0.0, 1.0))))
            assert angle_deg == pytest.approx(90.0, abs=1.0)
    finally:
        env.close()


def test_square_balance_motion_and_collision_free() -> None:
    """采集应保持 50/50 左→右 / 右→左平衡、±10° 初态、无碰撞及直线 10 mm/s + 圆角减速分布。"""
    base = AppConfig.load("configs/square_v3.yaml")
    directions = [sample_episode_task_config(base, idx).task.direction for idx in range(10)]
    assert directions.count("forward") == 5
    assert directions.count("reverse") == 5

    nominal_deg = np.array([90.0, 0.0, 90.0, 0.0, 90.0, 25.0])
    for ep_idx in (0, 1):
        config = sample_episode_task_config(base, ep_idx)
        seed = config.collection.seed + ep_idx
        env = WeldingEnv(config, seed, camera_observations=False, ignore_done=True)
        try:
            sample = sample_feasible_trajectory(env, config, np.random.default_rng(seed))
            init_deg = np.degrees(env.state().joint_position)
            assert np.all(np.abs(init_deg - nominal_deg) <= 10.0 + 1e-6)

            dy = float(sample.seam.end.position[1] - sample.seam.start.position[1])
            assert dy > 0.0 if config.task.direction == "forward" else dy < 0.0

            positions = [env.tcp_pose().position]
            for frame in sample.expert.frames:
                _, _, _, info = env.step(np.r_[frame.pose.position, frame.pose.quaternion_wxyz])
                assert not info["collision_pairs"]
                positions.append(env.tcp_pose().position)
            pos_arr = np.asarray(positions)
            spd = np.linalg.norm(np.diff(pos_arr, axis=0), axis=1) * 20.0 * 1000.0
            phase = np.array([frame.phase.value for frame in sample.expert.frames])
            prog = np.array([frame.seam_progress for frame in sample.expert.frames])
            assert spd[0] < 2.0 and spd[-1] < 2.0 and max(spd[:8]) > 5.0
            straight_mask = (phase == "track") & ((prog < 0.35) | (prog > 0.65))
            corner_mask = (phase == "track") & (prog > 0.45) & (prog < 0.55)
            assert np.median(spd[straight_mask]) == pytest.approx(10.0, abs=0.4)
            assert float(np.median(spd[corner_mask])) < 4.5
            assert 34.0 < np.percentile(spd[phase == "retreat"], 95) < 44.0
        finally:
            env.close()
