from copy import deepcopy
from itertools import pairwise

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.geometry import quaternion_to_matrix, rotation_error
from welding_path_vla.evaluation.trajectory_metrics import report_from_arrays
from welding_path_vla.simulation import ExpertTrajectory, WeldingEnv
from welding_path_vla.simulation.models import (
    SEAM_PENDING_RGBA,
    SEAM_WELDED_RGBA,
    Elfin5ProRobotModel,
    WeldingArena,
    WorkpieceObject,
)
from welding_path_vla.simulation.robosuite_compat import MujocoEnv, make
from welding_path_vla.simulation.task_sampling import (
    sample_collision_free_task,
    sample_episode_task_config,
    sample_feasible_trajectory,
    sample_grouped_task_config,
    sample_task_config,
    stage_for_task,
)
from welding_path_vla.simulation.tasks import (
    CircularSeamPath,
    RoundedCornerSeamPath,
    SinusoidalSeamPath,
    StraightSeamPath,
)


def test_welding_env_uses_dedicated_render_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """策略推理与 EGL 必须使用不同 GPU，避免在线渲染帧被污染。"""
    captured: dict[str, object] = {}

    def capture_init(self: object, **kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(MujocoEnv, "__init__", capture_init)
    config = AppConfig.load("configs/default.yaml")
    WeldingEnv(config)

    assert config.camera.render_gpu_device_id == 1
    assert captured["render_gpu_device_id"] == 1


def test_robosuite_reset_step_and_observations() -> None:
    """环境应遵循 robosuite 的 reset/step/observation 契约。"""
    config = AppConfig.load("configs/default.yaml")
    config.camera.width = 64
    config.camera.height = 48
    simulation = make("WeldingEnv", config=config, seed=7)
    try:
        assert isinstance(simulation, MujocoEnv)
        observation = simulation.reset(seed=7)
        expected = {
            "joint_position",
            "joint_velocity",
            "tcp_position",
            "tcp_quaternion_wxyz",
            "global_image",
            "wrist_image",
        }
        assert expected <= observation.keys()

        pose = simulation.tcp_pose()
        action = np.concatenate([pose.position, pose.quaternion_wxyz])
        next_observation, reward, done, info = simulation.step(action)

        assert expected <= next_observation.keys()
        assert simulation.mj_data.time == pytest.approx(1 / config.timing.policy_hz)
        assert reward == 0
        assert not done
        assert info["collision"] is False
        assert info["joint_command"].shape == (6,)
    finally:
        simulation.close()


def test_mujoco_model_and_cameras_load() -> None:
    config = AppConfig.load("configs/default.yaml")
    config.camera.width = 64
    config.camera.height = 48
    simulation = WeldingEnv(config)
    try:
        assert simulation.mj_model.njnt == 6
        assert simulation.mj_model.nu == 6
        assert simulation.mj_model.nmesh == 7
        assert isinstance(simulation.robot_model, Elfin5ProRobotModel)
        assert isinstance(simulation.arena, WeldingArena)
        assert isinstance(simulation.workpiece, WorkpieceObject)
        assert simulation.mj_model.body("tool_payload").mass[0] == 0.216
        assert (
            mujoco.mj_name2id(
                simulation.mj_model,
                mujoco.mjtObj.mjOBJ_GEOM,
                "elfin_link6_visual",
            )
            >= 0
        )
        assert mujoco.mj_name2id(simulation.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "torch_nozzle") >= 0
        ring = simulation.mj_model.geom("elfin_joint6_ring")
        np.testing.assert_allclose(ring.rgba, [0.02, 0.02, 0.025, 1.0])
        np.testing.assert_allclose(ring.pos, [0, -0.097, 0])
        np.testing.assert_allclose(ring.size[:2], [0.043, 0.008])
        assert simulation.mj_model.geom_contype[ring.id] == 0
        flange = simulation.mj_model.geom("torch_flange")
        tip = simulation.mj_model.geom("torch_tip")
        assert 2 * flange.size[1] == pytest.approx(0.020)
        assert 2 * tip.size[0] == pytest.approx(0.0005)
        np.testing.assert_allclose(flange.pos, [0, 0, 0.1665])
        np.testing.assert_allclose(simulation.mj_model.geom("torch_tube_1").pos[:2], [0, 0])
        tool_segments = [
            *(f"torch_tube_{index}" for index in range(1, 7)),
            "torch_collar",
            "torch_nozzle",
            "torch_tip",
        ]
        tool_length = 2 * flange.size[1] + sum(
            2 * simulation.mj_model.geom(name).size[1] for name in tool_segments
        )
        assert tool_length == pytest.approx(0.270, abs=0.015)
        tcp_id = simulation.name_id(mujoco.mjtObj.mjOBJ_SITE, "tcp")
        np.testing.assert_allclose(
            simulation.mj_model.site_pos[tcp_id] - [0, 0, 0.1565],
            [0.057557, -0.025778, 0.233020],
        )
        mount_id = simulation.mj_model.body("robot_mount").id
        assert simulation.mj_model.geom("elfin_base_visual").bodyid[0] == mount_id
        np.testing.assert_allclose(simulation.mj_model.body("robot_mount").pos, [0, 0, 0.29])
        expected_base_rotation = Rotation.from_euler("z", -90, degrees=True).as_matrix()
        np.testing.assert_allclose(simulation.base_rotation(), expected_base_rotation, atol=1e-7)
        np.testing.assert_allclose(
            quaternion_to_matrix(simulation.mj_model.body("robot_mount").quat),
            expected_base_rotation,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            quaternion_to_matrix(simulation.mj_model.body("elfin_link1").quat),
            np.eye(3),
            atol=1e-7,
        )
        table_frame = simulation.mj_model.body("table_frame")
        assert simulation.mj_model.camera("global").bodyid[0] == table_frame.id
        assert simulation.mj_model.geom("table").bodyid[0] == table_frame.id
        np.testing.assert_allclose(simulation.mj_model.body("elfin_link1").pos, [0, 0, 0.22])
        np.testing.assert_allclose(simulation.mj_data.xmat[mount_id].reshape(3, 3)[:, 2], [0, 0, 1])
        wrist_id = simulation.name_id(mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        np.testing.assert_allclose(
            simulation.mj_model.cam_pos[wrist_id], config.camera.wrist_position_link6_m
        )
        assert not simulation.collision
        assert (
            simulation.site_position("seam_start")[0]
            > simulation.mj_model.body_pos[simulation.workpiece_id][0]
        )
        assert simulation.site_position("seam_end")[1] > simulation.site_position("seam_start")[1]
        images = simulation.images_from_observation(simulation.observe())
        assert images["global"].shape == (48, 64, 3)
        assert images["wrist"].dtype == np.uint8
        assert images["global"].std() > 5
        assert images["wrist"].std() > 5
    finally:
        simulation.close()


def test_global_camera_is_fixed_across_episodes() -> None:
    """工件随机化不能改变全局相机外参。"""
    config = AppConfig.load("configs/default.yaml")
    simulation = WeldingEnv(config)
    try:
        camera_id = simulation.name_id(mujoco.mjtObj.mjOBJ_CAMERA, config.camera.global_name)
        position = simulation.mj_data.cam_xpos[camera_id].copy()
        rotation = simulation.mj_data.cam_xmat[camera_id].copy()
        for seed in range(6):
            simulation.randomize_workpiece(np.random.default_rng(seed))
            np.testing.assert_allclose(simulation.mj_data.cam_xpos[camera_id], position)
            np.testing.assert_allclose(simulation.mj_data.cam_xmat[camera_id], rotation)
    finally:
        simulation.close()


def test_global_camera_image_is_not_underexposed() -> None:
    """固定圆管场景的全局图像平均亮度不应低于可读范围。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    config.camera.width = 64
    config.camera.height = 48
    simulation = WeldingEnv(config, seed=0)
    try:
        image = simulation.reset(seed=0)["global_image"]
        luminance = image @ np.array([0.2126, 0.7152, 0.0722])
        assert float(luminance.mean()) >= 80
    finally:
        simulation.close()


def test_wrist_camera_mount_does_not_occlude_image() -> None:
    """腕部相机自身的安装杆和外壳不应进入图像中心。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    config.camera.width = 160
    config.camera.height = 120
    simulation = WeldingEnv(config, seed=0)
    try:
        segmentation = simulation.robosuite_sim.render(
            camera_name=config.camera.wrist_name,
            width=config.camera.width,
            height=config.camera.height,
            segmentation=True,
        )[::-1]
        mount_ids = {
            simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in (
                "wrist_camera_standoff",
                "wrist_camera_bracket",
                "wrist_camera_body",
            )
        }
        center = segmentation[20:100, 20:140]
        mount_mask = (center[..., 0] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(
            center[..., 1], list(mount_ids)
        )
        assert float(mount_mask.mean()) < 0.01
    finally:
        simulation.close()


def test_wrist_camera_table_brightness_remains_readable() -> None:
    """腕部视角中的桌面不应欠曝或接近饱和。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    config.camera.width = 160
    config.camera.height = 120
    simulation = WeldingEnv(config, seed=0)
    try:
        reference_joint_position = np.array(
            [1.914891, 0.429071, 2.304289, -0.651702, 0.621532, 1.219920]
        )
        simulation.set_joint_position(reference_joint_position)
        # 通过采集入口切换光心，确保计算的是该腕部姿态对应的反光。
        image = simulation.observe()["wrist_image"]
        segmentation = simulation.robosuite_sim.render(
            camera_name=config.camera.wrist_name,
            width=config.camera.width,
            height=config.camera.height,
            segmentation=True,
        )[::-1]
        table_id = simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, "table")
        table_mask = (segmentation[..., 0] == mujoco.mjtObj.mjOBJ_GEOM) & (
            segmentation[..., 1] == table_id
        )
        luminance = image @ np.array([0.2126, 0.7152, 0.0722])
        # 实拍腕部 12 帧的桌面均值约 156，P95 约 218；保留亮带和孔沿的细节。
        surface = luminance[table_mask]
        assert 130 <= surface.mean() <= 180
        assert 183 <= np.percentile(surface, 95) <= 245
        assert np.mean(surface >= 250) < 0.04
    finally:
        simulation.close()


def test_global_camera_moves_with_table_frame() -> None:
    """桌面安装位姿变化时，全局相机应保持相同桌面外参。"""
    config = AppConfig.load("configs/default.yaml")
    simulation = WeldingEnv(config)
    try:
        camera_id = simulation.name_id(mujoco.mjtObj.mjOBJ_CAMERA, config.camera.global_name)
        table_id = simulation.name_id(mujoco.mjtObj.mjOBJ_BODY, "table_frame")
        position = simulation.mj_data.cam_xpos[camera_id].copy()
        offset = np.array([0.12, -0.08, 0.05])
        simulation.mj_model.body_pos[table_id] += offset
        mujoco.mj_forward(simulation.mj_model, simulation.mj_data)
        np.testing.assert_allclose(simulation.mj_data.cam_xpos[camera_id], position + offset)
    finally:
        simulation.close()


def test_torch_body_and_fine_tip_collisions_are_detected() -> None:
    simulation = WeldingEnv(AppConfig.load("configs/default.yaml"))
    try:
        tube_id = simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, "torch_tube_3")
        tip_id = simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, "torch_tip")
        assert simulation.mj_model.geom_contype[tube_id] != 0
        assert simulation.mj_model.geom_contype[tip_id] != 0
        for geom_id in range(simulation.mj_model.ngeom):
            if geom_id != tube_id and simulation.mj_model.geom_conaffinity[geom_id] == 2:
                simulation.mj_model.geom_contype[geom_id] = 0
                simulation.mj_model.geom_conaffinity[geom_id] = 0
        simulation.mj_model.body_pos[simulation.workpiece_id] = simulation.mj_data.geom_xpos[
            tube_id
        ] - np.array([0.05, 0, 0])
        mujoco.mj_forward(simulation.mj_model, simulation.mj_data)
        contact_geoms = {
            mujoco.mj_id2name(simulation.mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            for contact in simulation.mj_data.contact
            for geom_id in (contact.geom1, contact.geom2)
        }
        assert simulation.collision
        assert "torch_tube_3" in contact_geoms
        pose = simulation.tcp_pose()
        simulation.step(np.concatenate([pose.position, pose.quaternion_wxyz]))
        assert any("torch_tube_3" in pair for pair in simulation.last_collision_pairs)
        for geom_id in range(simulation.mj_model.ngeom):
            if simulation.mj_model.geom_conaffinity[geom_id] == 2:
                simulation.mj_model.geom_contype[geom_id] = 0
                simulation.mj_model.geom_conaffinity[geom_id] = 0
        simulation.mj_model.geom_contype[tip_id] = 1
        simulation.mj_model.geom_conaffinity[tip_id] = 2
        tip_position = simulation.mj_data.geom_xpos[tip_id].copy()
        simulation.mj_model.body_pos[simulation.workpiece_id] = tip_position - np.array(
            [0.05, 0, 0.0025]
        )
        mujoco.mj_forward(simulation.mj_model, simulation.mj_data)
        tip_contact_geoms = {
            mujoco.mj_id2name(simulation.mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            for contact in simulation.mj_data.contact
            for geom_id in (contact.geom1, contact.geom2)
        }
        assert "torch_tip" in tip_contact_geoms
        assert simulation.collision
        assert any("torch_tip" in pair for pair in simulation.collision_pairs)
    finally:
        simulation.close()


def test_numerical_tip_grazing_does_not_fail_welding_episode() -> None:
    """低于配置力阈值的焊丝尖端接触不应判为碰撞失败。"""
    config = AppConfig.load("configs/default.yaml")
    simulation = WeldingEnv(config, seed=0, camera_observations=False)
    try:
        simulation.mj_model.body_pos[simulation.workpiece_id] = [
            0.361922935,
            0.072469151,
            0.2925,
        ]
        simulation.mj_model.body_quat[simulation.workpiece_id] = [
            0.992917289,
            0,
            0,
            -0.118807650,
        ]
        simulation.set_joint_position(
            np.array(
                [
                    0.961549498,
                    -0.638291614,
                    1.704152222,
                    0.726005863,
                    1.649208937,
                    -1.279462066,
                ]
            )
        )
        contacts = [
            contact
            for contact in simulation.mj_data.contact
            if {
                mujoco.mj_id2name(
                    simulation.mj_model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    contact.geom1,
                ),
                mujoco.mj_id2name(
                    simulation.mj_model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    contact.geom2,
                ),
            }
            == {"torch_tip", "plate_vertical"}
        ]
        assert len(contacts) == 1
        assert -0.0002 < contacts[0].dist < 0
        force = np.zeros(6)
        contact_index = list(simulation.mj_data.contact).index(contacts[0])
        mujoco.mj_contactForce(simulation.mj_model, simulation.mj_data, contact_index, force)
        assert np.linalg.norm(force[:3]) < config.safety.tip_contact_force_limit_n
        assert ("torch_tip", "plate_vertical") not in simulation.collision_pairs
    finally:
        simulation.close()


def test_shallow_tip_penetration_does_not_trigger_stiff_contact_false_positive() -> None:
    """焊丝尖端的亚毫米瞬时穿透不应因刚性接触力被误判为碰撞。"""
    config = AppConfig.load("configs/default.yaml")
    simulation = WeldingEnv(config, camera_observations=False)
    try:
        # 该状态来自一次真实失败 episode：视频中没有可见碰撞，但位置伺服
        # 对 0.47 mm 的瞬时穿透产生了 200 N 以上的数值接触力。
        simulation.mj_model.body_pos[simulation.workpiece_id] = [
            0.503268160,
            0.053294313,
            0.2925,
        ]
        simulation.mj_model.body_quat[simulation.workpiece_id] = [
            0.999350242,
            0.0,
            0.0,
            0.036042949,
        ]
        simulation.set_joint_position(
            np.array(
                [
                    1.120044391,
                    -1.912930020,
                    -0.644004063,
                    1.211661987,
                    2.457059563,
                    -0.450719372,
                ]
            )
        )
        contacts = [
            contact
            for contact in simulation.mj_data.contact
            if simulation.torch_tip_id in (contact.geom1, contact.geom2)
        ]

        assert len(contacts) == 1
        assert -0.0005 < contacts[0].dist < 0
        assert not simulation.collision
    finally:
        simulation.close()


def test_reference_welding_pose_clears_workpiece() -> None:
    config = AppConfig.load("configs/default.yaml")
    simulation = WeldingEnv(config)
    try:
        expert = ExpertTrajectory(config, simulation.tcp_pose(), simulation.active_seam())
        track = [frame for frame in expert.frames if frame.phase.value == "track"]
        for frame in track:
            joint_position, residual = simulation.solve_ik(frame.pose)
            simulation.mj_data.qpos[simulation.qpos_ids] = joint_position
            mujoco.mj_forward(simulation.mj_model, simulation.mj_data)
            assert residual < 0.005
            assert not simulation.collision
    finally:
        simulation.close()


def test_complete_expert_trajectory_is_collision_free() -> None:
    config = AppConfig.load("configs/default.yaml")
    config.task.speed_mps = 0.04
    simulation = WeldingEnv(config)
    try:
        seam, residual = stage_for_task(simulation, config)
        assert residual < 0.005
        expert = ExpertTrajectory(config, simulation.tcp_pose(), seam)
        for frame in expert.frames:
            action = np.concatenate([frame.pose.position, frame.pose.quaternion_wxyz])
            simulation.step(action)
            assert not simulation.last_collision_pairs
    finally:
        simulation.close()


def test_randomized_task_rejects_unreachable_staging_pose() -> None:
    config = AppConfig.load("configs/default.yaml")
    simulation = WeldingEnv(config)
    try:
        rng = np.random.default_rng(config.collection.seed + 14)
        _, residual, attempts = sample_collision_free_task(simulation, config, rng)
        assert attempts > 1
        assert residual < 0.005
        assert not simulation.collision
    finally:
        simulation.close()


def test_pipe_task_randomization_is_bounded_and_reproducible() -> None:
    """圆管 episode 应改变姿态、起点、圆弧长度和方向，但不修改基准配置。"""
    config = AppConfig.load("configs/pipe_bottom.yaml")
    first = sample_task_config(config, np.random.default_rng(7))
    repeated = sample_task_config(config, np.random.default_rng(7))
    assert first.as_dict() == repeated.as_dict()
    assert config.task.direction == "forward"
    assert config.task.arc_start_deg == 0
    assert config.task.arc_sweep_deg == 90
    assert first.task.instruction == config.task.instruction

    samples = [sample_task_config(config, np.random.default_rng(seed)) for seed in range(32)]
    directions = {sample.task.direction for sample in samples}
    geometric_starts = [
        (
            sample.task.arc_start_deg
            - (sample.task.arc_sweep_deg if sample.task.direction == "reverse" else 0)
            + 180
        )
        % 360
        - 180
        for sample in samples
    ]
    forward = [sample for sample in samples if sample.task.direction == "forward"]
    reverse = [sample for sample in samples if sample.task.direction == "reverse"]
    assert directions == {"forward", "reverse"}
    assert all(70 <= sample.task.arc_sweep_deg <= 110 for sample in samples)
    assert all(-30 <= start <= 30 for start in geometric_starts)
    assert all(42 <= sample.task.work_angle_deg <= 48 for sample in forward)
    assert all(-48 <= sample.task.work_angle_deg <= -42 for sample in reverse)
    assert all(7 <= sample.task.travel_angle_deg <= 13 for sample in forward)
    assert all(-13 <= sample.task.travel_angle_deg <= -7 for sample in reverse)
    assert all(-25 <= sample.task.tool_roll_deg <= -15 for sample in forward)
    assert all(155 <= sample.task.tool_roll_deg <= 165 for sample in reverse)
    assert all(isinstance(sample.task.work_angle_deg, int) for sample in samples)
    assert all(isinstance(sample.task.travel_angle_deg, int) for sample in samples)
    assert all(isinstance(sample.task.tool_roll_deg, int) for sample in samples)
    assert all(isinstance(sample.task.arc_start_deg, int) for sample in samples)
    assert all(isinstance(sample.task.arc_sweep_deg, int) for sample in samples)
    assert all(0.003 <= sample.task.speed_mps <= 0.005 for sample in samples)
    assert all(round(sample.task.speed_mps, 3) == sample.task.speed_mps for sample in samples)
    assert all(sample.task.orientation_follow_ratio == 1 for sample in samples)
    assert all(
        sample.task.approach_speed_mps == config.task.approach_speed_mps for sample in samples
    )
    assert all(sample.task.retreat_speed_mps == config.task.retreat_speed_mps for sample in samples)


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/default.yaml",
        "configs/pipe_bottom.yaml",
        "configs/pipe_top.yaml",
        "configs/curve_plate.yaml",
        "configs/trihedral_horizontal.yaml",
        "configs/trihedral_vertical.yaml",
    ],
)
def test_reverse_compensation_preserves_physical_torch_orientation(config_path: str) -> None:
    """反转有向切向并补偿 work/travel/roll 后，物理焊枪姿态应逐点相同。"""
    forward = AppConfig.load(config_path)
    reverse = deepcopy(forward)
    reverse.task.direction = "reverse"
    if reverse.workpiece.kind == "pipe_on_plate":
        reverse.task.arc_start_deg = (
            reverse.task.arc_start_deg + reverse.task.arc_sweep_deg + 180
        ) % 360 - 180
    reverse.task.work_angle_deg *= -1
    reverse.task.travel_angle_deg *= -1
    reverse.task.tool_roll_deg = (reverse.task.tool_roll_deg - 180 + 180) % 360 - 180

    forward_seam = WorkpieceObject(forward).seam(np.zeros(3), np.eye(3))
    reverse_seam = WorkpieceObject(reverse).seam(np.zeros(3), np.eye(3))
    forward_expert = ExpertTrajectory.__new__(ExpertTrajectory)
    reverse_expert = ExpertTrajectory.__new__(ExpertTrajectory)
    forward_expert.config = forward
    reverse_expert.config = reverse
    for progress in np.linspace(0, 1, 9):
        forward_frame = forward_seam.sample(progress)
        reverse_frame = reverse_seam.sample(1 - progress)
        np.testing.assert_allclose(forward_frame.position, reverse_frame.position, atol=1e-9)
        np.testing.assert_allclose(
            forward_expert.approach_direction(forward_frame),
            reverse_expert.approach_direction(reverse_frame),
            atol=1e-9,
        )
        forward_rotation = quaternion_to_matrix(
            forward_expert.geometric_welding_orientation(forward_frame)
        )
        reverse_rotation = quaternion_to_matrix(
            reverse_expert.geometric_welding_orientation(reverse_frame)
        )
        np.testing.assert_allclose(forward_rotation, reverse_rotation, atol=1e-9)


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/default.yaml",
        "configs/pipe_bottom.yaml",
        "configs/pipe_top.yaml",
        "configs/curve_plate.yaml",
        "configs/trihedral_horizontal.yaml",
        "configs/trihedral_vertical.yaml",
    ],
)
def test_workpiece_randomization_stays_on_table_and_uses_plausible_appearance(
    config_path: str,
) -> None:
    """扩大 XY 后工件仍完整落在桌上，金属和场景随机化保持在受控范围。"""
    config = AppConfig.load(config_path)
    simulation = WeldingEnv(config, camera_observations=False)
    try:
        simulation.randomize_workpiece(np.random.default_rng(17))
        position = simulation.mj_model.body_pos[simulation.workpiece_id]
        center = np.asarray(config.scene.table_center_m)
        half = np.asarray(config.scene.table_half_size_m)
        radius = simulation.workpiece.horizontal_radius
        assert np.all(position[:2] - radius >= center[:2] - half[:2])
        assert np.all(position[:2] + radius <= center[:2] + half[:2])
        table_top = center[2] + half[2]
        assert position[2] + simulation.workpiece.bottom_offset[2] >= table_top - 1e-9
        colors = simulation.mj_model.geom_rgba[simulation.workpiece_visual_geom_ids, :3]
        if config.scene.pipe_top_calibrated:
            # 实拍氧化管壁的蓝通道较暗，钢板应始终比圆管亮。
            assert np.all((colors >= 0.075) & (colors <= 0.55))
            assert colors[0].min() > colors[1:].max()
        else:
            assert np.all((colors >= 0.18) & (colors <= 0.72))
        assert simulation.scene_randomization_parameters["light_scale"] >= 0.75
        assert simulation.scene_randomization_parameters["light_scale"] <= 1.25
        assert 1 <= simulation.scene_randomization_parameters["light_count"] <= 2
    finally:
        simulation.close()


def test_lighting_randomizes_count_and_downward_direction() -> None:
    """顶灯数量和角度应变化，同时始终向下照射工作台。"""
    config = AppConfig.load("configs/default.yaml")
    simulation = WeldingEnv(config, camera_observations=False)
    counts: set[int] = set()
    directions: set[tuple[float, ...]] = set()
    try:
        for seed in range(12):
            simulation.randomize_appearance(np.random.default_rng(seed))
            parameters = simulation.scene_randomization_parameters
            counts.add(parameters["light_count"])
            directions.add(tuple(np.round(simulation.mj_model.light_dir.ravel(), 5)))
            np.testing.assert_allclose(
                np.linalg.norm(simulation.mj_model.light_dir, axis=1), 1.0, atol=1e-7
            )
            assert np.all(simulation.mj_model.light_dir[:, 2] <= -np.sin(np.radians(45)))
            assert np.count_nonzero(simulation.mj_model.light_active) == parameters["light_count"]
        assert counts == {1, 2}
        assert len(directions) == 12
    finally:
        simulation.close()


def test_task_parameters_change_once_per_ten_episode_indices() -> None:
    """同组任务参数应完全相同，跨组则重新确定性采样。"""
    config = AppConfig.load("configs/pipe_bottom.yaml")
    first_group = [sample_episode_task_config(config, index) for index in range(10)]
    second_group = sample_episode_task_config(config, 10)
    first_parameters = first_group[0].task

    assert all(sample.task == first_parameters for sample in first_group)
    assert second_group.task != first_parameters
    assert all(sample.task.instruction == config.task.instruction for sample in first_group)


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/default.yaml",
        "configs/pipe_bottom.yaml",
        "configs/pipe_top.yaml",
        "configs/curve_plate.yaml",
        "configs/trihedral_horizontal.yaml",
        "configs/trihedral_vertical.yaml",
    ],
)
def test_rollout_task_groups_cover_both_directions(config_path: str) -> None:
    """默认五条 rollout 应以两条一组稳定覆盖正反方向。"""
    config = AppConfig.load(config_path)
    samples = [
        sample_grouped_task_config(
            config,
            episode,
            config.deployment.seed,
            config.deployment.task_group_size,
            config.deployment.balance_directions,
        )
        for episode in range(5)
    ]
    assert [sample.task.direction for sample in samples] == [
        "forward",
        "forward",
        "reverse",
        "reverse",
        "forward",
    ]
    assert samples[0].task == samples[1].task
    assert samples[2].task == samples[3].task


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/default.yaml",
        "configs/pipe_bottom.yaml",
        "configs/pipe_top.yaml",
        "configs/curve_plate.yaml",
        "configs/trihedral_horizontal.yaml",
        "configs/trihedral_vertical.yaml",
    ],
)
def test_randomized_task_and_workpiece_are_jointly_rejected_until_reachable(
    config_path: str,
) -> None:
    """每类任务都应能在采样上限内获得无碰撞 staging 姿态。"""
    config = sample_episode_task_config(AppConfig.load(config_path), 0)
    rng = np.random.default_rng(config.collection.seed)
    simulation = WeldingEnv(config, camera_observations=False, ignore_done=True)
    try:
        _, residual, attempts = sample_collision_free_task(simulation, config, rng)
        assert attempts <= config.randomization.max_sampling_attempts
        assert residual < 0.005
        assert not simulation.collision
    finally:
        simulation.close()


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/default.yaml",
        "configs/pipe_bottom.yaml",
        "configs/pipe_top.yaml",
        "configs/curve_plate.yaml",
        "configs/trihedral_horizontal.yaml",
        "configs/trihedral_vertical.yaml",
    ],
)
def test_randomized_episode_has_continuous_collision_free_joint_plan(config_path: str) -> None:
    """每种任务都应在录制前获得连续、无碰撞且可达的完整关节轨迹。"""
    config = sample_episode_task_config(AppConfig.load(config_path), 0)
    simulation = WeldingEnv(config, camera_observations=False, ignore_done=True)
    try:
        sample = sample_feasible_trajectory(
            simulation,
            config,
            np.random.default_rng(config.collection.seed),
        )
        assert sample.planning_max_ik_residual_m <= 0.005
        assert sample.motion_sampling_attempts <= config.randomization.max_sampling_attempts
        assert len(sample.expert.frames) == len(sample.joint_trajectory)
    finally:
        simulation.close()


@pytest.mark.parametrize("config_path", ["configs/pipe_bottom.yaml", "configs/pipe_top.yaml"])
def test_pipe_workpiece_exposes_reachable_circular_seam(config_path: str) -> None:
    """上下圆弧应共用接口，并按配置生成连续焊枪姿态。"""
    config = AppConfig.load(config_path)
    simulation = WeldingEnv(config, camera_observations=False, ignore_done=True)
    try:
        seam, residual = stage_for_task(simulation, config)
        assert isinstance(seam, CircularSeamPath)
        assert seam.is_closed == (config.task.seam_id == "pipe_top")
        assert residual < 0.005
        assert seam.length_m == pytest.approx(
            np.radians(config.task.arc_sweep_deg) * seam.effective_radius_m
        )
        expert = ExpertTrajectory(config, simulation.tcp_pose(), seam)
        track = [frame for frame in expert.frames if frame.phase.value == "track"]
        start_rotation = quaternion_to_matrix(expert.welding_quaternion)
        end_rotation = quaternion_to_matrix(track[-1].pose.quaternion_wxyz)
        if config.task.orientation_follow_ratio == 0:
            np.testing.assert_allclose(start_rotation, end_rotation, atol=1e-7)
        elif abs(config.task.arc_sweep_deg) < 360:
            assert not np.allclose(start_rotation, end_rotation)
        if config.task.seam_id == "pipe_top":
            assert config.task.arc_sweep_deg == 360
            np.testing.assert_allclose(seam.start.position, seam.end.position, atol=1e-7)
        for frame in expert.frames:
            action = np.concatenate([frame.pose.position, frame.pose.quaternion_wxyz])
            *_, info = simulation.step(action)
            assert info["ik_residual_m"] < 0.005
            assert not info["collision_pairs"]
        wall_positions = [
            simulation.mj_model.geom(f"pipe_wall_{index:02d}").pos[:2]
            for index in range(config.workpiece.pipe_segments)
        ]
        radii = np.linalg.norm(wall_positions, axis=1)
        assert np.min(radii) > config.workpiece.pipe_wall_thickness_m
    finally:
        simulation.close()


def test_curve_plate_exposes_arc_length_parameterized_fixed_orientation_seam() -> None:
    """曲线焊缝应按弧长采样，且专家跟踪阶段姿态保持不变。"""
    config = sample_episode_task_config(AppConfig.load("configs/curve_plate.yaml"), 0)
    simulation = WeldingEnv(config, camera_observations=False)
    try:
        seam = simulation.active_seam()
        assert isinstance(seam, SinusoidalSeamPath)
        plate_visual = simulation.mj_model.geom("curve_plate_visual")
        assert simulation.mj_model.geom_contype[plate_visual.id] == 0
        curve_geom = simulation.mj_model.geom("weld_seam_curve_seam_000")
        assert simulation.mj_model.geom_contype[curve_geom.id] == 0
        assert curve_geom.rgba[3] == 1
        np.testing.assert_allclose(curve_geom.rgba, SEAM_PENDING_RGBA)
        frames = [seam.sample(progress) for progress in np.linspace(0, 1, 21)]
        distances = [
            np.linalg.norm(second.position - first.position) for first, second in pairwise(frames)
        ]
        assert max(distances) / min(distances) < 1.05
        assert all(frame.normal[2] > 0.98 for frame in frames)
        assert seam.project(frames[8].position).progress == pytest.approx(0.4, abs=0.002)

        expert = ExpertTrajectory(config, simulation.tcp_pose(), seam)
        track = [frame for frame in expert.frames if frame.phase.value == "track"]
        quaternions = np.asarray([frame.pose.quaternion_wxyz for frame in track])
        np.testing.assert_allclose(quaternions, np.tile(quaternions[0], (len(track), 1)), atol=1e-7)
    finally:
        simulation.close()


def test_curve_task_randomizes_function_amplitude_and_frequency_by_group() -> None:
    """平板曲线类型、振幅和频率应按任务组变化并保持量化。"""
    config = AppConfig.load("configs/curve_plate.yaml")
    samples = [sample_episode_task_config(config, index * 10) for index in range(20)]

    assert {sample.task.curve_kind for sample in samples} == {"sine", "cosine"}
    assert all(0.010 <= sample.task.curve_amplitude_m <= 0.030 for sample in samples)
    assert all(1.0 <= sample.task.curve_frequency <= 2.0 for sample in samples)
    assert all(
        round(sample.task.curve_amplitude_m, 3) == sample.task.curve_amplitude_m
        for sample in samples
    )
    assert all(
        round(sample.task.curve_frequency, 2) == sample.task.curve_frequency for sample in samples
    )
    assert all(sample.task.instruction == config.task.instruction for sample in samples)


def test_trihedral_workpiece_exposes_three_seams_and_moderate_randomness() -> None:
    """三面角应显示三条焊道，并以竖直焊缝作为当前可执行任务。"""
    base = AppConfig.load("configs/trihedral_vertical.yaml")
    samples = [sample_episode_task_config(base, index * 10) for index in range(8)]
    for sample in samples:
        assert abs(sample.task.seam_length_m - base.task.seam_length_m) <= 0.0101
        assert sample.task.seam_length_m == round(sample.task.seam_length_m, 3)
        for name in (
            "trihedral_floor_size_m",
            "trihedral_wall_x_size_m",
            "trihedral_wall_y_size_m",
        ):
            actual = np.asarray(getattr(sample.workpiece, name))
            nominal = np.asarray(getattr(base.workpiece, name))
            assert np.max(np.abs(actual - nominal)) <= 0.0081

    config = samples[0]
    simulation = WeldingEnv(config, camera_observations=False, ignore_done=True)
    try:
        seam = simulation.active_seam()
        assert isinstance(seam, StraightSeamPath)
        assert seam.seam_id == "vertical_corner"
        assert seam.tangent[2] > 0.999
        assert abs(seam.normal[2]) < 1e-7
        assert seam.length_m == pytest.approx(config.task.seam_length_m)
        for name in ("weld_seam_horizontal_pair_000", "weld_seam_vertical_corner_000"):
            geom = simulation.mj_model.geom(name)
            assert simulation.mj_model.geom_contype[geom.id] == 0
    finally:
        simulation.close()


def test_trihedral_horizontal_expert_tracks_both_lines_without_reapproach() -> None:
    """水平专家应从 X 侧外端经连续圆角一次运行到 Y 侧外端。"""
    base = AppConfig.load("configs/trihedral_horizontal.yaml")
    sampled_lengths = {
        sample_episode_task_config(base, index * 10).task.seam_length_m for index in range(8)
    }
    assert len(sampled_lengths) > 1
    assert all(abs(length - base.task.seam_length_m) <= 0.0101 for length in sampled_lengths)

    simulation = WeldingEnv(base, camera_observations=False, ignore_done=True)
    try:
        seam = simulation.active_seam()
        assert isinstance(seam, RoundedCornerSeamPath)
        assert seam.seam_id == "horizontal_pair"
        assert seam.start.tangent[0] < -0.999
        assert seam.end.tangent[1] > 0.999
        assert seam.sample(0.5).tangent[:2] == pytest.approx([-np.sqrt(0.5), np.sqrt(0.5)])
        for progress in np.linspace(0, 1, 9):
            frame = seam.sample(float(progress))
            projection = seam.project(frame.position, float(progress))
            assert projection.progress == pytest.approx(progress)
            assert projection.distance_m < 1e-9

        expert = ExpertTrajectory(base, simulation.tcp_pose(), seam)
        phases = [frame.phase.value for frame in expert.frames]
        transitions = list(pairwise(phases))
        assert (
            sum(current != "track" and following == "track" for current, following in transitions)
            == 1
        )
        assert (
            sum(current == "track" and following == "retreat" for current, following in transitions)
            == 1
        )
    finally:
        simulation.close()


@pytest.mark.parametrize(
    ("config_path", "seam_ids"),
    [
        ("configs/pipe_bottom.yaml", ("pipe_bottom", "pipe_top")),
        ("configs/deploy/smolvla_pipe_top.yaml", ("pipe_bottom", "pipe_top")),
        (
            "configs/trihedral_horizontal.yaml",
            ("horizontal_pair", "vertical_corner"),
        ),
        (
            "configs/trihedral_vertical.yaml",
            ("horizontal_pair", "vertical_corner"),
        ),
    ],
)
def test_shared_workpiece_displays_every_task_seam(
    config_path: str,
    seam_ids: tuple[str, ...],
) -> None:
    """共享工件在任一任务下都应显示全部候选黑色焊缝。"""
    simulation = WeldingEnv(AppConfig.load(config_path), camera_observations=False)
    try:
        names = simulation.workpiece.weld_visual_names
        assert all(
            any(name.startswith(f"weld_seam_{seam_id}_") for name in names) for seam_id in seam_ids
        )
        colors = simulation.mj_model.geom_rgba[simulation.weld_visual_geom_ids]
        np.testing.assert_allclose(colors, np.tile(SEAM_PENDING_RGBA, (len(colors), 1)))
    finally:
        simulation.close()


def test_weld_visuals_turn_white_near_tcp_and_reset_to_black() -> None:
    """TCP 经过目标焊缝后仅该任务分段变白，环境重置后恢复全黑。"""
    config = AppConfig.load("configs/trihedral_horizontal.yaml")
    simulation = WeldingEnv(config, camera_observations=False, ignore_done=True)
    try:
        horizontal = np.asarray(
            [
                simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in simulation.workpiece.weld_visual_names
                if name.startswith("weld_seam_horizontal_pair_")
            ]
        )
        vertical = np.asarray(
            [
                simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in simulation.workpiece.weld_visual_names
                if name.startswith("weld_seam_vertical_corner_")
            ]
        )
        seam = simulation.active_seam()
        for progress in np.linspace(0, 1, 201):
            simulation.update_weld_visuals(seam.sample(float(progress)).position)

        np.testing.assert_allclose(
            simulation.mj_model.geom_rgba[horizontal],
            np.tile(SEAM_WELDED_RGBA, (len(horizontal), 1)),
        )
        np.testing.assert_allclose(
            simulation.mj_model.geom_rgba[vertical],
            np.tile(SEAM_PENDING_RGBA, (len(vertical), 1)),
        )
        visual_length = float(np.sum(2 * simulation.mj_model.geom_size[horizontal, 1]))
        expected_length = 2 * config.task.seam_length_m
        assert visual_length == pytest.approx(expected_length, rel=0.002)

        simulation.reset()
        colors = simulation.mj_model.geom_rgba[simulation.weld_visual_geom_ids]
        np.testing.assert_allclose(colors, np.tile(SEAM_PENDING_RGBA, (len(colors), 1)))
    finally:
        simulation.close()


def test_weld_visuals_use_true_seam_coverage_instead_of_render_offset() -> None:
    """覆盖容差内的 TCP 应标白真实焊缝，不受显示线法向偏移影响。"""
    config = AppConfig.load("configs/default.yaml")
    simulation = WeldingEnv(config, camera_observations=False, ignore_done=True)
    try:
        seam = simulation.active_seam()
        offset_m = 0.8 * config.evaluation.coverage_tolerance_m
        for progress in np.linspace(0, 1, 201):
            frame = seam.sample(float(progress))
            simulation.update_weld_visuals(frame.position + offset_m * frame.normal)

        colors = simulation.mj_model.geom_rgba[simulation.weld_visual_geom_ids]
        np.testing.assert_allclose(
            colors,
            np.tile(SEAM_WELDED_RGBA, (len(colors), 1)),
        )

        simulation.reset_weld_visuals()
        far_offset_m = 1.2 * max(
            config.task.weld_success_distance_m,
            config.evaluation.coverage_tolerance_m,
        )
        for progress in np.linspace(0, 1, 201):
            frame = seam.sample(float(progress))
            simulation.update_weld_visuals(frame.position + far_offset_m * frame.normal)
        colors = simulation.mj_model.geom_rgba[simulation.weld_visual_geom_ids]
        np.testing.assert_allclose(
            colors,
            np.tile(SEAM_PENDING_RGBA, (len(colors), 1)),
        )
    finally:
        simulation.close()


def test_trihedral_horizontal_expert_execution_passes_quality_gate() -> None:
    """水平转角的实际控制轨迹应通过数据采集使用的质量门槛。"""
    base = AppConfig.load("configs/trihedral_horizontal.yaml")
    config = sample_episode_task_config(base, 0)
    seed = config.collection.seed
    simulation = WeldingEnv(config, seed, camera_observations=False, ignore_done=True)
    try:
        sample = sample_feasible_trajectory(simulation, config, np.random.default_rng(seed))
        phases: list[str] = []
        cross_track: list[float] = []
        orientation: list[float] = []
        progress: list[float] = []
        collisions: list[bool] = []
        collision_pairs: list[str] = []
        ik_residuals: list[float] = []
        for frame in sample.expert.frames:
            action = np.concatenate([frame.pose.position, frame.pose.quaternion_wxyz])
            _, _, _, info = simulation.step(action)
            state = simulation.state()
            phases.append(frame.phase.value)
            cross_track.append(
                sample.seam.project(state.tcp.position, frame.seam_progress).distance_m
            )
            orientation.append(
                float(
                    np.degrees(
                        np.linalg.norm(
                            rotation_error(
                                frame.pose.quaternion_wxyz,
                                state.tcp.quaternion_wxyz,
                            )
                        )
                    )
                )
            )
            progress.append(frame.seam_progress)
            collisions.append(bool(info["collision"]))
            collision_pairs.append(
                "|".join(f"{first}:{second}" for first, second in info["collision_pairs"])
            )
            ik_residuals.append(float(info["ik_residual_m"]))

        report = report_from_arrays(
            {
                "phase": np.asarray(phases),
                "cross_track_error": np.asarray(cross_track),
                "orientation_error_deg": np.asarray(orientation),
                "seam_progress": np.asarray(progress),
                "collision": np.asarray(collisions),
                "collision_pairs": np.asarray(collision_pairs),
                "ik_residual": np.asarray(ik_residuals),
            },
            config.quality,
            recovery=False,
        )
        assert report.valid, report.as_dict()
        active_visuals = np.asarray(
            [
                simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in simulation.workpiece.weld_visual_names
                if name.startswith("weld_seam_horizontal_pair_")
            ]
        )
        np.testing.assert_allclose(
            simulation.mj_model.geom_rgba[active_visuals],
            np.tile(SEAM_WELDED_RGBA, (len(active_visuals), 1)),
        )
    finally:
        simulation.close()


def test_expert_uses_independent_phase_speeds() -> None:
    """接近阶段的参考位移应明显大于低速焊接阶段。"""
    config = AppConfig.load("configs/pipe_bottom.yaml")
    simulation = WeldingEnv(config, camera_observations=False)
    try:
        seam, _ = stage_for_task(simulation, config)
        frames = ExpertTrajectory(config, simulation.tcp_pose(), seam).frames
        displacements: dict[str, list[float]] = {"approach": [], "track": [], "retreat": []}
        for previous, current in pairwise(frames):
            if previous.phase != current.phase:
                continue
            displacement = float(np.linalg.norm(current.pose.position - previous.pose.position))
            if displacement > 1e-9:
                displacements[current.phase.value].append(displacement)
        approach_step = float(np.median(displacements["approach"]))
        track_step = float(np.median(displacements["track"]))
        assert approach_step > 10 * track_step
        assert approach_step == pytest.approx(
            config.task.approach_speed_mps / config.timing.policy_hz,
            rel=0.05,
        )
        assert track_step == pytest.approx(
            config.task.speed_mps / config.timing.policy_hz,
            rel=0.05,
        )
    finally:
        simulation.close()


def test_initial_joint_randomization_is_bounded_and_collision_free() -> None:
    config = AppConfig.load("configs/default.yaml")
    simulation = WeldingEnv(config)
    try:
        rng = np.random.default_rng(11)
        sample_collision_free_task(simulation, config, rng)
        offset, attempts = simulation.randomize_joint_position(
            rng, config.randomization.joint_degs, config.randomization.max_sampling_attempts
        )
        joint1_deg = np.degrees(simulation.mj_data.qpos[simulation.qpos_ids][0])
        assert attempts <= config.randomization.max_sampling_attempts
        assert np.any(np.abs(offset) > 5)
        assert config.randomization.initial_joint1_range_deg[0] <= joint1_deg
        assert joint1_deg <= config.randomization.initial_joint1_range_deg[1]
        assert np.all(np.abs(offset[1:]) <= config.randomization.joint_degs[1:])
        assert not simulation.collision
    finally:
        simulation.close()


def test_expert_settles_at_seam_start_before_tracking() -> None:
    """起焊前应短暂停稳，避免控制滞后污染第一段焊缝。"""
    config = AppConfig.load("configs/default.yaml")
    simulation = WeldingEnv(config, camera_observations=False)
    try:
        seam, _ = stage_for_task(simulation, config)
        frames = ExpertTrajectory(config, simulation.tcp_pose(), seam).frames
        first_track = next(
            index for index, frame in enumerate(frames) if frame.phase.value == "track"
        )
        settle = frames[first_track - round(0.25 * config.timing.policy_hz) : first_track]

        assert len(settle) == round(0.25 * config.timing.policy_hz)
        assert all(frame.phase.value == "approach" for frame in settle)
        assert all(np.allclose(frame.pose.position, seam.start.position) for frame in settle)
    finally:
        simulation.close()


def test_l_joint_group_27_has_reachable_staging_pose() -> None:
    """L 型宽随机位姿应通过拒绝采样找到可达的双向预置姿态。"""
    base = AppConfig.load("configs/default.yaml")
    config = sample_episode_task_config(base, 270)
    seed = base.collection.seed + 270
    simulation = WeldingEnv(config, seed, camera_observations=False)
    try:
        _, residual, attempts = sample_collision_free_task(
            simulation,
            config,
            np.random.default_rng(seed),
        )
        assert attempts <= config.randomization.max_sampling_attempts
        assert residual <= 0.005
    finally:
        simulation.close()


def test_pipe_bottom_reverse_group_has_continuous_plan() -> None:
    """反向圆弧应补偿焊枪姿态，并通过完整连续轨迹预检。"""
    base = AppConfig.load("configs/pipe_bottom.yaml")
    base.collection.seed = 20260823
    base.randomization.task_group_size = 10
    base.randomization.reverse_probability = 1.0
    config = sample_episode_task_config(base, 0)
    simulation = WeldingEnv(config, camera_observations=False, ignore_done=True)
    try:
        sample = sample_feasible_trajectory(
            simulation,
            config,
            np.random.default_rng(base.collection.seed),
        )

        assert config.task.direction == "reverse"
        assert config.task.travel_angle_deg < 0
        assert config.task.tool_roll_deg > 150
        assert sample.planning_max_ik_residual_m <= 0.005
    finally:
        simulation.close()


def test_pipe_top_reverse_group_has_continuous_plan() -> None:
    """上圆整周反向任务应保持等价焊枪姿态，并通过连续轨迹预检。"""
    base = AppConfig.load("configs/pipe_top.yaml")
    base.collection.seed = 20260823
    base.randomization.task_group_size = 10
    base.randomization.reverse_probability = 1.0
    config = sample_episode_task_config(base, 0)

    assert config.task.direction == "reverse"
    assert config.task.travel_angle_deg == 0
    assert config.task.fixed_tcp_rpy_deg is not None

    simulation = WeldingEnv(config, camera_observations=False, ignore_done=True)
    try:
        sample = sample_feasible_trajectory(
            simulation,
            config,
            np.random.default_rng(base.collection.seed),
        )
        assert sample.planning_max_ik_residual_m <= 0.005
    finally:
        simulation.close()
