"""Elfin5-Pro v3 焊接仿真环境核心回归测试。"""

from itertools import pairwise

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.geometry import rotation_error
from welding_path_vla.evaluation.trajectory_metrics import report_from_arrays
from welding_path_vla.simulation import WeldingEnv
from welding_path_vla.simulation.models import (
    TCP,
    WORKPIECE_SPECS,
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
    stage_for_task,
)
from welding_path_vla.simulation.tasks import CircularSeamPath

V3_CONFIGS = (
    "configs/pipe_top.yaml",
    "configs/path_plate.yaml",
    "configs/trihedral_vertical_v3.yaml",
    "configs/square_v3.yaml",
)


def test_welding_env_forwards_configured_render_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """环境应把配置中的离屏渲染 GPU 编号透传给 robosuite。"""
    captured: dict[str, object] = {}

    def capture_init(self: object, **kwargs: object) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(MujocoEnv, "__init__", capture_init)
    config = AppConfig.load("configs/pipe_top.yaml")
    config.camera.render_gpu_device_id = 1
    WeldingEnv(config)
    assert captured["render_gpu_device_id"] == 1


def test_robosuite_reset_step_and_observations() -> None:
    """环境应遵循 robosuite 的 reset/step/observation 契约。"""
    config = AppConfig.load("configs/pipe_top.yaml")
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
        assert simulation.mj_data.time == pytest.approx(1.0 / config.timing.policy_hz)
        assert reward == 0.0
        assert not done
        assert info["collision"] is False
        assert info["joint_command"].shape == (6,)
    finally:
        simulation.close()


def test_v3_mujoco_model_and_cameras_load() -> None:
    """v3 机械臂、直探针 TCP、负载、光学平台与双相机应正确装配并渲染。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    config.camera.width = 64
    config.camera.height = 48
    simulation = WeldingEnv(config)
    try:
        assert simulation.mj_model.njnt == 6
        assert simulation.mj_model.nu == 6
        assert isinstance(simulation.robot_model, Elfin5ProRobotModel)
        assert isinstance(simulation.arena, WeldingArena)
        assert isinstance(simulation.workpiece, WorkpieceObject)
        assert set(WORKPIECE_SPECS) == {
            "pipe_on_plate",
            "flat_butt_plate",
            "t_gusset_corner",
            "square_tube_channel",
        }
        assert simulation.mj_model.body("tool_payload").mass[0] == pytest.approx(0.212)
        tcp_id = simulation.name_id(mujoco.mjtObj.mjOBJ_SITE, "tcp")
        np.testing.assert_allclose(simulation.mj_model.site_pos[tcp_id], TCP, atol=1e-6)
        expected_base_rotation = Rotation.from_euler("z", -90.0, degrees=True).as_matrix()
        np.testing.assert_allclose(simulation.base_rotation(), expected_base_rotation, atol=1e-7)
        wrist_id = simulation.name_id(mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        np.testing.assert_allclose(
            simulation.mj_model.cam_pos[wrist_id], config.camera.wrist_position_link6_m
        )
        assert not simulation.collision
        images = simulation.images_from_observation(simulation.observe())
        assert images["global"].shape == (48, 64, 3)
        assert images["wrist"].dtype == np.uint8
        assert images["global"].std() > 5.0
        assert images["wrist"].std() > 5.0
    finally:
        simulation.close()


def test_global_camera_is_fixed_across_episodes_and_moves_with_table() -> None:
    """工件随机化不改变全局相机外参；桌面整体平移时全局相机随桌面同步平移。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    simulation = WeldingEnv(config, camera_observations=False)
    try:
        camera_id = simulation.name_id(mujoco.mjtObj.mjOBJ_CAMERA, config.camera.global_name)
        table_id = simulation.name_id(mujoco.mjtObj.mjOBJ_BODY, "table_frame")
        position = simulation.mj_data.cam_xpos[camera_id].copy()
        rotation = simulation.mj_data.cam_xmat[camera_id].copy()
        for seed in range(6):
            simulation.randomize_workpiece(np.random.default_rng(seed))
            np.testing.assert_allclose(simulation.mj_data.cam_xpos[camera_id], position)
            np.testing.assert_allclose(simulation.mj_data.cam_xmat[camera_id], rotation)
        offset = np.array([0.12, -0.08, 0.05])
        simulation.mj_model.body_pos[table_id] += offset
        mujoco.mj_forward(simulation.mj_model, simulation.mj_data)
        np.testing.assert_allclose(simulation.mj_data.cam_xpos[camera_id], position + offset)
    finally:
        simulation.close()


def test_global_camera_exposure_and_wrist_mount_visibility() -> None:
    """全局图像亮度应处于可读范围，且腕部相机支架不应遮挡画面中心。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    config.camera.width = 160
    config.camera.height = 120
    simulation = WeldingEnv(config, seed=0)
    try:
        obs = simulation.reset(seed=0)
        luminance = obs["global_image"] @ np.array([0.2126, 0.7152, 0.0722])
        assert float(luminance.mean()) >= 80.0

        segmentation = simulation.robosuite_sim.render(
            camera_name=config.camera.wrist_name,
            width=config.camera.width,
            height=config.camera.height,
            segmentation=True,
        )[::-1]
        mount_ids = {
            simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("wrist_camera_standoff", "wrist_camera_bracket", "wrist_camera_body")
        }
        center = segmentation[20:100, 20:140]
        mount_mask = (center[..., 0] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(
            center[..., 1], list(mount_ids)
        )
        assert float(mount_mask.mean()) < 0.01
    finally:
        simulation.close()


def test_wrist_camera_table_brightness_remains_readable() -> None:
    """腕部视角中的拉丝不锈钢桌面应保持合理亮度，不过曝也不欠曝。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    config.camera.width = 160
    config.camera.height = 120
    simulation = WeldingEnv(config, seed=0)
    try:
        reference_joint_position = np.array(
            [1.914891, 0.429071, 2.304289, -0.651702, 0.621532, 1.219920]
        )
        simulation.set_joint_position(reference_joint_position)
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
        surface = luminance[table_mask]
        assert 125.0 <= float(surface.mean()) <= 185.0
        assert 175.0 <= float(np.percentile(surface, 95)) <= 248.0
        assert float(np.mean(surface >= 250)) < 0.04
    finally:
        simulation.close()


def test_stylus_body_and_tip_collisions_are_detected() -> None:
    """探针杆与探针尖深度穿透工件时均应触发有效碰撞。"""
    config = AppConfig.load("configs/path_plate.yaml")
    simulation = WeldingEnv(config, camera_observations=False)
    try:
        needle_id = simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, "torch_tube_1")
        tip_id = simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, "torch_tip")
        assert simulation.mj_model.geom_contype[needle_id] != 0
        assert simulation.mj_model.geom_contype[tip_id] != 0

        # 将平板移至探针杆侧方穿透位置，验证杆体碰撞检测。
        simulation.mj_model.body_pos[simulation.workpiece_id] = simulation.mj_data.geom_xpos[
            needle_id
        ] + np.array([0.02, 0.0, 0.0])
        mujoco.mj_forward(simulation.mj_model, simulation.mj_data)
        assert simulation.collision
        assert any("torch_tube_1" in pair for pair in simulation.collision_pairs)

        # 将平板抬至探针尖端深穿 2.5 mm，验证尖端深度碰撞检测。
        tip_pos = simulation.mj_data.site_xpos[simulation.tcp_id].copy()
        simulation.mj_model.body_pos[simulation.workpiece_id] = tip_pos + np.array(
            [0.02, 0.0, 0.002]
        )
        mujoco.mj_forward(simulation.mj_model, simulation.mj_data)
        assert simulation.collision
        assert any("torch_tip" in pair for pair in simulation.collision_pairs)

        # 验证高接触力浅穿透（刚体求解器把穿透压在 0.1 mm 以内但接触力远超 0.5 N）不能漏报。
        simulation.reset()
        tip_pos = simulation.mj_data.site_xpos[simulation.tcp_id].copy()
        plate_half_z = config.workpiece.flat_plate_size_m[2] / 2.0
        simulation.mj_model.body_pos[simulation.workpiece_id] = tip_pos + np.array(
            [0.025, 0.0, -plate_half_z - 0.001]
        )
        mujoco.mj_forward(simulation.mj_model, simulation.mj_data)
        push_pose = simulation.tcp_pose()
        push_pose.position[2] -= 0.008
        action = np.concatenate([push_pose.position, push_pose.quaternion_wxyz])
        _, _, _, info = simulation.step(action)
        assert info["collision"] is True
        assert any("torch_tip" in pair for pair in info["collision_pairs"])

        # 验证探针锥尖上段碰撞体（torch_tip_cone_*）与视觉外廓齐平，侧碰立即报错。
        cone_id = simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, "torch_tip_cone_0")
        assert simulation.mj_model.geom_contype[cone_id] != 0
        simulation.reset()
        simulation.mj_model.body_pos[simulation.workpiece_id] = simulation.mj_data.geom_xpos[
            cone_id
        ] + np.array([0.025, 0.0, 0.0])
        mujoco.mj_forward(simulation.mj_model, simulation.mj_data)
        assert simulation.collision
        assert any("torch_tip_cone_" in g for pair in simulation.collision_pairs for g in pair)

        # 验证手腕筒体碰撞体（elfin_link6_collision）已启用，手腕撞件能被及时拦截。
        wrist_col_id = simulation.name_id(mujoco.mjtObj.mjOBJ_GEOM, "elfin_link6_collision")
        assert simulation.mj_model.geom_contype[wrist_col_id] != 0
        simulation.reset()
        simulation.mj_model.body_pos[simulation.workpiece_id] = simulation.mj_data.geom_xpos[
            wrist_col_id
        ] + np.array([0.03, 0.0, 0.0])
        mujoco.mj_forward(simulation.mj_model, simulation.mj_data)
        assert simulation.collision
        assert any("elfin_link6_collision" in pair for pair in simulation.collision_pairs)
    finally:
        simulation.close()

    # 验证方管 90° 圆角拐角处焊道具备碰撞体（不漏拐角）。
    sq_cfg = AppConfig.load("configs/square_v3.yaml")
    sq_env = WeldingEnv(sq_cfg, camera_observations=False)
    try:
        weld_col_names = [
            mujoco.mj_id2name(sq_env.mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            for gid in sq_env.workpiece_geom_ids
            if sq_env.mj_model.geom_contype[gid] != 0
        ]
        assert sum(name.startswith("square_weld_col_") for name in weld_col_names) >= 20
    finally:
        sq_env.close()


@pytest.mark.parametrize("config_path", V3_CONFIGS)
def test_workpiece_randomization_bounds_and_scene_state_roundtrip(config_path: str) -> None:
    """四类 v3 工件随机化后应完整留在桌面上，且 scene_state 导出/恢复严格一致。"""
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
        params = simulation.scene_randomization_parameters
        assert 0.90 <= params["light_scale"] <= 1.10
        assert params["light_count"] == 2

        saved = simulation.scene_state()
        simulation.randomize_workpiece(np.random.default_rng(99))
        simulation.apply_scene_state(saved)
        np.testing.assert_allclose(
            simulation.mj_model.body_pos[simulation.workpiece_id],
            saved["workpiece"]["pose"]["position_m"],
        )
        np.testing.assert_allclose(
            simulation.mj_model.light_dir, saved["scene"]["lighting"]["direction"]
        )
    finally:
        simulation.close()


def test_lighting_randomizes_downward_direction() -> None:
    """顶灯方向应随种子变化，并始终保持向下照射光学平台。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    simulation = WeldingEnv(config, camera_observations=False)
    directions: set[tuple[float, ...]] = set()
    try:
        for seed in range(12):
            simulation.randomize_appearance(np.random.default_rng(seed))
            directions.add(tuple(np.round(simulation.mj_model.light_dir.ravel(), 5)))
            np.testing.assert_allclose(
                np.linalg.norm(simulation.mj_model.light_dir, axis=1), 1.0, atol=1e-7
            )
            assert np.all(simulation.mj_model.light_dir[:, 2] <= -np.sin(np.radians(45.0)))
        assert len(directions) == 12
    finally:
        simulation.close()


@pytest.mark.parametrize("config_path", V3_CONFIGS)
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
    assert [s.task.direction for s in samples] == [
        "forward",
        "forward",
        "reverse",
        "reverse",
        "forward",
    ]
    assert samples[0].task == samples[1].task
    assert samples[2].task == samples[3].task


@pytest.mark.parametrize("config_path", V3_CONFIGS)
def test_v3_tasks_have_continuous_collision_free_joint_plan(config_path: str) -> None:
    """四类 v3 任务在录制前均应获得连续、可达且无碰撞的完整关节轨迹。"""
    config = sample_episode_task_config(AppConfig.load(config_path), 0)
    simulation = WeldingEnv(config, camera_observations=False, ignore_done=True)
    try:
        sample = sample_feasible_trajectory(
            simulation, config, np.random.default_rng(config.collection.seed)
        )
        assert sample.planning_max_ik_residual_m <= 0.005
        assert sample.motion_sampling_attempts <= config.randomization.max_sampling_attempts
        assert len(sample.expert.frames) == len(sample.joint_trajectory)
    finally:
        simulation.close()


def test_pipe_top_execution_passes_quality_gate_and_phase_speeds() -> None:
    """v3 圆管整周轨迹应通过采集质量门槛，且接近速度显著高于跟踪速度。"""
    base = AppConfig.load("configs/pipe_top.yaml")
    config = sample_episode_task_config(base, 0)
    seed = config.collection.seed
    simulation = WeldingEnv(config, seed, camera_observations=False, ignore_done=True)
    try:
        sample = sample_feasible_trajectory(simulation, config, np.random.default_rng(seed))
        assert isinstance(sample.seam, CircularSeamPath)
        assert sample.seam.is_closed
        phases, cross_track, orientation, progress = [], [], [], []
        collisions, collision_pairs, ik_residuals = [], [], []
        for frame in sample.expert.frames:
            _, _, _, info = simulation.step(
                np.concatenate([frame.pose.position, frame.pose.quaternion_wxyz])
            )
            state = simulation.state()
            phases.append(frame.phase.value)
            cross_track.append(
                sample.seam.project(state.tcp.position, frame.seam_progress).distance_m
            )
            orientation.append(
                float(
                    np.degrees(
                        np.linalg.norm(
                            rotation_error(frame.pose.quaternion_wxyz, state.tcp.quaternion_wxyz)
                        )
                    )
                )
            )
            progress.append(frame.seam_progress)
            collisions.append(bool(info["collision"]))
            collision_pairs.append("|".join(f"{a}:{b}" for a, b in info["collision_pairs"]))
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

        # 验证接近段巡航位移明显大于跟踪段。
        disps: dict[str, list[float]] = {"approach": [], "track": [], "retreat": []}
        for prev, curr in pairwise(sample.expert.frames):
            if prev.phase == curr.phase:
                d = float(np.linalg.norm(curr.pose.position - prev.pose.position))
                if d > 1e-6:
                    disps[curr.phase.value].append(d)
        assert float(np.percentile(disps["approach"], 80)) > 2.5 * float(np.median(disps["track"]))
    finally:
        simulation.close()


def test_initial_joint_randomization_is_bounded_and_collision_free() -> None:
    """初始关节随机化应严格落在标称 (90,0,90,0,90,25)° ±10° 区间且无碰撞。"""
    config = AppConfig.load("configs/pipe_top.yaml")
    simulation = WeldingEnv(config, camera_observations=False)
    try:
        rng = np.random.default_rng(11)
        sample_collision_free_task(simulation, config, rng)
        offset, attempts = simulation.randomize_joint_position(
            rng, config.randomization.joint_degs, config.randomization.max_sampling_attempts
        )
        joint1_deg = np.degrees(simulation.mj_data.qpos[simulation.qpos_ids][0])
        assert attempts <= config.randomization.max_sampling_attempts
        assert config.randomization.initial_joint1_range_deg[0] <= joint1_deg
        assert joint1_deg <= config.randomization.initial_joint1_range_deg[1]
        assert np.all(np.abs(offset) <= np.asarray(config.randomization.joint_degs) + 1e-6)
        assert not simulation.collision
    finally:
        simulation.close()


def test_pipe_top_reverse_has_continuous_plan() -> None:
    """上圆整周反向任务应保持等价探针姿态并通过连续轨迹预检。"""
    base = AppConfig.load("configs/pipe_top.yaml")
    base.randomization.reverse_probability = 1.0
    config = sample_episode_task_config(base, 0)
    assert config.task.direction == "reverse"
    assert config.task.fixed_tcp_rpy_deg is not None
    simulation = WeldingEnv(config, camera_observations=False, ignore_done=True)
    try:
        sample = sample_feasible_trajectory(
            simulation, config, np.random.default_rng(base.collection.seed)
        )
        assert sample.planning_max_ik_residual_m <= 0.005
    finally:
        simulation.close()


def test_stage_for_task_succeeds_for_every_v3_workpiece() -> None:
    """所有 v3 工件在默认位置均可解出无碰撞空中预置姿态。"""
    for config_path in V3_CONFIGS:
        config = AppConfig.load(config_path)
        simulation = WeldingEnv(config, camera_observations=False)
        try:
            seam, residual = stage_for_task(simulation, config)
            assert residual < 0.005
            assert seam.length_m > 0.0
            assert not simulation.collision
        finally:
            simulation.close()


@pytest.mark.parametrize("config_path", V3_CONFIGS)
@pytest.mark.parametrize("entry_prob", [0.0, 1.0])
def test_recovery_pre_align_and_entry_recovery_are_collision_free(
    config_path: str, entry_prob: float
) -> None:
    """四类 v3 任务在起焊预对准（不降 Z 先横移）与入缝纠偏模式下均应连续无碰撞且通过质量门。"""
    base = AppConfig.load(config_path)
    base.randomization.recovery_probability = 1.0
    base.randomization.recovery_entry_probability = entry_prob
    config = sample_episode_task_config(base, 0)
    simulation = WeldingEnv(config, seed=77, camera_observations=False, ignore_done=True)
    try:
        sample = sample_feasible_trajectory(simulation, config, np.random.default_rng(77))
        assert sample.recovery is True
        expected_mode = "entry_recovery" if entry_prob == 1.0 else "pre_align"
        assert sample.expert.recovery_mode == expected_mode
        rec_frames = [f for f in sample.expert.frames if f.recovery]
        assert len(rec_frames) >= 8
        if expected_mode == "pre_align":
            # 预对准阶段严格不降 Z（末帧 Z >= 首帧 Z - 0.5 mm），先横移对齐再下探。
            assert rec_frames[-1].pose.position[2] >= rec_frames[0].pose.position[2] - 0.0005

        phases, cross_track, orientation, progress = [], [], [], []
        collisions, collision_pairs, ik_residuals, rec_flags = [], [], [], []
        for frame in sample.expert.frames:
            _, _, _, info = simulation.step(
                np.concatenate([frame.pose.position, frame.pose.quaternion_wxyz])
            )
            state = simulation.state()
            phases.append(frame.phase.value)
            cross_track.append(
                sample.seam.project(state.tcp.position, frame.seam_progress).distance_m
            )
            orientation.append(
                float(
                    np.degrees(
                        np.linalg.norm(
                            rotation_error(frame.pose.quaternion_wxyz, state.tcp.quaternion_wxyz)
                        )
                    )
                )
            )
            progress.append(frame.seam_progress)
            collisions.append(bool(info["collision"]))
            collision_pairs.append("|".join(f"{a}:{b}" for a, b in info["collision_pairs"]))
            ik_residuals.append(float(info["ik_residual_m"]))
            rec_flags.append(frame.recovery)

        report = report_from_arrays(
            {
                "phase": np.asarray(phases),
                "cross_track_error": np.asarray(cross_track),
                "orientation_error_deg": np.asarray(orientation),
                "seam_progress": np.asarray(progress),
                "collision": np.asarray(collisions),
                "collision_pairs": np.asarray(collision_pairs),
                "ik_residual": np.asarray(ik_residuals),
                "recovery_window": np.asarray(rec_flags),
            },
            config.quality,
            recovery=True,
        )
        assert report.valid, report.as_dict()
        assert report.status.value == "valid_recovery"
    finally:
        simulation.close()
