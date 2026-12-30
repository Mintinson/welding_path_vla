"""基于 robosuite 的 Elfin5-Pro v3 焊接仿真环境。"""

from __future__ import annotations

from collections import OrderedDict, deque
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.deployment_rules import (
    COMPLETION_DISTANCE_M,
    COMPLETION_PROGRESS_MIN,
)
from welding_path_vla.core.domain import Pose, RobotState
from welding_path_vla.core.geometry import (
    matrix_to_quaternion,
    quaternion_to_matrix,
    rotation_error,
    yaw_degrees_to_matrix,
)
from welding_path_vla.simulation.appearance import (
    apply_scene_state,
    export_scene_state,
    randomize_scene_appearance,
)
from welding_path_vla.simulation.camera_effects import CameraDelayModel, CameraEffects
from welding_path_vla.simulation.models import (
    WORKPIECE_MATERIAL,
    Elfin5ProRobotModel,
    SteelTable,
    WeldingArena,
    WorkpieceObject,
    calibrate_robot,
    calibrate_station,
    init_all_metal_textures,
    update_wrist_cable,
)
from welding_path_vla.simulation.robosuite_compat import (
    MujocoEnv,
    Observable,
    Task,
    register_env,
    sensor,
)
from welding_path_vla.simulation.tasks import SeamPath


class WeldingEnv(MujocoEnv):
    """Elfin5-Pro v3 焊接工位的 robosuite 环境。

    环境采用 600 Hz 物理仿真、120 Hz 阻尼最小二乘 IK 控制与 20 Hz 策略步进，
    支持双相机独立 600 Hz 时序延迟回溯、动态光学平台反射与非碰撞三维腕部线缆。
    动作格式为世界坐标系绝对 TCP 位姿 ``[x, y, z, qw, qx, qy, qz]``。
    """

    joint_names = tuple(f"elfin_joint{index}" for index in range(1, 7))
    motor_names = tuple(f"motor{index}" for index in range(1, 7))

    def __init__(
        self,
        config: AppConfig,
        seed: int | None = None,
        camera_observations: bool = True,
        ignore_done: bool = False,
    ) -> None:
        """创建焊接环境并初始化 robosuite 生命周期。"""
        self.config = config
        self.camera_observations = camera_observations
        self.steel_table: SteelTable | None = None
        self.camera_delay = CameraDelayModel(config)
        self.camera_effects = CameraEffects(config)
        self.qpos_history: deque[np.ndarray] = deque(
            maxlen=max(1, self.camera_delay.max_delay_steps + 1)
        )
        self.last_camera_delays_ms: dict[str, float] = {}
        self.camera_delay_params: dict[str, Any] = {}
        self.camera_effect_params: dict[str, Any] = {}
        self.has_pendant: bool = True
        self.table_lighting_scale: float = 1.0
        self.table_lighting_tint: list[float] = [1.0, 1.0, 1.0]
        self.last_collision_pairs: tuple[tuple[str, str], ...] = ()
        self.last_joint_command = np.radians(config.robot.initial_joint_deg)
        self.last_ik_residual = float("nan")
        self.target_pose: Pose | None = None
        self.policy_physics_step = 0
        self.control_index = 0
        self.seam_progress_hint = 0.0
        self.observed_contacts: set[tuple[str, str]] = set()
        super().__init__(
            has_renderer=False,
            has_offscreen_renderer=camera_observations,
            render_camera=config.camera.global_name,
            render_gpu_device_id=config.camera.render_gpu_device_id,
            render_collision_mesh=False,
            render_visual_mesh=True,
            control_freq=config.timing.policy_hz,
            horizon=config.deployment.max_steps,
            ignore_done=ignore_done,
            hard_reset=False,
            renderer="mujoco",
            seed=seed,
        )

    @property
    def robosuite_sim(self) -> Any:
        """返回 robosuite 的 MuJoCo 运行时包装器。"""
        return self.sim

    @property
    def mj_model(self) -> mujoco.MjModel:
        """返回底层 ``MjModel``。"""
        return self.robosuite_sim.model._model

    @property
    def mj_data(self) -> mujoco.MjData:
        """返回底层 ``MjData``。"""
        return self.robosuite_sim.data._data

    @property
    def action_dim(self) -> int:
        """返回绝对 TCP 位姿动作维数。"""
        return 7

    @property
    def action_spec(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 ``[位置, wxyz 四元数]`` 的数值范围。"""
        low = np.array([-np.inf, -np.inf, -np.inf, -1, -1, -1, -1], dtype=np.float64)
        high = np.array([np.inf, np.inf, np.inf, 1, 1, 1, 1], dtype=np.float64)
        return low, high

    def initialize_time(self, control_freq: float) -> None:
        """按实例配置初始化物理与策略步长，避免修改进程级全局常量。"""
        self.cur_time = 0
        self.model_timestep = 1.0 / self.config.timing.physics_hz
        self.control_freq = control_freq
        self.control_timestep = 1.0 / control_freq

    def _load_model(self) -> None:
        """组装机器人、Arena 与工件，并应用 v3 实机末端与工位标定。"""
        self.robot_model = Elfin5ProRobotModel(self.config)
        self.arena = WeldingArena(self.config)
        self.workpiece = WorkpieceObject(self.config)
        self.model = Task(self.arena, self.robot_model, self.workpiece)
        self.arena.apply_headlight(self.model.root)
        calibrate_robot(self.model.root, self.config)
        calibrate_station(self.model.root, self.config)

    def _initialize_sim(self, xml_string=None) -> None:
        """在离屏渲染上下文创建前一次性烘焙所有程序化金属与工件纹理。"""
        super()._initialize_sim(xml_string)
        init_all_metal_textures(self.mj_model)
        if self.camera_observations:
            self.steel_table = SteelTable(self.mj_model)

    def _setup_references(self) -> None:
        """缓存关节、执行器、TCP、工件、光照与示教器的 MuJoCo 索引及标称值。"""
        super()._setup_references()
        self.mj_model.opt.timestep = 1.0 / self.config.timing.physics_hz
        self.tcp_id = self.name_id(mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.workpiece_id = self.name_id(mujoco.mjtObj.mjOBJ_BODY, "workpiece")
        self.torch_tip_id = self.name_id(mujoco.mjtObj.mjOBJ_GEOM, "torch_tip")
        self.workpiece_geom_ids = {
            gid
            for gid in range(self.mj_model.ngeom)
            if self.mj_model.geom_bodyid[gid] == self.workpiece_id
        }
        self.workpiece_visual_geom_ids = np.asarray(
            [
                gid
                for gid in self.workpiece_geom_ids
                if (self.mj_model.geom(gid).name or "").endswith("_visual")
            ],
            dtype=np.int32,
        )
        if not hasattr(self, "nominal_workpiece_rgb"):
            self.nominal_workpiece_rgb = self.mj_model.geom_rgba[
                self.workpiece_visual_geom_ids, :3
            ].copy()
        self.pendant_id = self.name_id(mujoco.mjtObj.mjOBJ_BODY, "teach_pendant")
        self.nominal_pendant_pos = self.mj_model.body_pos[self.pendant_id].copy()
        self.table_visual_id = self.name_id(mujoco.mjtObj.mjOBJ_GEOM, "table")
        self.floor_visual_id = self.name_id(mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.nominal_table_rgba = self.mj_model.geom_rgba[self.table_visual_id].copy()
        self.nominal_floor_rgba = self.mj_model.geom_rgba[self.floor_visual_id].copy()
        self.nominal_light_diffuse = self.mj_model.light_diffuse.copy()
        self.nominal_light_pos = self.mj_model.light_pos.copy()
        self.nominal_light_dir = self.mj_model.light_dir.copy()
        self.nominal_headlight_ambient = self.mj_model.vis.headlight.ambient.copy()
        self.nominal_headlight_diffuse = self.mj_model.vis.headlight.diffuse.copy()
        self.workpiece_material_id = self.name_id(mujoco.mjtObj.mjOBJ_MATERIAL, WORKPIECE_MATERIAL)
        self.scene_randomization_parameters: dict[str, Any] = {}
        self.joint_ids = [self.name_id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self.qpos_ids = [int(self.mj_model.jnt_qposadr[jid]) for jid in self.joint_ids]
        self.dof_ids = [int(self.mj_model.jnt_dofadr[jid]) for jid in self.joint_ids]
        self.joint_ranges = self.mj_model.jnt_range[self.joint_ids].copy()
        self.motor_ids = [self.name_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.motor_names]
        self.ik_data = mujoco.MjData(self.mj_model)

    def _reset_internal(self) -> None:
        """重置仿真状态、渲染可见组、六轴标称初态与相机延迟/光学状态。"""
        super()._reset_internal()
        if self.camera_observations:
            context = self.robosuite_sim._render_context_offscreen
            context.vopt.geomgroup[0] = 0
            context.vopt.sitegroup[5] = 0
        self.set_joint_position(np.radians(self.config.robot.initial_joint_deg))
        self.camera_delay_params = self.camera_delay.reset(self.rng)
        self.camera_effects.set_nominal()
        self.camera_effect_params = {}
        self.last_camera_delays_ms = {}
        self.last_collision_pairs = ()
        self.target_pose = None
        self.seam_progress_hint = 0.0

    def reset_qpos_history(self) -> None:
        """以当前静止关节角重置 600 Hz 环形关节历史缓冲。"""
        self.qpos_history.clear()
        self.qpos_history.append(self.mj_data.qpos[self.qpos_ids].copy())

    def _update_observables(self, force: bool = False) -> None:
        """在 600 Hz 物理步内仅记录关节历史，避免 robosuite 在首步提前渲染过期图像。"""
        if not force:
            self.qpos_history.append(self.mj_data.qpos[self.qpos_ids].copy())
            return
        super()._update_observables(force=True)

    def _get_observations(self, force_update: bool = False) -> OrderedDict[str, np.ndarray]:
        """在策略周期末尾先刷新正运动学与相机位姿，再统一读取最新状态与延迟相机图像。"""
        del force_update
        mujoco.mj_kinematics(self.mj_model, self.mj_data)
        mujoco.mj_camlight(self.mj_model, self.mj_data)
        return super()._get_observations(force_update=True)

    def render_camera_image(self, camera_name: str) -> np.ndarray:
        """按指定相机通道的 600 Hz 延迟回溯历史位姿渲染 RGB，并叠加光学退化效果。"""
        delay_steps, delay_ms = self.camera_delay.sample_delay(
            camera_name, float(self.mj_data.time)
        )
        self.last_camera_delays_ms[camera_name] = delay_ms
        saved_qpos: np.ndarray | None = None
        if delay_steps > 0 and len(self.qpos_history) > 1:
            hist_idx = max(0, len(self.qpos_history) - 1 - delay_steps)
            saved_qpos = self.mj_data.qpos.copy()
            self.mj_data.qpos[self.qpos_ids] = self.qpos_history[hist_idx]
            mujoco.mj_kinematics(self.mj_model, self.mj_data)
            mujoco.mj_camlight(self.mj_model, self.mj_data)
        try:
            update_wrist_cable(self.mj_model, self.mj_data)
            if self.steel_table is not None and self.steel_table.update(
                self.mj_data, self.mj_data.camera(camera_name).xpos
            ):
                context = self.robosuite_sim._render_context_offscreen
                context.upload_texture(self.steel_table.texture_id)
            image = self.robosuite_sim.render(
                camera_name=camera_name,
                width=self.config.camera.width,
                height=self.config.camera.height,
            )
            rgb = image[::-1].copy()
        finally:
            if saved_qpos is not None:
                self.mj_data.qpos[:] = saved_qpos
                mujoco.mj_kinematics(self.mj_model, self.mj_data)
                mujoco.mj_camlight(self.mj_model, self.mj_data)
                update_wrist_cable(self.mj_model, self.mj_data)
        return self.camera_effects.apply(rgb, camera_name)

    def _setup_observables(self) -> OrderedDict[str, Observable]:
        """建立双相机、关节与 TCP 的统一观测字典。"""
        observables: OrderedDict[str, Observable] = OrderedDict()

        @sensor(modality="proprio")
        def joint_position(obs_cache: dict[str, Any]) -> np.ndarray:
            del obs_cache
            return self.mj_data.qpos[self.qpos_ids].copy()

        @sensor(modality="proprio")
        def joint_velocity(obs_cache: dict[str, Any]) -> np.ndarray:
            del obs_cache
            return self.mj_data.qvel[self.dof_ids].copy()

        @sensor(modality="proprio")
        def tcp_position(obs_cache: dict[str, Any]) -> np.ndarray:
            del obs_cache
            return self.mj_data.site_xpos[self.tcp_id].copy()

        @sensor(modality="proprio")
        def tcp_quaternion_wxyz(obs_cache: dict[str, Any]) -> np.ndarray:
            del obs_cache
            matrix = self.mj_data.site_xmat[self.tcp_id].reshape(3, 3)
            return matrix_to_quaternion(matrix)

        for proprio_sensor in (joint_position, joint_velocity, tcp_position, tcp_quaternion_wxyz):
            name = proprio_sensor.__name__
            observables[name] = Observable(
                name=name, sensor=proprio_sensor, sampling_rate=self.config.timing.control_hz
            )

        camera_names = (
            (self.config.camera.global_name, self.config.camera.wrist_name)
            if self.camera_observations
            else ()
        )
        for camera_name in camera_names:
            image_name = f"{camera_name}_image"

            @sensor(modality="image")
            def camera_image(
                obs_cache: dict[str, Any], camera_name: str = camera_name
            ) -> np.ndarray:
                del obs_cache
                return self.render_camera_image(camera_name)

            camera_image.__name__ = image_name
            observables[image_name] = Observable(
                name=image_name, sensor=camera_image, sampling_rate=self.config.timing.policy_hz
            )
        return observables

    def _pre_action(self, action: np.ndarray, policy_step: bool = False) -> None:
        """按 120 Hz 控制周期插值世界系绝对 TCP 位姿，并求解限速关节位置指令。"""
        self.observed_contacts.update(self.collision_pairs)
        if policy_step:
            values = np.asarray(action, dtype=np.float64).reshape(self.action_dim)
            quaternion = values[3:] / np.linalg.norm(values[3:])
            self.target_pose = Pose(values[:3].copy(), quaternion)
            self.policy_physics_step = 0
            self.control_index = 0
            self.observed_contacts.clear()

        if self.policy_physics_step % self.config.timing.physics_steps_per_control == 0:
            current = self.tcp_pose()
            fraction = 1.0 / (self.config.timing.controls_per_policy - self.control_index)
            target = self.target_pose
            assert target is not None
            rot_step = rotation_error(target.quaternion_wxyz, current.quaternion_wxyz)
            max_angle = (
                self.config.robot.tcp_angular_speed_limit_rad_s / self.config.timing.control_hz
            )
            angle = float(np.linalg.norm(rot_step))
            if angle > max_angle:
                rot_step *= max_angle / angle
            rotation = Rotation.from_rotvec(rot_step).as_matrix() @ quaternion_to_matrix(
                current.quaternion_wxyz
            )
            intermediate = Pose(
                current.position + fraction * (target.position - current.position),
                matrix_to_quaternion(rotation),
            )
            current_joint = self.mj_data.qpos[self.qpos_ids]
            command, residual = self.solve_ik(intermediate, self.last_joint_command)
            max_delta = self.config.robot.joint_velocity_limit / self.config.timing.control_hz
            command = current_joint + np.clip(command - current_joint, -max_delta, max_delta)
            self.last_joint_command = command.copy()
            self.last_ik_residual = residual
            self.control_index += 1

        self.mj_data.ctrl[self.motor_ids] = self.last_joint_command
        self.policy_physics_step += 1

    def _post_action(self, action: np.ndarray) -> tuple[float, bool, dict[str, Any]]:
        """汇总本策略周期的接触、成功标志与控制诊断信息。"""
        self.observed_contacts.update(self.collision_pairs)
        self.last_collision_pairs = tuple(sorted(self.observed_contacts))
        reward, done, info = super()._post_action(action)
        info.update(
            {
                "success": self._check_success(),
                "collision": bool(self.last_collision_pairs),
                "collision_pairs": self.last_collision_pairs,
                "joint_command": self.last_joint_command.copy(),
                "ik_residual_m": self.last_ik_residual,
            }
        )
        return reward, done, info

    def reward(self, action: np.ndarray | None = None) -> float:
        """稀疏任务奖励：到达焊缝末端且仍在跟踪带内时为 1。"""
        del action
        return float(self._check_success())

    def _check_success(self) -> bool:
        """判断 TCP 是否到达固定部署规则定义的自然完成区域。"""
        projection = self.active_seam().project(self.tcp_pose().position, self.seam_progress_hint)
        if projection.distance_m <= self.config.evaluation.tracking_band_m:
            self.seam_progress_hint = projection.progress
        return (
            projection.raw_progress >= COMPLETION_PROGRESS_MIN
            and projection.distance_m <= COMPLETION_DISTANCE_M
        )

    def active_seam(self) -> SeamPath:
        """返回当前工件位姿下的世界系有向焊缝。"""
        position = self.mj_data.xpos[self.workpiece_id].copy()
        rotation = self.mj_data.xmat[self.workpiece_id].reshape(3, 3).copy()
        return self.workpiece.seam(position, rotation)

    def base_rotation(self) -> np.ndarray:
        """返回机械臂底座相对世界系的旋转矩阵。"""
        return yaw_degrees_to_matrix(self.config.scene.robot_base_yaw_deg)

    def name_id(self, kind: mujoco.mjtObj, name: str) -> int:
        """按名称查询 MuJoCo 对象整型 ID。"""
        value = mujoco.mj_name2id(self.mj_model, kind, name)
        if value < 0:
            raise ValueError(f"MuJoCo object not found: {name}")
        return value

    def reset(self, seed: int | None = None) -> OrderedDict[str, np.ndarray]:
        """重置环境，并在提供种子时重置内部随机流。"""
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        return super().reset()

    def observe(self) -> OrderedDict[str, np.ndarray]:
        """立即读取与 ``reset`` / ``step`` 同构的最新观测。"""
        return self._get_observations(force_update=True)

    def visualize(self, vis_settings: dict[str, bool]) -> None:
        """保留 robosuite 可视化开关空实现。"""
        del vis_settings

    def images_from_observation(
        self, observation: OrderedDict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """从观测字典中提取 ``{camera_name: RGB}`` 图像映射。"""
        return {
            name: observation[f"{name}_image"]
            for name in (self.config.camera.global_name, self.config.camera.wrist_name)
        }

    def randomize_workpiece(self, rng: np.random.Generator) -> None:
        """按工件规格随机化桌面安全位姿、微倾角与工位渲染外观。"""
        rand = self.config.randomization
        position = np.asarray(self.config.scene.workpiece_position_m, dtype=np.float64).copy()
        table_center = np.asarray(self.config.scene.table_center_m, dtype=np.float64)
        table_half = np.asarray(self.config.scene.table_half_size_m, dtype=np.float64)
        radius = self.workpiece.horizontal_radius + 0.01
        table_low = table_center[:2] - table_half[:2] + radius
        table_high = table_center[:2] + table_half[:2] - radius
        desired_low = position[:2] - rand.xy_m
        desired_high = position[:2] + rand.xy_m
        if rand.x_range_m is not None:
            desired_low[0], desired_high[0] = rand.x_range_m
        sample_low = np.maximum(desired_low, table_low)
        sample_high = np.minimum(desired_high, table_high)
        if np.any(sample_low > sample_high):
            raise ValueError("workpiece does not fit on the configured table")

        position[:2] = rng.uniform(sample_low, sample_high)
        position[2] += rng.uniform(-rand.z_m, rand.z_m)
        table_top = table_center[2] + table_half[2]
        position[2] = max(position[2], table_top - self.workpiece.bottom_offset[2])

        camera_id = self.name_id(mujoco.mjtObj.mjOBJ_CAMERA, self.config.camera.global_name)
        cam_xy = self.mj_data.cam_xpos[camera_id, :2]
        spec = self.workpiece.spec
        yaw_center, yaw_radius = spec.sample_yaw_bounds(position, cam_xy, self.config, rng)
        yaw = yaw_center + float(rng.uniform(-yaw_radius, yaw_radius))

        tilt = np.radians(rng.uniform(-spec.tilt_range_deg, spec.tilt_range_deg, size=2))
        rot = Rotation.from_euler("xyz", [tilt[0], tilt[1], yaw])
        position[2] += self.workpiece.horizontal_radius * float(np.hypot(tilt[0], tilt[1]))
        self.mj_model.body_pos[self.workpiece_id] = position
        self.mj_model.body_quat[self.workpiece_id] = rot.as_quat(scalar_first=True)
        rotation = rot.as_matrix()
        seam = self.workpiece.seam(position, rotation)
        for name, frame in (("seam_start", seam.start), ("seam_end", seam.end)):
            self.mj_model.site(name).pos[:] = rotation.T @ (frame.position - position)

        self.randomize_appearance(rng)
        self.robosuite_sim.forward()

    def randomize_appearance(self, rng: np.random.Generator) -> None:
        """在受控工业光影与色彩范围内随机化场景外观与相机成像参数。"""
        self.scene_randomization_parameters = randomize_scene_appearance(self, rng)

    def scene_state(self) -> dict[str, Any]:
        """导出固定评价 scene bank 所需的完整场景状态。"""
        return export_scene_state(self)

    def apply_scene_state(self, state: dict[str, Any]) -> None:
        """将 scene bank 状态恢复至当前仿真环境。"""
        apply_scene_state(self, state)

    def site_position(self, name: str) -> np.ndarray:
        """返回指定 site 的世界坐标位置。"""
        return self.mj_data.site_xpos[self.name_id(mujoco.mjtObj.mjOBJ_SITE, name)].copy()

    def body_rotation(self, name: str) -> np.ndarray:
        """返回指定 body 的世界系旋转矩阵。"""
        return self.mj_data.xmat[self.name_id(mujoco.mjtObj.mjOBJ_BODY, name)].reshape(3, 3).copy()

    def tcp_pose(self) -> Pose:
        """返回当前 TCP 世界位姿。"""
        matrix = self.mj_data.site_xmat[self.tcp_id].reshape(3, 3)
        return Pose(self.mj_data.site_xpos[self.tcp_id].copy(), matrix_to_quaternion(matrix))

    def state(self) -> RobotState:
        """返回当前关节状态与 TCP 位姿。"""
        return RobotState(
            joint_position=self.mj_data.qpos[self.qpos_ids].copy(),
            joint_velocity=self.mj_data.qvel[self.dof_ids].copy(),
            tcp=self.tcp_pose(),
        )

    def set_joint_position(self, joint_position: np.ndarray) -> None:
        """直接设置六轴关节角，并同步执行器目标、三维线缆与 600 Hz 关节历史缓冲。"""
        self.mj_data.qpos[self.qpos_ids] = joint_position
        self.mj_data.qvel[:] = 0.0
        self.mj_data.ctrl[self.motor_ids] = joint_position
        self.last_joint_command = joint_position.copy()
        self.robosuite_sim.forward()
        update_wrist_cable(self.mj_model, self.mj_data)
        if self.cur_time == 0:
            self.reset_qpos_history()
        else:
            self.qpos_history.append(self.mj_data.qpos[self.qpos_ids].copy())

    def pose_for_joint_position(self, joint_position: np.ndarray) -> Pose:
        """使用独立 ``ik_data`` 计算给定关节角对应的 TCP 位姿。"""
        self.ik_data.qpos[:] = self.mj_data.qpos
        self.ik_data.qpos[self.qpos_ids] = joint_position
        mujoco.mj_forward(self.mj_model, self.ik_data)
        matrix = self.ik_data.site_xmat[self.tcp_id].reshape(3, 3)
        return Pose(self.ik_data.site_xpos[self.tcp_id].copy(), matrix_to_quaternion(matrix))

    def randomize_joint_position(
        self,
        rng: np.random.Generator,
        max_offset_deg: list[float],
        attempts: int,
    ) -> tuple[np.ndarray, int]:
        """围绕标称初始关节角在允许偏移内采样无碰撞初态。"""
        center = np.radians(self.config.robot.initial_joint_deg)
        radius = np.radians(max_offset_deg)
        margin = self.config.safety.joint_position_margin_rad
        lower = np.maximum(center - radius, self.joint_ranges[:, 0] + margin)
        upper = np.minimum(center + radius, self.joint_ranges[:, 1] - margin)
        joint1_range = np.radians(self.config.randomization.initial_joint1_range_deg)
        lower[0] = max(lower[0], joint1_range[0])
        upper[0] = min(upper[0], joint1_range[1])
        table_top = self.config.scene.table_center_m[2] + self.config.scene.table_half_size_m[2]
        for attempt in range(1, attempts + 1):
            candidate = rng.uniform(lower, upper)
            self.set_joint_position(candidate)
            if not self.collision and self.tcp_pose().position[2] > table_top:
                return np.degrees(candidate - center), attempt
        self.set_joint_position(center)
        raise RuntimeError(f"cannot sample collision-free initial joints after {attempts} attempts")

    def solve_ik(
        self,
        target: Pose,
        seed_joint_position: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """在独立 ``ik_data`` 上使用阻尼最小二乘法求解六轴逆运动学。"""
        robot = self.config.robot
        data = self.ik_data
        data.qpos[:] = self.mj_data.qpos
        if seed_joint_position is not None:
            data.qpos[self.qpos_ids] = seed_joint_position
        data.qvel[:] = self.mj_data.qvel
        mujoco.mj_forward(self.mj_model, data)
        residual = float("inf")
        for _ in range(robot.ik_iterations):
            matrix = data.site_xmat[self.tcp_id].reshape(3, 3)
            error = np.concatenate(
                [
                    target.position - data.site_xpos[self.tcp_id],
                    rotation_error(target.quaternion_wxyz, matrix_to_quaternion(matrix)),
                ]
            )
            residual = float(np.linalg.norm(error))
            if residual <= robot.ik_tolerance:
                break
            jac_pos = np.zeros((3, self.mj_model.nv))
            jac_rot = np.zeros((3, self.mj_model.nv))
            mujoco.mj_jacSite(self.mj_model, data, jac_pos, jac_rot, self.tcp_id)
            jacobian = np.vstack([jac_pos[:, self.dof_ids], jac_rot[:, self.dof_ids]])
            delta = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + (robot.ik_damping**2) * np.eye(6), error
            )
            norm = float(np.linalg.norm(delta))
            if norm > robot.ik_max_step:
                delta *= robot.ik_max_step / norm
            data.qpos[self.qpos_ids] = np.clip(
                data.qpos[self.qpos_ids] + delta,
                self.joint_ranges[:, 0],
                self.joint_ranges[:, 1],
            )
            mujoco.mj_forward(self.mj_model, data)
        matrix = data.site_xmat[self.tcp_id].reshape(3, 3)
        final_error = np.concatenate(
            [
                target.position - data.site_xpos[self.tcp_id],
                rotation_error(target.quaternion_wxyz, matrix_to_quaternion(matrix)),
            ]
        )
        return data.qpos[self.qpos_ids].copy(), float(np.linalg.norm(final_error))

    def perturb_tcp(
        self,
        offset: np.ndarray,
        rotation_vector: np.ndarray | None = None,
    ) -> bool:
        """给 TCP 施加无碰撞位置/姿态微扰，失败时自动回滚原关节状态。"""
        current = self.tcp_pose()
        current_joints = self.mj_data.qpos[self.qpos_ids].copy()
        rotation = (
            Rotation.from_rotvec(rotation_vector).as_matrix()
            if rotation_vector is not None and np.linalg.norm(rotation_vector)
            else np.eye(3)
        )
        target = Pose(
            current.position + offset,
            matrix_to_quaternion(rotation @ quaternion_to_matrix(current.quaternion_wxyz)),
        )
        solution, residual = self.solve_ik(target)
        if residual > 0.003:
            return False
        self.set_joint_position(solution)
        if self.collision:
            self.set_joint_position(current_joints)
            return False
        return True

    @property
    def collision(self) -> bool:
        """返回当前时刻是否存在有效碰撞。"""
        return bool(self.collision_pairs)

    @property
    def collision_pairs(self) -> tuple[tuple[str, str], ...]:
        """返回主仿真状态中的有效碰撞几何体对。"""
        return self.collision_pairs_for(self.mj_data)

    def collision_pairs_for(self, data: mujoco.MjData) -> tuple[tuple[str, str], ...]:
        """检测所有有效碰撞几何体对。

        探针尖端与工件仅在“穿透深度不超过容差 **且** 接触合力低于阈值”时视为可忽略的
        数值微擦；任一项越限（如刚体求解器压住了穿透但接触力超限，或静态预检出现深穿透）
        均判定为真实碰撞。其余任何几何体对接触一律判为碰撞。
        """
        pairs: list[tuple[str, str]] = []
        pen_limit = self.config.safety.tip_contact_penetration_limit_m
        force_limit = self.config.safety.tip_contact_force_limit_n
        for index, contact in enumerate(data.contact):
            geom_ids = (contact.geom1, contact.geom2)
            if self.torch_tip_id in geom_ids:
                other_id = contact.geom2 if contact.geom1 == self.torch_tip_id else contact.geom1
                if other_id in self.workpiece_geom_ids:
                    penetration = -float(contact.dist)
                    force = np.zeros(6)
                    mujoco.mj_contactForce(self.mj_model, data, index, force)
                    contact_force = float(np.linalg.norm(force[:3]))
                    if penetration <= pen_limit and contact_force < force_limit:
                        continue
            names = tuple(
                mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
                for gid in geom_ids
            )
            pairs.append((names[0], names[1]))
        return tuple(dict.fromkeys(pairs))


register_env(WeldingEnv)

__all__ = ["WeldingEnv"]
