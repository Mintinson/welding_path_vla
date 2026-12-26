"""基于 robosuite 的 Elfin5-Pro 焊接环境。"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import asdict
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
from welding_path_vla.simulation.camera_effects import CameraDelayModel, CameraEffects
from welding_path_vla.simulation.models import (
    SEAM_PENDING_RGBA,
    SEAM_WELDED_RGBA,
    WORKPIECE_MATERIAL,
    WORKPIECE_TEXTURE,
    Elfin5ProRobotModel,
    WeldingArena,
    WorkpieceObject,
)
from welding_path_vla.simulation.models.pipe_top import (
    calibrate_robot,
    calibrate_station,
    init_metal_textures,
    update_wrist_cable,
)
from welding_path_vla.simulation.models.steel_table import SteelTable
from welding_path_vla.simulation.pipe_top_replay import sample_start_joints
from welding_path_vla.simulation.robosuite_compat import (
    MujocoEnv,
    Observable,
    Task,
    register_env,
    sensor,
)
from welding_path_vla.simulation.tasks import SeamPath


class WeldingEnv(MujocoEnv):
    """Elfin5-Pro 焊接任务的 robosuite 环境。

    robosuite 负责 ``reset``、``step``、观测更新和 episode 时钟；项目继续
    复用已经验证的完整 MJCF、阻尼最小二乘 IK、TCP 与碰撞几何。环境动作是
    世界坐标系下的绝对 TCP 位姿 ``[x, y, z, qw, qx, qy, qz]``。

    Attributes:
        config: 项目统一配置。
        last_collision_pairs: 最近一个策略周期内出现过的碰撞几何体名称对。
        last_joint_command: 最近一次送入 MuJoCo 位置执行器的六关节目标。
        last_ik_residual: 最近一次 IK 的六维位姿误差范数。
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
        """创建环境并初始化 robosuite 生命周期。

        Args:
            config: 全局应用配置。
            seed: 环境随机数种子；任务采样仍可显式传入独立生成器。
            camera_observations: 是否创建离屏上下文并返回双相机观测。
            ignore_done: 是否忽略 horizon；专家采集使用该模式保存完整轨迹。
        """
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
        self.last_collision_pairs: tuple[tuple[str, str], ...] = ()
        self.last_joint_command = np.radians(config.robot.initial_joint_deg)
        self.last_ik_residual = float("nan")
        self.target_pose: Pose | None = None
        self.policy_physics_step = 0
        self.control_index = 0
        self.seam_progress_hint = 0.0
        # 仅连接相邻且连续的有效焊接帧，越界后立即清空，避免跨越未焊区域。
        self.last_weld_progress: float | None = None
        self.last_weld_tcp_position: np.ndarray | None = None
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
        """返回 robosuite 持有的底层 MuJoCo 模型。"""
        return self.robosuite_sim.model._model

    @property
    def mj_data(self) -> mujoco.MjData:
        """返回 robosuite 持有的底层 MuJoCo 运行时数据。"""
        return self.robosuite_sim.data._data

    @property
    def action_dim(self) -> int:
        """返回绝对 TCP 位姿动作维数。"""
        return 7

    @property
    def action_spec(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 ``[位置, wxyz 四元数]`` 动作的数值范围。"""
        low = np.array([-np.inf, -np.inf, -np.inf, -1, -1, -1, -1], dtype=np.float64)
        high = np.array([np.inf, np.inf, np.inf, 1, 1, 1, 1], dtype=np.float64)
        return low, high

    def initialize_time(self, control_freq: float) -> None:
        """按项目配置建立 600/120/30 Hz 多速率时钟。

        robosuite 默认从全局宏读取物理步长。这里使用实例配置，避免修改进程
        级全局状态，也允许测试用配置安全地改变频率。

        Args:
            control_freq: robosuite 调用 ``step`` 的策略频率。
        """
        self.cur_time = 0
        self.model_timestep = 1.0 / self.config.timing.physics_hz
        self.control_freq = control_freq
        self.control_timestep = 1.0 / control_freq

    def _load_model(self) -> None:
        """分别构建机器人、Arena 和可替换工件，再组合为 robosuite Task。"""
        self.robot_model = Elfin5ProRobotModel(self.config)
        self.arena = WeldingArena(self.config)
        self.workpiece = WorkpieceObject(self.config)
        self.model = Task(self.arena, self.robot_model, self.workpiece)
        self.arena.apply_headlight(self.model.root)
        if self.config.scene.pipe_top_calibrated:
            calibrate_robot(self.model.root, self.config)
            calibrate_station(self.model.root, self.config)

    def _initialize_sim(self, xml_string=None) -> None:
        """在创建渲染上下文前写入程序生成的桌面纹理。"""
        super()._initialize_sim(xml_string)
        if self.config.scene.pipe_top_calibrated:
            init_metal_textures(self.mj_model)
            if self.camera_observations:
                self.steel_table = SteelTable(self.mj_model)

    def _setup_references(self) -> None:
        """缓存关节、执行器、TCP 和工件的底层索引。"""
        super()._setup_references()
        self.mj_model.opt.timestep = 1.0 / self.config.timing.physics_hz
        self.tcp_id = self.name_id(mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.workpiece_id = self.name_id(mujoco.mjtObj.mjOBJ_BODY, "workpiece")
        self.torch_tip_id = self.name_id(mujoco.mjtObj.mjOBJ_GEOM, "torch_tip")
        self.workpiece_geom_ids = {
            geom_id
            for geom_id in range(self.mj_model.ngeom)
            if self.mj_model.geom_bodyid[geom_id] == self.workpiece_id
        }
        self.workpiece_visual_geom_ids = np.asarray(
            [
                geom_id
                for geom_id in self.workpiece_geom_ids
                if (self.mj_model.geom(geom_id).name or "").endswith("_visual")
            ],
            dtype=np.int32,
        )
        if self.config.scene.pipe_top_calibrated and not hasattr(self, "nominal_workpiece_rgb"):
            self.nominal_workpiece_rgb = self.mj_model.geom_rgba[
                self.workpiece_visual_geom_ids, :3
            ].copy()
        if self.config.scene.pipe_top_calibrated:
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
        self.workpiece_texture_id = self.name_id(mujoco.mjtObj.mjOBJ_TEXTURE, WORKPIECE_TEXTURE)
        self.scene_randomization_parameters: dict[str, Any] = {}
        self.weld_visual_geom_ids = np.asarray(
            [
                self.name_id(mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in self.workpiece.weld_visual_names
            ],
            dtype=np.int32,
        )
        active_prefix = f"weld_seam_{self.config.task.seam_id}_"
        # 共享工件可同时显示多条候选焊缝，但变白只允许作用于当前任务。
        active_visuals = [
            (geom_id, progress_range)
            for name, geom_id, progress_range in zip(
                self.workpiece.weld_visual_names,
                self.weld_visual_geom_ids,
                self.workpiece.weld_visual_progress_ranges,
                strict=True,
            )
            if name.startswith(active_prefix)
        ]
        self.active_weld_visual_geom_ids = np.asarray(
            [item[0] for item in active_visuals], dtype=np.int32
        )
        self.active_weld_visual_progress_ranges = np.asarray(
            [item[1] for item in active_visuals], dtype=np.float64
        )
        self.joint_ids = [
            self.name_id(mujoco.mjtObj.mjOBJ_JOINT, name) for name in self.joint_names
        ]
        self.qpos_ids = [int(self.mj_model.jnt_qposadr[joint_id]) for joint_id in self.joint_ids]
        self.dof_ids = [int(self.mj_model.jnt_dofadr[joint_id]) for joint_id in self.joint_ids]
        self.joint_ranges = self.mj_model.jnt_range[self.joint_ids].copy()
        self.motor_ids = [
            self.name_id(mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in self.motor_names
        ]
        self.ik_data = mujoco.MjData(self.mj_model)

    def _reset_internal(self) -> None:
        """重置 robosuite 状态、关节初值和渲染可见组。"""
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
        self.reset_weld_visuals()
        self.last_collision_pairs = ()
        self.target_pose = None
        self.seam_progress_hint = 0.0

    def reset_qpos_history(self) -> None:
        """用当前静止关节角重置 600 Hz 环形关节历史缓冲。"""
        self.qpos_history.clear()
        self.qpos_history.append(self.mj_data.qpos[self.qpos_ids].copy())

    def _update_observables(self, force: bool = False) -> None:
        """在 600 Hz 物理步内仅记录关节历史，避免 robosuite 在周期首步提前渲染过期图像。"""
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
        """按该通道的 600 Hz 延迟回溯历史位姿渲染 RGB，并叠加光学成像效果。

        整个过程在 ``finally`` 中完整恢复主仿真 ``qpos`` 与正运动学，不改变任何
        物理状态、接触力或监督动作标签。

        Args:
            camera_name: 相机名称（global 或 wrist）。

        Returns:
            左上角原点、``(H, W, 3)`` uint8 RGB 图像。
        """
        delay_steps, delay_ms = self.camera_delay.sample_delay(
            camera_name,
            float(self.mj_data.time),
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
            if self.config.scene.pipe_top_calibrated:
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
                if self.config.scene.pipe_top_calibrated:
                    update_wrist_cable(self.mj_model, self.mj_data)
        return self.camera_effects.apply(rgb, camera_name)

    def _setup_observables(self) -> OrderedDict[str, Observable]:
        """建立双相机、关节和 TCP 的统一 observation dictionary。"""
        observables: OrderedDict[str, Observable] = OrderedDict()

        @sensor(modality="proprio")
        def joint_position(obs_cache: dict[str, Any]) -> np.ndarray:
            """读取六轴关节角，单位为弧度。"""
            return self.mj_data.qpos[self.qpos_ids].copy()

        @sensor(modality="proprio")
        def joint_velocity(obs_cache: dict[str, Any]) -> np.ndarray:
            """读取六轴关节速度，单位为弧度每秒。"""
            return self.mj_data.qvel[self.dof_ids].copy()

        @sensor(modality="proprio")
        def tcp_position(obs_cache: dict[str, Any]) -> np.ndarray:
            """读取 TCP 世界坐标，单位为米。"""
            return self.mj_data.site_xpos[self.tcp_id].copy()

        @sensor(modality="proprio")
        def tcp_quaternion_wxyz(obs_cache: dict[str, Any]) -> np.ndarray:
            """读取 TCP 世界姿态，四元数顺序为 wxyz。"""
            matrix = self.mj_data.site_xmat[self.tcp_id].reshape(3, 3)
            return matrix_to_quaternion(matrix)

        proprio_sensors = (
            joint_position,
            joint_velocity,
            tcp_position,
            tcp_quaternion_wxyz,
        )
        for proprio_sensor in proprio_sensors:
            name = proprio_sensor.__name__
            observables[name] = Observable(
                name=name,
                sensor=proprio_sensor,
                sampling_rate=self.config.timing.control_hz,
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
                obs_cache: dict[str, Any],
                camera_name: str = camera_name,
            ) -> np.ndarray:
                """按独立相机时序延迟渲染 RGB 图像并应用光学成像模型。"""
                del obs_cache
                return self.render_camera_image(camera_name)

            camera_image.__name__ = image_name
            observables[image_name] = Observable(
                name=image_name,
                sensor=camera_image,
                sampling_rate=self.config.timing.policy_hz,
            )
        return observables

    def _pre_action(self, action: np.ndarray, policy_step: bool = False) -> None:
        """把一个绝对 TCP 目标转换为 120 Hz 关节位置命令。

        robosuite 在一个 30 Hz ``step`` 内调用本方法 20 次。每隔 5 个
        物理步重新求解一次 IK，从而保持 600 Hz 物理、120 Hz 控制
        和 30 Hz 策略时序。姿态从实测值沿最短旋转路径限速逼近目标，
        误差在单次角速度预算内时直接到达，不额外延迟到策略周期末尾。

        Args:
            action: 世界系绝对 TCP 位姿 ``[x, y, z, qw, qx, qy, qz]``。
            policy_step: 当前调用是否为新策略动作的第一个物理步。
        """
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
            controls_left = self.config.timing.controls_per_policy - self.control_index
            fraction = 1.0 / controls_left
            target = self.target_pose
            assert target is not None
            # 世界系旋转误差左乘当前姿态，等价于沿最短路径做 SLERP。
            rotation_step = rotation_error(target.quaternion_wxyz, current.quaternion_wxyz)
            max_angle = (
                self.config.robot.tcp_angular_speed_limit_rad_s / self.config.timing.control_hz
            )
            angle = float(np.linalg.norm(rotation_step))
            if angle > max_angle:
                rotation_step *= max_angle / angle
            rotation = Rotation.from_rotvec(rotation_step).as_matrix() @ quaternion_to_matrix(
                current.quaternion_wxyz
            )
            intermediate = Pose(
                current.position + fraction * (target.position - current.position),
                matrix_to_quaternion(rotation),
            )
            current_joint = self.mj_data.qpos[self.qpos_ids]
            # 上一控制目标比带有执行器滞后的实际状态更适合作为连续 IK 初值，
            # 可避免圆弧经过奇异邻域时在关节解分支之间跳转。
            command, residual = self.solve_ik(intermediate, self.last_joint_command)
            max_delta = self.config.robot.joint_velocity_limit / self.config.timing.control_hz
            command = current_joint + np.clip(command - current_joint, -max_delta, max_delta)
            self.last_joint_command = command.copy()
            self.last_ik_residual = residual
            self.control_index += 1

        self.mj_data.ctrl[self.motor_ids] = self.last_joint_command
        self.policy_physics_step += 1

    def _post_action(self, action: np.ndarray) -> tuple[float, bool, dict[str, Any]]:
        """汇总一个策略周期的接触、成功状态和控制诊断。"""
        self.observed_contacts.update(self.collision_pairs)
        self.last_collision_pairs = tuple(sorted(self.observed_contacts))
        self.update_weld_visuals()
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

    def reset_weld_visuals(self) -> None:
        """将所有候选焊缝恢复为未焊接的黑色。"""
        self.mj_model.geom_rgba[self.weld_visual_geom_ids] = SEAM_PENDING_RGBA
        self.last_weld_progress = None
        self.last_weld_tcp_position = None

    def update_weld_visuals(self, tcp_position: np.ndarray | None = None) -> None:
        """按真实焊缝覆盖状态将当前任务分段永久标记为白色。

        Args:
            tcp_position: 可选 TCP 世界坐标；默认读取当前仿真状态。
        """
        if not self.active_weld_visual_geom_ids.size:
            return
        tcp = self.tcp_pose().position if tcp_position is None else np.asarray(tcp_position)
        seam = self.active_seam()
        projection = seam.project(tcp, self.last_weld_progress)
        tolerance = max(
            self.config.task.weld_success_distance_m,
            self.config.evaluation.coverage_tolerance_m,
        )
        if projection.distance_m > tolerance:
            self.last_weld_progress = None
            self.last_weld_tcp_position = None
            return

        low = high = projection.progress
        if self.last_weld_progress is not None and self.last_weld_tcp_position is not None:
            arc_step = abs(projection.progress - self.last_weld_progress) * seam.length_m
            tcp_step = float(np.linalg.norm(tcp - self.last_weld_tcp_position))
            if max(arc_step, tcp_step) <= self.config.evaluation.coverage_max_step_m:
                low, high = sorted((self.last_weld_progress, projection.progress))

        geom_ids = self.active_weld_visual_geom_ids
        ranges = self.active_weld_visual_progress_ranges
        overlaps = (ranges[:, 1] >= low) & (ranges[:, 0] <= high)
        self.mj_model.geom_rgba[geom_ids[overlaps]] = SEAM_WELDED_RGBA
        self.last_weld_progress = projection.progress
        self.last_weld_tcp_position = tcp.copy()

    def reward(self, action: np.ndarray | None = None) -> float:
        """使用稀疏任务奖励：到达焊缝末端且仍在跟踪带内时为 1。"""
        return float(self._check_success())

    def _check_success(self) -> bool:
        """判断 TCP 是否到达固定部署规则定义的自然完成区域。"""
        projection = self.active_seam().project(
            self.tcp_pose().position,
            self.seam_progress_hint,
        )
        if projection.distance_m <= self.config.evaluation.tracking_band_m:
            self.seam_progress_hint = projection.progress
        return (
            projection.raw_progress >= COMPLETION_PROGRESS_MIN
            and projection.distance_m <= COMPLETION_DISTANCE_M
        )

    def active_seam(self) -> SeamPath:
        """返回当前随机化工件位姿下的有向焊缝。"""
        position = self.mj_data.xpos[self.workpiece_id].copy()
        rotation = self.mj_data.xmat[self.workpiece_id].reshape(3, 3).copy()
        return self.workpiece.seam(position, rotation)

    def base_rotation(self) -> np.ndarray:
        """返回机器人底座相对世界系的旋转矩阵。"""
        return yaw_degrees_to_matrix(self.config.scene.robot_base_yaw_deg)

    def name_id(self, kind: mujoco.mjtObj, name: str) -> int:
        """按名称查询底层 MuJoCo 对象 ID。

        Args:
            kind: MuJoCo 对象类型。
            name: MJCF 中的对象名称。

        Returns:
            对象整数 ID。
        """
        value = mujoco.mj_name2id(self.mj_model, kind, name)
        if value < 0:
            raise ValueError(f"MuJoCo object not found: {name}")
        return value

    def reset(self, seed: int | None = None) -> OrderedDict[str, np.ndarray]:
        """重置环境，并可同时更新 robosuite 随机数生成器。

        Args:
            seed: 新的随机种子；未传入时延续当前生成器。

        Returns:
            robosuite observation dictionary。
        """
        if seed is not None:
            self.seed = seed
            self.rng = np.random.default_rng(seed)
        return super().reset()

    def observe(self) -> OrderedDict[str, np.ndarray]:
        """立即读取与 ``reset`` / ``step`` 同构的最新观测。"""
        return self._get_observations(force_update=True)

    def visualize(self, vis_settings: dict[str, bool]) -> None:
        """保留 robosuite 可视化接口。

        当前不显示 robosuite 辅助 site，因此重置时无需切换对象标记。

        Args:
            vis_settings: robosuite 请求的可视化开关。
        """

    def images_from_observation(
        self,
        observation: OrderedDict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """从 robosuite 观测中提取数据集使用的相机名称映射。

        Args:
            observation: ``reset``、``step`` 或 ``observe`` 返回的观测。

        Returns:
            ``{"global": RGB, "wrist": RGB}`` 形式的图像字典。
        """
        return {
            name: observation[f"{name}_image"]
            for name in (self.config.camera.global_name, self.config.camera.wrist_name)
        }

    def randomize_workpiece(self, rng: np.random.Generator) -> None:
        """随机化工件位姿、金属外观、背景和光照。

        XY 采样范围与桌面安全边界取交集，使用工件水平包围圆处理任意 yaw，
        因此即使 ``xy_m=0.2`` 也不会让工件悬出桌沿。

        Args:
            rng: episode 专用随机数生成器。
        """
        randomization = self.config.randomization
        position = np.asarray(self.config.scene.workpiece_position_m, dtype=np.float64).copy()
        table_center = np.asarray(self.config.scene.table_center_m, dtype=np.float64)
        table_half = np.asarray(self.config.scene.table_half_size_m, dtype=np.float64)
        radius = self.workpiece.horizontal_radius + 0.01
        table_low = table_center[:2] - table_half[:2] + radius
        table_high = table_center[:2] + table_half[:2] - radius
        desired_low = position[:2] - randomization.xy_m
        desired_high = position[:2] + randomization.xy_m
        if randomization.x_range_m is not None:
            desired_low[0], desired_high[0] = randomization.x_range_m
        sample_low = np.maximum(desired_low, table_low)
        sample_high = np.minimum(desired_high, table_high)
        if np.any(sample_low > sample_high):
            raise ValueError("workpiece does not fit on the configured table")
        position[:2] = rng.uniform(sample_low, sample_high)
        position[2] += rng.uniform(-randomization.z_m, randomization.z_m)
        table_top = table_center[2] + table_half[2]
        position[2] = max(position[2], table_top - self.workpiece.bottom_offset[2])
        yaw_center = 0.0
        yaw_radius = np.radians(randomization.yaw_deg)
        if self.config.workpiece.kind == "trihedral_corner":
            # 两块立板分别位于局部 X=0、Y=0，开放内角为 +X/+Y 象限。
            # 位置随机化后重新朝向真实全局相机，避免只约束世界 yaw 而侧视遮缝。
            camera_id = self.name_id(mujoco.mjtObj.mjOBJ_CAMERA, self.config.camera.global_name)
            camera_offset = self.mj_data.cam_xpos[camera_id, :2] - position[:2]
            yaw_center = np.arctan2(camera_offset[1], camera_offset[0]) - np.pi / 4
            view_margin = np.radians(randomization.trihedral_camera_margin_deg)
            yaw_radius = min(yaw_radius, np.pi / 4 - view_margin)
        if self.config.workpiece.kind == "t_gusset_corner":
            # 随机选取左侧 (+Y) 或右侧 (-Y) 内角腔，使其 45° 开口角平分线朝向全局相机。
            camera_id = self.name_id(mujoco.mjtObj.mjOBJ_CAMERA, self.config.camera.global_name)
            camera_offset = self.mj_data.cam_xpos[camera_id, :2] - position[:2]
            side = float(rng.choice([-1.0, 1.0]))
            cam_angle = float(np.arctan2(camera_offset[1], camera_offset[0]))
            yaw_center = cam_angle - side * (np.pi / 4.0)
            yaw_radius = min(yaw_radius, np.radians(42.0))
        if self.config.workpiece.kind == "square_tube_channel":
            # 等概率选取四个基准朝向（覆盖槽钢开口朝前左/前右/后左/后右），前拐角面向全局相机 ±26°。
            camera_id = self.name_id(mujoco.mjtObj.mjOBJ_CAMERA, self.config.camera.global_name)
            camera_offset = self.mj_data.cam_xpos[camera_id, :2] - position[:2]
            cam_angle = float(np.arctan2(camera_offset[1], camera_offset[0]))
            quarter = int(rng.integers(4))
            yaw_center = cam_angle - np.pi / 4.0 + quarter * (np.pi / 2.0)
            yaw_radius = min(yaw_radius, np.radians(26.0))
        yaw = yaw_center + rng.uniform(-yaw_radius, yaw_radius)
        if self.config.scene.pipe_top_calibrated:
            # 平板、竖焊与槽钢方管贴合台面仅施加 ±0.4° 轻微不平，圆管工装施加 ±1.0° 微倾。
            tilt_deg = (
                0.4
                if self.config.workpiece.kind
                in {"flat_butt_plate", "t_gusset_corner", "square_tube_channel"}
                else 1.0
            )
            tilt = np.radians(rng.uniform(-tilt_deg, tilt_deg, size=2))
            rot = Rotation.from_euler("xyz", [tilt[0], tilt[1], yaw])
            position[2] += self.workpiece.horizontal_radius * float(np.hypot(tilt[0], tilt[1]))
            self.mj_model.body_pos[self.workpiece_id] = position
            self.mj_model.body_quat[self.workpiece_id] = rot.as_quat(scalar_first=True)
            rotation = rot.as_matrix()
            seam = self.workpiece.seam(position, rotation)
            for name, frame in (("seam_start", seam.start), ("seam_end", seam.end)):
                self.mj_model.site(name).pos[:] = rotation.T @ (frame.position - position)
        else:
            self.mj_model.body_pos[self.workpiece_id] = position
            self.mj_model.body_quat[self.workpiece_id] = [
                np.cos(yaw / 2),
                0,
                0,
                np.sin(yaw / 2),
            ]
        self.randomize_appearance(rng)
        self.robosuite_sim.forward()

    def randomize_appearance(self, rng: np.random.Generator) -> None:
        """在常见钢材和中性车间环境范围内随机化渲染参数。"""
        randomization = self.config.randomization
        metal_palette = np.asarray(
            [
                [0.32, 0.34, 0.36],  # 冷轧钢
                [0.42, 0.41, 0.38],  # 普通低碳钢
                [0.48, 0.50, 0.52],  # 浅色拉丝钢
                [0.35, 0.30, 0.25],  # 轻微氧化钢
            ]
        )
        metal = metal_palette[int(rng.integers(len(metal_palette)))]
        metal += rng.uniform(
            -randomization.workpiece_color_jitter,
            randomization.workpiece_color_jitter,
            size=3,
        )
        finish = rng.uniform(
            -randomization.workpiece_finish_jitter,
            randomization.workpiece_finish_jitter,
            size=len(self.workpiece_visual_geom_ids),
        )
        colors = np.clip(metal + finish[:, None], 0.18, 0.72)
        if self.config.scene.pipe_top_calibrated:
            # 整件共同偏色，保留钢板与氧化管壁的亮度差。
            shift = rng.uniform(
                -randomization.workpiece_color_jitter, randomization.workpiece_color_jitter
            )
            metal = self.nominal_workpiece_rgb + shift
            colors = metal + finish[:, None]
        self.mj_model.geom_rgba[self.workpiece_visual_geom_ids, :3] = colors
        material = self.workpiece_material_id
        specular = float(rng.uniform(0.20, 0.55))
        shininess = float(rng.uniform(0.20, 0.60))
        reflectance = float(rng.uniform(0.02, 0.16))
        if self.config.scene.pipe_top_calibrated:
            specular = float(rng.uniform(0.16, 0.26))
            reflectance = 0.0
        self.mj_model.mat_specular[material] = specular
        self.mj_model.mat_shininess[material] = shininess
        self.mj_model.mat_reflectance[material] = reflectance

        texture_seed = int(rng.integers(0, 2**32))
        pixels, texture_parameters = self.procedural_texture(texture_seed)
        texture = self.workpiece_texture_id
        address = int(self.mj_model.tex_adr[texture])
        self.mj_model.tex_data[address : address + pixels.size] = pixels.reshape(-1)

        background_jitter = randomization.background_color_jitter
        table_shift = rng.uniform(-background_jitter, background_jitter)
        floor_shift = rng.uniform(-background_jitter, background_jitter)
        self.mj_model.geom_rgba[self.table_visual_id, :3] = np.clip(
            self.nominal_table_rgba[:3] + table_shift,
            0.15,
            1.0 if self.config.scene.pipe_top_calibrated else 0.65,
        )
        self.mj_model.geom_rgba[self.floor_visual_id, :3] = np.clip(
            self.nominal_floor_rgba[:3] + floor_shift, 0.08, 0.45
        )

        light_low, light_high = randomization.lighting_intensity_range
        light_scale = float(rng.uniform(light_low, light_high))
        color_temperature = float(rng.uniform(-0.08, 0.08))
        tint = np.array([1 + color_temperature, 1.0, 1 - color_temperature])
        self.mj_model.light_diffuse[:] = np.clip(
            self.nominal_light_diffuse * light_scale * tint,
            0.05,
            1.0,
        )
        self.mj_model.light_pos[:] = self.nominal_light_pos + rng.uniform(
            [-0.08, -0.08, -0.05], [0.08, 0.08, 0.08], size=self.nominal_light_pos.shape
        )
        count_low, count_high = randomization.lighting_count_range
        light_count = min(int(rng.integers(count_low, count_high + 1)), self.mj_model.nlight)
        self.mj_model.light_active[:] = False
        self.mj_model.light_active[:light_count] = True
        nominal_azimuth = np.arctan2(self.nominal_light_dir[:, 1], self.nominal_light_dir[:, 0])
        nominal_elevation = np.arctan2(
            -self.nominal_light_dir[:, 2],
            np.linalg.norm(self.nominal_light_dir[:, :2], axis=1),
        )
        azimuth_offsets = rng.uniform(
            -randomization.lighting_azimuth_range_deg,
            randomization.lighting_azimuth_range_deg,
            size=self.mj_model.nlight,
        )
        elevation_offsets = rng.uniform(
            -randomization.lighting_elevation_range_deg,
            randomization.lighting_elevation_range_deg,
            size=self.mj_model.nlight,
        )
        azimuth = nominal_azimuth + np.radians(azimuth_offsets)
        elevation = np.clip(
            nominal_elevation + np.radians(elevation_offsets),
            np.radians(45.0),
            np.radians(89.0),
        )
        self.mj_model.light_dir[:] = np.column_stack(
            (
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                -np.sin(elevation),
            )
        )
        self.mj_model.vis.headlight.ambient[:] = np.clip(
            self.nominal_headlight_ambient * light_scale, 0.1, 0.6
        )
        self.mj_model.vis.headlight.diffuse[:] = np.clip(
            self.nominal_headlight_diffuse * light_scale * tint, 0.2, 1.0
        )
        has_pendant = True
        if self.config.scene.pipe_top_calibrated:
            # 与真机 v3 一致：示教器有时放置在桌左后侧并微调位姿，有时移出桌面。
            has_pendant = bool(rng.random() < 0.65)
            pendant_pos = self.nominal_pendant_pos.copy()
            if has_pendant:
                pendant_pos[:2] += rng.uniform(-0.025, 0.025, size=2)
                pendant_yaw = float(rng.uniform(-0.18, 0.18))
                self.mj_model.body_quat[self.pendant_id] = [
                    np.cos(pendant_yaw / 2),
                    0.0,
                    0.0,
                    np.sin(pendant_yaw / 2),
                ]
            else:
                pendant_pos[2] = -5.0
            self.mj_model.body_pos[self.pendant_id] = pendant_pos
            if self.steel_table is not None:
                self.steel_table.set_lighting_variation(
                    light_scale * (1.0 + table_shift),
                    tint,
                    has_pendant=has_pendant,
                )
        self.camera_delay_params = self.camera_delay.reset(rng)
        self.camera_effect_params = self.camera_effects.randomize(rng)
        self.scene_randomization_parameters = {
            "workpiece_rgb": metal[-1].tolist()
            if self.config.scene.pipe_top_calibrated
            else metal.tolist(),
            "workpiece_finish_offsets": finish.tolist(),
            "material_specular": specular,
            "material_shininess": shininess,
            "material_reflectance": reflectance,
            "texture": texture_parameters,
            "table_color_shift": table_shift,
            "floor_color_shift": floor_shift,
            "light_scale": light_scale,
            "light_count": light_count,
            "light_azimuth_offsets_deg": azimuth_offsets.tolist(),
            "light_elevation_offsets_deg": elevation_offsets.tolist(),
            "light_color_temperature": color_temperature,
            "camera_delay": self.camera_delay_params,
            "camera_effects": self.camera_effect_params,
        }

    def procedural_texture(self, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
        """按紧凑参数生成可复现的工件拉丝纹理。"""
        texture = self.workpiece_texture_id
        width = int(self.mj_model.tex_width[texture])
        height = int(self.mj_model.tex_height[texture])
        rng = np.random.default_rng(seed)
        period = float(rng.uniform(14, 28))
        phase = float(rng.uniform(0, 2 * np.pi))
        xx = np.indices((height, width))[1]
        grain = 0.94 + 0.035 * np.sin(2 * np.pi * xx / period + phase)
        grain += rng.normal(0, 0.012, size=(height, width))
        pixels = np.repeat(np.clip(grain[..., None] * 255, 210, 255), 3, axis=2).astype(np.uint8)
        return pixels, {
            "type": "procedural_grain_v1",
            "seed": seed,
            "period_px": period,
            "phase_rad": phase,
            "noise_std": 0.012,
        }

    def scene_state(self) -> dict[str, Any]:
        """导出固定 scene bank 所需的实际环境、机器人和工件状态。"""
        return {
            "scene": {
                "layout": {
                    "table_center_m": self.config.scene.table_center_m,
                    "table_half_size_m": self.config.scene.table_half_size_m,
                    "robot_base_position_m": self.config.scene.robot_base_position_m,
                    "robot_base_yaw_deg": self.config.scene.robot_base_yaw_deg,
                    "global_camera_position_table_m": (
                        self.config.scene.global_camera_position_table_m
                    ),
                    "global_camera_target_table_m": (
                        self.config.scene.global_camera_target_table_m
                    ),
                    "global_camera_up_table": self.config.scene.global_camera_up_table,
                },
                "camera": {"global_fovy_deg": self.config.camera.global_fovy_deg},
                "lighting": {
                    "diffuse": self.mj_model.light_diffuse.tolist(),
                    "position": self.mj_model.light_pos.tolist(),
                    "direction": self.mj_model.light_dir.tolist(),
                    "active": self.mj_model.light_active.tolist(),
                    "headlight_ambient": self.mj_model.vis.headlight.ambient.tolist(),
                    "headlight_diffuse": self.mj_model.vis.headlight.diffuse.tolist(),
                },
                "background": {
                    "table_rgb": self.mj_model.geom_rgba[self.table_visual_id, :3].tolist(),
                    "floor_rgb": self.mj_model.geom_rgba[self.floor_visual_id, :3].tolist(),
                },
            },
            "robot": {
                "joint_position_rad": self.mj_data.qpos[self.qpos_ids].tolist(),
                "joint_velocity_rad_s": self.mj_data.qvel[self.dof_ids].tolist(),
            },
            "workpiece": {
                "geometry": asdict(self.config.workpiece),
                "pose": {
                    "position_m": self.mj_model.body_pos[self.workpiece_id].tolist(),
                    "quaternion_wxyz": self.mj_model.body_quat[self.workpiece_id].tolist(),
                },
                "surface": {
                    "visual_rgb": self.mj_model.geom_rgba[
                        self.workpiece_visual_geom_ids, :3
                    ].tolist(),
                    "material_specular": float(
                        self.mj_model.mat_specular[self.workpiece_material_id]
                    ),
                    "material_shininess": float(
                        self.mj_model.mat_shininess[self.workpiece_material_id]
                    ),
                    "material_reflectance": float(
                        self.mj_model.mat_reflectance[self.workpiece_material_id]
                    ),
                    "texture": self.scene_randomization_parameters["texture"],
                },
            },
            "task": asdict(self.config.task),
        }

    def apply_scene_state(self, state: dict[str, Any]) -> None:
        """应用 scene bank 保存的实际光照、外观、位姿和机器人状态。"""
        scene = state["scene"]
        lighting = scene["lighting"]
        background = scene["background"]
        workpiece = state["workpiece"]
        surface = workpiece["surface"]
        self.mj_model.light_diffuse[:] = lighting["diffuse"]
        self.mj_model.light_pos[:] = lighting["position"]
        self.mj_model.light_dir[:] = lighting["direction"]
        self.mj_model.light_active[:] = lighting["active"]
        self.mj_model.vis.headlight.ambient[:] = lighting["headlight_ambient"]
        self.mj_model.vis.headlight.diffuse[:] = lighting["headlight_diffuse"]
        self.mj_model.geom_rgba[self.table_visual_id, :3] = background["table_rgb"]
        self.mj_model.geom_rgba[self.floor_visual_id, :3] = background["floor_rgb"]
        self.mj_model.body_pos[self.workpiece_id] = workpiece["pose"]["position_m"]
        self.mj_model.body_quat[self.workpiece_id] = workpiece["pose"]["quaternion_wxyz"]
        self.mj_model.geom_rgba[self.workpiece_visual_geom_ids, :3] = surface["visual_rgb"]
        self.mj_model.mat_specular[self.workpiece_material_id] = surface["material_specular"]
        self.mj_model.mat_shininess[self.workpiece_material_id] = surface["material_shininess"]
        self.mj_model.mat_reflectance[self.workpiece_material_id] = surface["material_reflectance"]
        texture = surface["texture"]
        pixels, _ = self.procedural_texture(int(texture["seed"]))
        address = int(self.mj_model.tex_adr[self.workpiece_texture_id])
        self.mj_model.tex_data[address : address + pixels.size] = pixels.reshape(-1)
        joints = np.asarray(state["robot"]["joint_position_rad"], dtype=np.float64)
        self.set_joint_position(joints)
        self.mj_data.qvel[self.dof_ids] = state["robot"]["joint_velocity_rad_s"]
        self.robosuite_sim.forward()

    def site_position(self, name: str) -> np.ndarray:
        """返回指定 site 的世界坐标位置。"""
        site_id = self.name_id(mujoco.mjtObj.mjOBJ_SITE, name)
        return self.mj_data.site_xpos[site_id].copy()

    def body_rotation(self, name: str) -> np.ndarray:
        """返回指定 body 的世界坐标旋转矩阵。"""
        body_id = self.name_id(mujoco.mjtObj.mjOBJ_BODY, name)
        return self.mj_data.xmat[body_id].reshape(3, 3).copy()

    def tcp_pose(self) -> Pose:
        """返回当前 TCP 世界位姿。"""
        matrix = self.mj_data.site_xmat[self.tcp_id].reshape(3, 3)
        return Pose(
            self.mj_data.site_xpos[self.tcp_id].copy(),
            matrix_to_quaternion(matrix),
        )

    def state(self) -> RobotState:
        """返回当前关节状态和 TCP 位姿。"""
        return RobotState(
            joint_position=self.mj_data.qpos[self.qpos_ids].copy(),
            joint_velocity=self.mj_data.qvel[self.dof_ids].copy(),
            tcp=self.tcp_pose(),
        )

    def set_joint_position(self, joint_position: np.ndarray) -> None:
        """直接设置六轴位置，并同步位置执行器目标、三维线缆与关节历史缓冲。"""
        self.mj_data.qpos[self.qpos_ids] = joint_position
        self.mj_data.qvel[:] = 0
        self.mj_data.ctrl[self.motor_ids] = joint_position
        self.last_joint_command = joint_position.copy()
        self.robosuite_sim.forward()
        if self.config.scene.pipe_top_calibrated:
            update_wrist_cable(self.mj_model, self.mj_data)
        if self.cur_time == 0:
            self.reset_qpos_history()
        else:
            self.qpos_history.append(self.mj_data.qpos[self.qpos_ids].copy())

    def pose_for_joint_position(self, joint_position: np.ndarray) -> Pose:
        """使用独立 IK 数据计算关节命令对应的 TCP 位姿。"""
        self.ik_data.qpos[:] = self.mj_data.qpos
        self.ik_data.qpos[self.qpos_ids] = joint_position
        mujoco.mj_forward(self.mj_model, self.ik_data)
        matrix = self.ik_data.site_xmat[self.tcp_id].reshape(3, 3)
        return Pose(
            self.ik_data.site_xpos[self.tcp_id].copy(),
            matrix_to_quaternion(matrix),
        )

    def randomize_joint_position(
        self,
        rng: np.random.Generator,
        max_offset_deg: list[float],
        attempts: int,
    ) -> tuple[np.ndarray, int]:
        """在预置构型或实测初态中心附近采样无碰撞初始关节位置。

        Args:
            rng: episode 专用随机数生成器。
            max_offset_deg: 六个关节各自允许的最大偏移角。
            attempts: 最大采样次数。

        Returns:
            实际关节偏移（度）和成功采样次数。
        """
        profiles = (
            self.config.scene.pipe_top_calibrated
            and self.config.randomization.sample_pipe_top_profiles
        )
        center = (
            np.radians(self.config.robot.initial_joint_deg)
            if self.config.scene.pipe_top_calibrated and not profiles
            else self.mj_data.qpos[self.qpos_ids].copy()
        )
        radius = np.radians(max_offset_deg)
        margin = self.config.safety.joint_position_margin_rad
        lower = np.maximum(center - radius, self.joint_ranges[:, 0] + margin)
        upper = np.minimum(center + radius, self.joint_ranges[:, 1] - margin)
        joint1_range = np.radians(self.config.randomization.initial_joint1_range_deg)
        if self.config.scene.pipe_top_calibrated and not profiles:
            lower[0] = max(lower[0], joint1_range[0])
            upper[0] = min(upper[0], joint1_range[1])
        else:
            lower[0] = max(joint1_range[0], self.joint_ranges[0, 0] + margin)
            upper[0] = min(joint1_range[1], self.joint_ranges[0, 1] - margin)
        table_top = self.config.scene.table_center_m[2] + self.config.scene.table_half_size_m[2]
        rpy = self.config.task.fixed_tcp_rpy_deg
        pre = None
        if profiles:
            # 实测预备点到初态距离的第 10 百分位约 117 mm，优先避免短距大转角组合。
            pre = self.site_position("seam_start")
            pre[2] += self.config.task.approach_distance_m
        for attempt in range(1, attempts + 1):
            if profiles:
                angles = sample_start_joints(rng, rpy is not None and rpy[2] < -80)
                candidate = np.radians(angles + rng.uniform(-1, 1, 6) * max_offset_deg)
                if not lower[0] <= candidate[0] <= upper[0] or np.any(
                    (candidate < self.joint_ranges[:, 0] + margin)
                    | (candidate > self.joint_ranges[:, 1] - margin)
                ):
                    continue
            else:
                candidate = rng.uniform(lower, upper)
            self.set_joint_position(candidate)
            position = self.tcp_pose().position
            if self.collision or position[2] <= table_top:
                continue
            # 仅在实测初态高度范围内保留候选构型。
            if pre is not None and (
                not 0.37 < position[2] < 0.64
                or (attempt == 1 and np.linalg.norm(position - pre) < 0.12)
            ):
                continue
            return np.degrees(candidate - center), attempt
        self.set_joint_position(center)
        raise RuntimeError(f"cannot sample collision-free initial joints after {attempts} attempts")

    def solve_ik(
        self,
        target: Pose,
        seed_joint_position: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """在独立 ``MjData`` 上使用阻尼最小二乘法求解 IK。

        独立数据避免在 robosuite 的 ``mj_step1`` / ``mj_step2`` 之间改写主
        仿真状态。

        Args:
            target: 世界坐标系下的目标 TCP 位姿。
            seed_joint_position: 可选的六轴初值；连续轨迹规划使用上一帧解，
                单步控制默认从当前实际关节位置开始。

        Returns:
            六关节解和最终六维位姿误差范数。
        """
        robot = self.config.robot
        data = self.ik_data
        data.qpos[:] = self.mj_data.qpos
        if seed_joint_position is not None:
            data.qpos[self.qpos_ids] = seed_joint_position
        data.qvel[:] = self.mj_data.qvel
        mujoco.mj_forward(self.mj_model, data)
        residual = float("inf")
        remaining_iterations = robot.ik_iterations
        while remaining_iterations:
            matrix = data.site_xmat[self.tcp_id].reshape(3, 3)
            error = np.concatenate(
                [
                    target.position - data.site_xpos[self.tcp_id],
                    rotation_error(
                        target.quaternion_wxyz,
                        matrix_to_quaternion(matrix),
                    ),
                ]
            )
            residual = float(np.linalg.norm(error))
            if residual <= robot.ik_tolerance:
                break
            jacobian_position = np.zeros((3, self.mj_model.nv))
            jacobian_rotation = np.zeros((3, self.mj_model.nv))
            mujoco.mj_jacSite(
                self.mj_model,
                data,
                jacobian_position,
                jacobian_rotation,
                self.tcp_id,
            )
            jacobian = np.vstack(
                [
                    jacobian_position[:, self.dof_ids],
                    jacobian_rotation[:, self.dof_ids],
                ]
            )
            regularizer = robot.ik_damping**2 * np.eye(6)
            delta = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + regularizer,
                error,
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
            remaining_iterations -= 1
        matrix = data.site_xmat[self.tcp_id].reshape(3, 3)
        final_error = np.concatenate(
            [
                target.position - data.site_xpos[self.tcp_id],
                rotation_error(
                    target.quaternion_wxyz,
                    matrix_to_quaternion(matrix),
                ),
            ]
        )
        residual = float(np.linalg.norm(final_error))
        return data.qpos[self.qpos_ids].copy(), residual

    def perturb_tcp(
        self,
        offset: np.ndarray,
        rotation_vector: np.ndarray | None = None,
    ) -> bool:
        """给 TCP 施加位置和姿态扰动，用于生成恢复样本。

        Args:
            offset: 三维世界系位置偏移，单位为米。
            rotation_vector: 三维旋转向量，单位为弧度。

        Returns:
            扰动是否成功且未产生碰撞。
        """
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
        """返回当前时刻是否存在需要中止任务的有效碰撞。"""
        return bool(self.collision_pairs)

    @property
    def collision_pairs(self) -> tuple[tuple[str, str], ...]:
        """返回有效碰撞对，忽略焊丝尖端对工件的浅层正常接触。"""
        return self.collision_pairs_for(self.mj_data)

    def collision_pairs_for(self, data: mujoco.MjData) -> tuple[tuple[str, str], ...]:
        """读取指定仿真状态中的有效碰撞对。

        Args:
            data: 主仿真状态或轨迹预检使用的独立 MuJoCo 状态。

        Returns:
            去除焊丝尖端正常擦碰后的几何体名称对。
        """
        pairs: list[tuple[str, str]] = []
        for index, contact in enumerate(data.contact):
            geom_ids = (contact.geom1, contact.geom2)
            if self.torch_tip_id in geom_ids:
                other_id = contact.geom2 if contact.geom1 == self.torch_tip_id else contact.geom1
                if other_id in self.workpiece_geom_ids:
                    # 刚性位置伺服会把亚毫米穿透放大为数百牛的瞬时接触力，
                    # 因此先用几何深度识别焊丝尖端在焊缝上的正常擦碰。
                    if contact.dist >= -self.config.safety.tip_contact_penetration_limit_m:
                        continue
                    force = np.zeros(6)
                    mujoco.mj_contactForce(self.mj_model, data, index, force)
                    if np.linalg.norm(force[:3]) < self.config.safety.tip_contact_force_limit_n:
                        continue
            names = tuple(
                mujoco.mj_id2name(
                    self.mj_model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    geom_id,
                )
                or f"geom_{geom_id}"
                for geom_id in geom_ids
            )
            pairs.append((names[0], names[1]))
        return tuple(pairs)


register_env(WeldingEnv)

__all__ = ["WeldingEnv"]
