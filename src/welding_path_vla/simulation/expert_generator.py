"""
根据有向焊缝几何生成接近、跟踪和退出参考轨迹。

该模块实现了从当前 TCP 位姿到指定有向焊缝（直线或圆弧）的完整专家轨迹规划，
包括抬升、水平转移、下降、焊缝跟踪和法向退出等阶段。所有轨迹帧以固定控制频率
离散，并输出世界坐标系下的目标位姿（位置 + 四元数姿态）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.domain import Phase, Pose
from welding_path_vla.core.geometry import matrix_to_quaternion, quaternion_to_matrix
from welding_path_vla.simulation.tasks import SeamFrame, SeamPath, SquareFilletSeamPath


@dataclass(slots=True)
class ReferenceFrame:
    """焊接路径中的一个参考帧。

    Attributes:
        pose: 世界坐标目标位姿。
        phase: 接近、跟踪或退出阶段。
        seam_progress: 有向焊缝归一化进度；非跟踪阶段取相邻边界值。
    """

    pose: Pose
    phase: Phase
    seam_progress: float


class ExpertTrajectory:
    """从当前 TCP 到任意 ``SeamPath`` 的完整专家轨迹。

    该类根据配置参数和焊缝几何信息，生成一条包含接近、跟踪和退出阶段的平滑轨迹。
    轨迹生成考虑了焊枪的工艺角度（工作角、行走角、滚转角）以及安全抬升高度等约束，
    并保证姿态的连续性（避免圆周焊接时的姿态跳变）。
    """

    def __init__(
        self,
        config: AppConfig,
        initial: Pose,
        seam: SeamPath,
        build_frames: bool = True,
        rng: np.random.Generator | None = None,
    ) -> None:
        """构建抬升、转移、下降、跟踪和退出轨迹。

        Args:
            config: 全局应用配置，包含任务参数（速度、角度、距离等）和时序参数。
            initial: 当前 TCP 世界位姿（通常为机械臂初始末端位姿）。
            seam: 当前工件提供的有向直线或圆弧焊缝，包含起点/终点局部标架和长度。
            build_frames: 是否立即离散完整轨迹；在 staging IK 只需要关键位姿时可设为
                False，以节省计算开销。
            rng: 采集时沿用每段独立的随机流，单独构建时使用配置种子。
        """
        self.config = config
        self.rng = rng if rng is not None else np.random.default_rng(config.collection.seed)
        self.initial = initial
        self.seam = seam

        # 焊缝起点/终点局部标架及其位置
        self.start_frame = seam.start
        self.end_frame = seam.end
        self.seam_start = self.start_frame.position
        self.seam_end = self.end_frame.position

        # 起点处的切向和法向（用于后续姿态计算）
        self.tangent = self.start_frame.tangent
        self.normal = self.start_frame.normal

        # 根据起点局部标架计算固定的焊接姿态（四元数）
        self.fixed_welding_quaternion = self.geometric_welding_orientation(self.start_frame)
        # 焊接姿态的初始值（在跟踪过程中可能会根据姿态跟随比例进行调整）
        self.welding_quaternion = self.fixed_welding_quaternion

        # 计算接近起点和退出终点：沿焊枪轴线方向偏移设定距离
        start_approach = self.approach_direction(self.start_frame)
        end_approach = self.approach_direction(self.end_frame)
        self.pre = self.seam_start + config.task.approach_distance_m * start_approach
        self.post = self.seam_end + config.task.retreat_distance_m * end_approach

        # 抬升高度：取当前 TCP 高度和焊缝起点上方安全间隙的较大值
        self.staging_height = max(
            float(initial.position[2]),
            float(self.seam_start[2] + config.task.staging_clearance_m),
        )

        # 抬升目标点（保持水平位置，只改变高度）
        self.lift = initial.position.copy()
        self.lift[2] = self.staging_height

        # 焊缝起点正上方（与 pre 点等高）
        self.above_pre = self.pre.copy()
        self.above_pre[2] = self.staging_height
        self.frames = self.build_frames() if build_frames else []

    def approach_direction(self, frame: SeamFrame) -> np.ndarray:
        """按统一的 work/travel 定义计算焊枪轴线方向。

        该函数根据配置的工作角和行走角，基于焊缝局部标架计算焊枪 TCP 的 Z 轴方向
        （即焊枪指向焊缝的方向）。工作角（work_angle）绕焊缝切向旋转参考法向，
        行走角（travel_angle）使焊枪在工作角轴线与切向之间前后倾斜。

        Args:
            frame: 焊缝局部标架（包含切向、法向和工作参考方向）。

        Returns:
            单位向量，表示焊枪 TCP 的 Z 轴在世界坐标系中的方向。
        """
        work = np.radians(self.config.task.work_angle_deg)
        travel = np.radians(self.config.task.travel_angle_deg)

        # 先绕切向旋转工作参考方向得到工作角后的轴线
        work_axis = Rotation.from_rotvec(work * frame.tangent).apply(frame.work_reference)

        # 再在 work_axis 与切向形成的平面内倾斜 travel 角
        # 公式：direction = cos(travel)*work_axis - sin(travel)*tangent
        direction = np.cos(travel) * work_axis - np.sin(travel) * frame.tangent
        return direction / np.linalg.norm(direction)

    def geometric_welding_orientation(self, frame: SeamFrame) -> np.ndarray:
        """根据当前焊缝局部标架计算完整跟随姿态。

        该方法构建一个右手坐标系，使得：
          - Z 轴与焊枪轴线方向一致（由 approach_direction 计算）；
          - X 轴尽可能与焊缝切向对齐（正交化后）；
          - Y 轴由右手定则确定。
        然后在此基础上施加绕 Z 轴的工具滚转角（tool_roll_deg）。

        Args:
            frame: 当前焊缝局部标架。

        Returns:
            wxyz 顺序的 TCP 姿态四元数。
        """
        fixed = self.config.task.fixed_tcp_rpy_deg
        if fixed is not None:
            return matrix_to_quaternion(Rotation.from_euler("xyz", fixed, degrees=True).as_matrix())
        if (
            self.config.scene.pipe_top_calibrated
            and self.config.workpiece.kind == "flat_butt_plate"
        ):
            # 对接平板直缝：探针竖直向下，腕部相机水平视向垂直于平板长边并朝向机械臂底座 (-X)。
            seam_xy = self.seam_end[:2] - self.seam_start[:2]
            if seam_xy[1] < 0:
                seam_xy = -seam_xy
            plate_yaw_deg = float(np.degrees(np.arctan2(seam_xy[1], seam_xy[0]))) - 90.0
            tcp_yaw_deg = plate_yaw_deg - 0.27 + self.config.task.tool_roll_deg
            return matrix_to_quaternion(
                Rotation.from_euler("xyz", [180.0, 0.0, tcp_yaw_deg], degrees=True).as_matrix()
            )
        if (
            self.config.scene.pipe_top_calibrated
            and self.config.workpiece.kind == "t_gusset_corner"
        ):
            # 竖直内角：探针前倾约 30.6°，偏航角 rz 沿两垂直立板 45° 角平分线并允许左右小幅波动。
            u_open = self.start_frame.normal[:2]
            bisect_deg = float(np.degrees(np.arctan2(u_open[1], u_open[0])))
            rz_deg = bisect_deg + self.config.task.tool_roll_deg
            pitch_deg = 30.6 + self.config.task.travel_angle_deg
            return matrix_to_quaternion(
                Rotation.from_euler("xyz", [180.0, pitch_deg, rz_deg], degrees=True).as_matrix()
            )
        if (
            self.config.scene.pipe_top_calibrated
            and self.config.workpiece.kind == "square_tube_channel"
        ):
            # 方管底座双边角焊：探针外倾约 36° 避开 147 mm 方管，腕部相机正交于所跟直边。
            u_out = frame.normal[:2]
            az_out_deg = float(np.degrees(np.arctan2(u_out[1], u_out[0])))
            tilt_deg = 36.0 + self.config.task.travel_angle_deg
            rz_deg = az_out_deg + self.config.task.tool_roll_deg
            return matrix_to_quaternion(
                Rotation.from_euler("xyz", [180.0, tilt_deg, rz_deg], degrees=True).as_matrix()
            )
        z_axis = self.approach_direction(frame)
        x_axis = frame.tangent - np.dot(frame.tangent, z_axis) * z_axis
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        x_axis = np.cross(y_axis, z_axis)
        seam_rotation = np.column_stack([x_axis, y_axis, z_axis])
        roll = Rotation.from_euler(
            "z",
            self.config.task.tool_roll_deg,
            degrees=True,
        ).as_matrix()
        return matrix_to_quaternion(seam_rotation @ roll)

    def follow_orientation(
        self,
        previous_output: np.ndarray,
        previous_geometric: np.ndarray,
        current_geometric: np.ndarray,
    ) -> np.ndarray:
        """按比例累积相邻焊缝帧之间的小旋转。

        逐点从起始姿态做 SLERP 会在圆周超过 180° 时切换最短旋转方向，
        产生不连续姿态。相邻帧增量始终很小，累积后可稳定覆盖完整圆周。

        Args:
            previous_output: 上一帧实际输出的 wxyz 姿态。
            previous_geometric: 上一帧完整几何跟随姿态。
            current_geometric: 当前帧完整几何跟随姿态。

        Returns:
            连续且按配置比例跟随的 wxyz 姿态。
        """
        previous_matrix = quaternion_to_matrix(previous_geometric)
        current_matrix = quaternion_to_matrix(current_geometric)
        rotation_vector = Rotation.from_matrix(previous_matrix.T @ current_matrix).as_rotvec()
        scaled_delta = Rotation.from_rotvec(
            self.config.task.orientation_follow_ratio * rotation_vector
        ).as_matrix()
        return matrix_to_quaternion(quaternion_to_matrix(previous_output) @ scaled_delta)

    def transport_welding_orientation(
        self,
        previous_orientation: np.ndarray,
        previous_frame: SeamFrame,
        current_frame: SeamFrame,
    ) -> np.ndarray:
        """用最小旋转把上一焊枪轴平行运输到当前焊枪轴。

        圆管整周若每帧都强制 TCP X 轴对齐切向，会额外让腕部滚转 360°；这不是
        焊接工艺要求，也会把连续 IK 推到关节限位。平行运输只跟随 work/travel
        决定的实际焊枪轴，保留上一帧滚转，因此 ``orientation_follow_ratio=1``
        仍表示完整轴线跟随，同时避免无意义的腕部绕枪轴旋转。
        """
        previous_axis = self.approach_direction(previous_frame)
        current_axis = self.approach_direction(current_frame)
        cross = np.cross(previous_axis, current_axis)
        cross_norm = float(np.linalg.norm(cross))
        if cross_norm < 1e-12:
            return previous_orientation.copy()
        angle = np.arctan2(cross_norm, np.dot(previous_axis, current_axis))
        delta = Rotation.from_rotvec(angle * cross / cross_norm).as_matrix()
        return matrix_to_quaternion(delta @ quaternion_to_matrix(previous_orientation))

    def segment(
        self,
        start: np.ndarray,
        end: np.ndarray,
        phase: Phase,
        start_quaternion: np.ndarray,
        end_quaternion: np.ndarray,
        seam_progress: float,
        speed_mps: float,
    ) -> list[ReferenceFrame]:
        """生成一段直线过渡，并使用 SLERP 连续插值姿态。

        Args:
            start: 世界坐标起点。
            end: 世界坐标终点。
            phase: 轨迹阶段。
            start_quaternion: 起点 wxyz 姿态。
            end_quaternion: 终点 wxyz 姿态。
            seam_progress: 该过渡段记录的焊缝边界进度。
            speed_mps: 当前阶段的 TCP 平移速度。

        Returns:
            不重复起点、包含终点的参考帧序列。
        """
        distance = float(np.linalg.norm(end - start))
        hz = self.config.timing.policy_hz
        if self.config.scene.pipe_top_calibrated:
            exiting = phase == Phase.RETREAT
            descending = not exiting and np.array_equal(end, self.seam_start)
            # 真机接近时平移与姿态同时结束，转角较大时受平均角速度约束。
            angle = 2 * np.arccos(np.clip(abs(start_quaternion @ end_quaternion), 0, 1))
            rot_rate_deg = 7.2 if self.config.workpiece.kind == "t_gusset_corner" else 9.2
            rotation_time = angle / np.deg2rad(rot_rate_deg)
            duration = max(distance / speed_mps, rotation_time)
            if self.config.workpiece.kind == "flat_butt_plate":
                ramp = 0.22 if exiting else 0.28
            elif self.config.workpiece.kind == "t_gusset_corner":
                ramp = 0.34 if exiting else 0.38
            else:
                ramp = 0.37 if exiting else 0.4
            progress = motion_progress(
                self.rng,
                hz,
                duration,
                0 if descending else ramp,
                ramp if descending or exiting else 0,
                phase,
            )
            # 姿态从静止平滑加速再减速，直线中段的角速度最高。
            time = np.arange(1, len(progress) + 1) / len(progress)
            rotation = (
                progress if rotation_time == duration else time**3 * (10 + time * (-15 + 6 * time))
            )
        else:
            count = max(1, int(np.ceil(distance * hz / speed_mps)))
            progress = rotation = np.arange(1, count + 1) / count
        return [
            ReferenceFrame(
                Pose(
                    start + t * (end - start),
                    interpolate_quaternion(start_quaternion, end_quaternion, u),
                ),
                phase,
                seam_progress,
            )
            for t, u in zip(progress, rotation, strict=True)
        ]

    def track_frames(self) -> list[ReferenceFrame]:
        """按焊接速度离散焊缝，并连续累积圆弧姿态增量。

        对于圆弧焊缝，直接使用全局几何姿态可能会在超过半圆时产生姿态跳变，
        因此采用相邻帧增量累积的方式保证姿态连续。对于轴对称为主的焊缝
        （工作角和行走角接近 0），使用平行运输法避免额外的滚转。

        Returns:
            焊缝跟踪阶段的参考帧列表。
        """
        # 根据焊缝长度、焊接速度和策略频率确定离散帧数
        count = max(
            1,
            int(
                np.ceil(
                    self.seam.length_m * self.config.timing.policy_hz / self.config.task.speed_mps
                )
            ),
        )
        if self.config.scene.pipe_top_calibrated and isinstance(self.seam, SquareFilletSeamPath):
            # 方管双边+90°圆角：两段直线按 10 mm/s 巡航，圆角按实测 ~15°/s 平滑转向 90°。
            hz = self.config.timing.policy_hz
            line_m = self.seam.straight_length_m
            arc_m = self.seam.arc_length_m
            total_m = self.seam.length_m
            p_arc0 = line_m / total_m
            p_arc1 = (line_m + arc_m) / total_m
            line_dur = line_m / self.config.task.speed_mps
            # 实测 90° 外圆角转动角速度约 15.2°/s（允许小幅随机变化 14–16.5°/s）。
            corner_rate_deg = float(self.rng.uniform(14.0, 16.5))
            arc_dur = max(arc_m / self.config.task.speed_mps, 90.0 / corner_rate_deg)
            p1 = motion_progress(self.rng, hz, line_dur, 0.12, 0.12, Phase.TRACK) * p_arc0
            p_arc = p_arc0 + motion_progress(self.rng, hz, arc_dur, 0.18, 0.18, Phase.TRACK) * (
                p_arc1 - p_arc0
            )
            p2 = p_arc1 + motion_progress(self.rng, hz, line_dur, 0.12, 0.12, Phase.TRACK) * (
                1.0 - p_arc1
            )
            progress_seq = np.concatenate([p1, p_arc, p2])
            return [
                ReferenceFrame(
                    Pose(
                        self.seam.sample(float(t)).position,
                        self.geometric_welding_orientation(self.seam.sample(float(t))),
                    ),
                    Phase.TRACK,
                    float(t),
                )
                for t in progress_seq
            ]
        if self.config.task.fixed_tcp_rpy_deg is not None or (
            self.config.scene.pipe_top_calibrated
            and self.config.workpiece.kind in {"flat_butt_plate", "t_gusset_corner"}
        ):
            progress = np.arange(1, count + 1) / count
            if self.config.scene.pipe_top_calibrated:
                progress = motion_progress(
                    self.rng,
                    self.config.timing.policy_hz,
                    self.seam.length_m / self.config.task.speed_mps,
                    0.09,
                    0.09,
                    Phase.TRACK,
                )
            return [
                ReferenceFrame(
                    Pose(self.seam.sample(t).position, self.fixed_welding_quaternion.copy()),
                    Phase.TRACK,
                    float(t),
                )
                for t in progress
            ]
        frames: list[ReferenceFrame] = []
        previous_frame = self.start_frame
        previous_geometric = self.fixed_welding_quaternion
        output_orientation = self.fixed_welding_quaternion
        for index in range(1, count + 1):
            progress = index / count
            seam_frame = self.seam.sample(progress)  # 采样焊缝上的点
            # 判断是否接近轴对称（工作角和行走角都很小），此时使用平行运输
            axisymmetric = (
                abs(self.config.task.work_angle_deg) < 5
                and abs(self.config.task.travel_angle_deg) < 5
            )
            # 计算当前帧的“几何目标姿态”（未应用跟随比例）
            current_geometric = (
                # 平行运输：只跟随焊枪轴，保留滚转
                self.transport_welding_orientation(
                    previous_geometric,
                    previous_frame,
                    seam_frame,
                )
                if axisymmetric
                # 完整几何跟随：根据局部标架计算姿态
                else self.geometric_welding_orientation(seam_frame)
            )
            # 按 orientation_follow_ratio 比例累积增量，得到实际输出姿态
            output_orientation = self.follow_orientation(
                output_orientation,
                previous_geometric,
                current_geometric,
            )
            frames.append(
                ReferenceFrame(
                    Pose(
                        seam_frame.position,
                        output_orientation,
                    ),
                    Phase.TRACK,
                    progress,
                )
            )
            # 更新上一帧状态
            previous_frame = seam_frame
            previous_geometric = current_geometric
        return frames

    def build_frames(self) -> list[ReferenceFrame]:
        """按安全接近、焊缝跟踪和法向退出的顺序拼接完整轨迹。

        轨迹阶段：
          1. 抬升：从当前 TCP 垂直上升到安全高度；
          2. 水平转移：从抬升点水平移动到焊缝起点的正上方；
          3. 下降：从正上方下降到接近起点（pre 点）；
          4. 最终接近：从 pre 点沿焊枪轴缓慢移动到焊缝起点；
          5. 起焊点短暂停顿（用于消除残余误差）；
          6. 焊缝跟踪；
          7. 法向退出：从焊缝终点沿焊枪轴缓慢后退。
        """
        initial_quaternion = self.initial.quaternion_wxyz
        start_quaternion = self.welding_quaternion
        track = self.track_frames()
        end_quaternion = track[-1].pose.quaternion_wxyz
        pre = self.pre
        post = self.post
        if self.config.scene.pipe_top_calibrated:
            if self.config.workpiece.kind == "flat_butt_plate":
                # 四点直线路径：起焊点上方（非正上方）→ 下降起焊点 → 焊缝结束点 → 抬起（非正上方）。
                u_t = self.seam_end[:2] - self.seam_start[:2]
                u_t = u_t / max(float(np.linalg.norm(u_t)), 1e-9)
                u_n = np.array([-u_t[1], u_t[0]])
                pre_t = float(self.rng.uniform(-0.010, 0.006))
                pre_n = float(self.rng.uniform(-0.005, 0.005))
                pre_z = float(self.rng.uniform(0.036, 0.058))
                pre = self.seam_start + np.array(
                    [
                        pre_t * u_t[0] + pre_n * u_n[0],
                        pre_t * u_t[1] + pre_n * u_n[1],
                        pre_z,
                    ]
                )
                ret_t = float(self.rng.uniform(0.006, 0.028))
                ret_n = float(self.rng.uniform(-0.007, 0.007))
                ret_z = float(self.rng.uniform(0.036, 0.058))
                post = self.seam_end + np.array(
                    [
                        ret_t * u_t[0] + ret_n * u_n[0],
                        ret_t * u_t[1] + ret_n * u_n[1],
                        ret_z,
                    ]
                )
            elif self.config.workpiece.kind == "t_gusset_corner":
                # 竖焊沿探针轴反方向（斜向上退出开口腔）进出，避开两面立板与底板，兼容正反向。
                probe_back = -quaternion_to_matrix(start_quaternion)[:, 2]
                u_open = self.start_frame.normal[:2]
                u_open = u_open / max(float(np.linalg.norm(u_open)), 1e-9)
                u_side = np.array([-u_open[1], u_open[0]])
                dist_app = float(self.rng.uniform(0.025, 0.042))
                app_lat = float(self.rng.uniform(-0.005, 0.005))
                app_z = float(self.rng.uniform(-0.004, 0.008))
                pre = (
                    self.seam_start
                    + dist_app * probe_back
                    + np.array([app_lat * u_side[0], app_lat * u_side[1], app_z])
                )
                dist_ret = float(self.rng.uniform(0.030, 0.052))
                ret_lat = float(self.rng.uniform(-0.007, 0.007))
                ret_z = float(self.rng.uniform(-0.004, 0.010))
                post = (
                    self.seam_end
                    + dist_ret * probe_back
                    + np.array([ret_lat * u_side[0], ret_lat * u_side[1], ret_z])
                )
            elif self.config.workpiece.kind == "square_tube_channel":
                # 沿首/末段探针外倾反方向进出，清晰避开 147 mm 高方管并兼容正反向。
                probe_back_start = -quaternion_to_matrix(start_quaternion)[:, 2]
                probe_back_end = -quaternion_to_matrix(end_quaternion)[:, 2]
                t_start = self.start_frame.tangent
                t_end = self.seam.sample(1.0).tangent
                dist_app = float(self.rng.uniform(0.036, 0.052))
                app_t = float(self.rng.uniform(-0.008, 0.004))
                app_z = float(self.rng.uniform(0.006, 0.016))
                pre = (
                    self.seam_start
                    + dist_app * probe_back_start
                    + app_t * t_start
                    + np.array([0.0, 0.0, app_z])
                )
                dist_ret = float(self.rng.uniform(0.030, 0.044))
                ret_t = float(self.rng.uniform(0.004, 0.014))
                ret_z = float(self.rng.uniform(0.004, 0.012))
                post = (
                    self.seam_end
                    + dist_ret * probe_back_end
                    + ret_t * t_end
                    + np.array([0.0, 0.0, ret_z])
                )
            else:
                # 实拍圆管退出方向相对竖直方向存在约 2°–11° 的小倾角。
                tilt_rad = np.radians(float(self.rng.uniform(2.0, 11.0)))
                azim = float(self.rng.uniform(0.0, 2.0 * np.pi))
                retreat_dir = np.array(
                    [
                        np.sin(tilt_rad) * np.cos(azim),
                        np.sin(tilt_rad) * np.sin(azim),
                        np.cos(tilt_rad),
                    ]
                )
                post = self.seam_end + self.config.task.retreat_distance_m * retreat_dir
        descend = self.segment(
            pre,
            self.seam_start,
            Phase.APPROACH,
            start_quaternion,
            start_quaternion,
            0.0,
            self.config.task.approach_speed_mps,
        )
        retreat = self.segment(
            self.seam_end,
            post,
            Phase.RETREAT,
            end_quaternion,
            end_quaternion,
            1.0,
            self.config.task.retreat_speed_mps,
        )
        if self.config.scene.pipe_top_calibrated:
            # 示范从随机初态直接插补至起焊点上方（pre），不经过统一高度的水平转移。
            approach = self.segment(
                self.initial.position,
                pre,
                Phase.APPROACH,
                initial_quaternion,
                start_quaternion,
                0.0,
                self.config.task.approach_speed_mps,
            )
            # 在预备点两侧用二次 Bézier 过渡，避免直接切换两段速度方向。
            half = min(
                round(0.17 * self.config.timing.policy_hz), len(approach) - 1, len(descend) - 1
            )
            if half:
                start = approach[-half - 1].pose.position
                end = descend[half - 1].pose.position
                for i, frame in enumerate(approach[-half:] + descend[: half - 1], 1):
                    t = i / (2 * half)
                    frame.pose.position[:] = (
                        (1 - t) ** 2 * start + 2 * t * (1 - t) * pre + t**2 * end
                    )
            # 首尾停留时间按各任务 v3 20 Hz 示教中的静止占比拟合。
            hz = self.config.timing.policy_hz
            if self.config.workpiece.kind == "flat_butt_plate":
                before = round(hz * np.clip(self.rng.lognormal(np.log(1.30), 0.35), 0.65, 2.3))
                after = round(hz * np.clip(self.rng.lognormal(np.log(0.86), 0.35), 0.30, 1.6))
            elif self.config.workpiece.kind == "t_gusset_corner":
                before = round(hz * np.clip(self.rng.lognormal(np.log(1.12), 0.25), 0.65, 1.8))
                after = round(hz * np.clip(self.rng.lognormal(np.log(0.75), 0.40), 0.25, 1.8))
            elif self.config.workpiece.kind == "square_tube_channel":
                before = round(hz * np.clip(self.rng.lognormal(np.log(1.45), 0.25), 0.85, 2.2))
                after = round(hz * np.clip(self.rng.lognormal(np.log(1.50), 0.25), 0.85, 2.4))
            else:
                before = round(hz * np.clip(self.rng.lognormal(np.log(1.38), 0.32), 0.65, 2.3))
                after = round(hz * np.clip(self.rng.lognormal(np.log(1.42), 0.35), 0.70, 2.4))
            return (
                [ReferenceFrame(self.initial, Phase.APPROACH, 0.0)] * before
                + approach
                + descend
                + [descend[-1]] * round(hz * self.rng.uniform(0.07, 0.19))
                + track
                + [ReferenceFrame(track[-1].pose, Phase.RETREAT, 1.0)]
                * round(hz * self.rng.uniform(0.05, 0.15))
                + retreat
                + [retreat[-1]] * after
            )

        lift = self.segment(
            self.initial.position,
            self.lift,
            Phase.APPROACH,
            initial_quaternion,
            initial_quaternion,
            0.0,
            self.config.task.approach_speed_mps,
        )
        transfer = self.segment(
            self.lift,
            self.above_pre,
            Phase.APPROACH,
            initial_quaternion,
            start_quaternion,
            0.0,
            self.config.task.approach_speed_mps,
        )
        lower = self.segment(
            self.above_pre,
            self.pre,
            Phase.APPROACH,
            start_quaternion,
            start_quaternion,
            0.0,
            self.config.task.approach_speed_mps,
        )
        # 起焊点短暂停稳，让位置伺服消除下降段残余误差；这些帧仍属于接近阶段，
        # 不会把控制器的瞬态误差错误计入焊缝跟踪质量。
        settle = [
            ReferenceFrame(
                Pose(self.seam_start.copy(), start_quaternion.copy()), Phase.APPROACH, 0.0
            )
            for _ in range(round(0.25 * self.config.timing.policy_hz))
        ]
        return lift + transfer + lower + descend + settle + track + retreat


def motion_progress(
    rng: np.random.Generator, hz: float, duration: float, rise: float, fall: float, phase: Phase
) -> np.ndarray:
    """按真机梯形速度曲线生成无量纲路程进度，精确落在终点。

    Args:
        rng: 本段采集的可复现随机流。
        hz: 参考帧频率，单位 Hz。
        duration: 按巡航速度走完整段所需秒数。
        rise: 起步加速秒数，零表示承接上一段。
        fall: 末端减速秒数，零表示与下一段衔接。
        phase: 选择对应阶段的巡航速度波动模型。

    Returns:
        每个时间步结束时的累计进度。仅改变路径采样时刻，不修改观测。
    """
    count = max(1, round(hz * (duration + (rise + fall) / 2)))
    time = (np.arange(count) + 0.5) / hz
    speed = np.ones(count)
    if rise:
        speed = np.minimum(speed, time / rise)
    if fall:
        speed = np.minimum(speed, time[::-1] / fall)
    # 按策略频率选择巡航相对速度标准差与 FIR 滤波核；20 Hz 系数由 v3 实测自相关拟合。
    if hz <= 22:
        variation, kernel = {
            Phase.APPROACH: (0.019, [0.95, 0.14, -0.05, -0.02, 0.0]),
            Phase.TRACK: (0.030, [0.88, 0.36, -0.18, -0.22, 0.04]),
            Phase.RETREAT: (0.024, [0.92, 0.12, -0.10, -0.06, 0.0]),
        }[phase]
    else:
        variation, kernel = {
            Phase.APPROACH: (0.032, [0.83, -0.21, 0.36, -0.14, 0.37, -0.07, 0.43]),
            Phase.TRACK: (0.042, [0.90, 0.14, 0.36, -0.25, 0.08, -0.33, 0.13]),
            Phase.RETREAT: (0.030, [1.02, -0.04, 0.21, -0.18, 0.09, -0.19, -0.04]),
        }[phase]
    noise = rng.standard_normal(count + len(kernel) - 1)
    ripple = np.convolve(noise, kernel, mode="valid")
    travel = np.cumsum(speed * (1 + variation * ripple))
    return travel / travel[-1]


def interpolate_quaternion(
    start_wxyz: np.ndarray,
    end_wxyz: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """使用 scipy 对两个 wxyz 四元数做球面线性插值。

    Args:
        start_wxyz: 起始 wxyz 四元数。
        end_wxyz: 终止 wxyz 四元数。
        alpha: 插值比例 ``[0, 1]``。

    Returns:
        插值后的 wxyz 四元数。
    """
    start = np.roll(start_wxyz, -1)
    end = np.roll(end_wxyz, -1)
    value = Slerp([0, 1], Rotation.from_quat([start, end]))([alpha]).as_quat()[0]
    return np.roll(value, 1)
