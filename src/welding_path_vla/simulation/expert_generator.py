"""根据有向焊缝与工件规格生成 v3 接近、跟踪和退出专家参考轨迹。

本模块仅负责通用插值、Bézier 预备圆滑过渡与阶段拼接；工件专属的跟踪姿态、
进退方向、加减速斜坡、停留时长与分段速度曲线均由 ``WorkpieceSpec`` 提供。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.domain import Phase, Pose
from welding_path_vla.core.geometry import matrix_to_quaternion, quaternion_to_matrix
from welding_path_vla.simulation.models.workpieces import (
    get_workpiece_spec,
    motion_progress,
)
from welding_path_vla.simulation.tasks import SeamFrame, SeamPath


@dataclass(slots=True)
class ReferenceFrame:
    """焊接参考轨迹中的单个时间步目标帧。

    Attributes:
        pose: 世界坐标目标 TCP 位姿。
        phase: 所属轨迹阶段（接近 / 跟踪 / 退出）。
        seam_progress: 有向焊缝归一化进度；非跟踪阶段取相邻边界值（0.0 或 1.0）。
        recovery: 是否属于避障对准或入缝纠偏窗口。
    """

    pose: Pose
    phase: Phase
    seam_progress: float
    recovery: bool = False


class ExpertTrajectory:
    """从当前 TCP 位姿到任意 ``SeamPath`` 的完整 v3 专家参考轨迹。"""

    def __init__(
        self,
        config: AppConfig,
        initial: Pose,
        seam: SeamPath,
        build_frames: bool = True,
        rng: np.random.Generator | None = None,
        recovery: bool = False,
    ) -> None:
        """初始化关键位姿并按需离散完整轨迹帧。

        Args:
            config: 全局应用配置。
            initial: 当前 TCP 世界位姿。
            seam: 当前工件位姿对应的有向焊缝路径。
            build_frames: 设为 False 时仅计算 staging 所需的起止关键位姿。
            rng: 当前轨迹的可复现随机流。
            recovery: 是否在当前回合生成起焊避障对准或入缝平滑纠偏轨迹。
        """
        self.config = config
        self.spec = get_workpiece_spec(config.workpiece.kind)
        self.rng = rng if rng is not None else np.random.default_rng(config.collection.seed)
        self.initial = initial
        self.seam = seam
        self.recovery = recovery
        self.recovery_mode = "none"

        self.start_frame = seam.start
        self.end_frame = seam.end
        self.seam_start = self.start_frame.position
        self.seam_end = self.end_frame.position
        self.tangent = self.start_frame.tangent
        self.normal = self.start_frame.normal

        self.welding_quaternion = self.geometric_welding_orientation(self.start_frame)
        self.pre = self.seam_start + config.task.approach_distance_m * self.start_frame.normal
        self.post = self.seam_end + config.task.retreat_distance_m * self.end_frame.normal
        self.staging_height = max(
            float(initial.position[2]),
            float(self.seam_start[2] + config.task.staging_clearance_m),
        )
        self.above_pre = self.pre.copy()
        self.above_pre[2] = self.staging_height
        self.frames = self.build_frames() if build_frames else []

    def geometric_welding_orientation(self, frame: SeamFrame) -> np.ndarray:
        """委托当前工件规格计算指定焊缝标架下的 TCP 目标姿态（wxyz 四元数）。"""
        return self.spec.welding_orientation(frame, self.seam, self.config)

    def segment(
        self,
        start: np.ndarray,
        end: np.ndarray,
        phase: Phase,
        start_quaternion: np.ndarray,
        end_quaternion: np.ndarray,
        seam_progress: float,
        speed_mps: float,
        recovery: bool = False,
    ) -> list[ReferenceFrame]:
        """生成一段梯形加减速直线过渡，并用五次多项式/进度曲线同步插值姿态。"""
        distance = float(np.linalg.norm(end - start))
        hz = self.config.timing.policy_hz
        exiting = phase == Phase.RETREAT
        descending = not exiting and np.array_equal(end, self.seam_start)

        angle = 2.0 * np.arccos(np.clip(abs(float(start_quaternion @ end_quaternion)), 0.0, 1.0))
        rotation_time = angle / np.deg2rad(self.spec.rotation_rate_deg_s)
        duration = max(distance / speed_mps, rotation_time)
        approach_ramp, retreat_ramp = self.spec.ramp_pair_s
        ramp = retreat_ramp if exiting else approach_ramp
        progress = motion_progress(
            self.rng,
            hz,
            duration,
            0.0 if descending else ramp,
            ramp if descending or exiting else 0.0,
            phase,
        )
        time = np.arange(1, len(progress) + 1) / len(progress)
        rotation = (
            progress
            if rotation_time == duration
            else time**3 * (10.0 + time * (-15.0 + 6.0 * time))
        )
        return [
            ReferenceFrame(
                Pose(
                    start + t * (end - start),
                    interpolate_quaternion(start_quaternion, end_quaternion, u),
                ),
                phase,
                seam_progress,
                recovery=recovery,
            )
            for t, u in zip(progress, rotation, strict=True)
        ]

    def track_frames(self) -> list[ReferenceFrame]:
        """按工件规格的速度曲线与姿态策略离散焊缝跟踪帧。"""
        progress_seq, per_frame_orientation = self.spec.build_track_progress(
            self.seam, self.config, self.rng
        )
        if per_frame_orientation:
            frames: list[ReferenceFrame] = []
            for t in progress_seq:
                sf = self.seam.sample(float(t))
                frames.append(
                    ReferenceFrame(
                        Pose(sf.position, self.geometric_welding_orientation(sf)),
                        Phase.TRACK,
                        float(t),
                    )
                )
            return frames
        return [
            ReferenceFrame(
                Pose(self.seam.sample(float(t)).position, self.welding_quaternion.copy()),
                Phase.TRACK,
                float(t),
            )
            for t in progress_seq
        ]

    def build_pre_align_approach(
        self,
        initial_quat: np.ndarray,
        start_quat: np.ndarray,
    ) -> list[ReferenceFrame]:
        """生成起焊前避障预对准示范：先到偏置安全点 → 不降高横移对准 → 垂直下探起焊点。"""
        rand = self.config.randomization
        kind = self.config.workpiece.kind
        u_clear, u_tan, u_lat = safe_clearance_basis(self.seam, start_quat, kind)
        lat_max = max(0.008, float(rand.recovery_approach_lateral_m))
        h_span = max(0.006, float(rand.recovery_approach_height_m))

        z_lift = 0.0
        if kind == "pipe_on_plate":
            h_mis = float(self.rng.uniform(0.010, 0.010 + h_span))
            theta = float(self.rng.uniform(0.0, 2.0 * np.pi))
            radius = float(self.rng.uniform(0.006, lat_max))
            lat_vec = radius * (np.cos(theta) * u_tan + np.sin(theta) * u_lat)
        elif kind == "flat_butt_plate":
            h_mis = float(self.rng.uniform(0.010, 0.010 + h_span))
            sign = float(self.rng.choice([-1.0, 1.0]))
            d_lat = sign * float(self.rng.uniform(0.006, lat_max))
            d_tan = float(self.rng.uniform(-0.010, 0.010))
            lat_vec = d_tan * u_tan + d_lat * u_lat
        elif kind == "t_gusset_corner":
            h_mis = float(self.rng.uniform(0.016, 0.016 + h_span))
            side_cap = min(0.012, lat_max)
            d_lat = float(self.rng.choice([-1.0, 1.0])) * float(self.rng.uniform(0.005, side_cap))
            # 沿垂直于探针退让轴的上方分量偏置，严格保证对准阶段不向内角或底板压低。
            u_up = u_tan if u_tan[2] >= 0.0 else -u_tan
            d_up = float(self.rng.uniform(-0.002, 0.010))
            lat_vec = d_lat * u_lat + d_up * u_up
        else:
            # 方管外拐角保持外撤与抬高裕量，切向偏置后严格不降 Z 先横移对准。
            h_mis = float(self.rng.uniform(0.018, 0.018 + h_span))
            z_lift = float(self.rng.uniform(0.005, 0.013))
            tan_cap = min(0.014, lat_max)
            d_tan = float(self.rng.choice([-1.0, 1.0])) * float(self.rng.uniform(0.006, tan_cap))
            d_out = float(self.rng.uniform(0.002, 0.008))
            lat_vec = d_tan * u_tan + d_out * self.seam.start.normal

        p_mis = self.seam_start + h_mis * u_clear + np.array([0.0, 0.0, z_lift]) + lat_vec
        # 对准点净空与世界 Z 均不低于偏置点，显式示范“偏了先横移、不硬降 z”。
        mis_clear = float((p_mis - self.seam_start) @ u_clear)
        h_align = max(h_mis, mis_clear) + float(self.rng.uniform(0.0, 0.004))
        z_align = z_lift + (float(self.rng.uniform(0.0, 0.003)) if z_lift > 0.0 else 0.0)
        p_align = self.seam_start + h_align * u_clear + np.array([0.0, 0.0, z_align])
        if p_align[2] < p_mis[2]:
            p_align[2] = float(p_mis[2]) + 0.001
        q_mis = perturbed_orientation(start_quat, self.rng, max(2.5, rand.recovery_rotation_deg))

        approach = self.segment(
            self.initial.position,
            p_mis,
            Phase.APPROACH,
            initial_quat,
            q_mis,
            0.0,
            self.config.task.approach_speed_mps,
        )
        align = self.segment(
            p_mis,
            p_align,
            Phase.APPROACH,
            q_mis,
            start_quat,
            0.0,
            float(self.rng.uniform(0.018, 0.028)),
            recovery=True,
        )
        descend = self.segment(
            p_align,
            self.seam_start,
            Phase.APPROACH,
            start_quat,
            start_quat,
            0.0,
            float(self.rng.uniform(0.026, 0.036)),
        )
        # 仅在 p_align 处做极短圆角（<=2 帧），保留清晰的“先横移后下探”正交拐点。
        half = min(2, len(align) - 1, len(descend) - 1)
        if half > 0:
            blend_corner(align, descend, p_align, half)
        return approach + align + descend

    def apply_entry_recovery(
        self,
        track: list[ReferenceFrame],
        start_quat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """在跟踪起始窗注入安全外撤/横向/姿态偏置，并按“先横移后落高”平滑收敛回焊缝。"""
        rand = self.config.randomization
        kind = self.config.workpiece.kind
        u_clear, u_tan, u_lat = safe_clearance_basis(self.seam, start_quat, kind)
        hz = self.config.timing.policy_hz

        pos_cap = max(0.006, float(rand.recovery_position_m) * 1.6)
        d_clear = float(self.rng.uniform(0.003, pos_cap))
        clear_vec = d_clear * u_clear
        if kind == "pipe_on_plate":
            theta = float(self.rng.uniform(0.0, 2.0 * np.pi))
            radius = float(self.rng.uniform(0.003, pos_cap))
            lat_vec = radius * (np.cos(theta) * u_tan + np.sin(theta) * u_lat)
        elif kind == "flat_butt_plate":
            sign = float(self.rng.choice([-1.0, 1.0]))
            lat_vec = sign * float(self.rng.uniform(0.003, pos_cap)) * u_lat
        elif kind == "t_gusset_corner":
            sign = float(self.rng.choice([-1.0, 1.0]))
            lat_vec = sign * float(self.rng.uniform(0.0025, min(0.0055, pos_cap))) * u_lat
        else:
            d_tan = float(self.rng.choice([-1.0, 1.0])) * float(
                self.rng.uniform(0.003, min(0.006, pos_cap))
            )
            d_out = float(self.rng.uniform(0.0015, 0.004))
            lat_vec = d_tan * u_tan + d_out * self.seam.start.normal
            clear_vec = clear_vec + np.array([0.0, 0.0, float(self.rng.uniform(0.002, 0.004))])

        rot_max = max(2.5, float(rand.recovery_rotation_deg))
        rot_err = Rotation.from_euler(
            "xyz",
            [
                float(self.rng.uniform(-0.55 * rot_max, 0.55 * rot_max)),
                float(self.rng.uniform(-0.55 * rot_max, 0.55 * rot_max)),
                float(self.rng.uniform(-rot_max, rot_max)),
            ],
            degrees=True,
        ).as_matrix()

        window = min(max(12, len(track) // 3), round(hz * float(self.rng.uniform(0.75, 1.10))))
        for idx in range(window):
            u = idx / max(1, window - 1)
            # 横向误差在前 65% 窗口内先收敛归零；高度净空前 25% 保持安全余量后再缓慢落位。
            w_lat = 1.0 - smoothstep(min(1.0, u / 0.65))
            w_clear = 1.0 - smoothstep(max(0.0, (u - 0.25) / 0.75))
            w_rot = 1.0 - smoothstep(u)
            base_pose = track[idx].pose
            new_pos = base_pose.position + w_clear * clear_vec + w_lat * lat_vec
            base_mat = quaternion_to_matrix(base_pose.quaternion_wxyz)
            err_quat = interpolate_quaternion(
                np.array([1.0, 0.0, 0.0, 0.0]), matrix_to_quaternion(rot_err), w_rot
            )
            new_quat = matrix_to_quaternion(base_mat @ quaternion_to_matrix(err_quat))
            track[idx] = ReferenceFrame(
                Pose(new_pos, new_quat),
                Phase.TRACK,
                track[idx].seam_progress,
                recovery=True,
            )
        return track[0].pose.position.copy(), track[0].pose.quaternion_wxyz.copy()

    def build_frames(self) -> list[ReferenceFrame]:
        """按实机示教结构拼接：起始停留 → 接近/避障预对准 → 跟踪/入缝纠偏 → 退出 → 结束停留。"""
        initial_quat = self.initial.quaternion_wxyz
        start_quat = self.welding_quaternion
        track = self.track_frames()
        end_quat = track[-1].pose.quaternion_wxyz
        hz = self.config.timing.policy_hz

        pre, post = self.spec.approach_retreat_poses(
            self.seam, start_quat, end_quat, self.config, self.rng
        )
        retreat = self.segment(
            self.seam_end,
            post,
            Phase.RETREAT,
            end_quat,
            end_quat,
            1.0,
            self.config.task.retreat_speed_mps,
        )

        entry_prob = self.config.randomization.recovery_entry_probability
        if self.recovery and self.rng.random() < entry_prob:
            self.recovery_mode = "entry_recovery"
            entry_pos, entry_quat = self.apply_entry_recovery(track, start_quat)
            pre_shifted = pre + (entry_pos - self.seam_start)
            approach = self.segment(
                self.initial.position,
                pre_shifted,
                Phase.APPROACH,
                initial_quat,
                entry_quat,
                0.0,
                self.config.task.approach_speed_mps,
            )
            descend = self.segment(
                pre_shifted,
                entry_pos,
                Phase.APPROACH,
                entry_quat,
                entry_quat,
                0.0,
                self.config.task.approach_speed_mps,
            )
            half = min(round(0.15 * hz), len(approach) - 1, len(descend) - 1)
            if half > 0:
                blend_corner(approach, descend, pre_shifted, half)
            entry_frames = approach + descend
            start_pause: list[ReferenceFrame] = []
        elif self.recovery:
            self.recovery_mode = "pre_align"
            entry_frames = self.build_pre_align_approach(initial_quat, start_quat)
            start_pause = [entry_frames[-1]] * round(hz * self.rng.uniform(0.05, 0.14))
        else:
            self.recovery_mode = "none"
            approach = self.segment(
                self.initial.position,
                pre,
                Phase.APPROACH,
                initial_quat,
                start_quat,
                0.0,
                self.config.task.approach_speed_mps,
            )
            descend = self.segment(
                pre,
                self.seam_start,
                Phase.APPROACH,
                start_quat,
                start_quat,
                0.0,
                self.config.task.approach_speed_mps,
            )
            half = min(round(0.17 * hz), len(approach) - 1, len(descend) - 1)
            if half > 0:
                blend_corner(approach, descend, pre, half)
            entry_frames = approach + descend
            start_pause = [descend[-1]] * round(hz * self.rng.uniform(0.07, 0.19))

        before = sample_dwell_frames(self.rng, hz, self.spec.before_dwell_s)
        after = sample_dwell_frames(self.rng, hz, self.spec.after_dwell_s)
        return (
            [ReferenceFrame(self.initial, Phase.APPROACH, 0.0)] * before
            + entry_frames
            + start_pause
            + track
            + [ReferenceFrame(track[-1].pose, Phase.RETREAT, 1.0)]
            * round(hz * self.rng.uniform(0.05, 0.15))
            + retreat
            + [retreat[-1]] * after
        )


def smoothstep(alpha: float) -> float:
    """返回区间 ``[0, 1]`` 上的三阶 Hermite 平滑插值权重。"""
    x = float(np.clip(alpha, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def blend_corner(
    incoming: list[ReferenceFrame],
    outgoing: list[ReferenceFrame],
    corner: np.ndarray,
    half: int,
) -> None:
    """在两段直线轨迹交界 ``corner`` 两侧原地应用二次 Bézier 圆滑过渡。"""
    blend_start = incoming[-half - 1].pose.position.copy()
    blend_end = outgoing[half - 1].pose.position.copy()
    for idx, frame in enumerate(incoming[-half:] + outgoing[: half - 1], 1):
        t = idx / (2.0 * half)
        frame.pose.position[:] = (
            (1.0 - t) ** 2 * blend_start + 2.0 * t * (1.0 - t) * corner + t**2 * blend_end
        )


def safe_clearance_basis(
    seam: SeamPath,
    start_quaternion: np.ndarray,
    workpiece_kind: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造起焊点处的正交安全基 ``(u_clear, u_tan, u_lat)``。

    竖直探针任务沿世界 ``+Z`` 退让；倾斜探针任务沿探针后退轴 ``-R_start[:, 2]``
    同时向外且向上退让，确保横向对准平面始终远离工件立面与焊道。
    """
    if workpiece_kind in {"t_gusset_corner", "square_tube_channel"}:
        u_clear = -quaternion_to_matrix(start_quaternion)[:, 2]
    else:
        u_clear = np.array([0.0, 0.0, 1.0])
    u_clear = u_clear / max(float(np.linalg.norm(u_clear)), 1e-9)

    tangent = seam.start.tangent - float(seam.start.tangent @ u_clear) * u_clear
    if float(np.linalg.norm(tangent)) < 1e-6:
        ref = np.array([1.0, 0.0, 0.0]) if abs(u_clear[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        tangent = ref - float(ref @ u_clear) * u_clear
    u_tan = tangent / float(np.linalg.norm(tangent))
    u_lat = np.cross(u_clear, u_tan)
    u_lat = u_lat / max(float(np.linalg.norm(u_lat)), 1e-9)
    return u_clear, u_tan, u_lat


def perturbed_orientation(
    base_quaternion_wxyz: np.ndarray,
    rng: np.random.Generator,
    max_deg: float,
) -> np.ndarray:
    """围绕目标焊接姿态叠加局部系微小欧拉角扰动，供起焊预对准同步纠偏。"""
    delta_mat = Rotation.from_euler(
        "xyz",
        [
            float(rng.uniform(-0.55 * max_deg, 0.55 * max_deg)),
            float(rng.uniform(-0.55 * max_deg, 0.55 * max_deg)),
            float(rng.uniform(-max_deg, max_deg)),
        ],
        degrees=True,
    ).as_matrix()
    return matrix_to_quaternion(quaternion_to_matrix(base_quaternion_wxyz) @ delta_mat)


def sample_dwell_frames(
    rng: np.random.Generator, hz: float, params: tuple[float, float, float, float]
) -> int:
    """按对数正态分布 ``(median_s, sigma, low_s, high_s)`` 采样静止停留帧数。"""
    median_s, sigma, low_s, high_s = params
    return round(hz * float(np.clip(rng.lognormal(np.log(median_s), sigma), low_s, high_s)))


def interpolate_quaternion(
    start_wxyz: np.ndarray,
    end_wxyz: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """使用 SciPy SLERP 对两个 wxyz 四元数做球面线性插值。"""
    start = np.roll(start_wxyz, -1)
    end = np.roll(end_wxyz, -1)
    value = Slerp([0, 1], Rotation.from_quat([start, end]))([alpha]).as_quat()[0]
    return np.roll(value, 1)
