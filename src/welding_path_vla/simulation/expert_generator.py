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
    """

    pose: Pose
    phase: Phase
    seam_progress: float


class ExpertTrajectory:
    """从当前 TCP 位姿到任意 ``SeamPath`` 的完整 v3 专家参考轨迹。"""

    def __init__(
        self,
        config: AppConfig,
        initial: Pose,
        seam: SeamPath,
        build_frames: bool = True,
        rng: np.random.Generator | None = None,
    ) -> None:
        """初始化关键位姿并按需离散完整轨迹帧。

        Args:
            config: 全局应用配置。
            initial: 当前 TCP 世界位姿。
            seam: 当前工件位姿对应的有向焊缝路径。
            build_frames: 设为 False 时仅计算 staging 所需的起止关键位姿。
            rng: 当前轨迹的可复现随机流。
        """
        self.config = config
        self.spec = get_workpiece_spec(config.workpiece.kind)
        self.rng = rng if rng is not None else np.random.default_rng(config.collection.seed)
        self.initial = initial
        self.seam = seam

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

    def build_frames(self) -> list[ReferenceFrame]:
        """按实机示教结构拼接：起始停留 → 接近与 Bézier 圆滑下探 → 跟踪 → 退出 → 结束停留。"""
        initial_quat = self.initial.quaternion_wxyz
        start_quat = self.welding_quaternion
        track = self.track_frames()
        end_quat = track[-1].pose.quaternion_wxyz

        pre, post = self.spec.approach_retreat_poses(
            self.seam, start_quat, end_quat, self.config, self.rng
        )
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
        retreat = self.segment(
            self.seam_end,
            post,
            Phase.RETREAT,
            end_quat,
            end_quat,
            1.0,
            self.config.task.retreat_speed_mps,
        )

        # 在预备点 pre 两侧使用二次 Bézier 圆滑拐角，消除进出速度方向突变。
        hz = self.config.timing.policy_hz
        half = min(round(0.17 * hz), len(approach) - 1, len(descend) - 1)
        if half > 0:
            blend_start = approach[-half - 1].pose.position
            blend_end = descend[half - 1].pose.position
            for idx, frame in enumerate(approach[-half:] + descend[: half - 1], 1):
                t = idx / (2.0 * half)
                frame.pose.position[:] = (
                    (1.0 - t) ** 2 * blend_start + 2.0 * t * (1.0 - t) * pre + t**2 * blend_end
                )

        before = sample_dwell_frames(self.rng, hz, self.spec.before_dwell_s)
        after = sample_dwell_frames(self.rng, hz, self.spec.after_dwell_s)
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
