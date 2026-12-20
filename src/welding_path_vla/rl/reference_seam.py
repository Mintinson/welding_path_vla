"""用示教器实测世界系 TCP 构造固定工装焊缝参考。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True, slots=True)
class SeamProjection:
    """沿示教方向的归一化进度、世界系参考点和距离（米）。"""

    progress: float
    distance_m: float
    position: np.ndarray


class RealReferenceSeam:
    """按采集方向排列的弧长参数化折线，保留闭合缝的独立首尾。

    Args:
        positions: 世界系 TCP 位置（米）。
        quaternions: 对应 TCP 姿态（wxyz）。
        initial_joints_deg: 启动示教脚本前的初始关节角（度）。
        projection_window_m: 从进度提示向前搜索的最大弧长（米）。
    """

    def __init__(
        self,
        positions: np.ndarray,
        quaternions: np.ndarray,
        initial_joints_deg: np.ndarray | None = None,
        *,
        projection_window_m: float = 0.03,
    ) -> None:
        positions = np.asarray(positions, dtype=np.float64)
        quaternions = np.asarray(quaternions, dtype=np.float64)
        if len(positions) < 2 or not np.isfinite(positions).all():
            raise ValueError("Reference seam requires at least two finite TCP samples")
        lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        keep = np.r_[True, lengths > 1e-8]
        self.positions, self.quaternions = positions[keep], quaternions[keep]
        self.initial_joints_deg = None
        if initial_joints_deg is not None:
            joints = np.asarray(initial_joints_deg, dtype=np.float64)
            if joints.shape != (6,) or not np.isfinite(joints).all():
                raise ValueError("Reference initial pose requires six finite joint angles")
            self.initial_joints_deg = joints
        self.projection_window_m = projection_window_m
        self.vectors = np.diff(self.positions, axis=0)
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        self.arc_lengths = np.r_[0.0, np.cumsum(self.lengths)]
        self.length_m = float(self.arc_lengths[-1])
        if not np.isfinite(self.length_m) or not self.length_m or projection_window_m <= 0:
            raise ValueError("Reference seam requires nonzero finite length and a positive window")
        rotations = Rotation.from_quat(self.quaternions[:, [1, 2, 3, 0]])
        self.orientation = Slerp(self.arc_lengths, rotations)

    @classmethod
    def from_recorded_trajectory(
        cls,
        states: np.ndarray,
        do_flags: np.ndarray,
        **options,
    ) -> "RealReferenceSeam":
        """从连续 13D 观测中截出一次完整的 DO 高电平区间。"""
        indices = np.flatnonzero(np.asarray(do_flags) == 1)
        if len(indices) < 2 or np.any(np.diff(indices) != 1):
            raise ValueError("Reference recording requires one continuous high DO interval")
        return cls(states[indices, 6:9], states[indices, 9:13], **options)

    def resolve_mode(self, mode: str, tolerance_m: float) -> str:
        """自动识别首尾相接的参考。显式闭缝模式拒绝明显未闭合的轨迹。"""
        gap = np.linalg.norm(self.positions[-1] - self.positions[0])
        closed = gap <= tolerance_m and self.length_m > 2 * tolerance_m
        if mode == "auto":
            return "closed_local" if closed else "open"
        if mode.startswith("closed") and not closed:
            raise ValueError(f"Closed seam required, endpoint gap is {gap * 1000:.2f} mm")
        return mode

    def nearest(self, position: np.ndarray) -> SeamProjection:
        """在整条折线上求最近点，独立于累计圈数和参考文件的切口。"""
        return self.project_interval(position, 0.0, self.length_m)

    def tangent(self, progress: float) -> np.ndarray:
        """返回投影位置处沿示教方向的单位切向量。"""
        idx = np.searchsorted(self.arc_lengths, progress * self.length_m, side="right") - 1
        idx = min(idx, len(self.vectors) - 1)
        return self.vectors[idx] / self.lengths[idx]

    def project(self, position: np.ndarray, hint_progress: float = 0.0) -> SeamProjection:
        """在前向局部弧长窗口内做线段投影，同坐标的闭合首尾不会串段。"""
        lower = np.clip(hint_progress, 0.0, 1.0) * self.length_m
        upper = min(self.length_m, lower + self.projection_window_m)
        return self.project_interval(position, lower, upper)

    def project_interval(self, position, lower, upper) -> SeamProjection:
        """求指定弧长区间内的最近点，上下界单位为米。"""
        start = np.clip(
            np.searchsorted(self.arc_lengths, lower, side="right") - 1, 0, len(self.lengths) - 1
        )
        end = min(np.searchsorted(self.arc_lengths, upper, side="right"), len(self.lengths))
        window = slice(start, end)
        origins = self.positions[window]
        vectors, lengths = self.vectors[window], self.lengths[window]
        arc = self.arc_lengths[window]
        fractions = np.sum((position - origins) * vectors, axis=1) / lengths**2
        fractions = np.clip(
            fractions,
            np.maximum(0, (lower - arc) / lengths),
            np.minimum(1, (upper - arc) / lengths),
        )
        points = origins + fractions[:, None] * vectors
        distances = np.linalg.norm(points - position, axis=1)
        closest = int(np.argmin(distances))
        progress = np.clip(
            (arc[closest] + fractions[closest] * lengths[closest]) / self.length_m,
            lower / self.length_m,
            1.0,
        )
        return SeamProjection(float(progress), float(distances[closest]), points[closest])

    def target_quaternion_for_progress(self, progress: float) -> np.ndarray:
        """按弧长做球面姿态插值，输出 wxyz 四元数。"""
        return self.orientation(np.clip(progress, 0, 1) * self.length_m).as_quat()[[3, 0, 1, 2]]

    def save(self, path: str | Path) -> None:
        """保存沿缝轨迹和可选的固定初始关节角。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joints = [] if self.initial_joints_deg is None else self.initial_joints_deg
        with path.open("wb") as handle:
            np.savez_compressed(
                handle,
                positions=self.positions,
                quaternions=self.quaternions,
                initial_joints_deg=joints,
                projection_window_m=self.projection_window_m,
            )

    @classmethod
    def load(cls, path: str | Path, **options) -> "RealReferenceSeam":
        """复用已有轨迹，允许加载时覆盖投影窗口。"""
        with np.load(path) as archive:
            joints = archive.get("initial_joints_deg", np.empty(0))
            options.setdefault(
                "projection_window_m", float(archive.get("projection_window_m", 0.03))
            )
            return cls(
                archive["positions"],
                archive["quaternions"],
                joints if joints.size else None,
                **options,
            )
