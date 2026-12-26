"""有向焊接路径的统一几何接口。

提供 v3 工位使用的三类有向焊缝：
  - ``StraightSeamPath``：有限直线焊缝（平板对接、竖直内角）；
  - ``CircularSeamPath``：圆柱面有限/闭合圆弧焊缝（圆管顶口）；
  - ``SquareFilletSeamPath``：双直线 + 90° 外圆角连续焊缝（方管底座）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from welding_path_vla.core.geometry import normalize


@dataclass(slots=True)
class SeamFrame:
    """焊缝某一归一化进度处的世界系局部标架。

    Attributes:
        position: TCP 参考位置，世界坐标（米）。
        tangent: 沿任务执行方向的单位切向。
        normal: 焊枪接近侧的单位法向。
        work_reference_normal: ``work_angle=0`` 时的参考法向；工作角按右手定则
            绕有向切向从该向量旋转。
    """

    position: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    work_reference_normal: np.ndarray | None = None

    @property
    def work_reference(self) -> np.ndarray:
        """返回工作角为零时的单位参考法向。"""
        reference = (
            self.normal if self.work_reference_normal is None else self.work_reference_normal
        )
        return normalize(reference)

    @property
    def rotation(self) -> np.ndarray:
        """返回列向量依次为切向、副法向和法向的旋转矩阵。"""
        binormal = normalize(np.cross(self.normal, self.tangent))
        return np.column_stack([self.tangent, binormal, self.normal])


@dataclass(slots=True)
class SeamProjection:
    """TCP 到有限焊缝的投影结果。

    Attributes:
        progress: 裁剪到 ``[0, 1]`` 的有向进度。
        raw_progress: 未裁剪进度，用于判断是否越过起止端点。
        position: 焊缝上最近的参考位置。
        distance_m: TCP 到参考位置的欧氏距离（米）。
    """

    progress: float
    raw_progress: float
    position: np.ndarray
    distance_m: float


class SeamPath:
    """工件无关的有向焊缝抽象基类。"""

    seam_id: str
    length_m: float
    is_closed: bool = False  # 仅几何闭合焊缝使用周期弧长展开。

    def sample(self, progress: float) -> SeamFrame:
        """返回指定归一化进度处的焊缝标架。"""
        raise NotImplementedError

    def project(
        self,
        position: np.ndarray,
        hint_progress: float | None = None,
    ) -> SeamProjection:
        """将世界坐标位置投影到有限焊缝。"""
        raise NotImplementedError

    @property
    def start(self) -> SeamFrame:
        """返回任务起点标架。"""
        return self.sample(0.0)

    @property
    def end(self) -> SeamFrame:
        """返回任务终点标架。"""
        return self.sample(1.0)


class StraightSeamPath(SeamPath):
    """具有固定法向的有限直线焊缝。"""

    def __init__(
        self,
        seam_id: str,
        start: np.ndarray,
        end: np.ndarray,
        normal: np.ndarray,
        work_reference_normal: np.ndarray | None = None,
    ) -> None:
        """创建有向直线焊缝。

        Args:
            seam_id: 稳定的焊缝标识。
            start: 世界坐标起点。
            end: 世界坐标终点。
            normal: 世界坐标焊接法向。
            work_reference_normal: 工作角为零时的世界坐标参考法向。
        """
        self.seam_id = seam_id
        self.start_position = np.asarray(start, dtype=np.float64)
        self.end_position = np.asarray(end, dtype=np.float64)
        self.vector = self.end_position - self.start_position
        self.length_m = float(np.linalg.norm(self.vector))
        self.tangent = self.vector / self.length_m
        self.normal = normalize(np.asarray(normal, dtype=np.float64))
        reference = normal if work_reference_normal is None else work_reference_normal
        self.work_reference_normal = normalize(np.asarray(reference, dtype=np.float64))

    def sample(self, progress: float) -> SeamFrame:
        """在线段上按进度线性插值位置。"""
        alpha = float(np.clip(progress, 0.0, 1.0))
        return SeamFrame(
            self.start_position + alpha * self.vector,
            self.tangent.copy(),
            self.normal.copy(),
            self.work_reference_normal.copy(),
        )

    def project(
        self,
        position: np.ndarray,
        hint_progress: float | None = None,
    ) -> SeamProjection:
        """解析计算空间点到有限线段的投影。"""
        del hint_progress
        raw = float(np.dot(position - self.start_position, self.vector) / self.length_m**2)
        progress = float(np.clip(raw, 0.0, 1.0))
        closest = self.sample(progress).position
        return SeamProjection(
            progress=progress,
            raw_progress=raw,
            position=closest,
            distance_m=float(np.linalg.norm(position - closest)),
        )


class SquareFilletSeamPath(SeamPath):
    """方管底座外侧双直线 + 90° 圆角过渡焊缝，外法向 C1 连续。"""

    def __init__(
        self,
        seam_id: str,
        center: np.ndarray,
        rotation: np.ndarray,
        n1_local: np.ndarray,
        n2_local: np.ndarray,
        offset_xy_m: float,
        height_m: float,
        straight_length_m: float,
        corner_radius_m: float,
        reverse: bool,
    ) -> None:
        """创建方管底座面向全局相机两侧的连续外圆角焊缝。

        Args:
            seam_id: 稳定的焊缝标识。
            center: 工件局部原点的世界坐标。
            rotation: 工件局部坐标到世界坐标的旋转矩阵。
            n1_local: 正向首条直线面的局部水平外法向（满足 n1 × n2 = +Z，对应左→右）。
            n2_local: 正向次条直线面的局部水平外法向。
            offset_xy_m: TCP 直线段相对方管中心线的水平垂直距离（米）。
            height_m: TCP 相对工件局部原点的高度（米）。
            straight_length_m: 每条直线段（不含圆角弧段）的有效长度（米）。
            corner_radius_m: 外拐角圆弧过渡半径（米）。
            reverse: 为 True 时从右到左反向执行。
        """
        self.seam_id = seam_id
        self.center = np.asarray(center, dtype=np.float64)
        self.workpiece_rotation = np.asarray(rotation, dtype=np.float64)
        self.n1_local = normalize(np.asarray(n1_local, dtype=np.float64))
        self.n2_local = normalize(np.asarray(n2_local, dtype=np.float64))
        self.offset_xy_m = float(offset_xy_m)
        self.height_m = float(height_m)
        self.straight_length_m = float(straight_length_m)
        self.corner_radius_m = float(corner_radius_m)
        self.reverse = bool(reverse)
        self.arc_length_m = 0.5 * np.pi * self.corner_radius_m
        self.length_m = 2.0 * self.straight_length_m + self.arc_length_m
        self.arc_center_local = (self.offset_xy_m - self.corner_radius_m) * (
            self.n1_local + self.n2_local
        ) + np.array([0.0, 0.0, self.height_m])

    def local_frame(self, distance_m: float) -> SeamFrame:
        """返回正向弧长位置对应的工件局部位置、切向与水平外法向。"""
        dist = float(np.clip(distance_m, 0.0, self.length_m))
        line = self.straight_length_m
        rad = self.corner_radius_m
        arc = self.arc_length_m
        n1, n2 = self.n1_local, self.n2_local
        if dist <= line:
            pos = self.arc_center_local + rad * n1 - (line - dist) * n2
            tangent, normal = n2, n1
        elif dist < line + arc:
            theta = (dist - line) / rad
            normal = np.cos(theta) * n1 + np.sin(theta) * n2
            tangent = -np.sin(theta) * n1 + np.cos(theta) * n2
            pos = self.arc_center_local + rad * normal
        else:
            pos = self.arc_center_local + rad * n2 - (dist - line - arc) * n1
            tangent, normal = -n1, n2
        return SeamFrame(pos, tangent, normal, np.array([0.0, 0.0, 1.0]))

    def sample(self, progress: float) -> SeamFrame:
        """按总弧长进度采样世界坐标位姿，圆角处位置与外法向均 C1 连续。"""
        alpha = float(np.clip(progress, 0.0, 1.0))
        distance = self.length_m * (1.0 - alpha if self.reverse else alpha)
        local = self.local_frame(distance)
        sign = -1.0 if self.reverse else 1.0
        return SeamFrame(
            self.center + self.workpiece_rotation @ local.position,
            normalize(sign * (self.workpiece_rotation @ local.tangent)),
            normalize(self.workpiece_rotation @ local.normal),
            normalize(self.workpiece_rotation @ local.work_reference),
        )

    def project(
        self,
        position: np.ndarray,
        hint_progress: float | None = None,
    ) -> SeamProjection:
        """解析投影到双直线或外圆角弧段，并用进度提示消除拐角对称歧义。"""
        local = self.workpiece_rotation.T @ (position - self.center)
        rel = local - self.arc_center_local
        c1 = float(np.dot(rel, self.n1_local))
        c2 = float(np.dot(rel, self.n2_local))
        line = self.straight_length_m
        rad = self.corner_radius_m

        first_raw = (line + c2) / line
        first_dist = float(np.clip(first_raw, 0.0, 1.0)) * line
        theta = float(np.clip(np.arctan2(c2, c1), 0.0, 0.5 * np.pi))
        arc_dist = line + theta * rad
        second_raw = -c1 / line
        second_dist = line + self.arc_length_m + float(np.clip(second_raw, 0.0, 1.0)) * line

        candidates = (first_dist, arc_dist, second_dist)
        projections = [self.local_frame(dist).position for dist in candidates]
        distances = [float(np.linalg.norm(local - proj)) for proj in projections]
        progresses = [
            1.0 - dist / self.length_m if self.reverse else dist / self.length_m
            for dist in candidates
        ]
        target = 0.5 if hint_progress is None else hint_progress
        best = min(
            range(3),
            key=lambda idx: (round(distances[idx], 10), abs(progresses[idx] - target)),
        )
        geo_raw = candidates[best] / self.length_m
        if best == 0 and first_raw < 0.0:
            geo_raw = first_raw * line / self.length_m
        elif best == 2 and second_raw > 1.0:
            geo_raw = (line + self.arc_length_m + second_raw * line) / self.length_m
        raw_progress = 1.0 - geo_raw if self.reverse else geo_raw
        progress = float(np.clip(raw_progress, 0.0, 1.0))
        world_point = self.center + self.workpiece_rotation @ projections[best]
        return SeamProjection(progress, raw_progress, world_point, distances[best])


class CircularSeamPath(SeamPath):
    """圆管顶口上的有限或闭合圆弧焊缝路径。"""

    def __init__(
        self,
        seam_id: str,
        center: np.ndarray,
        rotation: np.ndarray,
        radius_m: float,
        height_m: float,
        start_rad: float,
        sweep_rad: float,
        work_angle_rad: float,
        clearance_m: float,
    ) -> None:
        """初始化圆弧焊缝参数，并按工作角和净空计算有效半径与高度。

        Args:
            seam_id: 稳定的焊缝标识。
            center: 工件局部原点的世界坐标。
            rotation: 工件局部坐标到世界坐标的旋转矩阵。
            radius_m: 圆管外半径（米）。
            height_m: 圆弧在工件局部系中的高度（米）。
            start_rad: 局部 XY 平面内的起始极角（弧度）。
            sweep_rad: 有向扫掠角（弧度，正为逆时针，负为顺时针）。
            work_angle_rad: 焊枪相对竖直方向的工作角（弧度）。
            clearance_m: TCP 沿法向离开工件表面的安全净空（米）。
        """
        self.seam_id = seam_id
        self.center = np.asarray(center, dtype=np.float64)
        self.workpiece_rotation = np.asarray(rotation, dtype=np.float64)
        self.radius_m = radius_m
        self.height_m = height_m
        self.start_rad = start_rad
        self.sweep_rad = sweep_rad
        self.work_angle_rad = work_angle_rad
        self.clearance_m = clearance_m
        self.effective_radius_m = radius_m + clearance_m * np.sin(work_angle_rad)
        self.effective_height_m = height_m + clearance_m * np.cos(work_angle_rad)
        self.length_m = abs(sweep_rad) * self.effective_radius_m
        self.is_closed = bool(np.isclose(abs(sweep_rad), 2.0 * np.pi, rtol=0, atol=1e-9))

    def sample(self, progress: float) -> SeamFrame:
        """按归一化进度采样圆弧上的世界坐标位姿与法向。"""
        alpha = float(np.clip(progress, 0.0, 1.0))
        angle = self.start_rad + alpha * self.sweep_rad
        radial = np.array([np.cos(angle), np.sin(angle), 0.0])
        direction = np.sign(self.sweep_rad)
        tangent = direction * np.array([-np.sin(angle), np.cos(angle), 0.0])
        normal = np.sin(self.work_angle_rad) * radial + np.cos(self.work_angle_rad) * np.array(
            [0.0, 0.0, 1.0]
        )
        local_pos = np.array(
            [
                self.effective_radius_m * np.cos(angle),
                self.effective_radius_m * np.sin(angle),
                self.effective_height_m,
            ]
        )
        return SeamFrame(
            self.center + self.workpiece_rotation @ local_pos,
            normalize(self.workpiece_rotation @ tangent),
            normalize(self.workpiece_rotation @ normal),
            normalize(self.workpiece_rotation @ np.array([0.0, 0.0, 1.0])),
        )

    def project(
        self,
        position: np.ndarray,
        hint_progress: float | None = None,
    ) -> SeamProjection:
        """投影到圆弧焊缝，并利用 ``hint_progress`` 解缠闭合圆的 2π 周期歧义。"""
        local = self.workpiece_rotation.T @ (position - self.center)
        angle = float(np.arctan2(local[1], local[0]))
        direction = float(np.sign(self.sweep_rad))
        span = abs(self.sweep_rad)
        wrapped = (direction * (angle - self.start_rad)) % (2.0 * np.pi)
        candidates = np.array(
            [(wrapped - 2.0 * np.pi) / span, wrapped / span, (wrapped + 2.0 * np.pi) / span]
        )
        target = 0.5 if hint_progress is None else hint_progress
        raw = float(candidates[np.argmin(np.abs(candidates - target))])
        progress = float(np.clip(raw, 0.0, 1.0))
        closest = self.sample(progress).position
        return SeamProjection(progress, raw, closest, float(np.linalg.norm(position - closest)))
