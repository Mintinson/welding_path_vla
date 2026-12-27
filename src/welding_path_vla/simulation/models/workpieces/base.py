"""焊接工件规格的统一抽象基类与共享运动曲线工具。"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod

import numpy as np
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig, TaskConfig, WorkpieceConfig
from welding_path_vla.core.domain import Phase
from welding_path_vla.core.geometry import matrix_to_quaternion
from welding_path_vla.simulation.tasks import SeamFrame, SeamPath


def global_camera_direction_xy(config: AppConfig, position: np.ndarray) -> np.ndarray:
    """计算工件中心指向全局相机光心的水平二维向量。"""
    cam_world = np.asarray(config.scene.table_center_m, dtype=np.float64) + np.asarray(
        config.scene.global_camera_position_table_m, dtype=np.float64
    )
    return cam_world[:2] - position[:2]


def motion_progress(
    rng: np.random.Generator,
    hz: float,
    duration: float,
    rise: float,
    fall: float,
    phase: Phase,
) -> np.ndarray:
    """按 v3 20 Hz 真机梯形速度曲线与自相关微波动生成无量纲路程进度。

    Args:
        rng: 当前轨迹的可复现随机流。
        hz: 策略参考帧频率（Hz）。
        duration: 按巡航速度走完整段所需秒数。
        rise: 起步加速秒数，0 表示平滑承接上一段。
        fall: 末端减速秒数，0 表示与下一段衔接。
        phase: 轨迹阶段，用于选取对应的速度波动标准差与 FIR 滤波核。

    Returns:
        每个时间步结束时的累计归一化进度，末元素严格等于 1.0。
    """
    count = max(1, round(hz * (duration + (rise + fall) / 2.0)))
    time = (np.arange(count) + 0.5) / hz
    speed = np.ones(count)
    if rise:
        speed = np.minimum(speed, time / rise)
    if fall:
        speed = np.minimum(speed, time[::-1] / fall)
    variation, kernel = {
        Phase.APPROACH: (0.019, [0.95, 0.14, -0.05, -0.02, 0.0]),
        Phase.TRACK: (0.030, [0.88, 0.36, -0.18, -0.22, 0.04]),
        Phase.RETREAT: (0.024, [0.92, 0.12, -0.10, -0.06, 0.0]),
    }[phase]
    noise = rng.standard_normal(count + len(kernel) - 1)
    ripple = np.convolve(noise, kernel, mode="valid")
    travel = np.cumsum(speed * (1.0 + variation * ripple))
    return travel / travel[-1]


class WorkpieceSpec(ABC):
    """单个焊接工件的统一规格抽象。

    每个子类内聚封装对应工件的碰撞几何、原生 UV 外观、有向焊缝构造、
    桌面摆放偏航与微倾范围，以及专家轨迹的姿态、进退预备点与速度曲线。
    """

    kind: str
    allowed_seams: tuple[str, ...]
    table_shadow_geom: str
    tilt_range_deg: float = 0.4
    rotation_rate_deg_s: float = 9.2
    needs_room_backdrop: bool = False
    # 默认进退加减速斜坡时长（秒），依次为 (approach_ramp, retreat_ramp)。
    ramp_pair_s: tuple[float, float] = (0.40, 0.37)
    # 默认首尾静止停留对数正态参数：(median_s, sigma, min_s, max_s)。
    # 远短于 1.0 s 动作块，确保首帧即可触发非零起动且回退点不产生悬停死锁。
    before_dwell_s: tuple[float, float, float, float] = (0.12, 0.30, 0.05, 0.20)
    after_dwell_s: tuple[float, float, float, float] = (0.15, 0.30, 0.05, 0.25)

    @abstractmethod
    def build_body(self, asset: ET.Element, body: ET.Element, config: AppConfig) -> None:
        """向工件根 body 添加碰撞几何体与基础视觉几何体。"""

    @abstractmethod
    def decorate_visuals(self, root: ET.Element, config: AppConfig) -> None:
        """在完整工位 XML 上注册工件专属原生材质、纹理与显式 UV 网格。"""

    @abstractmethod
    def build_seam(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        config: AppConfig,
        task: TaskConfig,
    ) -> SeamPath:
        """按工件当前世界位姿构造有向焊缝路径。"""

    @abstractmethod
    def asset_id(self, workpiece: WorkpieceConfig) -> str:
        """生成写入 episode 元数据的稳定尺寸标识。"""

    @abstractmethod
    def bottom_offset(self, workpiece: WorkpieceConfig) -> np.ndarray:
        """返回工件根原点到最低触桌面的偏移向量。"""

    @abstractmethod
    def top_offset(self, workpiece: WorkpieceConfig) -> np.ndarray:
        """返回工件根原点到最高点的偏移向量。"""

    @abstractmethod
    def horizontal_radius(self, workpiece: WorkpieceConfig) -> float:
        """返回工件在桌面 XY 平面的水平包围圆半径（米）。"""

    def max_seam_length(self, workpiece: WorkpieceConfig) -> float | None:
        """返回直线/拐角类工件的最大有效焊缝长度；圆弧任务返回 ``None``。"""
        del workpiece
        return None

    def sample_yaw_bounds(
        self,
        position: np.ndarray,
        cam_xy: np.ndarray,
        config: AppConfig,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        """返回随机摆放时的 ``(偏航中心角 rad, 允许半宽 rad)``。"""
        del position, cam_xy, rng
        return 0.0, float(np.radians(config.randomization.yaw_deg))

    def welding_orientation(
        self,
        frame: SeamFrame,
        seam: SeamPath,
        config: AppConfig,
    ) -> np.ndarray:
        """计算当前焊缝标架处的 TCP 目标姿态（wxyz 四元数）。"""
        del frame, seam
        fixed = config.task.fixed_tcp_rpy_deg
        if fixed is None:
            raise ValueError(f"{self.kind} requires fixed_tcp_rpy_deg or custom orientation")
        return matrix_to_quaternion(Rotation.from_euler("xyz", fixed, degrees=True).as_matrix())

    def approach_retreat_poses(
        self,
        seam: SeamPath,
        start_quaternion: np.ndarray,
        end_quaternion: np.ndarray,
        config: AppConfig,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回接近预备点 ``pre`` 与退出终点 ``post`` 的世界坐标。"""
        del start_quaternion, end_quaternion
        pre = seam.start.position + config.task.approach_distance_m * seam.start.normal
        tilt_rad = np.radians(float(rng.uniform(2.0, 11.0)))
        azim = float(rng.uniform(0.0, 2.0 * np.pi))
        retreat_dir = np.array(
            [np.sin(tilt_rad) * np.cos(azim), np.sin(tilt_rad) * np.sin(azim), np.cos(tilt_rad)]
        )
        post = seam.end.position + config.task.retreat_distance_m * retreat_dir
        return pre, post

    def build_track_progress(
        self,
        seam: SeamPath,
        config: AppConfig,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, bool]:
        """生成跟踪阶段归一化进度序列，并返回是否需要逐帧更新姿态。"""
        progress = motion_progress(
            rng,
            config.timing.policy_hz,
            seam.length_m / config.task.speed_mps,
            0.09,
            0.09,
            Phase.TRACK,
        )
        return progress, False

    def sample_task_overrides(
        self,
        sampled: AppConfig,
        base: AppConfig,
        rng: np.random.Generator,
    ) -> None:
        """应用工件特有的任务参数随机化（默认无额外字段）。"""
        del sampled, base, rng
