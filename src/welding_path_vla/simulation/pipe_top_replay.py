"""从 pipe_top v3 的 20 Hz 关节和 TCP 观测恢复单段示范的场景。"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig


@dataclass(frozen=True)
class PipeTrack:
    """实测跟踪圆，位置与半径单位为米，首尾帧均包含在跟踪区间内。"""

    center: np.ndarray
    radius: float
    start_deg: float
    sweep_deg: float
    speed_mps: float
    first: int
    last: int
    rpy_deg: np.ndarray


def fit_track(states: np.ndarray, fps: int) -> PipeTrack:
    """拟合跟踪段，避免把接近与退出时经过同一高度的点混入圆周。

    Args:
        states: 依次为关节角、世界系 TCP 位置和 wxyz 四元数的 N×13 数组。
        fps: 采集频率。完整一周约 18 秒，退出通常不超过 4 秒。

    Returns:
        最长连续圆弧的几何与运动参数，扫角正负由实测轨迹决定。
    """
    points = states[:, 6:9]

    def identify(arc: np.ndarray):
        """用候选弧段估计圆和高度平面，再在全轨迹中找最长连续匹配。"""
        xy = arc[:, :2]
        design = np.column_stack((2 * xy, np.ones(len(xy))))
        solution = np.linalg.lstsq(design, np.sum(xy**2, axis=1), rcond=None)[0]
        center = np.r_[solution[:2], np.median(arc[:, 2])]
        radius = np.sqrt(solution[2] + center[:2] @ center[:2])
        radial = np.linalg.norm(points[:, :2] - center[:2], axis=1)
        # 示教平面可能倾斜，固定 Z 阈值会把有高差的完整圆割成两段。
        plane = np.linalg.lstsq(design, arc[:, 2], rcond=None)[0]
        height = 2 * points[:, :2] @ plane[:2] + plane[2]
        near = (np.abs(radial - radius) < 0.0015) & (np.abs(points[:, 2] - height) < 0.0018)
        edges = np.flatnonzero(np.diff(near, prepend=False, append=False))
        first, stop = max(edges.reshape(-1, 2), key=lambda pair: pair[1] - pair[0])
        return first, stop, center, radius

    win_start = max(0, len(points) - 16 * fps)
    win_end = max(win_start + 10, len(points) - 4 * fps)
    start, end, _, _ = identify(points[win_start:win_end])
    first, stop, center, radius = identify(points[start:end])
    arc = points[first:stop]

    offset = arc - center
    angle = np.unwrap(np.arctan2(offset[:, 1], offset[:, 0]))
    step = max(3, round(fps / 6))
    speed = np.median(np.abs(angle[step:] - angle[:-step])) * radius * fps / step
    rotation = Rotation.from_quat(states[first:stop, 9:13], scalar_first=True).mean()
    return PipeTrack(
        center,
        float(radius),
        float(np.degrees(angle[0])),
        float(np.degrees(angle[-1] - angle[0])),
        float(speed),
        int(first),
        int(stop - 1),
        rotation.as_euler("xyz", degrees=True),
    )


def replay_config(
    base: AppConfig, track: PipeTrack, episode: int, initial: np.ndarray
) -> AppConfig:
    """以实测圆心、起点与初态摆放工件，供 v3 真机单段动作与画面回放。"""
    del episode
    config = deepcopy(base)
    config.robot.initial_joint_deg = np.degrees(initial[:6]).tolist()
    config.scene.workpiece_position_m[:2] = track.center[:2].tolist()
    config.task.arc_start_deg = track.start_deg
    config.task.direction = "forward" if track.sweep_deg < 0 else "reverse"
    config.task.fixed_tcp_rpy_deg = track.rpy_deg.tolist()
    config.task.speed_mps = track.speed_mps
    return config


def apply_wrist_calibration(config: AppConfig, episode: int) -> None:
    """保留接口兼容；v3 折角支架刚性固定，全批次共用 YAML 腕部外参。"""
    del config, episode


def sample_start_joints(rng: np.random.Generator, late: bool) -> np.ndarray:
    """返回 v3 标称初始关节角中心，单位为度。"""
    del rng, late
    return np.array([90.0, 0.0, 90.0, 0.0, 90.0, 25.0])
