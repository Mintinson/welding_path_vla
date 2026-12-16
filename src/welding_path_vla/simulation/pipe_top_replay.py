"""从 pipe_top_fix 的 30 Hz 关节和 TCP 观测恢复单段示范的场景。"""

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
        fps: 采集频率。该批次完整一周约 18 秒，退出不超过 3 秒。

    Returns:
        最长连续圆弧的几何与运动参数，扫角正负由实测轨迹决定。
    """
    points = states[:, 6:9]

    # 尾部倒数 16 到 4 秒位于匀速段，用这段弧初始化圆心与高度。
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

    start, end, _, _ = identify(points[-16 * fps : -4 * fps])
    first, stop, center, radius = identify(points[start:end])
    arc = points[first:stop]

    offset = arc - center
    angle = np.unwrap(np.arctan2(offset[:, 1], offset[:, 0]))
    # 跨五帧差分降低毫米到微米取整及采样抖动的影响。
    speed = np.median(np.abs(angle[5:] - angle[:-5])) * radius * fps / 5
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
    """以实测圆心和初态摆放工件，并按采集批次应用估计的腕相机外参。"""
    config = deepcopy(base)
    config.robot.initial_joint_deg = np.degrees(initial[:6]).tolist()
    config.scene.workpiece_position_m[:2] = track.center[:2].tolist()
    config.task.arc_start_deg = track.start_deg
    config.task.direction = "forward" if track.sweep_deg < 0 else "reverse"
    config.task.fixed_tcp_rpy_deg = track.rpy_deg.tolist()
    config.task.speed_mps = track.speed_mps
    # 保持实物半径、高度及桌面不变，使回放仍可测量标称焊缝与示范的偏差。
    apply_wrist_calibration(config, episode)
    return config


def apply_wrist_calibration(config: AppConfig, episode: int) -> None:
    """按视频中喷嘴投影的变化区分三批腕相机安装位置，中间批次使用 YAML。"""
    camera = config.camera
    if episode < 11:
        camera.wrist_position_link6_m = [0.084024, -0.024878, 0.243536]
        camera.wrist_target_link6_m = [0.072489, -0.024082, 0.443201]
        # 前 11 段镜头有明显转动。沿 OpenCV 相机轴的旋转向量（度）由
        # 每段跟踪中后期的管口椭圆拟合，留出起焊帧核对投影。
        offsets = (
            (-3.05, 0.79, -6.28),
            (-3.26, 0.27, -4.53),
            (-4.28, 1.97, -6.33),
            (-5.47, 1.20, -5.31),
            (-0.17, 3.85, 4.44),
            (0.17, -0.20, -0.12),
            (-1.67, 0.13, -8.97),
            (0.12, 0.11, -5.20),
            (-3.05, 1.39, -11.20),
            (-6.97, 2.87, -8.05),
            (-9.32, 2.24, 1.48),
        )
        origin = np.asarray(camera.wrist_position_link6_m)
        axis = np.asarray(camera.wrist_target_link6_m) - origin
        axis /= np.linalg.norm(axis)
        up = np.array([0.935344, -0.349371, 0.055429])
        basis = np.column_stack((np.cross(axis, up), -up, axis))
        corrected = basis @ Rotation.from_rotvec(offsets[episode], degrees=True).as_matrix()
        camera.wrist_target_link6_m = (origin + 0.2 * corrected[:, 2]).tolist()
        camera.wrist_up_link6 = (-corrected[:, 1]).tolist()
    elif episode >= 80:
        camera.wrist_position_link6_m = [0.077569, -0.027144, 0.240269]
        camera.wrist_target_link6_m = [0.046430, -0.010849, 0.437157]
        camera.wrist_up_link6 = [0.957607, -0.232087, 0.170658]


def sample_start_joints(rng: np.random.Generator, late: bool) -> np.ndarray:
    """按固定姿态所在的示教批次抽取相关的六轴初态中心，单位为度。

    前 80 段的初态关节角用 12 类 K-means 中心概括，后 20 段单列
    重复出现 11 次的回零姿态。每行前一项是示教频次，后一项是六轴角。
    """
    if late:
        centers = [
            (11, [90, 0, 90, 0, 90, 25]),
            (1, [132, -4, 87, -12, 88, 36]),
            (1, [13, 11, 134, 44, 81, -132]),
            (4, [80, 22, 127, 54, 86, -62]),
            (3, [75, -5, 100, 28, 87, -16]),
        ]
    else:
        centers = [
            (6, [51, -29, 77, 34, 119, -116]),
            (4, [63, -25, 81, 31, 109, -83]),
            (1, [143, 24, 129, 18, 34, -32]),
            (7, [82, 18, 122, 44, 85, -94]),
            (13, [135, -7, 98, -4, 82, -33]),
            (4, [113, -21, 81, 21, 114, -110]),
            (9, [39, -7, 100, 28, 106, -138]),
            (9, [45, 14, 117, 38, 94, -116]),
            (9, [63, 3, 110, 35, 104, -119]),
            (5, [70, 15, 104, 5, 103, -112]),
            (7, [98, 14, 114, 21, 76, -56]),
            (6, [108, -3, 104, 45, 94, -75]),
        ]
    counts, angles = zip(*centers, strict=True)
    index = rng.choice(len(angles), p=np.asarray(counts) / sum(counts))
    return np.asarray(angles[index])
