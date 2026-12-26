"""将真机 LeRobot 数据集离线重采样到更低控制频率，并校验格式与轨迹质量。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.dataset as arrow_dataset
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from scipy.spatial.transform import Rotation, Slerp

from welding_path_vla.core.geometry import (
    absolute_ee_action_to_pose,
    matrix_to_quaternion,
    normalize_quaternion,
    pose_to_absolute_action,
    quaternion_to_matrix,
    rotation_error,
    rotation_from_6d_rows,
    rotation_to_6d_rows,
)
from welding_path_vla.dataset.export_lerobot import (
    GLOBAL_IMAGE,
    MANIFEST_PATH,
    WRIST_IMAGE,
)
from welding_path_vla.dataset.real_capture import CAPTURE_CONTRACT, validate_real_schema
from welding_path_vla.dataset.task_parameters import TASK_DIRECTION, TASK_PARAMETERS

AUTO_DATASET_COLUMNS = frozenset(
    {"timestamp", "frame_index", "episode_index", "index", "task_index"}
)
CAMERA_KEYS = (GLOBAL_IMAGE, WRIST_IMAGE)


@dataclass(frozen=True, slots=True)
class ResampledEpisode:
    """单个 episode 重采样后的状态、动作与原视频帧索引。

    Attributes:
        states: 目标频率下的 13D 机器人状态，形状 ``(M, 13)``。
        actions: 目标频率下的 9D 世界系绝对 TCP 后继目标，形状 ``(M, 9)``。
        image_indices: 每帧对应的原视频因果帧下标 ``floor(m * source_fps / target_fps)``。
    """

    states: np.ndarray
    actions: np.ndarray
    image_indices: np.ndarray


def target_episode_length(source_length: int, source_fps: int, target_fps: int) -> int:
    """计算零外推条件下的目标频率帧数。

    同时保证末帧状态时刻不超过源末帧状态时刻，且末帧动作时刻不超过源末帧后继时刻。

    Args:
        source_length: 源 episode 帧数 ``N``。
        source_fps: 源采样频率（Hz）。
        target_fps: 目标采样频率（Hz）。

    Returns:
        目标 episode 帧数 ``M``。
    """
    max_state_frames = math.floor((source_length - 1) * target_fps / source_fps) + 1
    max_action_frames = math.floor(source_length * target_fps / source_fps)
    return min(max_state_frames, max_action_frames)


def resample_episode_arrays(
    states: np.ndarray,
    actions: np.ndarray,
    source_fps: int,
    target_fps: int,
) -> ResampledEpisode:
    """将单条 episode 的状态与动作重采样到严格等间隔的目标频率网格。

    关节角与 TCP 位置使用线性插值，TCP 姿态使用 SO(3) 球面线性插值（SLERP），
    每帧动作严格取目标频率下一帧时刻的 TCP 位姿，避免非整数倍降采样引入步长抖动。

    Args:
        states: 源 13D 状态数组，形状 ``(N, 13)``。
        actions: 源 9D 绝对动作数组，形状 ``(N, 9)``，第 ``i`` 项对应 ``(i + 1) / source_fps``。
        source_fps: 源采样频率（Hz）。
        target_fps: 目标采样频率（Hz），须小于 ``source_fps`` 且为正整数。

    Returns:
        包含重采样状态、动作与原视频因果帧下标的 :class:`ResampledEpisode`。
    """
    if target_fps <= 0 or target_fps >= source_fps:
        raise ValueError(f"target_fps ({target_fps}) 必须为正整数且小于 source_fps ({source_fps})")
    source_states = np.asarray(states, dtype=np.float64)
    source_actions = np.asarray(actions, dtype=np.float64)
    source_length = len(source_states)
    if source_length < 2 or source_states.shape != (source_length, 13):
        raise ValueError(f"无效的源状态形状: {source_states.shape}")
    if source_actions.shape != (source_length, 9):
        raise ValueError(f"无效的源动作形状: {source_actions.shape}")

    target_length = target_episode_length(source_length, source_fps, target_fps)
    if target_length < 1:
        raise ValueError(f"源回合长度 {source_length} 不足以重采样到 {target_fps} Hz")

    # 拼接源末帧 action 对应的 t = N / source_fps 末端位姿，使动作插值覆盖完整区间。
    terminal_pose = absolute_ee_action_to_pose(source_actions[-1])
    tcp_positions = np.vstack((source_states[:, 6:9], terminal_pose.position[None]))
    tcp_quaternions = np.vstack(
        (normalize_quaternion(source_states[:, 9:13]), terminal_pose.quaternion_wxyz[None])
    )
    tcp_grid = np.arange(source_length + 1, dtype=np.float64)
    state_grid = np.arange(source_length, dtype=np.float64)

    # 目标状态时刻与动作时刻在原帧索引坐标系下的精确位置。
    state_positions = np.arange(target_length, dtype=np.float64) * source_fps / target_fps
    action_positions = np.arange(1, target_length + 1, dtype=np.float64) * source_fps / target_fps
    # 用整数整除计算因果原视频帧下标，彻底避免浮点舍入导致整除帧偏移。
    image_indices = (np.arange(target_length, dtype=np.int64) * source_fps) // target_fps

    # 线性插值 6 维关节角与 3 维 TCP 位置。
    new_states = np.empty((target_length, 13), dtype=np.float64)
    for col in range(9):
        new_states[:, col] = np.interp(state_positions, state_grid, source_states[:, col])

    # 在 SO(3) 上做 SLERP 插值，统一还原状态四元数与动作 6D 旋转。
    slerp = Slerp(tcp_grid, Rotation.from_matrix(quaternion_to_matrix(tcp_quaternions)))
    new_states[:, 9:13] = matrix_to_quaternion(slerp(state_positions).as_matrix())

    new_actions = np.empty((target_length, 9), dtype=np.float64)
    for col in range(3):
        new_actions[:, col] = np.interp(action_positions, tcp_grid, tcp_positions[:, col])
    new_actions[:, 3:9] = rotation_to_6d_rows(slerp(action_positions).as_matrix())

    return ResampledEpisode(
        states=new_states.astype(np.float32),
        actions=new_actions.astype(np.float32),
        image_indices=image_indices,
    )


class SequentialVideoReader:
    """按文件顺序解码多回合拼接的 MP4 视频，避免反复从头 seek。"""

    def __init__(self) -> None:
        self.current_path: Path | None = None
        self.container: av.container.InputContainer | None = None
        self.frame_iter: Any = None
        self.cursor = 0

    def close(self) -> None:
        """关闭当前打开的视频容器。"""
        if self.container is not None:
            self.container.close()
            self.container = None
            self.frame_iter = None
            self.current_path = None
            self.cursor = 0

    def open_if_needed(self, path: Path, start_frame: int) -> None:
        """切换视频文件或重置游标到起始位置。"""
        if self.current_path != path or self.cursor > start_frame:
            self.close()
            self.container = av.open(str(path))
            self.frame_iter = self.container.decode(video=0)
            self.current_path = path
            self.cursor = 0

    def read_selected(
        self,
        path: Path,
        start_frame: int,
        episode_length: int,
        local_indices: np.ndarray,
    ) -> list[np.ndarray]:
        """顺序读取该回合中指定局部下标的 RGB 帧。

        Args:
            path: 源 MP4 文件路径。
            start_frame: 当前回合在该 MP4 文件中的起始帧偏移。
            episode_length: 当前回合在源视频中的总帧数。
            local_indices: 非严格递增的局部帧下标数组（范围 ``[0, episode_length)``）。

        Returns:
            与 ``local_indices`` 一一对应的 RGB ``uint8`` 图像列表。
        """
        self.open_if_needed(path, start_frame)
        needed = {int(index) for index in local_indices}
        selected: dict[int, np.ndarray] = {}
        while self.cursor < start_frame:
            next(self.frame_iter)
            self.cursor += 1
        for local_index in range(episode_length):
            frame = next(self.frame_iter)
            self.cursor += 1
            if local_index in needed:
                selected[local_index] = frame.to_ndarray(format="rgb24")
        return [selected[int(index)] for index in local_indices]


def encoder_from_source_info(info: dict[str, Any]) -> RGBEncoderConfig:
    """复用源数据集视频编码参数构造 LeRobot 编码器配置。"""
    video_info = info["features"][GLOBAL_IMAGE].get("info", {})
    codec = video_info.get("video.codec", "av1")
    vcodec = "libsvtav1" if codec == "av1" else str(codec)
    preset = video_info.get("video.preset")
    return RGBEncoderConfig(
        vcodec=vcodec,
        pix_fmt=str(video_info.get("video.pix_fmt", "yuv420p")),
        g=video_info.get("video.g", 2),
        crf=video_info.get("video.crf", 30),
        preset=str(preset) if preset is not None else None,
        fast_decode=int(video_info.get("video.fast_decode", 0)),
        video_backend=str(video_info.get("video.video_backend", "pyav")),
        extra_options=dict(video_info.get("video.extra_options") or {}),
    )


def build_target_features(source_info: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """提取可传入 ``LeRobotDataset.create`` 的特征定义，剔除自动列与旧视频信息。"""
    features: dict[str, dict[str, Any]] = {}
    for key, definition in source_info["features"].items():
        if key in AUTO_DATASET_COLUMNS:
            continue
        cleaned = {
            "dtype": definition["dtype"],
            "shape": tuple(definition["shape"]),
            "names": definition.get("names"),
        }
        features[key] = cleaned
    return features


def format_task_feature_value(key: str, value: Any, definition: dict[str, Any]) -> Any:
    """将 Parquet 读出的任务标签转换为 ``LeRobotDataset.add_frame`` 期望的数组格式。"""
    dtype_name = definition["dtype"]
    if dtype_name == "string":
        return str(value)
    array = np.asarray(value, dtype=np.dtype(dtype_name))
    return array.reshape(tuple(definition["shape"]))


def load_source_rows_by_episode(
    source_root: Path,
    extra_columns: list[str],
) -> dict[int, list[dict[str, Any]]]:
    """按 episode 顺序读取源 Parquet 数值列。"""
    files = sorted((source_root / "data").rglob("*.parquet"))
    columns = ["episode_index", "frame_index", "observation.state", "action", *extra_columns]
    scanner = arrow_dataset.dataset(files, format="parquet").scanner(columns=columns)
    grouped: dict[int, list[dict[str, Any]]] = {}
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            episode = int(row["episode_index"])
            grouped.setdefault(episode, []).append(row)
    for rows in grouped.values():
        rows.sort(key=lambda item: int(item["frame_index"]))
    return grouped


def episode_video_offsets(
    meta: LeRobotDatasetMetadata,
    source_fps: int,
) -> dict[tuple[int, str], tuple[Path, int]]:
    """计算每个 episode 在对应源 MP4 中的精确起始帧偏移并交叉校验时间戳。"""
    file_cursors: dict[tuple[str, int, int], int] = {}
    offsets: dict[tuple[int, str], tuple[Path, int]] = {}
    for raw_episode in meta.episodes:
        episode_index = int(raw_episode["episode_index"])
        length = int(raw_episode["length"])
        for camera in CAMERA_KEYS:
            chunk_index = int(raw_episode[f"videos/{camera}/chunk_index"])
            file_index = int(raw_episode[f"videos/{camera}/file_index"])
            from_ts = float(raw_episode[f"videos/{camera}/from_timestamp"])
            cursor_key = (camera, chunk_index, file_index)
            start_frame = file_cursors.get(cursor_key, 0)
            expected_from_ts = round(from_ts * source_fps)
            if abs(expected_from_ts - start_frame) > 1:
                raise ValueError(
                    f"视频帧偏移不一致: ep={episode_index}, cam={camera}, "
                    f"cursor={start_frame}, from_ts_frame={expected_from_ts}"
                )
            path = (
                Path(meta.root)
                / f"videos/{camera}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
            )
            offsets[(episode_index, camera)] = (path, start_frame)
            file_cursors[cursor_key] = start_frame + length
    return offsets


def compute_tcp_speeds_mps(states: np.ndarray, fps: float) -> np.ndarray:
    """按给定采样频率计算相邻帧 TCP 平移速度（m/s）。"""
    return np.linalg.norm(np.diff(states[:, 6:9], axis=0), axis=1) * fps


def validate_resampled_dataset(
    source_root: str | Path,
    target_root: str | Path,
    repo_id: str,
    target_fps: int,
    require_task_labels: bool = True,
) -> dict[str, Any]:
    """全面校验重采样后数据集的格式契约、视频完整性与轨迹重采样质量。

    Args:
        source_root: 源 30 Hz 数据集目录。
        target_root: 生成的目标频率数据集目录。
        repo_id: 数据集 ``repo_id``。
        target_fps: 预期目标采样频率（Hz）。
        require_task_labels: 是否要求存在 ``task.direction`` 标签。

    Returns:
        包含格式检查结果与定量轨迹质量指标的汇总字典。
    """
    source_path = Path(source_root)
    target_path = Path(target_root)

    source_info = json.loads((source_path / "meta/info.json").read_text(encoding="utf-8"))
    target_info = json.loads((target_path / "meta/info.json").read_text(encoding="utf-8"))
    source_fps = int(source_info["fps"])

    # 1. 格式与契约检查
    if int(target_info["fps"]) != target_fps:
        raise ValueError(f"目标 info.json fps 应为 {target_fps}, 实际为 {target_info['fps']}")
    if target_info.get("robot_type") != "elfin_welding":
        raise ValueError(f"robot_type 应为 elfin_welding, 实际为 {target_info.get('robot_type')}")
    if (target_path / MANIFEST_PATH).exists():
        raise ValueError("未执行 prepare_real_dataset 前不应生成 relative_action manifest")
    contract = json.loads((target_path / CAPTURE_CONTRACT).read_text(encoding="utf-8"))
    if contract.get("fps") != target_fps or contract.get("action_source") != "next_measured_tcp":
        raise ValueError(f"real_capture_contract.json 契约不符: {contract}")
    validate_real_schema(target_info, require_task_labels=require_task_labels)

    for camera in CAMERA_KEYS:
        video_fps = target_info["features"][camera].get("info", {}).get("video.fps")
        if video_fps != target_fps:
            raise ValueError(f"{camera} video.fps 应为 {target_fps}, 实际为 {video_fps}")

    # 2. 逐回合 Parquet 连续性、数值合法性与轨迹保真度对比
    extra_cols = [
        key
        for key in target_info["features"]
        if key.startswith("task.") and key in source_info["features"]
    ]
    source_rows = load_source_rows_by_episode(source_path, extra_cols)
    target_rows = load_source_rows_by_episode(target_path, [*extra_cols, "timestamp"])

    if sorted(source_rows) != sorted(target_rows):
        raise ValueError("源与目标数据集的 episode 集合不一致")

    max_successor_pos_err_mm = 0.0
    max_successor_rot_err_deg = 0.0
    max_aligned_pos_err_mm = 0.0
    max_aligned_joint_err_deg = 0.0
    max_aligned_rot_err_deg = 0.0
    max_quat_norm_err = 0.0
    max_timestamp_err_s = 0.0
    max_arc_length_diff_mm = 0.0
    source_speeds_all: list[np.ndarray] = []
    target_speeds_all: list[np.ndarray] = []
    total_target_frames = 0

    for episode_index in sorted(source_rows):
        src_ep = source_rows[episode_index]
        dst_ep = target_rows[episode_index]
        expected_len = target_episode_length(len(src_ep), source_fps, target_fps)
        if len(dst_ep) != expected_len:
            raise ValueError(
                f"episode {episode_index} 帧数不符: 期望 {expected_len}, 实际 {len(dst_ep)}"
            )
        total_target_frames += len(dst_ep)

        src_states = np.asarray([row["observation.state"] for row in src_ep], dtype=np.float64)
        dst_states = np.asarray([row["observation.state"] for row in dst_ep], dtype=np.float64)
        dst_actions = np.asarray([row["action"] for row in dst_ep], dtype=np.float64)
        dst_timestamps = np.asarray([row["timestamp"] for row in dst_ep], dtype=np.float64)
        dst_frame_indices = [int(row["frame_index"]) for row in dst_ep]

        if dst_frame_indices != list(range(len(dst_ep))):
            raise ValueError(f"episode {episode_index} frame_index 不连续")
        if not np.isfinite(dst_states).all() or not np.isfinite(dst_actions).all():
            raise ValueError(f"episode {episode_index} 存在非有限数值")

        # 校验任务标签合法性与一致性。
        if TASK_DIRECTION in extra_cols:
            directions = [int(np.asarray(row[TASK_DIRECTION]).item()) for row in dst_ep]
            if any(value not in (0, 1) for value in directions):
                raise ValueError(f"episode {episode_index} task.direction 非法")
            if directions[0] != int(np.asarray(src_ep[0][TASK_DIRECTION]).item()):
                raise ValueError(f"episode {episode_index} task.direction 与源不一致")
        if TASK_PARAMETERS in extra_cols:
            params = np.asarray([row[TASK_PARAMETERS] for row in dst_ep], dtype=np.float64)
            if params.shape[1:] != (4,) or not np.isfinite(params).all():
                raise ValueError(f"episode {episode_index} task.parameters 非法")

        # 校验时间戳精度与四元数单位模长。
        expected_ts = np.arange(len(dst_ep), dtype=np.float64) / target_fps
        max_timestamp_err_s = max(
            max_timestamp_err_s, float(np.max(np.abs(dst_timestamps - expected_ts)))
        )
        quat_norms = np.linalg.norm(dst_states[:, 9:13], axis=1)
        max_quat_norm_err = max(max_quat_norm_err, float(np.max(np.abs(quat_norms - 1.0))))

        # 校验 6D 旋转全部可逆为合法 SO(3) 矩阵，并验证 action[m] == next_measured_tcp(state[m+1])。
        action_rotations = rotation_from_6d_rows(dst_actions[:, 3:9])
        if not np.isfinite(action_rotations).all():
            raise ValueError(f"episode {episode_index} action rotation_6d 退化")
        for frame_idx in range(len(dst_ep) - 1):
            next_action = pose_to_absolute_action(
                dst_states[frame_idx + 1, 6:9], dst_states[frame_idx + 1, 9:13]
            )
            pos_err = float(np.linalg.norm(dst_actions[frame_idx, :3] - next_action[:3]) * 1000.0)
            rot_err = float(
                np.degrees(
                    np.linalg.norm(
                        rotation_error(
                            matrix_to_quaternion(action_rotations[frame_idx]),
                            dst_states[frame_idx + 1, 9:13],
                        )
                    )
                )
            )
            max_successor_pos_err_mm = max(max_successor_pos_err_mm, pos_err)
            max_successor_rot_err_deg = max(max_successor_rot_err_deg, rot_err)

        # 校验整数对齐帧（如 30->20 时的偶数帧）与源状态严格一致。
        for frame_idx in range(len(dst_ep)):
            if (frame_idx * source_fps) % target_fps != 0:
                continue
            src_idx = (frame_idx * source_fps) // target_fps
            pos_err = float(
                np.linalg.norm(dst_states[frame_idx, 6:9] - src_states[src_idx, 6:9]) * 1000.0
            )
            joint_err = float(
                np.degrees(np.max(np.abs(dst_states[frame_idx, :6] - src_states[src_idx, :6])))
            )
            rot_err = float(
                np.degrees(
                    np.linalg.norm(
                        rotation_error(dst_states[frame_idx, 9:13], src_states[src_idx, 9:13])
                    )
                )
            )
            max_aligned_pos_err_mm = max(max_aligned_pos_err_mm, pos_err)
            max_aligned_joint_err_deg = max(max_aligned_joint_err_deg, joint_err)
            max_aligned_rot_err_deg = max(max_aligned_rot_err_deg, rot_err)

        # 统计源与目标的速度分布与总路径长度差异。
        src_arc = float(np.sum(np.linalg.norm(np.diff(src_states[:, 6:9], axis=0), axis=1)))
        dst_arc = float(np.sum(np.linalg.norm(np.diff(dst_states[:, 6:9], axis=0), axis=1)))
        max_arc_length_diff_mm = max(max_arc_length_diff_mm, abs(src_arc - dst_arc) * 1000.0)
        source_speeds_all.append(compute_tcp_speeds_mps(src_states, source_fps) * 1000.0)
        target_speeds_all.append(compute_tcp_speeds_mps(dst_states, target_fps) * 1000.0)

    if total_target_frames != int(target_info["total_frames"]):
        raise ValueError(
            f"Parquet 总帧数 {total_target_frames} 与 info.json "
            f"({target_info['total_frames']}) 不一致"
        )

    # 3. 视频容器帧率、帧数完整性与 LeRobotDataset 随机读取校验
    target_meta = LeRobotDatasetMetadata(repo_id, root=target_path)
    video_checks: dict[str, dict[str, Any]] = {}
    for camera in CAMERA_KEYS:
        expected_by_file: dict[Path, int] = {}
        for raw_episode in target_meta.episodes:
            c_idx = int(raw_episode[f"videos/{camera}/chunk_index"])
            f_idx = int(raw_episode[f"videos/{camera}/file_index"])
            video_file = target_path / f"videos/{camera}/chunk-{c_idx:03d}/file-{f_idx:03d}.mp4"
            expected_by_file[video_file] = expected_by_file.get(video_file, 0) + int(
                raw_episode["length"]
            )
        decoded_total = 0
        for video_file, expected_frames in sorted(expected_by_file.items()):
            with av.open(str(video_file)) as container:
                stream = container.streams.video[0]
                if stream.average_rate is None or float(stream.average_rate) != float(target_fps):
                    raise ValueError(
                        f"视频帧率不符: {video_file} average_rate={stream.average_rate}"
                    )
                decoded_count = sum(1 for _ in container.decode(video=0))
            if decoded_count != expected_frames:
                raise ValueError(
                    f"视频帧数不符: {video_file} "
                    f"decoded={decoded_count}, expected={expected_frames}"
                )
            decoded_total += decoded_count
        video_checks[camera] = {"files": len(expected_by_file), "decoded_frames": decoded_total}

    # 用 LeRobotDataset 抽检首、中、尾样本读取，确认可被训练 DataLoader 直接解码。
    reopened = LeRobotDataset(repo_id, root=target_path, video_backend="pyav")
    probe_indices = sorted({0, len(reopened) // 2, len(reopened) - 1})
    for sample_index in probe_indices:
        sample = reopened[sample_index]
        if tuple(sample["observation.state"].shape) != (13,):
            raise ValueError(f"抽检帧 {sample_index} state 形状异常")
        if tuple(sample["action"].shape) != (9,):
            raise ValueError(f"抽检帧 {sample_index} action 形状异常")
        for camera in CAMERA_KEYS:
            expected_hw = tuple(target_info["features"][camera]["shape"][:2])
            if tuple(sample[camera].shape) != (3, *expected_hw):
                raise ValueError(f"抽检帧 {sample_index} {camera} 形状异常: {sample[camera].shape}")

    src_speeds = np.concatenate(source_speeds_all)
    dst_speeds = np.concatenate(target_speeds_all)

    return {
        "source_root": str(source_path),
        "target_root": str(target_path),
        "source_fps": source_fps,
        "target_fps": target_fps,
        "episodes": len(target_rows),
        "source_frames": int(source_info["total_frames"]),
        "target_frames": total_target_frames,
        "manifest_created": False,
        "video_checks": video_checks,
        "quality": {
            "max_successor_pos_err_mm": round(max_successor_pos_err_mm, 6),
            "max_successor_rot_err_deg": round(max_successor_rot_err_deg, 6),
            "max_aligned_pos_err_mm": round(max_aligned_pos_err_mm, 6),
            "max_aligned_joint_err_deg": round(max_aligned_joint_err_deg, 6),
            "max_aligned_rot_err_deg": round(max_aligned_rot_err_deg, 6),
            "max_quat_norm_err": round(max_quat_norm_err, 8),
            "max_timestamp_err_s": round(max_timestamp_err_s, 8),
            "max_arc_length_diff_mm": round(max_arc_length_diff_mm, 4),
            "source_speed_mm_s": {
                "p50": round(float(np.percentile(src_speeds, 50)), 3),
                "p95": round(float(np.percentile(src_speeds, 95)), 3),
                "max": round(float(np.max(src_speeds)), 3),
            },
            "target_speed_mm_s": {
                "p50": round(float(np.percentile(dst_speeds, 50)), 3),
                "p95": round(float(np.percentile(dst_speeds, 95)), 3),
                "max": round(float(np.max(dst_speeds)), 3),
            },
        },
        "probe_indices_verified": probe_indices,
    }


def resample_real_dataset(
    source_root: str | Path,
    output_root: str | Path,
    target_fps: int = 20,
    repo_id: str = "huayan/elfin_welding_path_v1",
    encoder_threads: int = 4,
    encoder_queue_maxsize: int = 30,
    image_writer_threads: int = 8,
    require_task_labels: bool = True,
) -> dict[str, Any]:
    """离线将真机 LeRobot 数据集重采样到目标频率并执行格式与质量校验。

    不调用 ``prepare_real_dataset``，输出结构与原生 ``record-real`` 录制结果一致，
    可直接用于继续录制或后续运行 ``prepare_real_dataset.py``。

    Args:
        source_root: 源真机 LeRobot 数据集目录。
        output_root: 目标新数据集目录，必须尚不存在以避免覆盖。
        target_fps: 目标控制频率（Hz），默认 20。
        repo_id: LeRobot 数据集标识。
        encoder_threads: 每路视频编码器线程数。
        encoder_queue_maxsize: 流式视频编码帧队列上限。
        image_writer_threads: 图像写入线程数。
        require_task_labels: 校验时是否要求存在 ``task.direction`` 标签。

    Returns:
        包含转换规模与格式/质量校验指标的汇总报告。
    """
    source_path = Path(source_root)
    target_path = Path(output_root)
    if target_path.exists():
        raise FileExistsError(f"目标目录已存在, 请先移除或更换路径: {target_path}")

    source_info = json.loads((source_path / "meta/info.json").read_text(encoding="utf-8"))
    source_fps = int(source_info["fps"])
    if target_fps <= 0 or target_fps >= source_fps:
        raise ValueError(f"target_fps ({target_fps}) 必须小于源数据集 fps ({source_fps})")
    source_contract = json.loads((source_path / CAPTURE_CONTRACT).read_text(encoding="utf-8"))
    if (
        source_info.get("robot_type") != "elfin_welding"
        or source_contract.get("action_source") != "next_measured_tcp"
        or int(source_contract.get("fps", -1)) != source_fps
    ):
        raise ValueError("源数据集不符合本项目真机实测后继目标契约")

    source_meta = LeRobotDatasetMetadata(repo_id, root=source_path)
    target_features = build_target_features(source_info)
    task_columns = [key for key in target_features if key.startswith("task.")]
    source_rows = load_source_rows_by_episode(source_path, task_columns)
    video_offsets = episode_video_offsets(source_meta, source_fps)
    encoder = encoder_from_source_info(source_info)

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=target_fps,
        root=target_path,
        robot_type=source_info["robot_type"],
        features=target_features,
        use_videos=True,
        rgb_encoder=encoder,
        streaming_encoding=True,
        encoder_threads=encoder_threads,
        encoder_queue_maxsize=encoder_queue_maxsize,
        image_writer_threads=image_writer_threads,
    )

    readers = {camera: SequentialVideoReader() for camera in CAMERA_KEYS}
    try:
        for raw_episode in source_meta.episodes:
            episode_index = int(raw_episode["episode_index"])
            rows = source_rows[episode_index]
            task_text = str(raw_episode["tasks"][0])
            states = np.asarray([row["observation.state"] for row in rows], dtype=np.float64)
            actions = np.asarray([row["action"] for row in rows], dtype=np.float64)
            resampled = resample_episode_arrays(states, actions, source_fps, target_fps)

            camera_frames: dict[str, list[np.ndarray]] = {}
            for camera in CAMERA_KEYS:
                video_path, start_frame = video_offsets[(episode_index, camera)]
                camera_frames[camera] = readers[camera].read_selected(
                    video_path, start_frame, len(rows), resampled.image_indices
                )

            for frame_idx in range(len(resampled.states)):
                source_row = rows[int(resampled.image_indices[frame_idx])]
                task_values = {
                    key: format_task_feature_value(key, source_row[key], target_features[key])
                    for key in task_columns
                }
                frame: dict[str, Any] = {
                    "observation.state": resampled.states[frame_idx],
                    "action": resampled.actions[frame_idx],
                    GLOBAL_IMAGE: camera_frames[GLOBAL_IMAGE][frame_idx],
                    WRIST_IMAGE: camera_frames[WRIST_IMAGE][frame_idx],
                    "task": task_text,
                    **task_values,
                }
                dataset.add_frame(frame)
            dataset.save_episode(parallel_encoding=True)
    finally:
        for reader in readers.values():
            reader.close()
        dataset.finalize()

    # 写入更新后的真机采集契约（fps 同步为 target_fps），不生成 relative_action manifest。
    target_contract = {**source_contract, "fps": target_fps}
    (target_path / CAPTURE_CONTRACT).write_text(
        json.dumps(target_contract, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return validate_resampled_dataset(
        source_path,
        target_path,
        repo_id=repo_id,
        target_fps=target_fps,
        require_task_labels=require_task_labels,
    )


__all__ = [
    "ResampledEpisode",
    "resample_episode_arrays",
    "resample_real_dataset",
    "target_episode_length",
    "validate_resampled_dataset",
]
