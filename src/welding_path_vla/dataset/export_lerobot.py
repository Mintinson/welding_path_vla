"""把原始焊接 episode 增量转换为 LeRobot 数据集。"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from ctypes import CDLL
from dataclasses import asdict, dataclass, replace
from gc import collect
from pathlib import Path
from sys import platform
from time import sleep
from typing import Any

import av
import cv2
import httpx
import numpy as np
from lerobot.datasets.compute_stats import RunningQuantileStats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tqdm import tqdm

from welding_path_vla.core.config import LeRobotExportConfig
from welding_path_vla.core.domain import EpisodeStatus
from welding_path_vla.core.geometry import (
    quaternion_to_matrix,
    relative_ee_actions_from_absolute,
    rotation_from_6d_rows,
)
from welding_path_vla.dataset.actions import (
    ABSOLUTE_ACTION_NAMES,
    build_absolute_actions,
)
from welding_path_vla.dataset.phase_index import (
    PHASE_CODES,
    append_phase_index,
    load_phase_index,
    phase_index_path,
    phase_values,
)
from welding_path_vla.dataset.raw_schema import (
    METADATA_FILE,
    RAW_DATASET_FORMAT_V1,
    RAW_DATASET_FORMAT_V2,
    EpisodeReader,
)
from welding_path_vla.dataset.task_parameters import TASK_FEATURES, task_feature_values
from welding_path_vla.dataset.video_stats import compute_video_stats, read_raw_video_stats

GLOBAL_IMAGE = "observation.images.global"
WRIST_IMAGE = "observation.images.wrist"
OBSERVATION_STATE_NAMES = (
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "tcp_x",
    "tcp_y",
    "tcp_z",
    "tcp_qw",
    "tcp_qx",
    "tcp_qy",
    "tcp_qz",
)
MANIFEST_PATH = Path("meta/welding_path_vla_export.json")
VALID_STATUSES = {EpisodeStatus.VALID_SUCCESS.value, EpisodeStatus.VALID_RECOVERY.value}
ACTION_REPRESENTATION = "relative_action"
ACTION_STORAGE = "absolute_ee_world"
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ExportReport:
    """一次转换请求的选择与写入统计。"""

    output: str
    selected_episodes: int
    exported_episodes: int
    skipped_episodes: int
    first_episode: int | None
    last_episode: int | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BatchExportReport:
    """一次单源或多源转换的汇总统计。

    Attributes:
        output: 目标 LeRobot 数据集路径。
        sources: 本次请求的原始数据集路径。
        selected_episodes: 通过编号和质量筛选的 episode 数。
        exported_episodes: 本次新写入的 episode 数。
        skipped_episodes: 因增量清单已存在而跳过的 episode 数。
        hub_url: 上传成功后的 Hugging Face Dataset 地址。
    """

    output: str
    sources: list[str]
    selected_episodes: int
    exported_episodes: int
    skipped_episodes: int
    hub_url: str | None = None

    def as_dict(self) -> dict[str, object]:
        """转换为可直接输出的 JSON 字典。"""
        return asdict(self)


def episode_number(path: Path) -> int:
    """从 `episode_000123` 目录名提取编号。"""
    return int(path.name.rsplit("_", 1)[1])


def valid_episode_paths(
    dataset_root: str | Path,
    start_episode: int | None = None,
    end_episode: int | None = None,
) -> list[Path]:
    """按源 episode 编号闭区间选择有效数据。"""
    root = Path(dataset_root)
    paths = sorted((root / "episodes").glob("episode_*"), key=episode_number)
    selected = [
        path
        for path in paths
        if (start_episode is None or episode_number(path) >= start_episode)
        and (end_episode is None or episode_number(path) <= end_episode)
    ]
    return [
        path
        for path in selected
        if json.loads((path / METADATA_FILE).read_text(encoding="utf-8"))["quality"]["status"]
        in VALID_STATUSES
    ]


def source_id(root: Path) -> str:
    """生成不依赖绝对路径的原始数据集标识。"""
    summary_path = root / "dataset.json"
    if not summary_path.exists():
        return str(root.resolve())
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    values = [str(summary.get(key, "")) for key in ("dataset", "format", "seed")]
    return "|".join(values) if any(values) else str(root.resolve())


def read_dataset_info(destination: Path) -> dict[str, Any]:
    """读取已有 LeRobot 数据集元信息。"""
    path = destination / "meta/info.json"
    if not path.exists():
        raise ValueError(f"existing output is not a LeRobot dataset: {destination}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_manifest(
    destination: Path,
    source: str,
    existing_count: int,
    action_horizon: int,
    action_stride: int,
) -> dict[str, Any]:
    """读取增量清单，并拒绝混用旧动作定义的数据集。"""
    path = destination / MANIFEST_PATH
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
    elif existing_count:
        raise ValueError("现有数据集缺少 relative_action 清单, 请重新导出")
    else:
        manifest = {
            "format_version": 2,
            "action_representation": {
                "type": ACTION_REPRESENTATION,
                "storage": ACTION_STORAGE,
                "frame": "prediction_tcp",
                "rotation": "rotation_6d_rows",
                "horizon": action_horizon,
                "stride": action_stride,
            },
            "sources": {source: []},
        }
    representation = manifest.get("action_representation", {})
    expected = {
        "type": ACTION_REPRESENTATION,
        "storage": ACTION_STORAGE,
        "frame": "prediction_tcp",
        "rotation": "rotation_6d_rows",
        "horizon": action_horizon,
        "stride": action_stride,
    }
    if representation != expected:
        raise ValueError(f"目标数据集动作定义不兼容: expected={expected}, got={representation}")
    manifest.setdefault(
        "phase_index",
        {
            "path": "meta/phase_index.npz",
            "dtype": "uint8",
            "codes": PHASE_CODES,
        },
    )
    recorded = sum(len(set(names)) for names in manifest["sources"].values())
    if recorded != existing_count:
        raise ValueError(
            "incremental manifest and LeRobot metadata disagree; inspect the interrupted export"
        )
    return manifest


def write_manifest(destination: Path, manifest: dict[str, Any]) -> None:
    """原子写入源 episode 到目标 episode 的完成清单。"""
    path = destination / MANIFEST_PATH
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def idle_trim_metadata(options: LeRobotExportConfig) -> dict[str, Any] | None:
    """返回写入清单的首尾静止裁剪契约；未启用裁剪时返回 ``None``。"""
    if options.trim_leading_idle_frames is None and options.trim_trailing_idle_frames is None:
        return None
    return {
        "leading_frames": options.trim_leading_idle_frames,
        "trailing_frames": options.trim_trailing_idle_frames,
        "translation_threshold_m": options.idle_translation_threshold_m,
        "rotation_threshold_deg": options.idle_rotation_threshold_deg,
    }


def select_video_storage(
    manifest: dict[str, Any], options: LeRobotExportConfig, existing_count: int
) -> None:
    if options.video_passthrough and options.save_images:
        raise ValueError("video_passthrough and save_images cannot both be enabled")
    recorded = manifest.get("video_storage", {}).get("mode")
    if options.save_images:
        requested = "images"
    else:
        requested = "h264_passthrough" if options.video_passthrough else "encoded"

    if recorded is not None and recorded != requested:
        raise ValueError(f"目标数据集视频模式为 {recorded}, 不能用 {requested} 模式继续写入")
    if existing_count and recorded is None and options.video_passthrough:
        raise ValueError("旧目标数据集没有 passthrough 标记, 不能安全追加 H.264 packet")
    manifest.setdefault("video_storage", {"mode": requested})
    trim_meta = idle_trim_metadata(options)
    recorded_trim = manifest.get("idle_trim")
    if existing_count and recorded_trim != trim_meta:
        raise ValueError(
            f"目标数据集静止帧裁剪配置不一致: existing={recorded_trim}, requested={trim_meta}"
        )
    if trim_meta is not None:
        manifest["idle_trim"] = trim_meta


def features(camera: dict[str, Any], save_images: bool) -> dict[str, dict[str, object]]:
    """创建视频或图片模式的 LeRobot feature schema。"""
    visual_dtype = "image" if save_images else "video"
    visual = {
        "dtype": visual_dtype,
        "shape": (camera["height"], camera["width"], 3),
        "names": ["height", "width", "channels"],
    }
    return {
        GLOBAL_IMAGE: dict(visual),
        WRIST_IMAGE: dict(visual),
        "observation.state": {
            "dtype": "float32",
            "shape": (13,),
            "names": list(OBSERVATION_STATE_NAMES),
        },
        "action": {
            "dtype": "float32",
            "shape": (9,),
            "names": list(ABSOLUTE_ACTION_NAMES),
        },
        **{key: dict(value) for key, value in TASK_FEATURES.items()},
    }


def validate_existing_dataset(
    info: dict[str, Any],
    camera: dict[str, Any],
    fps: int,
    save_images: bool,
) -> None:
    """确保新增 episode 与目标数据集 schema 相容。"""
    expected_dtype = "image" if save_images else "video"
    expected_shape = [camera["height"], camera["width"], 3]
    for key in (GLOBAL_IMAGE, WRIST_IMAGE):
        feature = info["features"][key]
        if feature["dtype"] != expected_dtype or feature["shape"] != expected_shape:
            raise ValueError(f"existing dataset feature is incompatible: {key}")
    if info["fps"] != fps:
        raise ValueError(f"existing dataset fps={info['fps']} does not match source fps={fps}")
    if info["features"]["action"].get("names") != list(ABSOLUTE_ACTION_NAMES):
        raise ValueError("现有数据集不是 absolute EE storage, 不能增量写入 relative_action 数据")
    for key, expected in TASK_FEATURES.items():
        if info["features"].get(key) != {**expected, "shape": list(expected["shape"])}:
            raise ValueError(f"现有数据集缺少或不兼容 {key}; 请先运行 migrate-task-parameters")


def rgb_encoder(options: LeRobotExportConfig, info: dict[str, Any] | None = None) -> Any:
    """创建新编码器，增量写入时沿用已有视频编码参数。"""
    from lerobot.configs import RGBEncoderConfig

    if info is not None:
        return RGBEncoderConfig.from_video_info(info["features"][GLOBAL_IMAGE].get("info"))
    preset = None if options.video_codec == "auto" else options.video_preset
    return RGBEncoderConfig(
        vcodec=options.video_codec,
        crf=options.video_quality,
        preset=preset,
    )


def open_lerobot_dataset(
    repo_id: str,
    destination: Path,
    fps: int,
    schema: dict[str, dict[str, object]],
    options: LeRobotExportConfig,
    existing_info: dict[str, Any] | None,
) -> Any:
    """创建或恢复 LeRobot writer，并应用官方并行编码参数。"""

    encoder = None if options.save_images else rgb_encoder(options, existing_info)
    writer_options = {
        "image_writer_processes": options.image_writer_processes,
        "image_writer_threads": options.image_writer_threads,
        "rgb_encoder": encoder,
        "encoder_threads": options.encoder_threads,
        "streaming_encoding": options.streaming_encoding and not options.save_images,
        "encoder_queue_maxsize": options.encoder_queue_maxsize,
    }
    if existing_info is not None:
        return LeRobotDataset.resume(repo_id=repo_id, root=destination, **writer_options)
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        root=destination,
        features=schema,
        use_videos=not options.save_images,
        **writer_options,
    )


def idle_trim_bounds(
    states: np.ndarray,
    actions: np.ndarray,
    options: LeRobotExportConfig,
) -> tuple[int, int]:
    """按单步平移与姿态变化检测首尾静止停留段，返回裁剪后的半开区间 ``[start, end)``。

    Args:
        states: 形状 ``(N, 13)`` 的观测状态数组（6 关节 + TCP 位置 + wxyz 四元数）。
        actions: 形状 ``(N, 9)`` 的世界系绝对末端动作数组（位置 + 6D 旋转）。
        options: 包含首尾保留帧上限与静止阈值的导出配置。

    Returns:
        裁剪后的起止帧索引 ``(start, end)``；未启用裁剪或整段静止时返回 ``(0, N)``。
    """
    count = len(actions)
    if (
        count == 0
        or (options.trim_leading_idle_frames is None and options.trim_trailing_idle_frames is None)
    ):
        return 0, count
    translation_m = np.linalg.norm(actions[:, :3] - states[:, 6:9], axis=1)
    current_rot = quaternion_to_matrix(states[:, 9:13].astype(np.float64))
    action_rot = rotation_from_6d_rows(actions[:, 3:9].astype(np.float64))
    trace = np.einsum("nij,nij->n", current_rot, action_rot)
    rotation_deg = np.degrees(np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0)))
    moving = (translation_m > options.idle_translation_threshold_m) | (
        rotation_deg > options.idle_rotation_threshold_deg
    )
    if not np.any(moving):
        return 0, count
    first_moving = int(np.argmax(moving))
    last_moving = count - 1 - int(np.argmax(moving[::-1]))
    start = (
        max(0, first_moving - options.trim_leading_idle_frames)
        if options.trim_leading_idle_frames is not None
        else 0
    )
    end = (
        min(count, last_moving + 1 + options.trim_trailing_idle_frames)
        if options.trim_trailing_idle_frames is not None
        else count
    )
    return start, max(start + 1, end)


def h264_keyframe_indices(source: Path, max_index: int) -> set[int]:
    """扫描前 ``max_index + 1`` 个 H.264 packet，返回其中全部关键帧索引。"""
    keyframes: set[int] = set()
    packet_index = 0
    with av.open(str(source), "r") as container:
        stream = container.streams.video[0]
        for packet in container.demux(stream):
            if packet.dts is None:
                continue
            if packet.is_keyframe:
                keyframes.add(packet_index)
            if packet_index >= max_index:
                break
            packet_index += 1
    return keyframes


def align_passthrough_start(episode_path: Path, start_frame: int) -> int:
    """将 H.264 无损裁剪起点向下对齐到双相机共同的最近关键帧。

    Args:
        episode_path: 原始 episode 目录，包含 ``global.mp4`` 与 ``wrist.mp4``。
        start_frame: 目标裁剪起始帧索引。

    Returns:
        不大于 ``start_frame`` 且在双路视频中均为 IDR 关键帧的最大索引。
    """
    if start_frame <= 0:
        return 0
    common = h264_keyframe_indices(episode_path / "global.mp4", start_frame) & (
        h264_keyframe_indices(episode_path / "wrist.mp4", start_frame)
    )
    return max(common) if common else 0


def video_frame_pairs(
    path: Path,
    count: int,
    start_frame: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """逐帧解码双相机视频（支持跳过开头裁剪帧），避免把整个 episode 放入内存。"""
    captures = [cv2.VideoCapture(str(path / f"{name}.mp4")) for name in ("global", "wrist")]
    if not all(capture.isOpened() for capture in captures):
        raise RuntimeError(f"cannot open episode videos: {path}")
    try:
        for skipped in range(start_frame):
            if not all(capture.grab() for capture in captures):
                raise ValueError(f"video ended while skipping frame {skipped}: {path.name}")
        for index in range(count):
            frames = [capture.read() for capture in captures]
            if not all(ok for ok, _ in frames):
                raise ValueError(f"video ended before action {start_frame + index}: {path.name}")
            global_frame = cv2.cvtColor(frames[0][1], cv2.COLOR_BGR2RGB)
            wrist_frame = cv2.cvtColor(frames[1][1], cv2.COLOR_BGR2RGB)
            yield global_frame, wrist_frame
    finally:
        for capture in captures:
            capture.release()


def remux_h264_frames(
    source: Path,
    destination: Path,
    frame_count: int,
    fps: int,
    start_frame: int = 0,
) -> None:
    """把 H.264 从 ``start_frame`` 起的 ``frame_count`` 个 packet 原样重封装为独立 MP4。

    Args:
        source: raw episode 中的相机 MP4。
        destination: 交给 LeRobot writer 的临时 MP4。
        frame_count: 与动作对齐的目标帧数；raw 末尾状态帧及被裁剪帧不会写入。
        fps: 数据集策略频率，用于校验视频时间基。
        start_frame: 裁剪起始帧索引；非零时该帧必须为 H.264 关键帧。

    Raises:
        ValueError: 输入不是项目 passthrough 契约要求的 H.264、无 B 帧视频，
            起点不是关键帧，或 packet 数不足。
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    packet_index = 0
    presentation_ordered = True
    base_dts: int | None = None
    base_pts: int | None = None
    with av.open(str(source), "r") as input_video:
        stream = input_video.streams.video[0]
        if stream.codec_context.codec.canonical_name != "h264":
            raise ValueError(f"video_passthrough requires H.264 input: {source}")
        if stream.base_rate is None or int(stream.base_rate) != fps:
            raise ValueError(
                f"video fps={stream.base_rate} does not match dataset fps={fps}: {source}"
            )

        with av.open(str(destination), "w", options={"movflags": "faststart"}) as output_video:
            output_stream = output_video.add_stream_from_template(stream, opaque=True)
            output_stream.time_base = stream.time_base
            previous_pts = None
            for packet in input_video.demux(stream):
                # 跳过没有解码时间戳的 packet，通常是 flush 包或无效包。
                if packet.dts is None:
                    continue
                if packet_index < start_frame:
                    packet_index += 1
                    continue
                if written == frame_count:
                    break
                if written == 0:
                    if start_frame > 0 and not packet.is_keyframe:
                        destination.unlink(missing_ok=True)
                        raise ValueError(
                            f"video_passthrough trim start_frame={start_frame} is not a keyframe: "
                            f"{source}"
                        )
                    base_dts = packet.dts
                    base_pts = packet.pts if packet.pts is not None else packet.dts
                reordered = (
                    packet.pts is not None
                    and previous_pts is not None
                    and packet.pts <= previous_pts
                )
                if reordered:
                    presentation_ordered = False
                previous_pts = packet.pts
                if base_dts:
                    packet.dts -= base_dts
                if packet.pts is not None and base_pts:
                    packet.pts -= base_pts
                packet.stream = output_stream
                output_video.mux(packet)
                written += 1
                packet_index += 1
    if not presentation_ordered:
        destination.unlink(missing_ok=True)
        raise ValueError(f"video_passthrough requires H.264 without B-frames: {source}")
    if written != frame_count:
        destination.unlink(missing_ok=True)
        raise ValueError(f"video has only {written}/{frame_count} packets: {source}")


class PassthroughEpisodeEncoder:
    """把已重封装的视频接入 LeRobot streaming writer 的轻量适配器。"""

    def __init__(
        self,
        videos: dict[str, Path],
        frame_count: int,
        statistics: dict[str, dict[str, np.ndarray]] | None = None,
    ) -> None:
        self.videos = videos
        self.frame_count = frame_count
        self.statistics = statistics

    def finish_episode(self) -> dict[str, tuple[Path, dict[str, np.ndarray]]]:
        """返回临时视频和 raw 统计，归一化由 LeRobot writer 统一完成。"""
        if self.statistics is not None:
            return {key: (path, self.statistics[key]) for key, path in self.videos.items()}
        # 裁剪后双路视频并行重算精确统计，缩短整库导出耗时。
        with ThreadPoolExecutor(max_workers=len(self.videos)) as executor:
            futures = {
                key: executor.submit(compute_video_stats, path, self.frame_count)
                for key, path in self.videos.items()
            }
            return {key: (path, futures[key].result()) for key, path in self.videos.items()}

    def cancel_episode(self) -> None:
        """兼容 LeRobot 清理接口；文件由 writer 或调用方清理。"""

    def close(self) -> None:
        """passthrough 没有常驻编码线程需要关闭。"""


def passthrough_statistics(episode: EpisodeReader) -> dict[str, dict[str, np.ndarray]] | None:
    """读取已有 sidecar 并映射为 LeRobot 视频 feature 的 raw 统计。

    v1 没有 sidecar 时返回 ``None``，由 encoder 在重封装后解码回退；v1/v2 的
    有效 sidecar 都在 writer 创建元数据前通过校验，避免发布半成品数据集。
    """
    format_name = episode.metadata.get("dataset_format", RAW_DATASET_FORMAT_V1)
    sidecar = episode.path / "video_stats.json"
    if format_name == RAW_DATASET_FORMAT_V1 and not sidecar.exists():
        return None
    if format_name not in (RAW_DATASET_FORMAT_V1, RAW_DATASET_FORMAT_V2):
        raise ValueError(f"unsupported raw dataset format: {format_name}")
    raw = read_raw_video_stats(episode.path, ("global", "wrist"), episode.action_count)
    return {key: raw[name] for name, key in (("global", GLOBAL_IMAGE), ("wrist", WRIST_IMAGE))}


def passthrough_episode_buffer(
    dataset: Any,
    episode: EpisodeReader,
    states: np.ndarray,
    actions: np.ndarray,
    task_values: dict[str, Any],
) -> dict[str, Any]:
    """直接构造 LeRobot episode buffer，避免为视频调用逐帧接口。"""
    writer = dataset.writer
    count = len(states)
    buffer = writer._create_episode_buffer()
    buffer["size"] = count
    buffer["task"] = [episode.metadata["instruction"]] * count
    buffer["frame_index"] = list(range(count))
    buffer["timestamp"] = [index / dataset.meta.fps for index in range(count)]
    # 视频列不填真实帧，而是用 None 占位。
    # 因为视频不会走逐帧编码，而是由 PassthroughEpisodeEncoder 直接提供 MP4 文件。
    buffer[GLOBAL_IMAGE] = [None] * count
    buffer[WRIST_IMAGE] = [None] * count
    buffer["observation.state"] = list(states)
    buffer["action"] = list(actions)
    for key, value in task_values.items():
        buffer[key] = [value] * count
    return buffer


def add_passthrough_episode(
    dataset: Any,
    episode: EpisodeReader,
    states: np.ndarray,
    actions: np.ndarray,
    task_values: dict[str, Any],
    statistics: dict[str, dict[str, np.ndarray]] | None,
    start_frame: int = 0,
) -> None:
    """原样重封装 H.264，仅为统计解码 RGB，再交给 LeRobot writer。"""
    episode_index = dataset.meta.total_episodes
    frame_count = len(states)
    # 为当前 episode 创建两个临时输出路径
    videos = {
        key: dataset.root / f".passthrough-{episode_index:06d}-{name}" / "episode.mp4"
        for name, key in (("global", GLOBAL_IMAGE), ("wrist", WRIST_IMAGE))
    }
    # 重封装两个相机视频
    try:
        for name, key in (("global", GLOBAL_IMAGE), ("wrist", WRIST_IMAGE)):
            remux_h264_frames(
                episode.path / f"{name}.mp4",
                videos[key],
                frame_count,
                dataset.meta.fps,
                start_frame=start_frame,
            )
        # 临时替换 LeRobot writer 的 encoder
        writer = dataset.writer
        previous_encoder = writer._streaming_encoder
        writer._streaming_encoder = PassthroughEpisodeEncoder(videos, frame_count, statistics)
        try:
            dataset.save_episode(
                passthrough_episode_buffer(dataset, episode, states, actions, task_values),
                parallel_encoding=False,  # 禁用并行编码，因为这里不需要编码，视频已经准备好。
            )

        finally:
            writer._streaming_encoder = previous_encoder
    finally:
        for path in videos.values():
            path.unlink(missing_ok=True)
            if path.parent.exists():
                path.parent.rmdir()


def release_encoder_memory() -> None:
    """回收编码线程释放但 glibc 仍保留的原生堆内存。

    SVT-AV1 每条 episode 都会创建新的编码线程。线程退出后，其大块工作内存会
    留在 glibc arena 中，长时间转换时 RSS 会持续增长；Linux 下用
    ``malloc_trim`` 把已经空闲的页归还给系统。
    """
    collect()
    if platform.startswith("linux"):
        CDLL(None).malloc_trim(0)


def episode_export_data(
    episode: EpisodeReader, options: LeRobotExportConfig
) -> tuple[np.ndarray, np.ndarray, slice]:
    """统一计算视频、状态、动作及监督标签共用的原始帧区间。

    Returns:
        未裁剪的状态和绝对动作，以及按双相机关键帧对齐后的导出切片。
    """
    trajectory = episode.trajectory
    count = episode.action_count
    states = np.concatenate(
        [
            trajectory["joint_position"][:count],
            trajectory["tcp_position"][:count],
            trajectory["tcp_quaternion_wxyz"][:count],
        ],
        axis=1,
    ).astype(np.float32)
    action_source = episode.metadata["resolved_config"]["policy"]["action_source"]
    actions = build_absolute_actions(episode, source=action_source)
    start, end = idle_trim_bounds(states, actions, options)
    if options.video_passthrough and start > 0:
        start = align_passthrough_start(episode.path, start)
    return states, actions, slice(start, end)


def add_episode(
    dataset: Any,
    episode: EpisodeReader,
    options: LeRobotExportConfig,
    show_progress: bool = False,
) -> tuple[int, int]:
    """向 LeRobot 写入裁剪后的回合，返回同步裁剪阶段标签的源帧半开区间。"""
    states, actions, frames = episode_export_data(episode, options)
    start, end = frames.start, frames.stop
    trimmed = start > 0 or end < len(actions)
    states = states[frames]
    actions = actions[frames]
    kept_count = len(states)
    task_values = task_feature_values(episode.metadata)
    if options.video_passthrough:
        # 仅在未裁剪时复用原视频 sidecar；裁剪后按实际保留片段重算精确像素统计。
        stats = None if trimmed else passthrough_statistics(episode)
        add_passthrough_episode(
            dataset,
            episode,
            states,
            actions,
            task_values,
            stats,
            start_frame=start,
        )
        return start, end
    frames = tqdm(
        video_frame_pairs(episode.path, kept_count, start_frame=start),
        total=kept_count,
        desc=f"  {episode.path.name}",
        unit="frame",
        leave=False,
        disable=not show_progress,
    )
    for index, (global_frame, wrist_frame) in enumerate(frames):
        dataset.add_frame(
            {
                GLOBAL_IMAGE: global_frame,
                WRIST_IMAGE: wrist_frame,
                "observation.state": states[index],
                "action": actions[index],
                **task_values,
                "task": episode.metadata["instruction"],
            }
        )
    try:
        dataset.save_episode(parallel_encoding=options.parallel_video_encoding)
    finally:
        release_encoder_memory()
    return start, end


def remove_video_image_tree(destination: Path) -> None:
    """清除视频模式中断时遗留的临时图片。"""
    root = destination / "images"
    if not root.exists():
        return
    for path in sorted(root.rglob("*"), key=lambda value: len(value.parts), reverse=True):
        if path.is_file():
            path.unlink()
        else:
            path.rmdir()
    root.rmdir()


def update_episode_stats(
    statistics: RunningQuantileStats,
    actions: list[list[float]],
    states: list[list[float]],
    action_horizon: int,
    action_stride: int,
) -> None:
    """把一个 episode 中的有效 relative action chunks 加入统计量。"""
    action_array = np.asarray(actions, dtype=np.float32)
    state_array = np.asarray(states, dtype=np.float32)
    sample_count = len(action_array) - (action_horizon - 1) * action_stride
    if sample_count < 1:
        return
    offsets = np.arange(action_horizon) * action_stride
    for start in range(0, sample_count, 1024):
        starts = np.arange(start, min(start + 1024, sample_count))
        chunks = action_array[starts[:, None] + offsets]
        relative = relative_ee_actions_from_absolute(
            chunks,
            state_array[starts, 6:9],
            state_array[starts, 9:13],
        )
        statistics.update(relative)


def recompute_relative_action_stats(
    destination: Path,
    action_horizon: int,
    action_stride: int,
) -> None:
    """按训练时的共享锚点定义重算 action normalization statistics。"""
    import pyarrow.dataset as arrow_dataset

    files = sorted((destination / "data").rglob("*.parquet"))
    parquet = arrow_dataset.dataset([str(path) for path in files], format="parquet")
    scanner = parquet.scanner(columns=["action", "observation.state", "episode_index"])
    statistics = RunningQuantileStats()
    current_episode: int | None = None
    actions: list[list[float]] = []
    states: list[list[float]] = []
    for batch in scanner.to_batches():
        for action, state, episode in zip(
            batch.column("action").to_pylist(),
            batch.column("observation.state").to_pylist(),
            batch.column("episode_index").to_pylist(),
            strict=True,
        ):
            if current_episode is not None and episode != current_episode:
                update_episode_stats(statistics, actions, states, action_horizon, action_stride)
                actions, states = [], []
            current_episode = episode
            actions.append(action)
            states.append(state)
    if actions:
        update_episode_stats(statistics, actions, states, action_horizon, action_stride)
    action_stats = {
        name: np.asarray(value).tolist() for name, value in statistics.get_statistics().items()
    }
    path = destination / "meta/stats.json"
    stats = json.loads(path.read_text(encoding="utf-8"))
    stats["action"] = action_stats
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def export_lerobot(
    dataset_root: str | Path,
    output: str | Path,
    repo_id: str,
    options: LeRobotExportConfig | None = None,
    action_horizon: int = 30,
    action_stride: int = 1,
    *,
    recompute_stats: bool = True,
    show_progress: bool = True,
) -> ExportReport:
    """导出绝对目标，并写入 relative action 训练所需的统计与契约。"""
    options = options or LeRobotExportConfig()
    root = Path(dataset_root)
    destination = Path(output)
    if destination.exists() and not options.incremental:
        raise FileExistsError(f"output already exists; enable incremental mode: {destination}")

    selected = valid_episode_paths(root, options.start_episode, options.end_episode)
    if not selected:
        raise ValueError(f"no valid episodes found in selected range: {root}")
    first = EpisodeReader(selected[0])
    camera = first.metadata["resolved_config"]["camera"]
    fps = int(first.metadata["resolved_config"]["timing"]["policy_hz"])
    source = source_id(root)
    existing_info = read_dataset_info(destination) if destination.exists() else None
    existing_count = int(existing_info["total_episodes"]) if existing_info else 0
    if existing_count and not phase_index_path(destination).exists():
        raise ValueError(
            "existing LeRobot dataset is missing meta/phase_index.npz; "
            "run scripts/build_phase_index.py before incremental export"
        )
    if existing_info is not None and existing_count:
        existing_phase = load_phase_index(phase_index_path(destination))
        if len(existing_phase) != int(existing_info["total_frames"]):
            raise ValueError(
                f"phase index has {len(existing_phase)} frames, but LeRobot metadata has "
                f"{existing_info['total_frames']}"
            )
    manifest = load_manifest(
        destination,
        source,
        existing_count,
        action_horizon,
        action_stride,
    )
    select_video_storage(manifest, options, existing_count)
    exported_names = set(manifest["sources"].get(source, []))
    pending = [path for path in selected if path.name not in exported_names]
    if not pending:
        phase = load_phase_index(phase_index_path(destination))
        expected_frames = int(existing_info["total_frames"]) if existing_info else 0
        if len(phase) != expected_frames:
            raise ValueError(
                f"phase index has {len(phase)} frames, but LeRobot metadata has {expected_frames}"
            )
        write_manifest(destination, manifest)
        if not options.save_images:
            remove_video_image_tree(destination)
        return ExportReport(
            str(destination),
            len(selected),
            0,
            len(selected),
            episode_number(selected[0]),
            episode_number(selected[-1]),
        )

    if options.video_passthrough and idle_trim_metadata(options) is None:
        for path in pending:
            passthrough_statistics(EpisodeReader(path))

    schema = features(camera, options.save_images)
    if existing_info:
        validate_existing_dataset(existing_info, camera, fps, options.save_images)
    dataset = open_lerobot_dataset(repo_id, destination, fps, schema, options, existing_info)
    saved: list[str] = []
    phase_chunks: list[np.ndarray] = []
    try:
        for path in tqdm(
            pending,
            desc=f"Exporting {root.name}",
            unit="episode",
            disable=not show_progress,
        ):
            episode = EpisodeReader(path)
            phase = phase_values(episode.trajectory)
            start, end = add_episode(dataset, episode, options, show_progress)
            phase_chunks.append(phase[start:end])
            saved.append(path.name)
    finally:
        dataset.finalize()
        if saved:
            if recompute_stats:
                recompute_relative_action_stats(destination, action_horizon, action_stride)
            append_phase_index(
                destination,
                phase_chunks,
                expected_frames=int(read_dataset_info(destination)["total_frames"]),
            )
            manifest["sources"].setdefault(source, []).extend(saved)
            write_manifest(destination, manifest)
        if not options.save_images:
            remove_video_image_tree(destination)

    return ExportReport(
        str(destination),
        len(selected),
        len(saved),
        len(selected) - len(saved),
        episode_number(selected[0]),
        episode_number(selected[-1]),
    )


def export_sequentially(
    roots: list[Path],
    destination: Path,
    repo_id: str,
    options: LeRobotExportConfig,
    action_horizon: int,
    action_stride: int,
) -> BatchExportReport:
    """使用单 writer 安全创建或增量写入多个源。

    Args:
        roots: 按写入顺序排列的原始数据集。
        destination: 新建或已有的 LeRobot 目标。
        repo_id: 目标数据集仓库标识。
        options: 选择、增量和编码配置。
        action_horizon: 训练动作块长度。
        action_stride: 动作块相邻目标的帧间隔。

    Returns:
        所有源的汇总转换统计。
    """
    reports = []
    try:
        for index, root in enumerate(roots):
            step_options = replace(
                options,
                incremental=options.incremental or index > 0,
            )
            reports.append(
                export_lerobot(
                    root,
                    destination,
                    repo_id,
                    step_options,
                    action_horizon,
                    action_stride,
                    recompute_stats=False,
                )
            )
    finally:
        if (destination / "meta/stats.json").exists():
            recompute_relative_action_stats(destination, action_horizon, action_stride)
    return BatchExportReport(
        str(destination),
        [str(root) for root in roots],
        sum(report.selected_episodes for report in reports),
        sum(report.exported_episodes for report in reports),
        sum(report.skipped_episodes for report in reports),
    )


def export_lerobot_many(
    dataset_roots: Sequence[str | Path],
    output: str | Path,
    repo_id: str,
    options: LeRobotExportConfig | None = None,
    action_horizon: int = 30,
    action_stride: int = 1,
) -> BatchExportReport:
    """用单 writer 转换一个或多个原始数据集。

    episode 按顺序写入，避免多个数据集 writer 和视频编码器同时占用内存；
    双相机视频仍由 LeRobot 在每个 episode 内并行编码。

    Args:
        dataset_roots: 一个或多个原始数据集根目录。
        output: 目标 LeRobot 数据集路径。
        repo_id: 目标数据集仓库标识。
        options: 选择、增量和编码配置。
        action_horizon: 训练动作块长度。
        action_stride: 动作块相邻目标的帧间隔。

    Returns:
        多个原始数据源的汇总转换统计。
    """
    options = options or LeRobotExportConfig()
    roots = list(dict.fromkeys(Path(root) for root in dataset_roots))
    if not roots:
        raise ValueError("at least one raw dataset is required")
    destination = Path(output)
    report = export_sequentially(
        roots,
        destination,
        repo_id,
        options,
        action_horizon,
        action_stride,
    )
    return push_export_to_hub(report, destination, repo_id, options)


def push_export_to_hub(
    report: BatchExportReport,
    destination: Path,
    repo_id: str,
    options: LeRobotExportConfig,
) -> BatchExportReport:
    """将已 finalize 的 LeRobot 数据集上传到 Dataset Hub。

    Args:
        report: 本次转换统计。
        destination: 完整的本地 LeRobot 数据集。
        repo_id: Hugging Face Dataset 仓库标识。
        options: Hub 开关和可见性配置。

    Returns:
        未启用上传时返回原报告，否则附加 Dataset Hub 地址。
    """
    if not options.push_to_hub:
        return report
    hub_url = upload_lerobot_dataset(
        destination,
        repo_id,
        private=options.hub_private,
        attempts=options.hub_upload_attempts,
        retry_wait_s=options.hub_retry_wait_s,
    )
    return replace(report, hub_url=hub_url)


def upload_lerobot_dataset(
    root: str | Path,
    repo_id: str,
    *,
    private: bool = True,
    attempts: int = 5,
    retry_wait_s: float = 30.0,
) -> str:
    """上传已经完成的本地 LeRobot 数据集，并重试临时网络错误。

    Hugging Face 的文件上传会复用本地缓存；命令中断后可再次调用本函数，
    不会重新转换原始 episode。

    Args:
        root: 已完成 `finalize()` 的本地 LeRobot 数据集目录。
        repo_id: Hugging Face Dataset 仓库标识。
        private: 新建仓库时是否设为私有。
        attempts: 包含首次请求在内的总尝试次数。
        retry_wait_s: 两次尝试之间的等待秒数。

    Returns:
        上传目标的 Dataset Hub 地址。
    """
    if attempts < 1:
        raise ValueError("upload attempts must be positive")
    dataset = LeRobotDataset(repo_id=repo_id, root=Path(root))
    for attempt in range(1, attempts + 1):
        try:
            dataset.push_to_hub(
                tags=["lerobot", "robotics", "welding"],
                private=private,
            )
            break
        except httpx.TransportError:
            if attempt == attempts:
                raise
            logger.warning(
                "Hub connection failed (%d/%d); retrying in %.0f seconds",
                attempt,
                attempts,
                retry_wait_s,
            )
            sleep(retry_wait_s)
    return f"https://huggingface.co/datasets/{repo_id}"


__all__ = [
    "OBSERVATION_STATE_NAMES",
    "BatchExportReport",
    "ExportReport",
    "export_lerobot",
    "export_lerobot_many",
    "push_export_to_hub",
    "upload_lerobot_dataset",
    "valid_episode_paths",
]
