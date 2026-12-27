#!/usr/bin/env python3
"""将仿真专家的有向进度和阶段对齐到 LeRobot 观测，保留原有三阶段索引。"""

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

from welding_path_vla.core.config import LeRobotExportConfig
from welding_path_vla.dataset.export_lerobot import MANIFEST_PATH, episode_export_data
from welding_path_vla.dataset.phase_index import load_phase_index, phase_index_path, phase_values
from welding_path_vla.dataset.raw_schema import EpisodeReader


def trim_options(manifest: dict) -> LeRobotExportConfig | None:
    """从导出清单还原静止判定和视频裁剪参数，旧清单沿用完整轨迹。"""
    trim = manifest.get("idle_trim")
    if not trim:
        return None
    return LeRobotExportConfig(
        trim_leading_idle_frames=trim["leading_frames"],
        trim_trailing_idle_frames=trim["trailing_frames"],
        idle_translation_threshold_m=trim["translation_threshold_m"],
        idle_rotation_threshold_deg=trim["rotation_threshold_deg"],
        video_passthrough=manifest.get("video_storage", {}).get("mode") == "h264_passthrough",
    )


def build_targets(root: Path, raw_root: Path, output: Path) -> None:
    """按指令和导出顺序查找原轨迹，用实测 TCP 逐帧验证全局索引。

    原始第 i 条命令指向下一观测，故当前进度取上一条命令的参考进度。
    阶段表示当前待执行动作，完成表示跟踪结束，不能用作真机停止信号。
    """
    meta = LeRobotDatasetMetadata("local/memory", root=root)
    manifest = json.loads((root / MANIFEST_PATH).read_text())
    options = trim_options(manifest)
    rows = defaultdict(deque)
    for episode in meta.episodes:
        rows[episode["tasks"][0]].append(episode)
    table = pq.read_table(root / "data", columns=["index", "observation.state"]).sort_by("index")
    positions = np.asarray(table["observation.state"].to_pylist())[:, 6:9]
    phases = load_phase_index(phase_index_path(root))
    progress = np.full(meta.total_frames, np.nan, np.float32)
    for source, names in manifest["sources"].items():
        for name in names:
            folder = raw_root / source.split("|")[0] / "episodes" / name
            raw = EpisodeReader(folder)
            with raw.trajectory as trajectory:
                episode = rows[raw.metadata["instruction"]].popleft()
                start, end = int(episode["dataset_from_index"]), int(episode["dataset_to_index"])
                raw_phase = phase_values(trajectory)
                frames = slice(0, len(raw_phase))
                if options is not None:
                    _, _, frames = episode_export_data(raw, options)
                if not np.array_equal(phases[start:end], raw_phase[frames]) or not np.allclose(
                    positions[start:end], trajectory["tcp_position"][frames], atol=1e-6, rtol=0
                ):
                    raise ValueError(f"Episode alignment mismatch: {folder}")
                # 先对齐原始命令与观测，再裁剪，保留导出首帧对应的上一条命令。
                progress[start:end] = np.r_[0, trajectory["seam_progress"][:-1]][frames]
    if len(phases) != meta.total_frames or not np.all((progress >= 0) & (progress <= 1)):
        raise ValueError("Invalid or incomplete memory targets")
    # 0 接近、1 对准、2 跟踪、3 退出。仿真未显式标注对准，保留该类别供人工标注。
    phase = np.array([0, 2, 3], np.int64)[phases]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, phase=phase, progress=progress, completion=phase == 3)
    print(f"Wrote {output} ({meta.total_episodes} episodes, {len(phase)} frames)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, default=Path("datasets"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    destination = args.output or args.dataset_root / "meta/memory_targets.npz"
    if destination.exists():
        parser.error(f"File already exists: {destination}")
    build_targets(args.dataset_root, args.raw_root, destination)
