"""闭环 rollout 实时拼屏绘制、离线视频还原与多回合轨迹诊断图生成。

本模块为在线高效录制（``simulation_rollout.py`` / ``evaluate_sim2real_suite.py``）与离线
可视化还原（``scripts/visualize_rollouts.py``）提供同一套画面合成与渲染逻辑：
  1. ``compose_preview_frame``：将全局与腕部 RGB 横向拼接并叠加 48 px 深色状态栏 HUD，
     单路 H.264 编码更快、文件更小且无需手工双窗口对齐；
  2. ``render_trajectory_overviews``：仅依赖 ``rollout.npz`` 与场景库焊缝，秒级输出每个任务
     的参考/实测轨迹对比图与焊缝距离曲线（零 GPU 占用）；
  3. ``reconstruct_rollout_visualizations``：按任务复用单个 ``WeldingEnv``，无需加载 VLA、
     无需物理步进或 IK，从已保存的 ``rollout.npz`` 高保真还原双相机视频。
"""

from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import mujoco
import numpy as np
from tqdm import tqdm

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.deployment_rules import COLLISION_FRAME_HOLD_S
from welding_path_vla.dataset.video import VideoRecorder
from welding_path_vla.simulation.evaluation_scenes import config_for_scene, load_scene_bank

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HUD_HEIGHT_PX = 48


@dataclass(frozen=True, slots=True)
class RolloutEpisodeRecord:
    """磁盘上已保存的单条 rollout 目录索引。"""

    episode_dir: Path
    task_id: str
    episode: int
    tier: str
    direction: str
    termination_reason: str
    success: bool
    precision_success: bool
    steps: int
    scene_bank_path: str | None


@dataclass(frozen=True, slots=True)
class VisualizationReport:
    """一次离线可视化还原的汇总报告。"""

    root: str
    output_dir: str | None
    episodes_discovered: int
    episodes_selected: int
    videos_rendered: int
    videos_skipped: int
    total_frames_rendered: int
    overview_plots: list[str]
    video_paths: list[str]

    def as_dict(self) -> dict[str, Any]:
        """转为可序列化 JSON 字典。"""
        return asdict(self)


def compose_preview_frame(
    global_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    *,
    title: str,
    status: str,
    seam_distance_mm: float | None = None,
    seam_progress: float | None = None,
    collision_text: str = "",
    is_tracking: bool = False,
    is_collision: bool = False,
) -> np.ndarray:
    """将双相机画面横向拼接并叠加简洁 HUD 状态栏，输出 ``(H+48, 2W, 3)`` RGB 帧。

    Args:
        global_rgb: 全局相机 ``(H, W, 3)`` uint8 RGB 图像。
        wrist_rgb: 腕部相机 ``(H, W, 3)`` uint8 RGB 图像。
        title: 顶部左侧标题（任务、回合、方向与步数）。
        status: 当前阶段或终态标签（如 ``APPROACH``、``TRACK``、``COLLISION``）。
        seam_distance_mm: 当前 TCP 到参考焊缝的实时距离（毫米）。
        seam_progress: 当前沿焊缝进度 ``[0, 1]``。
        collision_text: 碰撞发生时的接触几何体对文本。
        is_tracking: 当前帧是否处于有效跟踪带内。
        is_collision: 当前帧是否发生碰撞（开启红色高亮边框）。

    Returns:
        尺寸满足 H.264 宏块对齐的拼接预览 RGB 帧。
    """
    h, w = global_rgb.shape[:2]
    if wrist_rgb.shape[:2] != (h, w):
        wrist_rgb = cv2.resize(wrist_rgb, (w, h), interpolation=cv2.INTER_AREA)

    canvas = np.full((h + HUD_HEIGHT_PX, w * 2, 3), 24, dtype=np.uint8)
    canvas[HUD_HEIGHT_PX:, :w] = global_rgb
    canvas[HUD_HEIGHT_PX:, w:] = wrist_rgb
    # 中缝分割线与视角标签。
    canvas[HUD_HEIGHT_PX:, w - 1 : w + 1] = 48

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, title, (14, 31), font, 0.62, (235, 240, 245), 1, cv2.LINE_AA)

    dist_part = "--" if seam_distance_mm is None else f"{seam_distance_mm:5.1f}mm"
    prog_part = "--" if seam_progress is None else f"{seam_progress * 100:5.1f}%"
    right_text = f"dist={dist_part}  prog={prog_part}  [{status}]"
    if is_collision:
        status_color = (245, 85, 85)
    elif status == "COMPLETED" or is_tracking:
        status_color = (95, 225, 130)
    elif status == "TIMEOUT":
        status_color = (245, 185, 75)
    else:
        status_color = (160, 205, 245)

    (tw, _), _ = cv2.getTextSize(right_text, font, 0.60, 1)
    cv2.putText(
        canvas,
        right_text,
        (max(w, w * 2 - tw - 16), 31),
        font,
        0.60,
        status_color,
        1,
        cv2.LINE_AA,
    )

    # 双视角角标。
    for tag, x0 in (("GLOBAL", 10), ("WRIST", w + 10)):
        cv2.rectangle(
            canvas, (x0, HUD_HEIGHT_PX + 8), (x0 + 78, HUD_HEIGHT_PX + 30), (20, 20, 20), -1
        )
        cv2.putText(
            canvas, tag, (x0 + 6, HUD_HEIGHT_PX + 24), font, 0.50, (230, 230, 230), 1, cv2.LINE_AA
        )

    if is_collision:
        cv2.rectangle(
            canvas, (0, HUD_HEIGHT_PX), (w * 2 - 1, h + HUD_HEIGHT_PX - 1), (235, 55, 55), 4
        )
        if collision_text:
            label = f"COLLISION: {collision_text[:96]}"
            cv2.rectangle(
                canvas,
                (0, h + HUD_HEIGHT_PX - 32),
                (w * 2, h + HUD_HEIGHT_PX),
                (145, 28, 28),
                -1,
            )
            cv2.putText(
                canvas,
                label,
                (14, h + HUD_HEIGHT_PX - 10),
                font,
                0.55,
                (255, 245, 245),
                1,
                cv2.LINE_AA,
            )
    return canvas


def discover_rollout_episodes(root: Path) -> list[RolloutEpisodeRecord]:
    """递归扫描目录下全部含 ``rollout.npz + summary.json + config.json`` 的回合。"""
    candidates: list[Path] = []
    if (root / "rollout.npz").is_file():
        candidates = [root]
    else:
        candidates = sorted(p.parent for p in root.rglob("rollout.npz"))

    records: list[RolloutEpisodeRecord] = []
    for ep_dir in candidates:
        summary_path = ep_dir / "summary.json"
        config_path = ep_dir / "config.json"
        if not summary_path.is_file() or not config_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        meta = summary.get("diagnostics", {}).get("scene_metadata", {})
        ev = summary.get("evaluation") or {}
        records.append(
            RolloutEpisodeRecord(
                episode_dir=ep_dir,
                task_id=str(summary.get("task", cfg.get("task", {}).get("task_id", "unknown"))),
                episode=int(summary.get("episode", 0)),
                tier=str(meta.get("tier", "sim")),
                direction=str(cfg.get("task", {}).get("direction", "forward")),
                termination_reason=str(summary.get("termination_reason", "unknown")),
                success=bool(ev.get("success", False)),
                precision_success=bool(ev.get("precision_success", False)),
                steps=int(summary.get("steps", 0)),
                scene_bank_path=cfg.get("deployment", {}).get("scene_bank_path"),
            )
        )
    records.sort(key=lambda item: (item.task_id, item.episode, str(item.episode_dir)))
    return records


def load_scene_lookup(bank_path: str | Path) -> dict[tuple[str, int], dict[str, Any]]:
    """按 ``(task_id, episode)`` 索引固定场景库，供多回合快速检索。"""
    bank = load_scene_bank(bank_path)
    return {
        (str(scene["task"]["task_id"]), int(scene["episode"])): scene
        for scene in bank["scenes"]
    }


def sample_reference_seam_points(
    config: AppConfig,
    scene: dict[str, Any] | None,
) -> np.ndarray | None:
    """在不创建渲染上下文的前提下，从场景工件位姿快速计算参考焊缝折线（世界系米）。"""
    if scene is None:
        return None
    from scipy.spatial.transform import Rotation

    from welding_path_vla.simulation.models import WorkpieceObject

    workpiece = WorkpieceObject(config)
    pose = scene["workpiece"]["pose"]
    position = np.asarray(pose["position_m"], dtype=np.float64)
    quat_wxyz = np.asarray(pose["quaternion_wxyz"], dtype=np.float64)
    rotation = Rotation.from_quat(
        [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]
    ).as_matrix()
    seam = workpiece.seam(position, rotation)
    return np.stack([seam.sample(alpha).position for alpha in np.linspace(0.0, 1.0, 81)])


def render_trajectory_overviews(
    records: list[RolloutEpisodeRecord],
    plot_root: Path,
    scene_lookups: dict[str, dict[tuple[str, int], dict[str, Any]]],
) -> list[str]:
    """按任务生成二维投影轨迹与焊缝距离曲线诊断总览图（零 GPU、秒级完成）。"""
    plot_root.mkdir(parents=True, exist_ok=True)
    by_task: dict[str, list[RolloutEpisodeRecord]] = {}
    for rec in records:
        by_task.setdefault(rec.task_id, []).append(rec)

    saved_paths: list[str] = []
    for task_id, items in sorted(by_task.items()):
        # 竖焊以 XZ 为主投影面，其余三类平面/圆管/方管以 XY 为俯视主投影面。
        if task_id == "trihedral_vertical":
            ax_i, ax_j, lbl_i, lbl_j = 1, 2, "Y (mm)", "Z (mm)"
        else:
            ax_i, ax_j, lbl_i, lbl_j = 0, 1, "X (mm)", "Y (mm)"

        cols = min(4, max(1, len(items)))
        traj_rows = (len(items) + cols - 1) // cols
        fig = plt.figure(figsize=(4.4 * cols, 3.6 * traj_rows + 3.2), dpi=130)
        gs = fig.add_gridspec(traj_rows + 1, cols, height_ratios=[1.0] * traj_rows + [0.85])
        dist_ax = fig.add_subplot(gs[-1, :])

        for idx, rec in enumerate(items):
            r, c = divmod(idx, cols)
            ax = fig.add_subplot(gs[r, c])
            data = np.load(rec.episode_dir / "rollout.npz")
            summary = json.loads((rec.episode_dir / "summary.json").read_text(encoding="utf-8"))
            cfg = AppConfig.from_dict(
                json.loads((rec.episode_dir / "config.json").read_text(encoding="utf-8"))
            )
            scene = None
            if rec.scene_bank_path and rec.scene_bank_path in scene_lookups:
                scene = scene_lookups[rec.scene_bank_path].get((rec.task_id, rec.episode))

            seam_pts = sample_reference_seam_points(cfg, scene)
            if seam_pts is not None:
                ax.plot(
                    seam_pts[:, ax_i] * 1000.0,
                    seam_pts[:, ax_j] * 1000.0,
                    "k--",
                    lw=1.6,
                    label="ref seam",
                )
                ax.scatter(
                    [seam_pts[0, ax_i] * 1000.0],
                    [seam_pts[0, ax_j] * 1000.0],
                    c="black",
                    s=28,
                    zorder=5,
                )

            pos = np.concatenate(
                (data["observation_tcp_position"][:1], data["tcp_position"]), axis=0
            )
            track = np.concatenate((np.array([False]), data["track_mask"].astype(bool)))
            ax.plot(
                pos[:, ax_i] * 1000.0,
                pos[:, ax_j] * 1000.0,
                color="#4e79a7",
                lw=1.2,
                alpha=0.7,
            )
            if np.any(track):
                ax.scatter(
                    pos[track, ax_i] * 1000.0,
                    pos[track, ax_j] * 1000.0,
                    c="#2ca02c",
                    s=5,
                    zorder=4,
                    label="track",
                )
            if rec.termination_reason == "collision":
                ax.scatter(
                    [pos[-1, ax_i] * 1000.0],
                    [pos[-1, ax_j] * 1000.0],
                    c="#d62728",
                    marker="x",
                    s=55,
                    lw=2.0,
                    zorder=6,
                )

            ev = summary.get("evaluation") or {}
            cte95 = ev.get("cte_p95_m")
            cte_str = "-" if cte95 is None else f"{cte95 * 1000.0:.1f}mm"
            dir_tag = "fwd" if rec.direction == "forward" else "rev"
            cov5 = ev.get("coverage_ratio", 0.0) * 100.0
            ax.set_title(
                f"ep{rec.episode:02d} [{dir_tag}] {rec.termination_reason}\n"
                f"steps={rec.steps} cov5={cov5:.0f}% cte95={cte_str}",
                fontsize=8.5,
            )
            ax.set_xlabel(lbl_i, fontsize=7.5)
            ax.set_ylabel(lbl_j, fontsize=7.5)
            ax.tick_params(labelsize=7)
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(True, alpha=0.25)

            ts = data["timestamp"]
            dist_mm = data["seam_distance_m"] * 1000.0
            ep_label = f"ep{rec.episode:02d} ({rec.termination_reason})"
            dist_ax.plot(ts, dist_mm, lw=1.1, label=ep_label)

        dist_ax.axhline(1.5, color="#2ca02c", ls="--", lw=1.0, label="1.5mm precision")
        dist_ax.axhline(5.0, color="#ff7f0e", ls=":", lw=1.0, label="5.0mm relaxed")
        dist_ax.set_ylim(0.0, 55.0)
        dist_ax.set_xlabel("Time (s)", fontsize=8.5)
        dist_ax.set_ylabel("Seam Distance (mm)", fontsize=8.5)
        dist_ax.set_title(f"{task_id} — Seam Distance vs Time", fontsize=9.5)
        dist_ax.grid(True, alpha=0.25)
        dist_ax.legend(ncol=min(6, len(items) + 2), fontsize=7.2, loc="upper right")

        fig.suptitle(
            f"Rollout Diagnostics Overview: {task_id} ({len(items)} episodes)",
            fontsize=12,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
        out_path = plot_root / f"trajectory_overview_{task_id}.png"
        fig.savefig(out_path)
        plt.close(fig)
        saved_paths.append(str(out_path))
    return saved_paths


def target_video_paths(ep_dir: Path, layout: str, camera_names: tuple[str, str]) -> list[Path]:
    """返回指定布局下该回合应生成的视频文件路径列表。"""
    if layout == "side_by_side":
        return [ep_dir / "preview.mp4"]
    return [ep_dir / f"{name}.mp4" for name in camera_names]


def render_task_group_videos(
    task_id: str,
    task_records: list[RolloutEpisodeRecord],
    root_path: Path,
    out_root: Path | None,
    layout: str,
    stride: int,
    skip_existing: bool,
    scene_lookups: dict[str, dict[tuple[str, int], dict[str, Any]]],
    show_progress: bool,
) -> tuple[int, int, int, list[str]]:
    """在单进程内复用一个 ``WeldingEnv`` 连续还原同一任务下的所有回合视频。

    使用纯正运动学更新（跳过完整动力学与接触求解）并缓存静止帧 RGB，大幅加快超时停滞回合的渲染。
    """
    from welding_path_vla.simulation import WeldingEnv

    first_cfg_path = task_records[0].episode_dir / "config.json"
    first_cfg = AppConfig.from_dict(json.loads(first_cfg_path.read_text(encoding="utf-8")))
    camera_names = (first_cfg.camera.global_name, first_cfg.camera.wrist_name)
    env = WeldingEnv(first_cfg, seed=0, camera_observations=True, ignore_done=True)

    videos_rendered = 0
    videos_skipped = 0
    total_frames = 0
    video_paths: list[str] = []
    try:
        iterator = tqdm(
            task_records,
            desc=f"Render {task_id}",
            unit="ep",
            disable=not show_progress,
        )
        for rec in iterator:
            if out_root is not None:
                rel = rec.episode_dir.relative_to(root_path)
                dest_dir = out_root / rel
                dest_dir.mkdir(parents=True, exist_ok=True)
            else:
                dest_dir = rec.episode_dir

            expected_files = target_video_paths(dest_dir, layout, camera_names)
            if skip_existing and all(path.is_file() for path in expected_files):
                videos_skipped += 1
                video_paths.extend(str(path) for path in expected_files)
                continue

            cfg = AppConfig.from_dict(
                json.loads((rec.episode_dir / "config.json").read_text(encoding="utf-8"))
            )
            scene = None
            if rec.scene_bank_path and rec.scene_bank_path in scene_lookups:
                scene = scene_lookups[rec.scene_bank_path].get((rec.task_id, rec.episode))
            if scene is not None:
                env.config = config_for_scene(cfg, scene)
                env.reset()
                env.apply_scene_state(scene)
            else:
                env.config = cfg
                env.reset()
            env.reset_qpos_history()

            data = np.load(rec.episode_dir / "rollout.npz")
            joints = np.concatenate(
                (data["observation_joint_position"][:1], data["joint_position"]), axis=0
            )
            dists = np.concatenate(([np.nan], data["seam_distance_m"]))
            progs = np.concatenate(([0.0], data["seam_progress"]))
            tracks = np.concatenate(([False], data["track_mask"].astype(bool)))
            colls = np.concatenate(([False], data["collision"].astype(bool)))
            pairs = np.concatenate(([""], data["collision_pairs"].astype(str)))

            # 抽帧索引始终保留末帧，确保碰撞或完成终态完整可见。
            indices = list(range(0, len(joints), stride))
            if indices[-1] != len(joints) - 1:
                indices.append(len(joints) - 1)
            out_fps = max(1, round(cfg.timing.policy_hz / stride))
            hold = (
                max(1, round(COLLISION_FRAME_HOLD_S * out_fps))
                if rec.termination_reason == "collision"
                else 1
            )
            if hold > 1:
                indices.extend([len(joints) - 1] * (hold - 1))

            channels = ("preview",) if layout == "side_by_side" else camera_names
            tmp_dir = Path(tempfile.mkdtemp(prefix=".vis-", dir=dest_dir))
            recorder = VideoRecorder.start(tmp_dir, channels, out_fps, profile="preview")
            last_frame_idx = -1
            last_rendered_q: np.ndarray | None = None
            cached_raw_pair: tuple[np.ndarray, np.ndarray] | None = None
            cached_payload: dict[str, np.ndarray] | None = None
            try:
                total_steps = max(1, len(joints) - 1)
                dir_short = "fwd" if rec.direction == "forward" else "rev"
                for frame_idx in indices:
                    if frame_idx == last_frame_idx and cached_payload is not None:
                        recorder.append(cached_payload)
                        continue
                    q = joints[frame_idx]
                    # 关节几乎未动（如停滞超时段）时复用上一渲染 RGB，仅刷新 HUD 跳过重复渲染。
                    if (
                        last_rendered_q is not None
                        and cached_raw_pair is not None
                        and float(np.max(np.abs(q - last_rendered_q))) < 1e-4
                    ):
                        g_img, w_img = cached_raw_pair
                    else:
                        env.mj_data.qpos[env.qpos_ids] = q
                        mujoco.mj_kinematics(env.mj_model, env.mj_data)
                        mujoco.mj_camlight(env.mj_model, env.mj_data)
                        g_img = env.render_camera_image(camera_names[0])
                        w_img = env.render_camera_image(camera_names[1])
                        last_rendered_q = q
                        cached_raw_pair = (g_img, w_img)

                    if layout == "side_by_side":
                        is_last = frame_idx == len(joints) - 1
                        is_coll = bool(colls[frame_idx])
                        is_trk = bool(tracks[frame_idx])
                        if is_coll:
                            status = "COLLISION"
                        elif is_last and rec.termination_reason == "completed":
                            status = "COMPLETED"
                        elif is_last and rec.termination_reason == "timeout":
                            status = "TIMEOUT"
                        elif is_trk:
                            status = "TRACK"
                        else:
                            status = "APPROACH"
                        raw_dist = dists[frame_idx]
                        dist_val = None if np.isnan(raw_dist) else float(raw_dist * 1000.0)
                        preview = compose_preview_frame(
                            g_img,
                            w_img,
                            title=(
                                f"{task_id} ep{rec.episode:02d} [{dir_short}/{rec.tier}] "
                                f"step {frame_idx}/{total_steps}"
                            ),
                            status=status,
                            seam_distance_mm=dist_val,
                            seam_progress=float(progs[frame_idx]),
                            collision_text=str(pairs[frame_idx]),
                            is_tracking=is_trk,
                            is_collision=is_coll,
                        )
                        cached_payload = {"preview": preview}
                    else:
                        cached_payload = {camera_names[0]: g_img, camera_names[1]: w_img}
                    last_frame_idx = frame_idx
                    recorder.append(cached_payload)
                rendered = recorder.finish()
                recorder = None
                moved: list[str] = []
                for src in map(Path, rendered):
                    dst = dest_dir / src.name
                    os.replace(src, dst)
                    moved.append(str(dst))
                video_paths.extend(moved)
                total_frames += len(indices)
                videos_rendered += 1
                # 原地写回时同步更新 summary.json 中的 videos 字段。
                if out_root is None:
                    summary_path = rec.episode_dir / "summary.json"
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    existing_vids = list(summary.get("videos") or [])
                    for path_str in moved:
                        if path_str not in existing_vids:
                            existing_vids.append(path_str)
                    summary["videos"] = existing_vids
                    summary_path.write_text(
                        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
            finally:
                if recorder is not None:
                    recorder.close()
                shutil.rmtree(tmp_dir, ignore_errors=True)
    finally:
        env.close()
    return videos_rendered, videos_skipped, total_frames, video_paths


def reconstruct_rollout_visualizations(
    root: str | Path,
    *,
    output_dir: str | Path | None = None,
    layout: str = "side_by_side",
    stride: int = 2,
    only_failed: bool = False,
    tasks: list[str] | None = None,
    episodes: list[int] | None = None,
    skip_existing: bool = True,
    render_videos: bool = True,
    render_plots: bool = True,
    workers: int = 1,
    show_progress: bool = True,
) -> VisualizationReport:
    """从已保存的 ``rollout.npz`` 与场景库高保真离线还原视频及轨迹诊断总览图。

    按任务分组并每任务仅构建一次 ``WeldingEnv``，使用纯正运动学更新与静止帧缓存，
    支持多进程按任务并行渲染（``workers > 1``），极大降低还原耗时与显存占用。
    """
    if layout not in {"side_by_side", "split"}:
        raise ValueError("layout must be side_by_side or split")
    if stride < 1 or workers < 1:
        raise ValueError("stride and workers must be at least 1")

    root_path = Path(root)
    out_root = Path(output_dir) if output_dir is not None else None
    all_records = discover_rollout_episodes(root_path)
    selected = [
        rec
        for rec in all_records
        if (not only_failed or not rec.success)
        and (not tasks or rec.task_id in tasks)
        and (not episodes or rec.episode in episodes)
    ]

    scene_lookups: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    for rec in selected:
        if (
            rec.scene_bank_path
            and rec.scene_bank_path not in scene_lookups
            and Path(rec.scene_bank_path).is_file()
        ):
            scene_lookups[rec.scene_bank_path] = load_scene_lookup(rec.scene_bank_path)

    overview_plots: list[str] = []
    if render_plots and selected:
        plot_dir = out_root if out_root is not None else (root_path / "visualizations")
        overview_plots = render_trajectory_overviews(selected, plot_dir, scene_lookups)

    videos_rendered = 0
    videos_skipped = 0
    total_frames = 0
    video_paths: list[str] = []

    if render_videos and selected:
        grouped: dict[str, list[RolloutEpisodeRecord]] = {}
        for rec in selected:
            grouped.setdefault(rec.task_id, []).append(rec)

        task_items = sorted(grouped.items())
        actual_workers = min(workers, len(task_items))
        if actual_workers <= 1:
            for task_id, task_records in task_items:
                r_cnt, s_cnt, f_cnt, paths = render_task_group_videos(
                    task_id,
                    task_records,
                    root_path,
                    out_root,
                    layout,
                    stride,
                    skip_existing,
                    scene_lookups,
                    show_progress,
                )
                videos_rendered += r_cnt
                videos_skipped += s_cnt
                total_frames += f_cnt
                video_paths.extend(paths)
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=actual_workers, mp_context=ctx) as pool:
                futures = [
                    pool.submit(
                        render_task_group_videos,
                        task_id,
                        task_records,
                        root_path,
                        out_root,
                        layout,
                        stride,
                        skip_existing,
                        scene_lookups,
                        False,
                    )
                    for task_id, task_records in task_items
                ]
                for future in futures:
                    r_cnt, s_cnt, f_cnt, paths = future.result()
                    videos_rendered += r_cnt
                    videos_skipped += s_cnt
                    total_frames += f_cnt
                    video_paths.extend(paths)

    return VisualizationReport(
        root=str(root_path),
        output_dir=str(out_root) if out_root is not None else None,
        episodes_discovered=len(all_records),
        episodes_selected=len(selected),
        videos_rendered=videos_rendered,
        videos_skipped=videos_skipped,
        total_frames_rendered=total_frames,
        overview_plots=overview_plots,
        video_paths=video_paths,
    )


__all__ = [
    "RolloutEpisodeRecord",
    "VisualizationReport",
    "compose_preview_frame",
    "discover_rollout_episodes",
    "reconstruct_rollout_visualizations",
    "render_trajectory_overviews",
]
