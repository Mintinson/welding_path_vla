"""分层 Sim2Real 闭环评测套件（T0/T1/T2/T3）与真机跟踪段开环锚点评测核心编排。"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from lerobot.datasets import LeRobotDataset

from welding_path_vla.core.config import AppConfig, RTCDeploymentConfig
from welding_path_vla.core.geometry import rotation_from_6d_rows
from welding_path_vla.evaluation.rollout_summary import rollout_metric_summary
from welding_path_vla.evaluation.rollout_visualizer import reconstruct_rollout_visualizations
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.factory import get_policy_pipeline
from welding_path_vla.policies.simulation_rollout import (
    checkpoint_experiment_name,
    deploy_episodes,
)

# 默认真机 v3 参考数据集，用于跟踪段开环锚点校准。
DEFAULT_REAL_ANCHOR_DATASETS: dict[str, str] = {
    "pipe_top": "datasets/real/elfin_welding_pipe_top_v3",
    "path_plate": "datasets/real/elfin_welding_path_plate_v3",
    "trihedral_vertical": "datasets/real/elfin_welding_vertical_v3",
    "square_tube_corner": "datasets/real/elfin_welding_square_v3",
}


@dataclass
class Sim2RealSuiteConfig:
    """分层仿真闭环与真机开环锚点评测配置。

    Attributes:
        app_config: 基础部署 YAML（默认 ``configs/deploy/smolvla_v3.yaml``）。
        checkpoint: 待评测模型目录；缺省沿用 ``app_config`` 中的 ``policy.checkpoint``。
        tiers: 要运行的层次列表，可选 ``T0,T1,T2,T3,real_anchor``。
        include_tasks: 可选任务过滤；空列表表示评估场景库内全部任务。
        scene_limit: 每个任务最多执行的场景条数，便于快速验证。
        output_root: 汇总报告与子集轨迹输出根目录。
        t2_delay_mode: T2 真机时序层延迟模式（``profile`` 或 ``fixed``）。
        t2_delay_steps: ``t2_delay_mode=fixed`` 时的固定延迟步数。
        t2_latency_profile: 可选 ``benchmark_inference.py`` 导出的延迟档案 JSON。
        t2_servo_lookahead_s: T2 模拟真机 ServoP 前瞻滞后（秒）。
        t2_simulate_remote_jpeg: T2 是否叠加远端 ``serve_policy`` JPEG 压缩伪影。
        t3_position_offset_m: T3 ``track_handoff`` 起焊入口位置偏置（米）。
        t3_rotation_offset_deg: T3 ``track_handoff`` 起焊入口姿态偏置（度）。
        t3_clear_state_history: T3 成功施加扰动后清空短时运动历史，保留任务记忆。
        real_max_episodes: 每个真机锚点数据集最多抽查的回合数。
        real_samples_per_episode: 每条真机回合在跟踪段内均匀采样的帧数。
        video_mode: 在线高效视频录制策略：``none``、``failed``（仅保留失败回合）或 ``all``。
        video_layout: 画面布局：``side_by_side``（双画面+HUD ``preview.mp4``）或 ``split``。
        video_stride: 录制抽帧步长（默认 ``2`` 即 10 Hz 流畅预览，设为 ``1`` 为全 20 Hz）。
        video_tiers: 仅对指定层次录视频；空列表表示全部所选仿真层。
        render_plots: 是否在每个仿真层结束后自动生成按任务汇总的轨迹与误差曲线诊断 PNG。
        seed: 真机开环采样随机种子。
    """

    app_config: Path = Path("configs/deploy/smolvla_v3.yaml")
    checkpoint: str | None = None
    tiers: list[str] = field(default_factory=lambda: ["T0", "T1", "T2", "T3", "real_anchor"])
    include_tasks: list[str] = field(default_factory=list)
    scene_limit: int | None = None
    output_root: Path = Path("outputs/evaluation/sim2real_suite")
    t2_delay_mode: str = "profile"
    t2_delay_steps: int = 2
    t2_latency_profile: str | None = None
    t2_servo_lookahead_s: float = 0.05
    t2_simulate_remote_jpeg: bool = False
    t3_position_offset_m: float = 0.005
    t3_rotation_offset_deg: float = 3.0
    t3_clear_state_history: bool = True
    real_max_episodes: int = 5
    real_samples_per_episode: int = 8
    video_mode: str = "none"
    video_layout: str = "side_by_side"
    video_stride: int = 2
    video_tiers: list[str] = field(default_factory=list)
    render_plots: bool = True
    seed: int = 42


def tensor_image_to_uint8_hwc(image: torch.Tensor) -> np.ndarray:
    """将 LeRobotDataset 返回的浮点 CHW 图像张量转换为 uint8 HWC 数组。"""
    return (
        image.detach()
        .permute(1, 2, 0)
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )


def evaluate_real_anchor_dataset(
    runtime: Any,
    dataset_root: Path,
    max_episodes: int,
    samples_per_episode: int,
    seed: int,
) -> dict[str, Any]:
    """在真机 v3 数据集上评估跟踪段零样本开环方向、速度、位姿误差与首帧卡死率。"""
    parquet_files = sorted((dataset_root / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(path) for path in parquet_files], ignore_index=True)

    episode_ids = sorted(int(eid) for eid in df["episode_index"].unique())[:max_episodes]
    policy_cfg = getattr(getattr(runtime, "policy", None), "config", None)
    horizon = max(1, int(getattr(policy_cfg, "n_action_steps", 8)))
    selected_rows: list[tuple[int, int, str]] = []
    for eid in episode_ids:
        edf = df[df["episode_index"] == eid].reset_index(drop=True)
        if len(edf) <= horizon + 2:
            continue
        selected_rows.append((eid, int(edf["index"].iloc[0]), "start"))
        states = np.stack(list(edf["observation.state"]))
        actions = np.stack(list(edf["action"]))
        step_mm = np.linalg.norm(actions[:, :3] - states[:, 6:9], axis=1) * 1000.0
        # 跟踪段近似筛选：稳定运动且剔除高速接近/退刀段（20 Hz 下 10~12 mm/s 对应 ~0.5 mm/step）。
        track_candidates = np.flatnonzero((step_mm >= 0.20) & (step_mm <= 0.95))
        track_candidates = track_candidates[track_candidates < len(edf) - horizon]
        if len(track_candidates) < 2:
            track_candidates = np.arange(len(edf) // 3, max(len(edf) // 3 + 1, 2 * len(edf) // 3))
            track_candidates = track_candidates[track_candidates < len(edf) - horizon]
        sample_count = min(samples_per_episode, len(track_candidates))
        pick = np.linspace(0, len(track_candidates) - 1, sample_count)
        for pos in np.unique(np.round(pick).astype(int)):
            rel = int(track_candidates[pos])
            selected_rows.append((eid, int(edf["index"].iloc[rel]), "track"))

    dataset = LeRobotDataset(
        repo_id=dataset_root.name,
        root=dataset_root,
        video_backend="torchcodec",
    )
    df_by_index = df.set_index("index")
    cosines: list[float] = []
    speed_ratios: list[float] = []
    pos_errors_mm: list[float] = []
    rot_errors_deg: list[float] = []
    start_stalls = 0
    start_total = 0

    for idx_i, (eid, global_idx, kind) in enumerate(selected_rows):
        del eid
        sample = dataset[global_idx]
        row = df_by_index.loc[global_idx]
        s = np.asarray(row["observation.state"], dtype=np.float32)
        direction = "forward" if int(row["task.direction"]) == 0 else "reverse"
        obs = Observation(
            timestamp=0.0,
            images={
                "global": tensor_image_to_uint8_hwc(sample["observation.images.global"]),
                "wrist": tensor_image_to_uint8_hwc(sample["observation.images.wrist"]),
            },
            state=s,
            instruction=str(sample["task"]),
            direction=direction,
        )
        torch.manual_seed(seed + idx_i)
        runtime.reset()
        chunk = runtime.predict_absolute_chunk(obs)
        steps = len(chunk)
        pr_disp = (chunk[-1, :3] - s[6:9]) * 1000.0
        pr_norm = float(np.linalg.norm(pr_disp))
        if kind == "start":
            start_total += 1
            if pr_norm < 1.5:
                start_stalls += 1
            continue
        gt_row = df_by_index.loc[global_idx + steps - 1]
        gt_action = np.asarray(gt_row["action"], dtype=np.float64)
        gt_disp = (gt_action[:3] - s[6:9]) * 1000.0
        gt_norm = float(np.linalg.norm(gt_disp))
        if gt_norm > 0.5:
            speed_ratios.append(pr_norm / gt_norm)
            if pr_norm > 0.2:
                cosines.append(float(np.dot(gt_disp, pr_disp) / (gt_norm * pr_norm)))
        pos_errors_mm.append(float(np.linalg.norm(chunk[-1, :3] - gt_action[:3]) * 1000.0))
        r_pred = rotation_from_6d_rows(chunk[-1, 3:9])
        r_gt = rotation_from_6d_rows(gt_action[3:9])
        rot_err = float(
            np.degrees(np.arccos(np.clip((np.trace(r_gt.T @ r_pred) - 1.0) * 0.5, -1.0, 1.0)))
        )
        rot_errors_deg.append(rot_err)

    return {
        "dataset_root": str(dataset_root),
        "episodes_checked": len(episode_ids),
        "track_samples": len(pos_errors_mm),
        "start_stall_rate": start_stalls / start_total if start_total else 0.0,
        "track_dir_cos_mean": round(float(np.mean(cosines)), 4) if cosines else None,
        "track_speed_ratio_mean": (
            round(float(np.mean(speed_ratios)), 4) if speed_ratios else None
        ),
        "track_pos_err_mean_mm": (
            round(float(np.mean(pos_errors_mm)), 3) if pos_errors_mm else None
        ),
        "track_rot_err_mean_deg": (
            round(float(np.mean(rot_errors_deg)), 3) if rot_errors_deg else None
        ),
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """将分层 Sim2Real 套件与真机开环锚点结果排版为精简清晰的 Markdown 表格。"""
    header_sim = (
        "| Tier | 协议 | 回合 | 主成功率 (5mm) | 精焊率 (3mm/2.5mm) "
        "| 碰撞率 | 5mm覆盖 | CTE P95 (mm) | 姿态 P95 (°) |"
    )
    lines = [
        "# Sim2Real 闭环与真机锚点评测报告",
        "",
        f"- **Checkpoint**: `{report['checkpoint']}`",
        f"- **Config**: `{report['config_path']}`",
        "",
        "## 1. 分层仿真闭环汇总 (核心 6 指标)",
        "",
        header_sim,
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def fmt(val: float | None, scale: float = 1.0, digits: int = 2) -> str:
        return "-" if val is None else f"{val * scale:.{digits}f}"

    for tier, item in report.get("sim_tiers", {}).items():
        m = item["metrics"]
        protocol = item["protocol"]
        if "clear_state_history" in item:
            protocol += " / " + ("clear" if item["clear_state_history"] else "keep")
        lines.append(
            f"| {tier} | `{protocol}` | {m['episodes']} "
            f"| {m['success_rate'] * 100:.1f}% | {m['precision_success_rate'] * 100:.1f}% "
            f"| {m['collision_rate'] * 100:.1f}% | {m['coverage_ratio_mean'] * 100:.1f}% "
            f"| {fmt(m['cte_p95_mean_m'], 1000.0)} | {fmt(m['orientation_p95_mean_deg'])} |"
        )

    if report.get("real_anchor"):
        header_real = (
            "| 任务 | 抽查回合 | 跟踪样本 | 首帧卡死率 | 方向余弦 "
            "| 速度比 | 块末位置误差 (mm) | 姿态误差 (°) |"
        )
        lines.extend(
            [
                "",
                "## 2. 真机 v3 跟踪段零样本开环锚点",
                "",
                header_real,
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for task_id, item in report["real_anchor"].items():
            cos_str = fmt(item["track_dir_cos_mean"], 1.0, 3)
            lines.append(
                f"| {task_id} | {item['episodes_checked']} | {item['track_samples']} "
                f"| {item['start_stall_rate'] * 100:.1f}% | {cos_str} "
                f"| {fmt(item['track_speed_ratio_mean'], 1.0, 3)} "
                f"| {fmt(item['track_pos_err_mean_mm'])} | {fmt(item['track_rot_err_mean_deg'])} |"
            )
    return "\n".join(lines) + "\n"


def load_suite_runtime(base: AppConfig, checkpoint: str | None) -> tuple[Any, bool]:
    """统一加载本地模型或远端代理运行时，并返回结束时是否需要 ``close()``。"""
    if base.deployment.remote_url:
        from welding_path_vla.policies.remote import RemoteLeRobotRuntime

        runtime = RemoteLeRobotRuntime(
            base_url=base.deployment.remote_url,
            timeout_s=base.deployment.remote_timeout_s,
            jpeg_quality=base.deployment.remote_jpeg_quality,
            image_size=base.deployment.remote_image_size,
            action_steps=base.deployment.action_steps or base.policy.action_steps,
        )
        return runtime, True
    if not checkpoint:
        raise ValueError("checkpoint or deployment.remote_url is required")
    return get_policy_pipeline(base.policy.family).load_runtime(base, checkpoint), False


def run_sim2real_suite(config: Sim2RealSuiteConfig) -> dict[str, Any]:
    """加载一次模型并顺序执行所选分层仿真与真机开环锚点评测。"""
    if config.video_mode not in {"none", "failed", "all"}:
        raise ValueError("video_mode must be none, failed, or all")
    if config.video_layout not in {"side_by_side", "split"}:
        raise ValueError("video_layout must be side_by_side or split")
    if config.video_stride < 1:
        raise ValueError("video_stride must be at least 1")

    base = AppConfig.load(config.app_config)
    checkpoint = config.checkpoint or base.policy.checkpoint
    base.policy.checkpoint = checkpoint
    if config.include_tasks:
        base.deployment.include_tasks = list(config.include_tasks)
    if config.scene_limit is not None:
        base.deployment.scene_limit = config.scene_limit

    exp_label = checkpoint_experiment_name(checkpoint or base.deployment.remote_url or "remote")
    run_dir = config.output_root / exp_label / datetime.now().strftime("%Y-%m-%d-%H-%M")
    run_dir.mkdir(parents=True, exist_ok=True)

    runtime, should_close = load_suite_runtime(base, checkpoint)
    results: dict[str, Any] = {
        "checkpoint": checkpoint or base.deployment.remote_url,
        "config_path": str(config.app_config),
        "sim_tiers": {},
        "real_anchor": {},
    }
    try:
        for tier in config.tiers:
            print(f"[Sim2RealSuite] Running tier={tier} ...", flush=True)
            if tier == "real_anchor":
                tasks = config.include_tasks or list(DEFAULT_REAL_ANCHOR_DATASETS)
                for task_id in tasks:
                    raw_path = DEFAULT_REAL_ANCHOR_DATASETS.get(task_id)
                    if raw_path and Path(raw_path).is_dir():
                        results["real_anchor"][task_id] = evaluate_real_anchor_dataset(
                            runtime,
                            Path(raw_path),
                            config.real_max_episodes,
                            config.real_samples_per_episode,
                            config.seed,
                        )
                continue

            tier_cfg = AppConfig.from_dict(base.as_dict())
            tier_cfg.source_config_path = str(config.app_config)
            tier_cfg.deployment.output_root = str(run_dir / tier)
            record_this_tier = config.video_mode != "none" and (
                not config.video_tiers or tier in config.video_tiers
            )
            tier_cfg.deployment.record_video = record_this_tier
            tier_cfg.deployment.video_layout = config.video_layout
            tier_cfg.deployment.video_stride = config.video_stride
            tier_cfg.deployment.video_keep_only_failed = config.video_mode == "failed"

            if tier == "T0":
                tier_cfg.deployment.protocol = "full_cycle"
                tier_cfg.deployment.include_tiers = ["T0"]
                tier_cfg.deployment.sim_delay_mode = "off"
            elif tier == "T1":
                tier_cfg.deployment.protocol = "full_cycle"
                tier_cfg.deployment.include_tiers = ["T1"]
                tier_cfg.deployment.sim_delay_mode = "off"
            elif tier == "T2":
                tier_cfg.deployment.protocol = "full_cycle"
                tier_cfg.deployment.include_tiers = ["T0"]
                tier_cfg.deployment.sim_delay_mode = config.t2_delay_mode
                tier_cfg.deployment.sim_delay_steps = config.t2_delay_steps
                tier_cfg.deployment.sim_latency_profile = config.t2_latency_profile
                tier_cfg.deployment.sim_servo_lookahead_s = config.t2_servo_lookahead_s
                tier_cfg.deployment.simulate_remote_jpeg = config.t2_simulate_remote_jpeg
                tier_cfg.deployment.check_real_base_fence = True
                if tier_cfg.deployment.rtc is None:
                    tier_cfg.deployment.rtc = RTCDeploymentConfig(
                        mode="guided",
                        execution_horizon=10,
                        queue_threshold=14,
                        max_guidance_weight=10.0,
                        prefix_attention_schedule="EXP",
                    )
            elif tier == "T3":
                tier_cfg.deployment.protocol = "track_handoff"
                tier_cfg.deployment.include_tiers = ["T0"]
                tier_cfg.deployment.sim_delay_mode = "off"
                tier_cfg.deployment.handoff_position_offset_m = config.t3_position_offset_m
                tier_cfg.deployment.handoff_rotation_offset_deg = config.t3_rotation_offset_deg
                tier_cfg.deployment.handoff_clear_state_history = config.t3_clear_state_history
            else:
                raise ValueError(f"unsupported tier: {tier}")

            reports = deploy_episodes(tier_cfg, runtime)
            summary = rollout_metric_summary(tier_cfg, reports)
            overview_plots: list[str] = []
            if config.render_plots and reports:
                vis_report = reconstruct_rollout_visualizations(
                    run_dir / tier,
                    render_videos=False,
                    render_plots=True,
                    show_progress=False,
                )
                overview_plots = vis_report.overview_plots
            results["sim_tiers"][tier] = {
                "protocol": tier_cfg.deployment.protocol,
                "metrics": summary["metrics"],
                "overview_plots": overview_plots,
            }
            if tier == "T3":
                results["sim_tiers"][tier].update(
                    clear_state_history=config.t3_clear_state_history,
                    position_offset_m=config.t3_position_offset_m,
                    rotation_offset_deg=config.t3_rotation_offset_deg,
                )
    finally:
        if should_close:
            runtime.close()

    (run_dir / "suite_report.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "suite_report.md").write_text(format_markdown_report(results), encoding="utf-8")
    return {"report_dir": str(run_dir), **results}


__all__ = [
    "DEFAULT_REAL_ANCHOR_DATASETS",
    "Sim2RealSuiteConfig",
    "evaluate_real_anchor_dataset",
    "format_markdown_report",
    "run_sim2real_suite",
]
