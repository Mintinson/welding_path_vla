"""闭环 rollout 精简汇总统计、失败归因与分层摘要。

将多回合汇总从 ``simulation_rollout.py`` 独立出来，顶层保留核心 6 项主指标与
``test_deployment`` 兼容字段，子分组（``per_task`` / ``by_tier`` / ``by_wrist_visibility``）
仅输出紧凑的 8 项核心摘要，避免汇总 JSON 过度膨胀。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from welding_path_vla.core.config import AppConfig


def bootstrap_mean_ci95(values: list[float], n_resamples: int = 1000) -> list[float] | None:
    """用确定性自助法计算均值的 95% 置信区间，样本少于 2 条时返回 ``None``。"""
    if len(values) < 2:
        return None
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(20261227)
    samples = rng.choice(arr, size=(n_resamples, len(arr)), replace=True).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return [round(float(low), 6), round(float(high), 6)]


def classify_failure_reason(report: Any) -> str | None:
    """按优先级为未通过主成功率（``success``）的回合归类唯一主因。"""
    ev = report.evaluation or {}
    if ev and bool(ev.get("success", False)):
        return None
    if report.termination_reason == "setup_failure":
        return "setup_failure"
    if report.collision:
        return "collision"
    if report.termination_reason == "action_violation" or report.termination_reason.startswith(
        "safety_violation"
    ):
        return "safety_or_action_violation"
    if not bool(ev.get("reached_start", False)):
        return "approach_missed_or_stalled"
    if bool(ev.get("premature_retreat", False)):
        return "premature_retreat"
    if bool(ev.get("overrun_loop", False)):
        return "overrun_or_no_stop"
    if report.termination_reason == "timeout":
        return "timeout_incomplete"
    return "incomplete_coverage_or_direction"


def collect_numeric(metrics: list[dict[str, Any]], key: str) -> list[float]:
    """提取一组评估字典中指定键的非空浮点数。"""
    return [float(item[key]) for item in metrics if item.get(key) is not None]


def mean_or_none(values: list[float]) -> float | None:
    """非空时返回算术均值，否则返回 ``None``。"""
    return float(np.mean(values)) if values else None


def failure_counts(reports: list[Any]) -> dict[str, int]:
    """统计一组回合中各类主失败原因的出现次数。"""
    counts: dict[str, int] = {}
    for report in reports:
        reason = classify_failure_reason(report)
        if reason is not None:
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def compact_group_metrics(reports: list[Any]) -> dict[str, Any]:
    """为子分组（单任务、分层、腕部可见性）输出紧凑的 8 项核心摘要。"""
    count = len(reports)
    metrics = [report.evaluation or {} for report in reports]
    succ = sum(bool(item.get("success", False)) for item in metrics)
    prec = sum(bool(item.get("precision_success", False)) for item in metrics)
    coll = sum(bool(report.collision) for report in reports)
    cte_p95 = collect_numeric(metrics, "cte_p95_m")
    ori_p95 = collect_numeric(metrics, "orientation_p95_deg")
    return {
        "episodes": count,
        "success_rate": succ / count if count else 0.0,
        "precision_success_rate": prec / count if count else 0.0,
        "collision_rate": coll / count if count else 0.0,
        "coverage_ratio_mean": (
            sum(float(item.get("coverage_ratio", 0.0)) for item in metrics) / count
            if count
            else 0.0
        ),
        "cte_p95_mean_m": mean_or_none(cte_p95),
        "orientation_p95_mean_deg": mean_or_none(ori_p95),
        "failure_breakdown": failure_counts(reports),
    }


def aggregate_report_group(reports: list[Any]) -> dict[str, Any]:
    """聚合整批 rollout 的核心主指标、到达/超时/碰撞计数与置信区间。"""
    count = len(reports)
    metrics = [report.evaluation or {} for report in reports]
    success_flags = [1.0 if bool(item.get("success", False)) else 0.0 for item in metrics]
    precision_flags = [
        1.0 if bool(item.get("precision_success", False)) else 0.0 for item in metrics
    ]
    cte_p95 = collect_numeric(metrics, "cte_p95_m")
    ori_p95 = collect_numeric(metrics, "orientation_p95_deg")
    complete_cnt = sum(bool(report.completed) for report in reports)
    timeout_cnt = sum(report.termination_reason == "timeout" for report in reports)
    collision_cnt = sum(bool(report.collision) for report in reports)
    arrival_cnt = sum(bool(item.get("reached_start", False)) for item in metrics)
    return {
        "episodes": count,
        "complete_rate": complete_cnt / count if count else 0.0,
        "complete_episodes": complete_cnt,
        "success_rate": float(np.mean(success_flags)) if count else 0.0,
        "success_episodes": int(sum(success_flags)),
        "success_ci95": bootstrap_mean_ci95(success_flags),
        "precision_success_rate": float(np.mean(precision_flags)) if count else 0.0,
        "precision_success_episodes": int(sum(precision_flags)),
        "arrival_rate": arrival_cnt / count if count else 0.0,
        "arrival_episodes": arrival_cnt,
        "timeout_rate": timeout_cnt / count if count else 0.0,
        "timeout_episodes": timeout_cnt,
        "collision_rate": collision_cnt / count if count else 0.0,
        "collision_episodes": collision_cnt,
        "coverage_ratio_mean": (
            sum(float(item.get("coverage_ratio", 0.0)) for item in metrics) / count
            if count
            else 0.0
        ),
        "coverage_precision_mean": (
            sum(float(item.get("coverage_precision", 0.0)) for item in metrics) / count
            if count
            else 0.0
        ),
        "direction_ratio_mean": (
            sum(float(item.get("direction_ratio", 0.0)) for item in metrics) / count
            if count
            else 0.0
        ),
        "cte_p95_mean_m": mean_or_none(cte_p95),
        "cte_p95_ci95_m": bootstrap_mean_ci95(cte_p95),
        "orientation_p95_mean_deg": mean_or_none(ori_p95),
        "cte_observed_episodes": len(cte_p95),
        "failure_breakdown": failure_counts(reports),
    }


def rollout_metric_summary(config: AppConfig, reports: list[Any]) -> dict[str, Any]:
    """汇总部署来源、精简主指标、紧凑分组摘要与 episode 分类索引。"""

    def episode_refs(items: list[Any]) -> list[dict[str, str | int]]:
        return [{"task": report.task, "episode": report.episode} for report in items]

    summary_metrics = aggregate_report_group(reports)
    task_ids = sorted({report.task for report in reports})
    if task_ids:
        summary_metrics["per_task"] = {
            task_id: compact_group_metrics([r for r in reports if r.task == task_id])
            for task_id in task_ids
        }
    tiers = sorted(
        {
            str(report.diagnostics["scene_metadata"]["tier"])
            for report in reports
            if isinstance(report.diagnostics.get("scene_metadata"), dict)
            and "tier" in report.diagnostics["scene_metadata"]
        }
    )
    if tiers:
        summary_metrics["by_tier"] = {
            tier: compact_group_metrics(
                [
                    r
                    for r in reports
                    if isinstance(r.diagnostics.get("scene_metadata"), dict)
                    and r.diagnostics["scene_metadata"].get("tier") == tier
                ]
            )
            for tier in tiers
        }
    vis_flags = {
        bool(report.diagnostics["scene_metadata"]["wrist_visible_at_start"])
        for report in reports
        if isinstance(report.diagnostics.get("scene_metadata"), dict)
        and "wrist_visible_at_start" in report.diagnostics["scene_metadata"]
    }
    if vis_flags:
        summary_metrics["by_wrist_visibility"] = {
            ("visible" if flag else "blind"): compact_group_metrics(
                [
                    r
                    for r in reports
                    if isinstance(r.diagnostics.get("scene_metadata"), dict)
                    and r.diagnostics["scene_metadata"].get("wrist_visible_at_start") is flag
                ]
            )
            for flag in sorted(vis_flags, reverse=True)
        }

    complete = [report for report in reports if report.completed]
    success = [
        report
        for report in reports
        if report.evaluation and bool(report.evaluation.get("success", False))
    ]
    timeout = [report for report in reports if report.termination_reason == "timeout"]
    collision = [report for report in reports if report.collision]

    return {
        "checkpoint": config.policy.checkpoint,
        "config_path": config.source_config_path,
        **({"scene_limit": config.deployment.scene_limit} if config.deployment.scene_limit else {}),
        "metrics": summary_metrics,
        "episode_groups": {
            "complete": episode_refs(complete),
            "success": episode_refs(success),
            "timeout": episode_refs(timeout),
            "collision": episode_refs(collision),
        },
    }


__all__ = [
    "aggregate_report_group",
    "bootstrap_mean_ci95",
    "classify_failure_reason",
    "compact_group_metrics",
    "rollout_metric_summary",
]
