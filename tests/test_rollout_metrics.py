"""闭环主指标的覆盖、方向和失败口径回归测试。"""

import numpy as np
import pytest

from welding_path_vla.core.config import EvaluationConfig
from welding_path_vla.evaluation.rollout_metrics import evaluate_rollout


def straight_path() -> tuple[np.ndarray, np.ndarray]:
    """返回 1 m 焊缝与轻微偏移的完整正向执行轨迹。"""
    x = np.linspace(0, 1, 201)
    seam = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    execution = seam.copy()
    execution[:, 1] = 0.001
    return execution, seam


def test_complete_path_reports_tracking_metrics_and_arrival() -> None:
    execution, seam = straight_path()
    report = evaluate_rollout(execution, seam, "completed", EvaluationConfig())
    assert report.success
    assert report.precision_success
    assert report.coverage_ratio == pytest.approx(1)
    assert report.coverage_precision == pytest.approx(1)
    assert report.direction_ratio == pytest.approx(1)
    assert report.cte_p95_m == pytest.approx(0.001)
    assert report.cte_max_m == pytest.approx(0.001)
    assert report.reached_start
    assert report.clean_stop
    assert not report.premature_retreat
    assert not report.overrun_loop
    assert report.tracking_frames == len(execution)
    assert {
        "success",
        "precision_success",
        "coverage_ratio",
        "coverage_precision",
        "direction_ratio",
        "reached_start",
        "tracking_frames",
        "cte_p95_m",
        "cte_max_m",
        "normal_err_p95_m",
        "lateral_err_p95_m",
        "orientation_p95_deg",
        "tilt_p95_deg",
        "roll_p95_deg",
        "clean_stop",
        "premature_retreat",
        "overrun_loop",
    }.issubset(set(report.as_dict()))


def test_jump_to_endpoint_does_not_count_as_full_coverage() -> None:
    execution, seam = straight_path()
    report = evaluate_rollout(execution[[0, -1]], seam, "completed", EvaluationConfig())
    assert report.coverage_ratio < 0.1
    assert not report.success


def test_sparse_but_continuous_path_is_not_penalized_by_sampling() -> None:
    execution, seam = straight_path()
    sparse = execution[::3]
    report = evaluate_rollout(sparse, seam, "completed", EvaluationConfig())
    assert report.coverage_ratio > 0.95
    assert report.success


def test_reverse_and_no_entry_are_failures_with_complete_denominator() -> None:
    execution, seam = straight_path()
    reverse = evaluate_rollout(execution[::-1], seam, "timeout", EvaluationConfig())
    missed = evaluate_rollout(
        execution + np.array([0, 0.1, 0]), seam, "timeout", EvaluationConfig()
    )
    assert reverse.coverage_ratio == pytest.approx(1)
    assert reverse.direction_ratio == 0
    assert reverse.cte_p95_m == pytest.approx(0.001)
    assert reverse.reached_start
    assert not reverse.success
    assert missed.coverage_ratio == 0
    assert missed.cte_p95_m is None
    assert missed.tracking_frames == 0
    assert not missed.reached_start
    assert not missed.success


def test_partial_path_has_metrics_without_reaching_start() -> None:
    _, seam = straight_path()
    x = np.linspace(0.25, 0.75, 101)
    execution = np.column_stack((x, np.full_like(x, 0.002), np.zeros_like(x)))
    report = evaluate_rollout(execution, seam, "timeout", EvaluationConfig())
    assert 0.49 <= report.coverage_ratio <= 0.52
    assert report.direction_ratio == pytest.approx(1)
    assert report.cte_p95_m == pytest.approx(0.002)
    assert not report.success


def test_far_off_seam_frames_are_excluded_from_tracking_cte() -> None:
    execution, seam = straight_path()
    execution[50:150, 1] = 0.03
    report = evaluate_rollout(execution, seam, "completed", EvaluationConfig())
    assert report.cte_p95_m == pytest.approx(0.001)
    assert report.coverage_ratio < 0.9
    clean, _ = straight_path()
    collision = evaluate_rollout(clean, seam, "collision", EvaluationConfig())
    assert collision.coverage_ratio == pytest.approx(1)
    assert not collision.success


def test_relaxed_direction_threshold_allows_moderate_backtracking() -> None:
    _, seam = straight_path()
    x = np.concatenate((
        np.linspace(0, 0.5, 101),
        np.linspace(0.5, 0.3, 41)[1:],
        np.linspace(0.3, 1, 141)[1:],
    ))
    execution = np.column_stack((x, np.full_like(x, 0.001), np.zeros_like(x)))
    report = evaluate_rollout(execution, seam, "completed", EvaluationConfig())
    assert 0.85 <= report.direction_ratio < 0.90
    assert report.success


def circle_path(progress: np.ndarray) -> np.ndarray:
    """返回半径 50 mm 的圆形焊缝在指定进度处的点。"""
    angle = 2 * np.pi * progress
    return 0.05 * np.column_stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)))


@pytest.mark.parametrize("sign", [1, -1])
def test_closed_seam_direction_accepts_forward_seam_crossing(sign: int) -> None:
    """沿任务方向走过圆环接缝不能被当成倒退一圈。"""
    seam = circle_path(sign * np.linspace(0, 1, 201))
    execution = circle_path(sign * np.linspace(0.002, 1.008, 201))
    report = evaluate_rollout(execution, seam, "completed", EvaluationConfig())

    assert report.coverage_ratio == pytest.approx(1)
    assert report.direction_ratio == pytest.approx(1)
    assert report.success


def test_closed_seam_direction_rejects_reverse_seam_crossing() -> None:
    """反向跨过圆环接缝不能被当成大幅正向推进。"""
    seam = circle_path(np.linspace(0, 1, 201))
    execution = circle_path(np.linspace(0.005, -0.005, 11))
    report = evaluate_rollout(execution, seam, "timeout", EvaluationConfig())

    assert report.direction_ratio == pytest.approx(0)


def test_closed_seam_direction_closes_reference_without_changing_coverage() -> None:
    """显式闭环拓扑应补齐专家参考缺少的首段，其他指标不变。"""
    seam = circle_path(np.linspace(0, 1, 201)[1:])
    execution = circle_path(np.linspace(0.002, 1.008, 201))
    config = EvaluationConfig()
    old = evaluate_rollout(execution, seam, "completed", config, seam_is_closed=False)
    corrected = evaluate_rollout(execution, seam, "completed", config, seam_is_closed=True)

    assert old.direction_ratio < 0.85
    assert corrected.direction_ratio == pytest.approx(1)
    assert corrected.success
    assert corrected.coverage_ratio == old.coverage_ratio
    assert corrected.reached_start == old.reached_start
    assert corrected.cte_p95_m == old.cte_p95_m


@pytest.mark.parametrize(
    ("progress", "tracking"),
    [([0.8, 0.1], None), ([0.99, 0.0, 0.01], [True, False, True])],
)
def test_closed_seam_direction_excludes_invalid_pairs(
    progress: list[float], tracking: list[bool] | None
) -> None:
    """异常跳步和离缝断段都不应计入正向弧长。"""
    seam = circle_path(np.linspace(0, 1, 201))
    mask = np.asarray(tracking) if tracking is not None else None
    report = evaluate_rollout(
        circle_path(np.asarray(progress)), seam, "timeout", EvaluationConfig(), mask
    )

    assert report.direction_ratio == 0


def test_closed_seam_end_hits_requires_mid_arc_traversal() -> None:
    """闭合圆环在起焊点附近小幅倒退跨缝，未经过中段弧长不得误判到达终点。"""
    seam = circle_path(np.linspace(0, 1, 201))
    jitter = circle_path(np.array([0.003, 0.001, -0.002, -0.004]))
    cfg = EvaluationConfig(coverage_ratio_min=0.0, direction_ratio_min=0.0)
    report = evaluate_rollout(jitter, seam, "completed", cfg, seam_is_closed=True)
    assert report.reached_start
    assert not report.success


def test_precision_success_separates_coarse_and_strict_tracking() -> None:
    """3.5 mm 偏移应通过主任务 success（5 mm），但不通过精焊 precision_success（3 mm / 2.5 mm）。"""
    _, seam = straight_path()
    coarse = seam.copy()
    coarse[:, 1] = 0.0035
    report = evaluate_rollout(coarse, seam, "completed", EvaluationConfig())
    assert report.success
    assert not report.precision_success
    assert report.coverage_ratio == pytest.approx(1.0)
    assert report.coverage_precision == pytest.approx(0.0)
    assert report.cte_p95_m == pytest.approx(0.0035)

    # 2.0 mm 偏移在放宽后的精焊档（3 mm 覆盖 / 2.5 mm P95）内，应双档均通过。
    moderate = seam.copy()
    moderate[:, 1] = 0.0020
    report_ok = evaluate_rollout(moderate, seam, "completed", EvaluationConfig())
    assert report_ok.success
    assert report_ok.precision_success
    assert report_ok.coverage_precision == pytest.approx(1.0)


def test_core_track_window_excludes_vertical_approach_and_retreat() -> None:
    """纯净核心跟踪窗应剔除 10 mm 垂直进退刀过渡，不再把进退刀距离混入跟踪 CTE。"""
    _, seam = straight_path()
    approach = np.column_stack(
        (np.zeros(12), np.zeros(12), np.linspace(0.030, 0.001, 12))
    )
    weld = seam.copy()
    weld[:, 1] = 0.0008
    retreat = np.column_stack(
        (np.ones(12), np.zeros(12), np.linspace(0.001, 0.030, 12))
    )
    traj = np.vstack([approach, weld, retreat])
    report = evaluate_rollout(traj, seam, "completed", EvaluationConfig())
    assert report.cte_p95_m is not None
    assert report.cte_p95_m == pytest.approx(0.0008, abs=1e-4)
    assert report.cte_max_m == pytest.approx(0.0008, abs=1e-4)
    assert report.success


def test_normal_lateral_and_tilt_roll_decomposition() -> None:
    """位置误差应准确拆分法向与侧偏，姿态误差应准确拆分倾角（tilt）与滚转（roll）。"""
    from scipy.spatial.transform import Rotation

    _, seam = straight_path()
    normals = np.tile([0.0, 0.0, 1.0], (len(seam), 1))
    execution = seam.copy()
    execution[:, 1] = 0.0012  # 侧偏 1.2 mm
    execution[:, 2] = 0.0005  # 法向高度 0.5 mm
    des_rot = Rotation.from_euler("xyz", [180.0, 0.0, 0.0], degrees=True)
    # 相对期望姿态：先绕局部 X 倾 4°，再绕局部 Z 滚转 6°。
    act_rot = des_rot * Rotation.from_euler("x", 4.0, degrees=True) * Rotation.from_euler(
        "z", 6.0, degrees=True
    )
    des_q = np.tile(des_rot.as_quat(scalar_first=True), (len(seam), 1))
    act_q = np.tile(act_rot.as_quat(scalar_first=True), (len(execution), 1))

    report = evaluate_rollout(
        execution,
        seam,
        "completed",
        EvaluationConfig(),
        quaternions_wxyz=act_q,
        seam_quaternions_wxyz=des_q,
        seam_normals=normals,
    )
    assert report.normal_err_p95_m == pytest.approx(0.0005, abs=1e-5)
    assert report.lateral_err_p95_m == pytest.approx(0.0012, abs=1e-5)
    assert report.tilt_p95_deg == pytest.approx(4.0, abs=0.05)
    assert report.roll_p95_deg == pytest.approx(6.0, abs=0.05)
    assert report.success  # 位置误差 1.3 mm 在主任务 5 mm 内
    assert not report.precision_success  # 姿态总误差 > 3.0° 精焊阈值


def test_memory_stop_diagnostics_detect_premature_retreat_and_overrun_loop() -> None:
    """应准确识别中途提前退刀与闭环焊缝重复绕圈超程。"""
    _, seam = straight_path()
    half = seam[:80].copy()
    lift = np.column_stack((np.full(10, half[-1, 0]), np.zeros(10), np.linspace(0.0, 0.03, 10)))
    early = evaluate_rollout(np.vstack([half, lift]), seam, "timeout", EvaluationConfig())
    assert early.premature_retreat
    assert not early.clean_stop

    ring = circle_path(np.linspace(0, 1, 201))
    double_lap = circle_path(np.linspace(0, 1.4, 281))
    over = evaluate_rollout(double_lap, ring, "timeout", EvaluationConfig(), seam_is_closed=True)
    assert over.overrun_loop
