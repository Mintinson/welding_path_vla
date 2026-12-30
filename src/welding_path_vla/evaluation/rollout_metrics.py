"""闭环焊缝路径执行的双档成功判定与纯净跟踪误差分解。"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from welding_path_vla.core.config import EvaluationConfig
from welding_path_vla.core.geometry import quaternion_to_matrix
from welding_path_vla.evaluation.motion_metrics import (
    closed_seam_direction_ratio,
    derivative,
    direction_ratio,
)
from welding_path_vla.evaluation.seam_geometry import (
    SeamProjection,
    interpolate_quaternions,
    project_to_seam,
)


@dataclass(frozen=True, slots=True)
class RolloutMetrics:
    """精简后的闭环核心指标：任务主成功率、精焊进阶档、误差分解与收尾诊断。

    Attributes:
        success: 主任务成功率（到达起终点、5 mm 覆盖 ≥ 85%、方向率 ≥ 80%、无硬碰撞/违规）。
        precision_success: 精焊进阶档（在 ``success`` 基础上满足 3 mm 覆盖 ≥ 85%、
            CTE P95 ≤ 2.5 mm、CTE Max ≤ 5.0 mm、姿态 P95 ≤ 3.0°）。
        coverage_ratio: 5 mm 容差下的有向焊缝覆盖率。
        coverage_precision: 精焊容差（默认 3 mm）下的有向焊缝覆盖率。
        direction_ratio: 跟踪段沿任务期望方向前进的距离占比。
        reached_start: 是否在放宽窗口（10 mm）内安全进入起焊端。
        tracking_frames: 纯净核心跟踪窗内的有效帧数。
        cte_p95_m: 核心跟踪窗 3D 横向误差 95 分位数（米）。
        cte_max_m: 核心跟踪窗 3D 横向误差最大值（米）。
        normal_err_p95_m: 沿焊缝法向的高度误差 95 分位数（米）。
        lateral_err_p95_m: 沿焊缝侧向（双法向）的侧偏误差 95 分位数（米）。
        orientation_p95_deg: 核心跟踪窗姿态测地线误差 95 分位数（度）。
        tilt_p95_deg: 探针轴线倾角误差 95 分位数（度）。
        roll_p95_deg: 绕探针轴线滚转误差 95 分位数（度）。
        speed_mape: 核心跟踪窗沿焊缝切向速率相对目标焊速的平均绝对百分比误差。
        chunk_seam_jump_p95_mm: 动作块交接处的空间步进突变 95 分位数（毫米）。
        clean_stop: 是否在到达焊缝末端后正常退出完成。
        premature_retreat: 是否在进度不足 85% 时提前抬枪离缝。
        overrun_loop: 闭环焊缝是否重复绕圈超程或在终点停滞超时。
        corner_cte_p95_m: 方管前圆角过渡段（进度 40%–60%）的 CTE P95（米）。
        corner_orientation_p95_deg: 方管前圆角过渡段的姿态误差 P95（度）。
        recovery_arc_m: 偏置接管后误差首次收敛至精焊阈值以内所需的推进弧长（米）。
    """

    success: bool
    precision_success: bool
    coverage_ratio: float
    coverage_precision: float
    direction_ratio: float
    reached_start: bool
    tracking_frames: int
    cte_p95_m: float | None = None
    cte_max_m: float | None = None
    normal_err_p95_m: float | None = None
    lateral_err_p95_m: float | None = None
    orientation_p95_deg: float | None = None
    tilt_p95_deg: float | None = None
    roll_p95_deg: float | None = None
    speed_mape: float | None = None
    chunk_seam_jump_p95_mm: float | None = None
    clean_stop: bool = False
    premature_retreat: bool = False
    overrun_loop: bool = False
    corner_cte_p95_m: float | None = None
    corner_orientation_p95_deg: float | None = None
    recovery_arc_m: float | None = None

    def as_dict(self) -> dict[str, bool | float | int | None]:
        """返回可直接写入 episode JSON 的指标字典。"""
        return asdict(self)


def compute_bin_coverage(
    positions: np.ndarray,
    arc: np.ndarray,
    length: float,
    near: np.ndarray,
    bins: int,
    max_step_m: float,
) -> float:
    """按连续微步填充计算有向焊缝在指定容差带内的分箱覆盖率。"""
    if length <= 1e-12 or len(positions) == 0:
        return 0.0
    covered = np.zeros(bins, dtype=bool)
    for frame in range(len(positions)):
        if not near[frame]:
            continue
        progress = arc[frame]
        index = min(int(progress / length * bins + 1e-4), bins - 1)
        covered[index] = True
        if frame > 0 and near[frame - 1]:
            arc_step = abs(progress - arc[frame - 1])
            tcp_step = float(np.linalg.norm(positions[frame] - positions[frame - 1]))
            if arc_step <= max_step_m + 1e-9 and tcp_step <= max_step_m + 1e-9:
                previous_bin = min(int(arc[frame - 1] / length * bins + 1e-4), bins - 1)
                low, high = sorted((previous_bin, index))
                covered[low : high + 1] = True
    return float(np.mean(covered))


def extract_core_track_mask(
    distance: np.ndarray,
    arc: np.ndarray,
    length: float,
    tracking: np.ndarray,
    config: EvaluationConfig,
) -> np.ndarray:
    """从跟踪掩码中剔除垂直进刀与抬枪退刀过渡段，返回纯净核心跟踪窗。

    当轨迹不包含离缝进退段（如纯跟踪合成轨迹）时直接保留原 ``tracking`` 掩码；
    当轨迹包含接近或退刀段时，从首次越过首端过渡区起至末次离开末端过渡区止，
    保留窗口内全部在跟踪带中的帧，既去除进退刀污染，又绝不隐藏焊缝中段偏离。
    """
    if not np.any(tracking) or length <= 1e-12:
        return tracking.copy()
    has_off_seam = bool(np.any(distance > config.tracking_band_m))
    if not has_off_seam:
        return tracking.copy()
    trim = float(np.clip(config.core_track_trim_ratio, 0.0, 0.25))
    low_arc = trim * length
    high_arc = (1.0 - trim) * length
    interior = tracking & (arc >= low_arc) & (arc <= high_arc)
    if int(np.sum(interior)) < 3:
        return tracking.copy()
    indices = np.flatnonzero(interior)
    core = np.zeros_like(tracking, dtype=bool)
    core[indices[0] : indices[-1] + 1] = tracking[indices[0] : indices[-1] + 1]
    return core


def interpolate_unit_normals(
    seam_normals: np.ndarray,
    projection: SeamProjection,
) -> np.ndarray:
    """在折线投影点插值焊缝法向并相对局部切向正交归一化。"""
    start = seam_normals[projection.segment_indices]
    end = seam_normals[projection.segment_indices + 1]
    frac = projection.segment_fractions[:, None]
    interp = (1.0 - frac) * start + frac * end
    tangents = projection.tangents
    interp = interp - np.sum(interp * tangents, axis=1, keepdims=True) * tangents
    norms = np.linalg.norm(interp, axis=1, keepdims=True)
    safe = np.where(norms > 1e-9, norms, 1.0)
    return interp / safe


def decompose_orientation_errors_deg(
    actual_quaternions_wxyz: np.ndarray,
    desired_quaternions_wxyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将姿态误差分解为总测地线角、探针轴倾角（tilt）与绕轴滚转角（roll）。"""
    r_act = quaternion_to_matrix(actual_quaternions_wxyz.astype(np.float64))
    r_des = quaternion_to_matrix(desired_quaternions_wxyz.astype(np.float64))
    r_rel = np.einsum("nji,njk->nik", r_des, r_act)
    trace = r_rel[:, 0, 0] + r_rel[:, 1, 1] + r_rel[:, 2, 2]
    total_deg = np.degrees(np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0)))
    # 探针局部 Z 轴在期望系下的夹角即轴线倾角误差。
    tilt_deg = np.degrees(np.arccos(np.clip(r_rel[:, 2, 2], -1.0, 1.0)))
    # 精确 swing-twist 闭式解：R_rel = R_swing * R_z(phi) => phi = atan2(R10 - R01, R00 + R11)。
    roll_deg = np.abs(
        np.degrees(np.arctan2(r_rel[:, 1, 0] - r_rel[:, 0, 1], r_rel[:, 0, 0] + r_rel[:, 1, 1]))
    )
    return total_deg, tilt_deg, roll_deg


def compute_chunk_seam_jump_p95_mm(
    positions: np.ndarray,
    core_mask: np.ndarray,
    chunk_boundaries: np.ndarray | None,
) -> float | None:
    """计算核心跟踪窗内动作块切换处的空间速度突变 95 分位数（毫米）。"""
    if chunk_boundaries is None or len(positions) < 3:
        return None
    flags = np.asarray(chunk_boundaries, dtype=bool)
    if flags.shape != (len(positions),):
        return None
    indices = np.flatnonzero(flags)
    jumps: list[float] = []
    for idx in indices:
        if 2 <= idx < len(positions) and core_mask[idx] and core_mask[idx - 1]:
            step_now = positions[idx] - positions[idx - 1]
            step_prev = positions[idx - 1] - positions[idx - 2]
            jumps.append(float(np.linalg.norm(step_now - step_prev) * 1000.0))
    return float(np.percentile(jumps, 95)) if jumps else None


def evaluate_rollout(
    positions: np.ndarray,
    seam_points: np.ndarray,
    termination_reason: str,
    config: EvaluationConfig,
    track_mask: np.ndarray | None = None,
    *,
    seam_is_closed: bool | None = None,
    quaternions_wxyz: np.ndarray | None = None,
    seam_quaternions_wxyz: np.ndarray | None = None,
    seam_normals: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    desired_speed_mps: float | None = None,
    chunk_boundaries: np.ndarray | None = None,
    seam_id: str | None = None,
) -> RolloutMetrics:
    """评价有向焊缝覆盖与精焊跟踪误差，分离靠近到达与纯净核心跟踪。

    Args:
        positions: TCP 世界坐标序列 ``(N, 3)``。
        seam_points: 按任务期望方向排列的焊缝参考折线 ``(M, 3)``。
        termination_reason: rollout 终止原因。
        config: 全模型共用的评价阈值配置。
        track_mask: 可选外置跟踪掩码；缺省按 ``tracking_band_m`` 推导。
        seam_is_closed: 焊缝是否闭环；缺省按首尾点重合自动判定。
        quaternions_wxyz: 与 ``positions`` 对齐的实测 TCP 四元数 ``(N, 4)``。
        seam_quaternions_wxyz: 与 ``seam_points`` 对齐的期望焊接四元数 ``(M, 4)``。
        seam_normals: 与 ``seam_points`` 对齐的局部焊缝法向 ``(M, 3)``，用于分解法向/侧偏误差。
        timestamps: 与 ``positions`` 对齐的时间戳（秒），用于计算 ``speed_mape``。
        desired_speed_mps: 期望焊接速度（m/s）。
        chunk_boundaries: 与 ``positions`` 对齐的换块布尔标记，用于统计块交接空间跳变。
        seam_id: 焊缝标识；为 ``square_front_corner`` 时额外输出拐角段误差。

    Returns:
        包含双档成功判定与核心跟踪误差分解的 :class:`RolloutMetrics`。
    """
    positions = np.asarray(positions, dtype=np.float64)
    seam_points = np.asarray(seam_points, dtype=np.float64)
    if len(positions) == 0:
        return RolloutMetrics(False, False, 0.0, 0.0, 0.0, False, 0)

    projection = project_to_seam(positions, seam_points)
    arc = projection.arc_lengths
    length = projection.total_length
    displacement = positions - projection.points
    distance = np.linalg.norm(displacement, axis=1)

    if track_mask is None:
        tracking = distance <= config.tracking_band_m
    else:
        tracking = np.asarray(track_mask, dtype=bool)
        if tracking.shape != distance.shape:
            raise ValueError("track_mask must have the same length as positions")

    if seam_is_closed is None:
        seam_is_closed = bool(np.allclose(seam_points[0], seam_points[-1], rtol=0, atol=1e-9))

    # 靠近阶段放宽到达窗口，允许以更宽松距离确认安全入缝。
    start_tol = max(config.coverage_tolerance_m, config.start_arrival_tolerance_m)
    near_coarse = distance <= config.coverage_tolerance_m
    near_prec = distance <= config.precision_coverage_tolerance_m
    start_hits = np.flatnonzero((distance <= start_tol) & (arc <= 0.08 * length))
    first = int(start_hits[0]) if len(start_hits) else None
    if first is None:
        end_hits = np.empty(0, dtype=int)
    elif seam_is_closed:
        # 闭合圆环起终点重合：必须先经过中段 [35%, 65%] 再回到末端，避免起点微回退误判到达。
        mid_hits = np.flatnonzero(
            near_coarse[first:] & (arc[first:] >= 0.35 * length) & (arc[first:] <= 0.65 * length)
        )
        if len(mid_hits):
            mid_idx = first + int(mid_hits[0])
            end_hits = np.flatnonzero(near_coarse[mid_idx:] & (arc[mid_idx:] >= 0.95 * length))
        else:
            end_hits = np.empty(0, dtype=int)
    else:
        end_hits = np.flatnonzero(near_coarse[first:] & (arc[first:] >= 0.95 * length))

    coverage_coarse = compute_bin_coverage(
        positions, arc, length, near_coarse, config.coverage_bins, config.coverage_max_step_m
    )
    coverage_prec = compute_bin_coverage(
        positions, arc, length, near_prec, config.coverage_bins, config.coverage_max_step_m
    )

    if seam_is_closed:
        direction = closed_seam_direction_ratio(
            positions, seam_points, tracking, config.coverage_max_step_m
        )
    else:
        direction = direction_ratio(np.diff(arc)[tracking[:-1] & tracking[1:]])

    # 提取剔除垂直进退刀过渡后的纯净核心跟踪窗。
    core_mask = extract_core_track_mask(distance, arc, length, tracking, config)
    core_indices = np.flatnonzero(core_mask)
    cte_p95 = cte_max = None
    normal_p95 = lateral_p95 = None
    ori_p95 = tilt_p95 = roll_p95 = None
    speed_mape = None
    corner_cte_p95 = corner_ori_p95 = None
    recovery_arc = None

    if core_indices.size:
        perp = (
            displacement[core_indices]
            - np.sum(displacement[core_indices] * projection.tangents[core_indices], axis=1)[
                :, None
            ]
            * projection.tangents[core_indices]
        )
        cte = np.linalg.norm(perp, axis=1)
        cte_p95 = float(np.percentile(cte, 95))
        cte_max = float(np.max(cte))

        if seam_normals is not None and len(seam_normals) == len(seam_points):
            normals_all = interpolate_unit_normals(
                np.asarray(seam_normals, dtype=np.float64), projection
            )
            n_core = normals_all[core_indices]
            b_core = np.cross(projection.tangents[core_indices], n_core)
            normal_err = np.abs(np.sum(perp * n_core, axis=1))
            lateral_err = np.abs(np.sum(perp * b_core, axis=1))
            normal_p95 = float(np.percentile(normal_err, 95))
            lateral_p95 = float(np.percentile(lateral_err, 95))

        if (
            quaternions_wxyz is not None
            and seam_quaternions_wxyz is not None
            and len(quaternions_wxyz) == len(positions)
            and len(seam_quaternions_wxyz) == len(seam_points)
        ):
            desired_q = interpolate_quaternions(
                np.asarray(seam_quaternions_wxyz, dtype=np.float64),
                projection.segment_indices[core_indices],
                projection.segment_fractions[core_indices],
            )
            ori_deg, tilt_deg, roll_deg = decompose_orientation_errors_deg(
                np.asarray(quaternions_wxyz, dtype=np.float64)[core_indices],
                desired_q,
            )
            ori_p95 = float(np.percentile(ori_deg, 95))
            tilt_p95 = float(np.percentile(tilt_deg, 95))
            roll_p95 = float(np.percentile(roll_deg, 95))
            if seam_id == "square_front_corner":
                core_prog = arc[core_indices] / max(length, 1e-12)
                corner = (core_prog >= 0.40) & (core_prog <= 0.60)
                if np.any(corner):
                    corner_cte_p95 = float(np.percentile(cte[corner], 95))
                    corner_ori_p95 = float(np.percentile(ori_deg[corner], 95))
        elif seam_id == "square_front_corner":
            core_prog = arc[core_indices] / max(length, 1e-12)
            corner = (core_prog >= 0.40) & (core_prog <= 0.60)
            if np.any(corner):
                corner_cte_p95 = float(np.percentile(cte[corner], 95))

        if (
            timestamps is not None
            and desired_speed_mps is not None
            and desired_speed_mps > 1e-6
            and len(timestamps) == len(positions)
            and core_indices.size >= 3
        ):
            ts_core = np.asarray(timestamps, dtype=np.float64)[core_indices]
            if np.all(np.diff(ts_core) > 1e-9):
                vel = derivative(positions[core_indices], ts_core)
                parallel = np.sum(vel * projection.tangents[core_indices], axis=1)
                speed_mape = float(
                    np.mean(np.abs(parallel - desired_speed_mps) / desired_speed_mps)
                )

        # 若入缝首帧误差大于精焊 CTE P95 阈值，记录首次收敛回阈值以内所需的推进弧长。
        rec_tol = config.precision_cte_p95_m
        if cte[0] > rec_tol:
            converged = np.flatnonzero(cte <= rec_tol)
            if converged.size:
                delta_arc = arc[core_indices[converged[0]]] - arc[core_indices[0]]
                recovery_arc = float(max(0.0, delta_arc))

    chunk_jump_p95 = compute_chunk_seam_jump_p95_mm(positions, core_mask, chunk_boundaries)

    # 记忆与收尾判别指标：识别提前退刀和闭环超程绕圈。
    hard_failure = termination_reason in {
        "collision",
        "action_violation",
    } or termination_reason.startswith("safety_violation")
    max_progress = float(np.max(arc[tracking]) / max(length, 1e-12)) if np.any(tracking) else 0.0
    clean_stop = termination_reason == "completed"
    premature_retreat = bool(
        first is not None
        and not hard_failure
        and not clean_stop
        and max_progress < 0.85
        and float(distance[-1]) > 0.015
    )
    overrun_loop = False
    if seam_is_closed and np.any(tracking):
        ring = np.concatenate((seam_points, seam_points[:1]))
        ring_proj = project_to_seam(positions, ring)
        period = ring_proj.total_length
        delta = (np.diff(ring_proj.arc_lengths) + period / 2.0) % period - period / 2.0
        tcp_step = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        valid = tracking[:-1] & tracking[1:] & (
            np.maximum(np.abs(delta), tcp_step) <= config.coverage_max_step_m
        )
        forward_arc = float(np.sum(np.clip(delta[valid], 0.0, None)))
        overrun_loop = bool(
            forward_arc > 1.15 * period
            or (
                termination_reason == "timeout"
                and coverage_coarse >= 0.85
                and forward_arc >= 0.90 * period
            )
        )
    elif termination_reason == "timeout" and max_progress >= 0.95 and coverage_coarse >= 0.85:
        overrun_loop = True

    success = bool(
        first is not None
        and len(end_hits)
        and coverage_coarse >= config.coverage_ratio_min
        and direction >= config.direction_ratio_min
        and not hard_failure
    )
    precision_success = bool(
        success
        and coverage_prec >= config.precision_coverage_min
        and cte_p95 is not None
        and cte_p95 <= config.precision_cte_p95_m
        and cte_max is not None
        and cte_max <= config.precision_cte_max_m
        and (ori_p95 is None or ori_p95 <= config.precision_orientation_p95_deg)
    )

    return RolloutMetrics(
        success=success,
        precision_success=precision_success,
        coverage_ratio=coverage_coarse,
        coverage_precision=coverage_prec,
        direction_ratio=direction,
        reached_start=first is not None,
        tracking_frames=int(core_indices.size),
        cte_p95_m=cte_p95,
        cte_max_m=cte_max,
        normal_err_p95_m=normal_p95,
        lateral_err_p95_m=lateral_p95,
        orientation_p95_deg=ori_p95,
        tilt_p95_deg=tilt_p95,
        roll_p95_deg=roll_p95,
        speed_mape=speed_mape,
        chunk_seam_jump_p95_mm=chunk_jump_p95,
        clean_stop=clean_stop,
        premature_retreat=premature_retreat,
        overrun_loop=overrun_loop,
        corner_cte_p95_m=corner_cte_p95,
        corner_orientation_p95_deg=corner_ori_p95,
        recovery_arc_m=recovery_arc,
    )
