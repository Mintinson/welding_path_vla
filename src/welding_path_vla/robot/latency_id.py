"""真机伺服滞后系统辨识：互相关时间对齐、误差拆分与一阶惯性（FOPDT）拟合。

参考 UMI 附录 A（执行延迟互相关标定）与 Realtime-VLA V2（离散一阶动态模型），
对上位机提交目标 ``p_submit``、100 Hz 插值发送 ``p_interp``、控制器内部命令
``p_cmd``（``ReadCmdPos``）以及机械臂实测 ``p_act``（``ReadActPos``）进行量化拆分。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation


@dataclass(frozen=True, slots=True)
class LagEstimate:
    """两路时间序列之间的最优时间滞后与对齐误差统计。

    Attributes:
        lag_ms: 最优时间滞后（毫秒）；正值表示响应信号滞后于参考信号。
        raw_rmse: 未对齐（τ=0）时的逐时刻欧氏均方根误差。
        aligned_rmse: 按最优滞后对齐后的均方根误差（反映纯滞后之外的波形失真）。
        r2_aligned: 对齐后的决定系数 R²。
        lags_ms: 扫描网格上的候选滞后数组（毫秒）。
        rmse_curve: 与 ``lags_ms`` 对应的误差曲线。
    """

    lag_ms: float
    raw_rmse: float
    aligned_rmse: float
    r2_aligned: float
    lags_ms: np.ndarray
    rmse_curve: np.ndarray

    def to_summary(self) -> dict[str, float]:
        """转换为可直接写入 JSON 报告的标量字典。"""
        return {
            "lag_ms": round(self.lag_ms, 2),
            "raw_rmse": round(self.raw_rmse, 3),
            "aligned_rmse": round(self.aligned_rmse, 3),
            "r2_aligned": round(self.r2_aligned, 4),
        }


@dataclass(frozen=True, slots=True)
class FirstOrderFit:
    """带纯滞后的离散一阶动态模型（FOPDT）辨识结果。

    模型形式：``x[k+1] = a * x[k] + (1 - a) * y[k - dead_steps]``，
    其中 ``a = exp(-dt / tau_1st)``，总等效滞后约等于 ``dead_time_ms + tau_1st_ms``。

    Attributes:
        dt_ms: 辨识使用的固定离散周期（毫秒，默认 10 ms 对应 100 Hz）。
        dead_steps: 整数纯滞后步数。
        dead_time_ms: 纯通信/缓冲死区时间（毫秒）。
        pole_a: 离散一阶极点系数 ``a``（0 < a < 1）。
        tau_1st_ms: 一阶惯性时间常数（毫秒）。
        effective_lag_ms: 近似总等效滞后 ``dead_time_ms + tau_1st_ms``（毫秒）。
        rollout_rmse_mm: 用辨识模型开环递推整条轨迹的均方根误差（毫米）。
        raw_rmse_mm: 未补偿直接对比指令与实测的均方根误差（毫米）。
        grid_t: 递推验证时间轴（秒）。
        predicted_mm: 辨识模型开环递推预测的相对位移（毫米，shape ``[N, 3]``）。
    """

    dt_ms: float
    dead_steps: int
    dead_time_ms: float
    pole_a: float
    tau_1st_ms: float
    effective_lag_ms: float
    rollout_rmse_mm: float
    raw_rmse_mm: float
    grid_t: np.ndarray
    predicted_mm: np.ndarray

    def to_summary(self, unit: str = "mm") -> dict[str, float | int]:
        """转换为可直接写入 JSON 报告的标量字典。"""
        return {
            "dt_ms": round(self.dt_ms, 2),
            "dead_steps": self.dead_steps,
            "dead_time_ms": round(self.dead_time_ms, 2),
            "pole_a": round(self.pole_a, 4),
            "tau_1st_ms": round(self.tau_1st_ms, 2),
            "effective_lag_ms": round(self.effective_lag_ms, 2),
            f"rollout_rmse_{unit}": round(self.rollout_rmse_mm, 3),
            f"raw_rmse_{unit}": round(self.raw_rmse_mm, 3),
        }


def resample_series(times: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """将多维时间序列按列线性插值到统一时间网格。

    Args:
        times: 单调递增的原始时间戳（秒），形状 ``[T]``。
        values: 原始向量序列，形状 ``[T, D]``。
        grid: 目标统一时间网格（秒），形状 ``[M]``。

    Returns:
        插值后的数组，形状 ``[M, D]``。
    """
    order = np.argsort(times, kind="mergesort")
    sorted_t = times[order]
    sorted_v = values[order]
    # 合并可能出现的极小重复时间戳，保证 np.interp 严格单调。
    unique_t, unique_idx = np.unique(sorted_t, return_index=True)
    unique_v = sorted_v[unique_idx]
    return np.column_stack([np.interp(grid, unique_t, col) for col in unique_v.T])


def align_quaternion_signs(quats_wxyz: np.ndarray) -> np.ndarray:
    """将四元数序列对齐到连续同一半球，消除 q 与 -q 符号跳变。"""
    aligned = np.asarray(quats_wxyz, dtype=np.float64).copy()
    norms = np.linalg.norm(aligned, axis=1, keepdims=True)
    aligned = aligned / np.maximum(norms, 1e-12)
    for idx in range(1, len(aligned)):
        if float(np.dot(aligned[idx - 1], aligned[idx])) < 0.0:
            aligned[idx] = -aligned[idx]
    return aligned


def resample_quaternions(
    times: np.ndarray,
    quats_wxyz: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """将 wxyz 四元数序列做符号对齐与归一化线性插值（NLERP）到统一时间网格。"""
    order = np.argsort(times, kind="mergesort")
    sorted_t = times[order]
    sorted_q = quats_wxyz[order]
    unique_t, unique_idx = np.unique(sorted_t, return_index=True)
    aligned = align_quaternion_signs(sorted_q[unique_idx])
    interp = np.column_stack([np.interp(grid, unique_t, col) for col in aligned.T])
    return interp / np.maximum(np.linalg.norm(interp, axis=1, keepdims=True), 1e-12)


def quaternions_to_rel_rotvec_deg(
    quats_wxyz: np.ndarray,
    ref_quat_wxyz: np.ndarray,
) -> np.ndarray:
    """将世界系 wxyz 四元数转为相对初始姿态的世界系旋转向量（度，形状 ``[T, 3]``）。

    采用 ``R_seq * R_ref.inv()``（世界系增量旋转），避免欧拉角万向节锁与 ±180° 跳变，
    且第三分量直接对应绕世界 Z 轴的偏航旋转（Rz）。
    """
    ref_xyzw = np.asarray(ref_quat_wxyz, dtype=np.float64)[[1, 2, 3, 0]]
    seq_xyzw = np.asarray(quats_wxyz, dtype=np.float64)[:, [1, 2, 3, 0]]
    rel = Rotation.from_quat(seq_xyzw) * Rotation.from_quat(ref_xyzw).inv()
    return np.degrees(rel.as_rotvec())


def geodesic_angle_deg(q1_wxyz: np.ndarray, q2_wxyz: np.ndarray) -> np.ndarray:
    """计算两组单位 wxyz 四元数之间的精确 SO(3) 测地夹角（度）。"""
    n1 = q1_wxyz / np.maximum(np.linalg.norm(q1_wxyz, axis=-1, keepdims=True), 1e-12)
    n2 = q2_wxyz / np.maximum(np.linalg.norm(q2_wxyz, axis=-1, keepdims=True), 1e-12)
    dots = np.clip(np.abs(np.sum(n1 * n2, axis=-1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def estimate_time_lag(
    t_ref: np.ndarray,
    x_ref: np.ndarray,
    t_resp: np.ndarray,
    x_resp: np.ndarray,
    *,
    min_lag_ms: float = -40.0,
    max_lag_ms: float = 350.0,
    step_ms: float = 1.0,
    scale: float = 1.0,
) -> LagEstimate:
    """用时间平移最小二乘（UMI 互相关口径）估计响应相对参考的精确时间滞后。

    Args:
        t_ref: 参考信号时间戳（秒）。
        x_ref: 参考信号序列，形状 ``[T1, D]``。
        t_resp: 响应信号时间戳（秒）。
        x_resp: 响应信号序列，形状 ``[T2, D]``。
        min_lag_ms: 扫描最小滞后（毫秒）。
        max_lag_ms: 扫描最大滞后（毫秒）。
        step_ms: 扫描步长（毫秒）。
        scale: 输出误差单位缩放系数（例如米转毫米传 ``1000.0``）。

    Returns:
        最优滞后与误差曲线封装 :class:`LagEstimate`。
    """
    t0 = max(float(t_ref.min()), float(t_resp.min())) + max(0.0, max_lag_ms / 1000.0)
    t1 = min(float(t_ref.max()), float(t_resp.max())) + min(0.0, min_lag_ms / 1000.0)
    if t1 <= t0 + 0.2:
        raise ValueError(f"信号重叠有效窗口不足 ({t1 - t0:.3f}s), 无法估计滞后")

    eval_dt = max(step_ms / 1000.0, 0.002)
    grid = np.arange(t0, t1, eval_dt, dtype=np.float64)
    resp_grid = resample_series(t_resp, x_resp, grid) * scale

    lags_ms = np.arange(min_lag_ms, max_lag_ms + 0.5 * step_ms, step_ms, dtype=np.float64)
    rmse_curve = np.empty_like(lags_ms)
    for idx, lag in enumerate(lags_ms):
        ref_shifted = resample_series(t_ref, x_ref, grid - lag / 1000.0) * scale
        diff = resp_grid - ref_shifted
        rmse_curve[idx] = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))

    best_idx = int(np.argmin(rmse_curve))
    best_lag = float(lags_ms[best_idx])
    # 在离散最优点邻域做三点抛物线插值，得到亚毫秒级滞后估计。
    if 0 < best_idx < len(lags_ms) - 1:
        y0, y1, y2 = rmse_curve[best_idx - 1], rmse_curve[best_idx], rmse_curve[best_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom > 1e-12:
            delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
            best_lag = float(lags_ms[best_idx] + delta * step_ms)

    ref_zero = resample_series(t_ref, x_ref, grid) * scale
    raw_rmse = float(np.sqrt(np.mean(np.sum((resp_grid - ref_zero) ** 2, axis=1))))
    ref_best = resample_series(t_ref, x_ref, grid - best_lag / 1000.0) * scale
    err_best = resp_grid - ref_best
    aligned_rmse = float(np.sqrt(np.mean(np.sum(err_best * err_best, axis=1))))
    ss_res = float(np.sum(err_best * err_best))
    ss_tot = float(np.sum((resp_grid - resp_grid.mean(axis=0, keepdims=True)) ** 2))
    r2_aligned = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return LagEstimate(
        lag_ms=best_lag,
        raw_rmse=raw_rmse,
        aligned_rmse=aligned_rmse,
        r2_aligned=r2_aligned,
        lags_ms=lags_ms,
        rmse_curve=rmse_curve,
    )


def simulate_first_order(
    y_cmd: np.ndarray,
    x0: np.ndarray,
    pole_a: float,
    dead_steps: int,
) -> np.ndarray:
    """按 ``x[k+1] = a * x[k] + (1 - a) * y[k - dead_steps]`` 开环递推整条响应轨迹。"""
    n_steps = len(y_cmd)
    if n_steps <= 1:
        return np.asarray(x0, dtype=np.float64)[None, :].copy()
    src_idx = np.maximum(0, np.arange(n_steps - 1) - dead_steps)
    u = y_cmd[src_idx]
    zi = pole_a * np.asarray(x0, dtype=np.float64)[None, :]
    response, _ = lfilter([1.0 - pole_a], [1.0, -pole_a], u, axis=0, zi=zi)
    return np.vstack((np.asarray(x0, dtype=np.float64)[None, :], response))


def fit_first_order_dynamics(
    t_cmd: np.ndarray,
    y_cmd_m: np.ndarray,
    t_act: np.ndarray,
    x_act_m: np.ndarray,
    *,
    dt_s: float = 0.01,
    max_dead_steps: int = 20,
    scale: float = 1000.0,
) -> FirstOrderFit:
    """拟合带纯死区的离散一阶响应模型（Realtime-VLA V2 思路），以开环递推误差寻优。

    Args:
        t_cmd: 输入指令时间戳（秒）。
        y_cmd_m: 输入指令向量序列，形状 ``[T1, D]``（位置默认米，姿态可传度并设 ``scale=1.0``）。
        t_act: 实测状态时间戳（秒）。
        x_act_m: 实测向量序列，形状 ``[T2, D]``。
        dt_s: 离散化步长（秒，默认 0.01 s 对齐 100 Hz ServoP）。
        max_dead_steps: 允许扫描的最大纯死区步数。
        scale: 输入到误差指标的单位缩放系数（位置米转毫米传 ``1000.0``，姿态度传 ``1.0``）。

    Returns:
        最优 FOPDT 辨识结果 :class:`FirstOrderFit`。
    """
    t0 = max(float(t_cmd.min()), float(t_act.min()))
    t1 = min(float(t_cmd.max()), float(t_act.max()))
    grid = np.arange(t0, t1, dt_s, dtype=np.float64)
    origin = resample_series(t_act, x_act_m, np.array([t0]))[0]
    y_mm = (resample_series(t_cmd, y_cmd_m, grid) - origin) * scale
    x_mm = (resample_series(t_act, x_act_m, grid) - origin) * scale
    raw_rmse = float(np.sqrt(np.mean(np.sum((x_mm - y_mm) ** 2, axis=1))))

    # 在 (dead_steps, pole_a) 网格上以开环整段递推 RMSE 寻优，避免单步拟合低估累积滞后。
    best_rmse = float("inf")
    best_dead = 0
    best_a = 0.5
    best_pred = x_mm
    a_candidates = np.concatenate((np.linspace(0.0, 0.90, 46), np.linspace(0.91, 0.99, 17)))
    for dead in range(max_dead_steps + 1):
        for pole_a in a_candidates:
            pred = simulate_first_order(y_mm, x_mm[0], float(pole_a), dead)
            diff = pred[max_dead_steps:] - x_mm[max_dead_steps:]
            rmse = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
            if rmse < best_rmse:
                best_rmse = rmse
                best_dead = dead
                best_a = float(pole_a)
                best_pred = pred

    # 在最优点附近细搜 pole_a 到 0.002 分辨率。
    fine_lo = max(0.0, best_a - 0.025)
    fine_hi = min(0.995, best_a + 0.025)
    for pole_a in np.linspace(fine_lo, fine_hi, 26):
        pred = simulate_first_order(y_mm, x_mm[0], float(pole_a), best_dead)
        diff = pred[max_dead_steps:] - x_mm[max_dead_steps:]
        rmse = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
        if rmse < best_rmse:
            best_rmse = rmse
            best_a = float(pole_a)
            best_pred = pred

    dead_time_ms = best_dead * dt_s * 1000.0
    tau_1st_ms = 0.0 if best_a <= 1e-6 else float(-dt_s * 1000.0 / np.log(best_a))
    return FirstOrderFit(
        dt_ms=dt_s * 1000.0,
        dead_steps=best_dead,
        dead_time_ms=dead_time_ms,
        pole_a=best_a,
        tau_1st_ms=tau_1st_ms,
        effective_lag_ms=dead_time_ms + tau_1st_ms,
        rollout_rmse_mm=best_rmse,
        raw_rmse_mm=raw_rmse,
        grid_t=grid - t0,
        predicted_mm=best_pred,
    )


def analyze_trace(trace: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, Any]]:
    """对采集到的八字轨迹做全链路滞后拆分、空间误差统计与一阶动态辨识。

    Args:
        trace: 包含 ``t_submit, p_submit, t_interp, p_interp, t_cmd, p_cmd, q_cmd,
            t_act, p_act, q_act, rtt_act_ms, rtt_cmd_ms`` 的字典。

    Returns:
        ``(summary_dict, artifacts_dict)``，前者可直接写入 JSON，后者用于绘图。
    """
    t_sub, p_sub = trace["t_submit"], trace["p_submit"]
    t_int, p_int = trace["t_interp"], trace["p_interp"]
    t_cmd, p_cmd = trace["t_cmd"], trace["p_cmd"]
    t_act, p_act = trace["t_act"], trace["p_act"]
    q_cmd, q_act = trace["q_cmd"], trace["q_act"]

    lag_sw = estimate_time_lag(t_sub, p_sub, t_int, p_int, scale=1000.0)
    lag_ctrl = estimate_time_lag(t_int, p_int, t_cmd, p_cmd, scale=1000.0)
    lag_mech = estimate_time_lag(t_cmd, p_cmd, t_act, p_act, scale=1000.0)
    lag_hw = estimate_time_lag(t_int, p_int, t_act, p_act, scale=1000.0)
    lag_total = estimate_time_lag(t_sub, p_sub, t_act, p_act, scale=1000.0)
    lag_joint_mech = estimate_time_lag(
        t_cmd, np.degrees(q_cmd), t_act, np.degrees(q_act), scale=1.0
    )

    fopdt_hw = fit_first_order_dynamics(t_int, p_int, t_act, p_act, dt_s=0.01)
    fopdt_total = fit_first_order_dynamics(t_sub, p_sub, t_act, p_act, dt_s=0.01)

    # 在公共 100 Hz 网格上统计瞬时跟踪误差 e_sw / e1 / e2 / e_total 及运动速度。
    t0 = max(float(t_sub.min()), float(t_int.min()), float(t_cmd.min()), float(t_act.min()))
    t1 = min(float(t_sub.max()), float(t_int.max()), float(t_cmd.max()), float(t_act.max()))
    grid = np.arange(t0, t1, 0.01, dtype=np.float64)
    g_sub = resample_series(t_sub, p_sub, grid) * 1000.0
    g_int = resample_series(t_int, p_int, grid) * 1000.0
    g_cmd = resample_series(t_cmd, p_cmd, grid) * 1000.0
    g_act = resample_series(t_act, p_act, grid) * 1000.0

    e_sw = np.linalg.norm(g_sub - g_int, axis=1)
    e1_ctrl = np.linalg.norm(g_int - g_cmd, axis=1)
    e2_mech = np.linalg.norm(g_cmd - g_act, axis=1)
    e_hw = np.linalg.norm(g_int - g_act, axis=1)
    e_total = np.linalg.norm(g_sub - g_act, axis=1)
    speed_mm_s = np.r_[0.0, np.linalg.norm(np.diff(g_int, axis=0), axis=1) / 0.01]
    moving = speed_mm_s >= 10.0

    def dist_stats(arr: np.ndarray) -> dict[str, float]:
        focus = arr[moving] if moving.any() else arr
        return {
            "mean_mm": round(float(np.mean(focus)), 3),
            "p95_mm": round(float(np.percentile(focus, 95)), 3),
            "max_mm": round(float(np.max(focus)), 3),
        }

    summary: dict[str, Any] = {
        "motion_speed_mm_s": {
            "mean": round(float(np.mean(speed_mm_s[moving])) if moving.any() else 0.0, 2),
            "p95": round(float(np.percentile(speed_mm_s, 95)), 2),
            "max": round(float(np.max(speed_mm_s)), 2),
        },
        "sdk_rtt_ms": {
            "read_act_p50": round(float(np.percentile(trace["rtt_act_ms"], 50)), 2),
            "read_act_p95": round(float(np.percentile(trace["rtt_act_ms"], 95)), 2),
            "read_cmd_p50": round(float(np.percentile(trace["rtt_cmd_ms"], 50)), 2),
            "read_cmd_p95": round(float(np.percentile(trace["rtt_cmd_ms"], 95)), 2),
        },
        "cross_correlation_lags": {
            "software_submit_to_interp": lag_sw.to_summary(),
            "controller_interp_to_cmd": lag_ctrl.to_summary(),
            "mechanical_cmd_to_act": lag_mech.to_summary(),
            "hardware_interp_to_act": lag_hw.to_summary(),
            "total_submit_to_act": lag_total.to_summary(),
            "joint_cmd_to_act_deg": lag_joint_mech.to_summary(),
        },
        "tracking_error_split_moving": {
            "e_sw_submit_minus_interp": dist_stats(e_sw),
            "e1_interp_minus_cmd": dist_stats(e1_ctrl),
            "e2_cmd_minus_act": dist_stats(e2_mech),
            "e_hw_interp_minus_act": dist_stats(e_hw),
            "e_total_submit_minus_act": dist_stats(e_total),
        },
        "first_order_fopdt": {
            "hardware_interp_to_act": fopdt_hw.to_summary(),
            "total_submit_to_act": fopdt_total.to_summary(),
        },
        "recommended_parameters": {
            "umi_robot_action_latency_s": round(max(0.0, lag_total.lag_ms / 1000.0), 4),
            "hardware_only_latency_s": round(max(0.0, lag_hw.lag_ms / 1000.0), 4),
            "feedforward_tau_hw_s": round(max(0.0, fopdt_hw.effective_lag_ms / 1000.0), 4),
        },
    }
    artifacts: dict[str, Any] = {
        "grid_t": grid - t0,
        "origin_mm": g_act[0],
        "g_sub": g_sub - g_act[0],
        "g_int": g_int - g_act[0],
        "g_cmd": g_cmd - g_act[0],
        "g_act": g_act - g_act[0],
        "e_sw": e_sw,
        "e1_ctrl": e1_ctrl,
        "e2_mech": e2_mech,
        "e_total": e_total,
        "speed_mm_s": speed_mm_s,
        "lags": {
            "sw": lag_sw,
            "ctrl": lag_ctrl,
            "mech": lag_mech,
            "hw": lag_hw,
            "total": lag_total,
        },
        "fopdt_hw": fopdt_hw,
        "orientation": None,
    }

    # 若轨迹包含姿态四元数且姿态幅值 >= 1°，独立做 SO(3) 姿态滞后拆分与一阶模型拟合。
    has_quats = all(key in trace for key in ("quat_submit", "quat_interp", "quat_cmd", "quat_act"))
    if has_quats:
        q_sub = align_quaternion_signs(trace["quat_submit"])
        q_int = align_quaternion_signs(trace["quat_interp"])
        q_cmd_ori = align_quaternion_signs(trace["quat_cmd"])
        q_act_ori = align_quaternion_signs(trace["quat_act"])
        max_excursion = float(np.max(geodesic_angle_deg(q_int, q_int[0:1])))
        if max_excursion >= 1.0:
            ref_q = q_act_ori[0]
            rv_sub = quaternions_to_rel_rotvec_deg(q_sub, ref_q)
            rv_int = quaternions_to_rel_rotvec_deg(q_int, ref_q)
            rv_cmd = quaternions_to_rel_rotvec_deg(q_cmd_ori, ref_q)
            rv_act = quaternions_to_rel_rotvec_deg(q_act_ori, ref_q)

            rot_sw = estimate_time_lag(t_sub, rv_sub, t_int, rv_int, scale=1.0)
            rot_ctrl = estimate_time_lag(t_int, rv_int, t_cmd, rv_cmd, scale=1.0)
            rot_mech = estimate_time_lag(t_cmd, rv_cmd, t_act, rv_act, scale=1.0)
            rot_hw = estimate_time_lag(t_int, rv_int, t_act, rv_act, scale=1.0)
            rot_total = estimate_time_lag(t_sub, rv_sub, t_act, rv_act, scale=1.0)

            rot_lags_summary: dict[str, Any] = {
                "software_submit_to_interp": rot_sw.to_summary(),
                "controller_interp_to_cmd": rot_ctrl.to_summary(),
                "mechanical_cmd_to_act": rot_mech.to_summary(),
                "hardware_interp_to_act": rot_hw.to_summary(),
                "total_submit_to_act": rot_total.to_summary(),
            }
            if float(np.ptp(rv_int[:, :2])) >= 2.0:
                rot_lags_summary["tilt_xy_interp_to_act"] = estimate_time_lag(
                    t_int, rv_int[:, :2], t_act, rv_act[:, :2], scale=1.0
                ).to_summary()
            if float(np.ptp(rv_int[:, 2])) >= 2.0:
                rot_lags_summary["yaw_z_interp_to_act"] = estimate_time_lag(
                    t_int, rv_int[:, 2:3], t_act, rv_act[:, 2:3], scale=1.0
                ).to_summary()

            gq_sub = resample_quaternions(t_sub, q_sub, grid)
            gq_int = resample_quaternions(t_int, q_int, grid)
            gq_cmd = resample_quaternions(t_cmd, q_cmd_ori, grid)
            gq_act = resample_quaternions(t_act, q_act_ori, grid)

            r_sw = geodesic_angle_deg(gq_sub, gq_int)
            r1_ctrl = geodesic_angle_deg(gq_int, gq_cmd)
            r2_mech = geodesic_angle_deg(gq_cmd, gq_act)
            r_hw = geodesic_angle_deg(gq_int, gq_act)
            r_total = geodesic_angle_deg(gq_sub, gq_act)
            ang_speed = np.r_[0.0, geodesic_angle_deg(gq_int[:-1], gq_int[1:]) / 0.01]
            rotating = ang_speed >= 2.0

            def deg_stats(arr: np.ndarray) -> dict[str, float]:
                focus = arr[rotating] if rotating.any() else arr
                return {
                    "mean_deg": round(float(np.mean(focus)), 3),
                    "p95_deg": round(float(np.percentile(focus, 95)), 3),
                    "max_deg": round(float(np.max(focus)), 3),
                }

            fopdt_rot_hw = fit_first_order_dynamics(
                t_int, rv_int, t_act, rv_act, dt_s=0.01, scale=1.0
            )
            fopdt_rot_total = fit_first_order_dynamics(
                t_sub, rv_sub, t_act, rv_act, dt_s=0.01, scale=1.0
            )
            summary["orientation_analysis"] = {
                "excited": True,
                "max_excursion_deg": round(max_excursion, 2),
                "angular_speed_deg_s": {
                    "mean": round(
                        float(np.mean(ang_speed[rotating])) if rotating.any() else 0.0, 2
                    ),
                    "p95": round(float(np.percentile(ang_speed, 95)), 2),
                    "max": round(float(np.max(ang_speed)), 2),
                },
                "cross_correlation_lags_deg": rot_lags_summary,
                "tracking_error_split_moving": {
                    "r_sw_submit_minus_interp": deg_stats(r_sw),
                    "r1_interp_minus_cmd": deg_stats(r1_ctrl),
                    "r2_cmd_minus_act": deg_stats(r2_mech),
                    "r_hw_interp_minus_act": deg_stats(r_hw),
                    "r_total_submit_minus_act": deg_stats(r_total),
                },
                "first_order_fopdt": {
                    "hardware_interp_to_act": fopdt_rot_hw.to_summary(unit="deg"),
                    "total_submit_to_act": fopdt_rot_total.to_summary(unit="deg"),
                },
            }
            summary["recommended_parameters"]["rot_action_latency_s"] = round(
                max(0.0, rot_total.lag_ms / 1000.0), 4
            )
            summary["recommended_parameters"]["rot_hardware_only_latency_s"] = round(
                max(0.0, rot_hw.lag_ms / 1000.0), 4
            )
            summary["recommended_parameters"]["rot_minus_pos_hw_lag_ms"] = round(
                rot_hw.lag_ms - lag_hw.lag_ms, 2
            )
            artifacts["orientation"] = {
                "r_sw": r_sw,
                "r1_ctrl": r1_ctrl,
                "r2_mech": r2_mech,
                "r_total": r_total,
                "ang_speed_deg_s": ang_speed,
                "lags": {
                    "sw": rot_sw,
                    "ctrl": rot_ctrl,
                    "mech": rot_mech,
                    "hw": rot_hw,
                    "total": rot_total,
                },
            }
        else:
            summary["orientation_analysis"] = {
                "excited": False,
                "max_excursion_deg": round(max_excursion, 3),
            }
    else:
        summary["orientation_analysis"] = {"excited": False}

    return summary, artifacts


def save_latency_plot(
    artifacts: dict[str, Any],
    summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """绘制诊断图：纯平动输出 2×2 四联图，含姿态激励时输出 3×2 六联图。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = artifacts["grid_t"]
    ori = artifacts.get("orientation")
    nrows = 3 if ori is not None else 2
    fig, axes = plt.subplots(nrows, 2, figsize=(14, 4.5 * nrows), dpi=130)

    # 1. Y 轴（八字幅值最大轴）四路信号叠加对比。
    ax = axes[0, 0]
    ax.plot(t, artifacts["g_sub"][:, 1], "--", lw=1.2, alpha=0.8, label="p_submit (20 Hz)")
    ax.plot(t, artifacts["g_int"][:, 1], "-", lw=1.4, label="p_interp (100 Hz PushServoP)")
    ax.plot(t, artifacts["g_cmd"][:, 1], "-", lw=1.4, label="p_cmd (ReadCmdPos)")
    ax.plot(t, artifacts["g_act"][:, 1], "-", lw=1.6, label="p_act (ReadActPos)")
    ax.set_title("Y-Axis Relative Position (mm)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("dY (mm)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2. 位置互相关滞后扫描曲线（RMSE mm vs lag_ms）。
    ax = axes[0, 1]
    for label, key in (
        ("Total (submit->act)", "total"),
        ("Hardware (interp->act)", "hw"),
        ("Controller (interp->cmd)", "ctrl"),
        ("Mechanical (cmd->act)", "mech"),
        ("Software (submit->interp)", "sw"),
    ):
        est: LagEstimate = artifacts["lags"][key]
        ax.plot(est.lags_ms, est.rmse_curve, lw=1.5, label=f"{label}: {est.lag_ms:.1f} ms")
    ax.axvline(0.0, color="gray", ls=":", lw=1.0)
    ax.set_title("Position Cross-Correlation Lag Alignment (RMSE vs Shift)")
    ax.set_xlabel("Time Lag tau (ms)")
    ax.set_ylabel("3D Position RMSE (mm)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3. 位置瞬时跟踪误差拆分（e_sw / e1 / e2 / e_total）与线速度对照。
    ax = axes[1, 0]
    ax.plot(t, artifacts["e_total"], lw=1.6, label="e_total = ||submit - act||")
    ax.plot(t, artifacts["e_sw"], lw=1.2, label="e_sw = ||submit - interp||")
    ax.plot(t, artifacts["e1_ctrl"], lw=1.3, label="e1 = ||interp - cmd||")
    ax.plot(t, artifacts["e2_mech"], lw=1.3, label="e2 = ||cmd - act||")
    ax.set_title("Position Tracking Error Breakdown vs Time")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("3D Error (mm)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(t, artifacts["speed_mm_s"], ":", color="gray", alpha=0.6, label="speed (mm/s)")
    ax2.set_ylabel("Speed (mm/s)", color="gray")

    # 4. Realtime-VLA V2 位置一阶 FOPDT 模型开环递推拟合对比。
    ax = axes[1, 1]
    fit: FirstOrderFit = artifacts["fopdt_hw"]
    act_on_fit = resample_series(t, artifacts["g_act"], fit.grid_t)
    ax.plot(fit.grid_t, act_on_fit[:, 1], "-", lw=1.6, label="Actual dY")
    fit_label = (
        f"FOPDT pred (d={fit.dead_time_ms:.0f}ms, "
        f"tau={fit.tau_1st_ms:.1f}ms, RMSE={fit.rollout_rmse_mm:.2f}mm)"
    )
    ax.plot(fit.grid_t, fit.predicted_mm[:, 1], "--", lw=1.5, label=fit_label)
    ax.set_title("Position Hardware First-Order Fit (interp -> act)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("dY (mm)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    lags = summary["cross_correlation_lags"]
    title = (
        f"Elfin5-Pro Servo Latency ID | Pos total={lags['total_submit_to_act']['lag_ms']:.1f}ms "
        f"(sw={lags['software_submit_to_interp']['lag_ms']:.1f} + "
        f"ctrl={lags['controller_interp_to_cmd']['lag_ms']:.1f} + "
        f"mech={lags['mechanical_cmd_to_act']['lag_ms']:.1f}ms)"
    )
    if ori is not None:
        # 5. 姿态 SO(3) 互相关滞后扫描曲线（RMSE deg vs lag_ms）。
        ax = axes[2, 0]
        for label, key in (
            ("Total (submit->act)", "total"),
            ("Hardware (interp->act)", "hw"),
            ("Controller (interp->cmd)", "ctrl"),
            ("Mechanical (cmd->act)", "mech"),
            ("Software (submit->interp)", "sw"),
        ):
            est_r: LagEstimate = ori["lags"][key]
            ax.plot(
                est_r.lags_ms, est_r.rmse_curve, lw=1.5, label=f"{label}: {est_r.lag_ms:.1f} ms"
            )
        ax.axvline(0.0, color="gray", ls=":", lw=1.0)
        ax.set_title("Orientation Cross-Correlation Lag Alignment (RMSE vs Shift)")
        ax.set_xlabel("Time Lag tau (ms)")
        ax.set_ylabel("SO(3) Rotvec RMSE (deg)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        # 6. 姿态测地角跟踪误差拆分（r_sw / r1 / r2 / r_total）与角速度对照。
        ax = axes[2, 1]
        ax.plot(t, ori["r_total"], lw=1.6, label="r_total = angle(submit, act)")
        ax.plot(t, ori["r_sw"], lw=1.2, label="r_sw = angle(submit, interp)")
        ax.plot(t, ori["r1_ctrl"], lw=1.3, label="r1 = angle(interp, cmd)")
        ax.plot(t, ori["r2_mech"], lw=1.3, label="r2 = angle(cmd, act)")
        ax.set_title("Orientation Geodesic Error Breakdown vs Time")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Geodesic Error (deg)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
        ax3 = ax.twinx()
        ax3.plot(t, ori["ang_speed_deg_s"], ":", color="gray", alpha=0.6, label="ang_speed")
        ax3.set_ylabel("Ang Speed (deg/s)", color="gray")

        rlags = summary["orientation_analysis"]["cross_correlation_lags_deg"]
        title += (
            f"\nRot total={rlags['total_submit_to_act']['lag_ms']:.1f}ms "
            f"(sw={rlags['software_submit_to_interp']['lag_ms']:.1f} + "
            f"ctrl={rlags['controller_interp_to_cmd']['lag_ms']:.1f} + "
            f"mech={rlags['mechanical_cmd_to_act']['lag_ms']:.1f}ms)"
        )

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


__all__ = [
    "FirstOrderFit",
    "LagEstimate",
    "align_quaternion_signs",
    "analyze_trace",
    "estimate_time_lag",
    "fit_first_order_dynamics",
    "geodesic_angle_deg",
    "quaternions_to_rel_rotvec_deg",
    "resample_quaternions",
    "resample_series",
    "save_latency_plot",
    "simulate_first_order",
]
