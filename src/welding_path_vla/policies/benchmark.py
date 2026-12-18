"""本地与远端策略推理延迟分解、RTC 调参指标与可视化终端报告工具。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from welding_path_vla.core.config import TaskConfig
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.open_loop import (
    build_dataset_observation,
    rotation_geodesic_deg,
)
from welding_path_vla.policies.rtc import configure_runtime_rtc, make_rtc_config, resolve_rtc_plan


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """单指标的百分位与均值统计摘要。"""

    count: int
    mean: float
    std: float
    min: float
    p50: float
    p90: float
    p95: float
    p99: float
    max: float


@dataclass(frozen=True, slots=True)
class RTCTuningMetrics:
    """用于调节 ``max_guidance_weight`` 与 ``prefix_attention_schedule`` 的轨迹和引导统计。"""

    chunks: int
    simulated_delay: int
    stride: int
    seam_pos_jump_mean_mm: float | None = None
    seam_pos_jump_p95_mm: float | None = None
    seam_pos_jump_max_mm: float | None = None
    seam_rot_jump_mean_deg: float | None = None
    seam_rot_jump_max_deg: float | None = None
    within_chunk_pos_step_mean_mm: float | None = None
    seam_jump_ratio: float | None = None
    prefix_pos_err_mean_mm: float | None = None
    prefix_pos_err_max_mm: float | None = None
    prefix_rot_err_mean_deg: float | None = None
    pos_jerk_mean_mm: float | None = None
    pos_jerk_p95_mm: float | None = None
    gt_pos_mae_mm: float | None = None
    gt_pos_p95_mm: float | None = None
    gt_rot_mae_deg: float | None = None
    gt_action_mse: float | None = None
    debug_steps: int = 0
    guidance_clip_ratio: float | None = None
    correction_norm_mean: float | None = None
    correction_norm_max: float | None = None
    prefix_err_norm_mean: float | None = None
    prefix_err_norm_max: float | None = None
    correction_to_velocity_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class RTCRecommendation:
    """根据实测延迟与动作块规格推导的 RTC 与队列超参建议。"""

    fps: float
    chunk_size: int
    rtc_mode: str
    rtc_training_max_delay: int
    delay_p50_steps: int
    delay_p90_steps: int
    delay_p95_steps: int
    delay_max_steps: int
    recommended_execution_horizon: int | None
    recommended_queue_threshold: int | None
    feasible: bool
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """单次基准评测的完整结构化结果。"""

    deployment: str
    policy_type: str
    device: str
    rtc_mode: str
    execution_horizon: int
    max_guidance_weight: float
    prefix_attention_schedule: str
    fps: float
    chunk_size: int
    n_action_steps: int
    rtc_supported: bool
    rtc_training_max_delay: int
    observation_source: str
    warmup_iters: int
    num_iters: int
    throughput_hz: float
    e2e_ms: LatencySummary
    # 预热与正式样本独立保存，便于核对首帧编译、偶发抖动和稳态分位数。
    warmup_ms: list[float] = field(default_factory=list)
    samples_ms: list[float] = field(default_factory=list)
    inference_dtype: str | None = None
    parameter_dtypes: list[str] = field(default_factory=list)
    compile_mode: str | None = None
    inference_steps: int | None = None
    remote_stages_ms: dict[str, LatencySummary] = field(default_factory=dict)
    health_ping_ms: LatencySummary | None = None
    request_kb_mean: float | None = None
    response_kb_mean: float | None = None
    peak_vram_mb: float | None = None
    tuning: RTCTuningMetrics | None = None
    recommendation: RTCRecommendation | None = None

    def as_dict(self) -> dict[str, Any]:
        """返回可直接序列化为 JSON 的结果字典。"""
        return asdict(self)


def summarize_series(values: list[float]) -> LatencySummary:
    """对数值序列计算均值、标准差及常用百分位。"""
    if not values:
        return LatencySummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    array = np.asarray(values, dtype=np.float64)
    p50, p90, p95, p99 = np.percentile(array, [50, 90, 95, 99])
    return LatencySummary(
        count=int(array.size),
        mean=float(np.mean(array)),
        std=float(np.std(array)),
        min=float(np.min(array)),
        p50=float(p50),
        p90=float(p90),
        p95=float(p95),
        p99=float(p99),
        max=float(np.max(array)),
    )


def is_jax_runtime(runtime: Any) -> bool:
    """判断本地运行时是否运行在 JAX 设备上，避免混入 PyTorch CUDA 初始化与统计。"""
    device = getattr(runtime, "device", None)
    return device is not None and callable(getattr(device, "memory_stats", None))


def sync_accelerator(runtime: Any) -> None:
    """在本地 PyTorch CUDA 推理前后同步 GPU，避免异步派发低估真实耗时。"""
    if is_jax_runtime(runtime):
        # JAX SLA 运行时在返回 NumPy 动作时已阻塞同步主机，无需触发 PyTorch CUDA。
        return
    device = str(getattr(runtime, "device", ""))
    if not device.startswith("cuda"):
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize(torch.device(device))


def read_peak_vram_mb(runtime: Any) -> float | None:
    """读取本地 CUDA/JAX 设备的峰值显存占用（MB）；非 GPU 或远端返回 ``None``。"""
    if is_jax_runtime(runtime):
        stats = runtime.device.memory_stats()
        if not stats or "peak_bytes_in_use" not in stats:
            return None
        return float(stats["peak_bytes_in_use"]) / (1024.0 * 1024.0)
    device = str(getattr(runtime, "device", ""))
    if not device.startswith("cuda"):
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    return float(torch.cuda.max_memory_allocated(torch.device(device)) / (1024.0 * 1024.0))


def make_synthetic_observations(
    runtime_info: dict[str, Any],
    task: TaskConfig,
    count: int,
    fps: float,
    image_size_override: int | None = None,
) -> list[Observation]:
    """按运行时元数据生成带真实纹理噪声的虚拟观测序列，无需数据集即可测速与测 JPEG 体积。"""
    camera_names = runtime_info.get("camera_names") or ["global", "wrist"]
    side = int(image_size_override or runtime_info.get("image_max_side") or 480)
    state_dim = int(runtime_info.get("state_dim", 13))
    rng = np.random.default_rng(42)
    # 叠加梯度与高频纹理，使 JPEG 压缩率接近真实工业相机画面而非纯黑图像。
    grid = np.linspace(0, 255, side, dtype=np.float32)
    base_pattern = np.stack(
        [
            np.broadcast_to(grid[None, :], (side, side)),
            np.broadcast_to(grid[:, None], (side, side)),
            np.full((side, side), 128.0, dtype=np.float32),
        ],
        axis=-1,
    )
    observations: list[Observation] = []
    for index in range(max(1, count)):
        images: dict[str, np.ndarray] = {}
        for name in camera_names:
            noise = rng.integers(-24, 25, size=(side, side, 3), dtype=np.int16)
            images[name] = np.clip(base_pattern + noise, 0, 255).astype(np.uint8)
        state = np.zeros(state_dim, dtype=np.float64)
        if state_dim >= 13:
            # 沿 X 轴缓慢平移并保持单位四元数，便于验证 RTC 重锚定与连续性。
            state[6] = 0.35 + 0.001 * index
            state[8] = 0.40
            state[9] = 1.0
        observations.append(Observation.from_state(index / fps, images, state, task))
    return observations


def load_dataset_observations(
    dataset_root: Path,
    episode: int,
    max_frames: int,
    *,
    dataset_repo_id: str | None = None,
    video_backend: str = "pyav",
    task_override: str | None = None,
    direction_override: str | None = None,
) -> tuple[list[Observation], np.ndarray]:
    """从本地 LeRobot 数据集读取连续帧观测与世界系真值动作 ``[T, 9]``。"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    repo_id = dataset_repo_id or dataset_root.name
    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=dataset_root,
        episodes=[episode],
        video_backend=video_backend,
    )
    end = min(len(dataset), max_frames)
    observations: list[Observation] = []
    gt_actions: list[np.ndarray] = []
    for row_index in range(end):
        sample = dataset[row_index]
        observations.append(
            build_dataset_observation(
                sample,
                task_override=task_override,
                direction_override=direction_override,
            )
        )
        action = sample["action"]
        action_np = (
            action.detach().cpu().numpy() if hasattr(action, "detach") else np.asarray(action)
        )
        gt_actions.append(np.asarray(action_np, dtype=np.float64))
    return observations, np.stack(gt_actions, axis=0)


def recommend_rtc_params(
    e2e_ms: LatencySummary,
    *,
    fps: float,
    chunk_size: int,
    rtc_mode: str,
    rtc_training_max_delay: int,
) -> RTCRecommendation:
    """结合端到端延迟分位与动作块长度，推导推荐的 ``execution_horizon`` 与 ``queue_threshold``。"""
    delay_p50 = max(1, math.ceil(e2e_ms.p50 / 1000.0 * fps))
    delay_p90 = max(1, math.ceil(e2e_ms.p90 / 1000.0 * fps))
    delay_p95 = max(1, math.ceil(e2e_ms.p95 / 1000.0 * fps))
    delay_max = max(1, math.ceil(e2e_ms.max / 1000.0 * fps))
    notes: list[str] = []

    if rtc_mode == "trained":
        if rtc_training_max_delay <= 0:
            return RTCRecommendation(
                fps=fps,
                chunk_size=chunk_size,
                rtc_mode=rtc_mode,
                rtc_training_max_delay=rtc_training_max_delay,
                delay_p50_steps=delay_p50,
                delay_p90_steps=delay_p90,
                delay_p95_steps=delay_p95,
                delay_max_steps=delay_max,
                recommended_execution_horizon=None,
                recommended_queue_threshold=None,
                feasible=False,
                notes=["Checkpoint has rtc_training_max_delay=0; use --rtc_mode=guided instead."],
            )
        upper = chunk_size - rtc_training_max_delay
        feasible = delay_p95 <= rtc_training_max_delay and rtc_training_max_delay <= upper
        rec_horizon = min(upper, max(rtc_training_max_delay, delay_p95 + 4))
        rec_threshold = min(chunk_size, max(rtc_training_max_delay, rec_horizon + 2))
        if delay_p95 > rtc_training_max_delay:
            notes.append(
                f"P95 delay ({delay_p95} steps) exceeds rtc_training_max_delay="
                f"{rtc_training_max_delay}; chunks will frequently be discarded. "
                "Reduce inference_steps, lower fps, or retrain with larger max_delay."
            )
        elif delay_max > rtc_training_max_delay:
            notes.append(
                f"P95 delay ({delay_p95}) fits max_delay={rtc_training_max_delay}, "
                f"but tail Max delay ({delay_max}) occasionally exceeds it."
            )
        else:
            notes.append(
                f"All observed delays (Max={delay_max}) are within trained range "
                f"[0, {rtc_training_max_delay}]."
            )
        return RTCRecommendation(
            fps=fps,
            chunk_size=chunk_size,
            rtc_mode=rtc_mode,
            rtc_training_max_delay=rtc_training_max_delay,
            delay_p50_steps=delay_p50,
            delay_p90_steps=delay_p90,
            delay_p95_steps=delay_p95,
            delay_max_steps=delay_max,
            recommended_execution_horizon=rec_horizon,
            recommended_queue_threshold=rec_threshold,
            feasible=feasible,
            notes=notes,
        )

    if rtc_mode == "off":
        notes.append(
            "RTC disabled. This estimate excludes guidance cost. Benchmark guided mode separately."
        )
    feasible = delay_p95 < chunk_size - 2
    if feasible:
        rec_horizon = min(chunk_size - 2, max(delay_p95 + 6, delay_max + 2))
        rec_threshold = min(chunk_size, max(rec_horizon + 4, delay_p95 + 10))
        notes.append(
            f"IT-RTC margin: P95 delay={delay_p95} steps, recommended execution_horizon="
            f"{rec_horizon} (overlap {rec_horizon - delay_p95} steps), "
            f"queue_threshold={rec_threshold}."
        )
        if rtc_training_max_delay > 0 and delay_p95 <= rtc_training_max_delay:
            notes.append(
                f"Checkpoint also supports TT-RTC (max_delay={rtc_training_max_delay}); "
                "try --rtc_mode=trained to eliminate guidance backward overhead."
            )
    else:
        rec_horizon = None
        rec_threshold = None
        notes.append(
            f"P95 delay ({delay_p95} steps) approaches or exceeds chunk_size ({chunk_size}); "
            "RTC cannot overlap safely at this fps. Lower inference_steps or use sync mode."
        )
    return RTCRecommendation(
        fps=fps,
        chunk_size=chunk_size,
        rtc_mode=rtc_mode,
        rtc_training_max_delay=rtc_training_max_delay,
        delay_p50_steps=delay_p50,
        delay_p90_steps=delay_p90,
        delay_p95_steps=delay_p95,
        delay_max_steps=delay_max,
        recommended_execution_horizon=rec_horizon,
        recommended_queue_threshold=rec_threshold,
        feasible=feasible,
        notes=notes,
    )


def summarize_debug_tracker(
    policy: Any | None,
    max_guidance_weight: float,
) -> dict[str, Any]:
    """从 LeRobot ``RTCProcessor.tracker`` 汇总引导权重饱和率与梯度修正量。"""
    processor = getattr(policy, "rtc_processor", None)
    if processor is None or not callable(getattr(processor, "get_all_debug_steps", None)):
        return {}
    steps = processor.get_all_debug_steps()
    if not steps:
        return {}
    clipped = 0
    corr_norms: list[float] = []
    err_norms: list[float] = []
    ratios: list[float] = []
    for step in steps:
        weight = getattr(step, "guidance_weight", None)
        if weight is not None:
            weight_val = float(weight.item() if hasattr(weight, "item") else weight)
            if weight_val >= max_guidance_weight - 1e-5:
                clipped += 1
        correction = getattr(step, "correction", None)
        err = getattr(step, "err", None)
        velocity = getattr(step, "v_t", None)
        if correction is not None:
            corr_norm = float(correction.detach().float().norm().item())
            corr_norms.append(corr_norm)
            if velocity is not None and weight is not None:
                vel_norm = float(velocity.detach().float().norm().item())
                weight_val = float(weight.item() if hasattr(weight, "item") else weight)
                ratios.append((weight_val * corr_norm) / max(vel_norm, 1e-8))
        if err is not None:
            err_norms.append(float(err.detach().float().norm().item()))
    return {
        "debug_steps": len(steps),
        "guidance_clip_ratio": clipped / len(steps),
        "correction_norm_mean": float(np.mean(corr_norms)) if corr_norms else None,
        "correction_norm_max": float(np.max(corr_norms)) if corr_norms else None,
        "prefix_err_norm_mean": float(np.mean(err_norms)) if err_norms else None,
        "prefix_err_norm_max": float(np.max(err_norms)) if err_norms else None,
        "correction_to_velocity_ratio": float(np.mean(ratios)) if ratios else None,
    }


def compute_tuning_metrics(
    chunks: list[np.ndarray],
    *,
    simulated_delay: int,
    stride: int,
    gt_actions: np.ndarray | None,
    debug_stats: dict[str, Any],
) -> RTCTuningMetrics:
    """按连续换块拼接执行轨迹，统计边界跳变、前缀对齐误差、加加速度与真值误差。"""
    seam_pos_jumps: list[float] = []
    seam_rot_jumps: list[float] = []
    within_steps: list[float] = []
    prefix_pos_errs: list[float] = []
    prefix_rot_errs: list[float] = []
    stitched: list[np.ndarray] = []

    for idx, chunk in enumerate(chunks):
        # 首块在下一块推理的 delay 期间仍继续执行 [stride : stride + delay]。
        executed = (
            chunk[: stride + simulated_delay]
            if idx == 0
            else chunk[simulated_delay : simulated_delay + stride]
        )
        if len(executed) == 0:
            continue
        if len(executed) > 1:
            step_dists = np.linalg.norm(np.diff(executed[:, :3], axis=0), axis=1) * 1000.0
            within_steps.extend(step_dists.tolist())
        if idx > 0 and stitched:
            prev_chunk = chunks[idx - 1]
            # 交接点跳变: 上一块最后执行步 -> 本块新切换第一步。
            last_executed = stitched[-1][-1]
            first_new = executed[0]
            seam_pos_jumps.append(float(np.linalg.norm(first_new[:3] - last_executed[:3]) * 1000.0))
            if last_executed.shape[-1] >= 9 and first_new.shape[-1] >= 9:
                seam_rot_jumps.append(
                    float(rotation_geodesic_deg(last_executed[None, 3:9], first_new[None, 3:9])[0])
                )
            # 前缀对齐误差: 比较上一块剩余前缀与本块前 [0:delay] 步的偏差。
            prev_leftover = prev_chunk[stride:]
            overlap = min(simulated_delay, len(prev_leftover), len(chunk))
            if overlap > 0:
                pos_err = np.linalg.norm(chunk[:overlap, :3] - prev_leftover[:overlap, :3], axis=1)
                prefix_pos_errs.extend((pos_err * 1000.0).tolist())
                if chunk.shape[-1] >= 9 and prev_leftover.shape[-1] >= 9:
                    rot_err = rotation_geodesic_deg(
                        chunk[:overlap, 3:9], prev_leftover[:overlap, 3:9]
                    )
                    prefix_rot_errs.extend(rot_err.tolist())
        stitched.append(executed)

    trajectory = (
        np.concatenate(stitched, axis=0) if stitched else np.zeros((0, 9), dtype=np.float64)
    )
    pos_jerk_mean = pos_jerk_p95 = None
    if len(trajectory) >= 3:
        accel = np.diff(trajectory[:, :3], n=2, axis=0)
        jerk_mm = np.linalg.norm(accel, axis=1) * 1000.0
        pos_jerk_mean = float(np.mean(jerk_mm))
        pos_jerk_p95 = float(np.percentile(jerk_mm, 95))

    within_mean = float(np.mean(within_steps)) if within_steps else None
    seam_mean = float(np.mean(seam_pos_jumps)) if seam_pos_jumps else None
    seam_ratio = (
        seam_mean / within_mean
        if seam_mean is not None and within_mean is not None and within_mean > 1e-6
        else None
    )

    gt_pos_mae = gt_pos_p95 = gt_rot_mae = gt_mse = None
    if gt_actions is not None and len(trajectory) > 0:
        valid = min(len(trajectory), len(gt_actions))
        pred_v = trajectory[:valid]
        gt_v = gt_actions[:valid]
        pos_err_mm = np.linalg.norm(pred_v[:, :3] - gt_v[:, :3], axis=1) * 1000.0
        gt_pos_mae = float(np.mean(pos_err_mm))
        gt_pos_p95 = float(np.percentile(pos_err_mm, 95))
        if pred_v.shape[-1] >= 9 and gt_v.shape[-1] >= 9:
            gt_rot_mae = float(np.mean(rotation_geodesic_deg(pred_v[:, 3:9], gt_v[:, 3:9])))
        dims = min(pred_v.shape[-1], gt_v.shape[-1])
        gt_mse = float(np.mean((pred_v[:, :dims] - gt_v[:, :dims]) ** 2))

    return RTCTuningMetrics(
        chunks=len(chunks),
        simulated_delay=simulated_delay,
        stride=stride,
        seam_pos_jump_mean_mm=seam_mean,
        seam_pos_jump_p95_mm=(float(np.percentile(seam_pos_jumps, 95)) if seam_pos_jumps else None),
        seam_pos_jump_max_mm=float(np.max(seam_pos_jumps)) if seam_pos_jumps else None,
        seam_rot_jump_mean_deg=float(np.mean(seam_rot_jumps)) if seam_rot_jumps else None,
        seam_rot_jump_max_deg=float(np.max(seam_rot_jumps)) if seam_rot_jumps else None,
        within_chunk_pos_step_mean_mm=within_mean,
        seam_jump_ratio=seam_ratio,
        prefix_pos_err_mean_mm=float(np.mean(prefix_pos_errs)) if prefix_pos_errs else None,
        prefix_pos_err_max_mm=float(np.max(prefix_pos_errs)) if prefix_pos_errs else None,
        prefix_rot_err_mean_deg=float(np.mean(prefix_rot_errs)) if prefix_rot_errs else None,
        pos_jerk_mean_mm=pos_jerk_mean,
        pos_jerk_p95_mm=pos_jerk_p95,
        gt_pos_mae_mm=gt_pos_mae,
        gt_pos_p95_mm=gt_pos_p95,
        gt_rot_mae_deg=gt_rot_mae,
        gt_action_mse=gt_mse,
        debug_steps=int(debug_stats.get("debug_steps", 0)),
        guidance_clip_ratio=debug_stats.get("guidance_clip_ratio"),
        correction_norm_mean=debug_stats.get("correction_norm_mean"),
        correction_norm_max=debug_stats.get("correction_norm_max"),
        prefix_err_norm_mean=debug_stats.get("prefix_err_norm_mean"),
        prefix_err_norm_max=debug_stats.get("prefix_err_norm_max"),
        correction_to_velocity_ratio=debug_stats.get("correction_to_velocity_ratio"),
    )


def measure_health_ping(runtime: Any, count: int = 5) -> LatencySummary | None:
    """测量远端服务 ``GET /health`` 空载基准往返延时，用于区分空载 RTT 与传图耗时。"""
    fetch_health = getattr(runtime, "fetch_health", None)
    if not callable(fetch_health):
        return None
    samples: list[float] = []
    for _ in range(max(1, count)):
        started = perf_counter()
        fetch_health()
        samples.append((perf_counter() - started) * 1000.0)
    return summarize_series(samples)


def run_benchmark(
    runtime: Any,
    observations: list[Observation],
    *,
    rtc_mode: str = "off",
    execution_horizon: int = 12,
    max_guidance_weight: float = 10.0,
    prefix_attention_schedule: str = "EXP",
    fps: float = 30.0,
    warmup_iters: int = 3,
    num_iters: int = 20,
    simulated_delay: int | None = None,
    stride: int | None = None,
    gt_actions: np.ndarray | None = None,
    observation_source: str = "synthetic",
    track_rtc_debug: bool = True,
    compile_mode: str | None = None,
    seed: int | None = 0,
) -> BenchmarkResult:
    """在本地或远端运行时上执行完整预热、分阶段计时采样与 RTC 调参指标采集。"""
    if num_iters < 1 or warmup_iters < 0 or fps <= 0 or not observations:
        raise ValueError(
            "Require observations, positive num_iters and fps, and nonnegative warmup_iters"
        )
    info = runtime.runtime_info()
    is_remote = hasattr(runtime, "last_timing")
    chunk_size = int(info.get("chunk_size", 30))
    n_action_steps = int(info.get("n_action_steps", 8))
    max_delay = int(info.get("rtc_training_max_delay", 0))
    rtc_supported = bool(info.get("rtc_supported", False))

    jax_local = not is_remote and is_jax_runtime(runtime)
    plan = resolve_rtc_plan(
        None,
        mode=rtc_mode,
        execution_horizon=execution_horizon,
        queue_threshold=max(execution_horizon, max_delay, 1),
        max_guidance_weight=max_guidance_weight,
        prefix_attention_schedule=prefix_attention_schedule,
    )
    if plan.enabled:
        rtc_config = make_rtc_config(
            plan.mode, execution_horizon, max_guidance_weight, prefix_attention_schedule
        )
        if plan.mode == "guided" and track_rtc_debug and not is_remote:
            rtc_config.debug = True
            rtc_config.debug_maxlen = max(200, num_iters * 20)
        plan = type(plan)(plan.mode, rtc_config, plan.queue_threshold, explicit=True)
        configure_runtime_rtc(runtime, plan)

    runtime.reset()
    health_ping = measure_health_ping(runtime) if is_remote else None

    device_name = str(info.get("device", getattr(runtime, "device", "unknown")))

    # 预热阶段同时覆盖无前缀与带前缀图，并用于估算默认 simulated_delay。
    warmup_latencies: list[float] = []
    warmup_prev_abs: Any = None
    warmup_prev_orig: Any = None
    # 固定模拟延迟时，预热也使用正式值，避免按 Python 整数特化后在首个带前缀样本重编译。
    warmup_delay = 1 if (plan.enabled and (not plan.trained or max_delay >= 1)) else 0
    if simulated_delay is not None:
        warmup_delay = max(0, int(simulated_delay))
    for idx in range(max(0, warmup_iters)):
        obs = observations[idx % len(observations)]
        sync_accelerator(runtime)
        started = perf_counter()
        if plan.enabled:
            orig, abs_chunk = runtime.predict_rtc_chunk(
                obs,
                prev_abs=warmup_prev_abs,
                prev_orig=warmup_prev_orig,
                inference_delay=0 if warmup_prev_abs is None else warmup_delay,
                execution_horizon=execution_horizon,
            )
            warmup_prev_orig, warmup_prev_abs = orig, abs_chunk
        else:
            runtime.predict_absolute_chunk(obs)
        sync_accelerator(runtime)
        warmup_latencies.append((perf_counter() - started) * 1000.0)

    # 正式测量从干净的策略队列和历史开始，显存峰值不计入编译临时张量。
    runtime.reset()
    if seed is not None:
        seed_fn = getattr(runtime, "seed_inference", None)
        if callable(seed_fn):
            seed_fn(seed)
        if not jax_local:
            try:
                import torch

                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            except ImportError:
                pass

    if not is_remote and not jax_local and device_name.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(torch.device(device_name))
    # 清除预热期 debug tracker 数据，保证统计只来自正式测试轮次。
    policy = getattr(runtime, "policy", None)
    processor = getattr(policy, "rtc_processor", None)
    if processor is not None and callable(getattr(processor, "reset_tracker", None)):
        processor.reset_tracker()

    if simulated_delay is not None:
        effective_delay = max(0, int(simulated_delay))
    elif plan.enabled and warmup_latencies:
        # 首次无前缀且可能触发编译，优先使用后续带前缀的耗时。
        guided_times = warmup_latencies[1:] or warmup_latencies
        estimated = max(1, math.ceil(float(np.median(guided_times)) / 1000.0 * fps))
        cap = max_delay if plan.trained else max(1, execution_horizon - 1)
        effective_delay = min(estimated, cap)
    else:
        effective_delay = 0

    effective_stride = (
        int(stride)
        if stride is not None
        else (
            max(1, min(n_action_steps, chunk_size - effective_delay))
            if plan.enabled
            else n_action_steps
        )
    )

    if not 1 <= effective_stride <= (chunk_size if plan.enabled else n_action_steps):
        raise ValueError("stride exceeds available actions or is not positive")
    if plan.enabled and (effective_delay < 0 or effective_stride + effective_delay > chunk_size):
        raise ValueError("RTC stride and delay must fit in one chunk")
    # 回放不能从末帧绕回首帧，否则换块跳变和真值误差会失去时间对齐。
    if gt_actions is not None:
        available = min(len(observations), len(gt_actions))
        full_chunks = (available - (effective_delay if plan.enabled else 0)) // effective_stride
        if full_chunks < 1:
            raise ValueError("Episode too short for a complete benchmark stride")
        num_iters = min(num_iters, full_chunks)

    e2e_samples: list[float] = []
    stage_buckets: dict[str, list[float]] = {
        "client_encode_ms": [],
        "network_ms": [],
        "server_decode_ms": [],
        "server_lock_wait_ms": [],
        "server_infer_ms": [],
        "server_pack_ms": [],
        "client_decode_ms": [],
    }
    req_bytes_list: list[float] = []
    resp_bytes_list: list[float] = []
    predicted_chunks: list[np.ndarray] = []

    prev_abs: Any = None
    prev_orig: Any = None
    cursor = 0
    for idx in range(num_iters):
        obs = observations[cursor % len(observations)]
        sync_accelerator(runtime)
        started = perf_counter()
        if plan.enabled:
            cur_delay = 0 if idx == 0 else effective_delay
            orig, abs_chunk = runtime.predict_rtc_chunk(
                obs,
                prev_abs=prev_abs,
                prev_orig=prev_orig,
                inference_delay=cur_delay,
                execution_horizon=execution_horizon,
            )
            sync_accelerator(runtime)
            elapsed_ms = (perf_counter() - started) * 1000.0
            abs_np = (
                abs_chunk.detach().cpu().numpy()
                if hasattr(abs_chunk, "detach")
                else np.asarray(abs_chunk)
            )
            predicted_chunks.append(np.asarray(abs_np, dtype=np.float64))
            # 模拟执行 effective_stride 步后，将余下未执行前缀传给下一次 RTC 预测。
            if hasattr(abs_chunk, "__getitem__") and len(abs_chunk) > effective_stride:
                prev_abs = abs_chunk[effective_stride:]
                prev_orig = orig[effective_stride:]
            else:
                prev_abs = None
                prev_orig = None
        else:
            abs_chunk = runtime.predict_absolute_chunk(obs)
            sync_accelerator(runtime)
            elapsed_ms = (perf_counter() - started) * 1000.0
            predicted_chunks.append(np.asarray(abs_chunk, dtype=np.float64))
        if not np.isfinite(predicted_chunks[-1]).all():
            raise ValueError(f"Non-finite action in benchmark iteration {idx}")
        e2e_samples.append(elapsed_ms)
        if is_remote and runtime.last_timing:
            timing = runtime.last_timing
            for key, bucket in stage_buckets.items():
                bucket.append(float(timing.get(key, 0.0)))
            req_bytes_list.append(float(timing.get("request_bytes", 0.0)))
            resp_bytes_list.append(float(timing.get("response_bytes", 0.0)))
        cursor += effective_stride

    e2e_summary = summarize_series(e2e_samples)
    throughput = 1000.0 / e2e_summary.mean if e2e_summary.mean > 0 else 0.0
    remote_stages = (
        {key: summarize_series(values) for key, values in stage_buckets.items() if values}
        if is_remote
        else {}
    )
    debug_stats = (
        summarize_debug_tracker(policy, max_guidance_weight)
        if plan.mode == "guided" and not is_remote
        else {}
    )
    tuning = compute_tuning_metrics(
        predicted_chunks,
        simulated_delay=effective_delay if plan.enabled else 0,
        stride=effective_stride,
        gt_actions=gt_actions,
        debug_stats=debug_stats,
    )
    recommendation = recommend_rtc_params(
        e2e_summary,
        fps=fps,
        chunk_size=chunk_size,
        rtc_mode=plan.mode,
        rtc_training_max_delay=max_delay,
    )
    # 区分用户请求的精度与权重实际类型，避免将混合权重误报为全 FP32。
    parameters = getattr(policy, "parameters", None)
    dtypes = sorted({str(p.dtype) for p in parameters()}) if callable(parameters) else []
    policy_config = getattr(policy, "config", None)
    return BenchmarkResult(
        deployment="remote" if is_remote else "local",
        policy_type=str(info.get("policy_type", "unknown")),
        device=device_name,
        rtc_mode=plan.mode,
        execution_horizon=execution_horizon,
        max_guidance_weight=max_guidance_weight,
        prefix_attention_schedule=prefix_attention_schedule.upper(),
        fps=fps,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        rtc_supported=rtc_supported,
        rtc_training_max_delay=max_delay,
        observation_source=observation_source,
        warmup_iters=warmup_iters,
        num_iters=num_iters,
        throughput_hz=throughput,
        e2e_ms=e2e_summary,
        warmup_ms=warmup_latencies,
        samples_ms=e2e_samples,
        inference_dtype=info.get("inference_dtype"),
        parameter_dtypes=dtypes,
        compile_mode=compile_mode,
        inference_steps=getattr(
            policy_config, "num_steps", getattr(policy_config, "num_inference_steps", None)
        ),
        remote_stages_ms=remote_stages,
        health_ping_ms=health_ping,
        request_kb_mean=float(np.mean(req_bytes_list)) / 1024.0 if req_bytes_list else None,
        response_kb_mean=float(np.mean(resp_bytes_list)) / 1024.0 if resp_bytes_list else None,
        peak_vram_mb=read_peak_vram_mb(runtime) if not is_remote else None,
        tuning=tuning,
        recommendation=recommendation,
    )


def format_optional(value: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    """格式化可选浮点指标，缺失时统一显示 ``-``。"""
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:{fmt}}{suffix}"


def format_benchmark_report(
    result: BenchmarkResult,
    sweep_results: list[BenchmarkResult] | None = None,
) -> str:
    """生成清晰对齐、适合终端直接查阅的中文性能与 RTC 调参报告。"""
    bar = "=" * 86
    thin = "-" * 86
    lines: list[str] = [
        bar,
        "  VLA 推理延迟与 RTC 调参基准报告 (Inference & RTC Benchmark Report)",
        bar,
        f"  部署方式     : {result.deployment.upper()}  |  策略: {result.policy_type}  |  "
        f"设备: {result.device}",
        f"  动作块规格   : chunk_size={result.chunk_size}, n_action_steps={result.n_action_steps}, "
        f"目标频率={result.fps:.1f} Hz",
        f"  RTC 能力     : IT-RTC(guided)={'YES' if result.rtc_supported else 'NO'}, "
        f"TT-RTC(trained) max_delay={result.rtc_training_max_delay}",
        f"  当前评测模式 : rtc_mode={result.rtc_mode}  |  horizon={result.execution_horizon}, "
        f"weight={result.max_guidance_weight}, schedule={result.prefix_attention_schedule}",
        f"  观测与采样   : source={result.observation_source}, "
        f"warmup={result.warmup_iters}, iters={result.num_iters}",
    ]
    if result.parameter_dtypes:
        lines.append(
            f"  Parameters: {', '.join(result.parameter_dtypes)} | "
            f"compile: {result.compile_mode or 'off'} | steps: {result.inference_steps}"
        )
    if result.peak_vram_mb is not None:
        lines.append(f"  峰值显存     : {result.peak_vram_mb:.1f} MB")

    # 1. 端到端或分阶段耗时表
    lines.extend(["", "[1] 延迟统计与阶段分解 (单位: ms)", thin])
    if result.deployment == "remote" and result.remote_stages_ms:
        lines.append(
            f"  {'Stage':<30} {'Mean':>8} {'P50':>8} {'P90':>8} {'P95':>8} {'Max':>8} {'Share':>7}"
        )
        lines.append(f"  {thin}")
        stage_labels = [
            ("client_encode_ms", "1. Client Encode (Resize+JPG)"),
            ("network_ms", "2. Network Transfer (Up+Down)"),
            ("server_decode_ms", "3. Server Decode (Unpack+JPG)"),
            ("server_lock_wait_ms", "4. Server Lock Wait"),
            ("server_infer_ms", "5. Server Inference (Model)"),
            ("server_pack_ms", "6. Server Pack Response"),
            ("client_decode_ms", "7. Client Decode Response"),
        ]
        total_mean = max(result.e2e_ms.mean, 1e-6)
        for key, label in stage_labels:
            stat = result.remote_stages_ms.get(key)
            if stat is None:
                continue
            share = stat.mean / total_mean * 100.0
            lines.append(
                f"  {label:<30} {stat.mean:8.2f} {stat.p50:8.2f} {stat.p90:8.2f} "
                f"{stat.p95:8.2f} {stat.max:8.2f} {share:6.1f}%"
            )
        lines.append(f"  {thin}")
        e2e = result.e2e_ms
        lines.append(
            f"  {'Total End-to-End (E2E)':<30} {e2e.mean:8.2f} {e2e.p50:8.2f} {e2e.p90:8.2f} "
            f"{e2e.p95:8.2f} {e2e.max:8.2f} {'100.0%':>7}"
        )
        extra_bits = [f"吞吐量: {result.throughput_hz:.2f} chunks/s"]
        if result.request_kb_mean is not None and result.response_kb_mean is not None:
            extra_bits.append(
                f"载荷: 上行 {result.request_kb_mean:.1f} KB / "
                f"下行 {result.response_kb_mean:.1f} KB"
            )
        if result.health_ping_ms is not None:
            extra_bits.append(f"/health 空载 RTT P50: {result.health_ping_ms.p50:.2f} ms")
        lines.append("  " + "  |  ".join(extra_bits))
    else:
        e2e = result.e2e_ms
        lines.append(
            f"  {'Metric':<20} {'Mean':>8} {'Std':>8} {'Min':>8} {'P50':>8} "
            f"{'P90':>8} {'P95':>8} {'P99':>8} {'Max':>8}"
        )
        lines.append(f"  {thin}")
        lines.append(
            f"  {'Policy call (ms)':<20} {e2e.mean:8.2f} {e2e.std:8.2f} {e2e.min:8.2f} "
            f"{e2e.p50:8.2f} {e2e.p90:8.2f} {e2e.p95:8.2f} {e2e.p99:8.2f} {e2e.max:8.2f}"
        )
        lines.append(f"  吞吐量: {result.throughput_hz:.2f} chunks/s")
        lines.append(
            "  In-memory observation to CPU actions. Excludes video decoding and robot I/O."
        )
        if result.warmup_ms:
            lines.append(f"  First warmup call: {result.warmup_ms[0]:.2f} ms")

    # 2. RTC 延迟步数与自动推荐配置
    rec = result.recommendation
    if rec is not None:
        lines.extend(["", f"[2] {rec.fps:.0f} Hz 延迟步数映射与 RTC 推荐参数", thin])
        lines.append(
            f"  实测延迟步数 : P50={rec.delay_p50_steps} 步 | P90={rec.delay_p90_steps} 步 | "
            f"P95={rec.delay_p95_steps} 步 | Max={rec.delay_max_steps} 步  "
            f"(chunk_size={rec.chunk_size})"
        )
        status = "FEASIBLE" if rec.feasible else "WARNING"
        lines.append(
            f"  推荐超参     : [{status}] execution_horizon={rec.recommended_execution_horizon}, "
            f"queue_threshold={rec.recommended_queue_threshold}"
        )
        for note in rec.notes:
            lines.append(f"  建议说明     : {note}")

    # 3. RTC 调参指标 (max_guidance_weight / prefix_attention_schedule)
    tuning = result.tuning
    if tuning is not None:
        lines.extend(
            [
                "",
                "[3] 轨迹连续性与 RTC 引导诊断 (用于调 max_guidance_weight / schedule)",
                thin,
            ]
        )
        lines.append(
            f"  模拟换块配置 : chunks={tuning.chunks}, "
            f"simulated_delay={tuning.simulated_delay} 步, stride={tuning.stride} 步"
        )
        seam_mean_s = format_optional(tuning.seam_pos_jump_mean_mm, ".3f", " mm")
        seam_p95_s = format_optional(tuning.seam_pos_jump_p95_mm, ".3f", " mm")
        seam_max_s = format_optional(tuning.seam_pos_jump_max_mm, ".3f", " mm")
        within_s = format_optional(tuning.within_chunk_pos_step_mean_mm, ".3f", " mm")
        ratio_s = format_optional(tuning.seam_jump_ratio, ".2f", "x")
        lines.append(
            f"  换块位置跳变 : Mean={seam_mean_s} | P95={seam_p95_s} | Max={seam_max_s}  "
            f"(块内步长={within_s}, 跳变比={ratio_s})"
        )
        rot_mean_s = format_optional(tuning.seam_rot_jump_mean_deg, ".3f", " deg")
        rot_max_s = format_optional(tuning.seam_rot_jump_max_deg, ".3f", " deg")
        lines.append(f"  换块姿态跳变 : Mean={rot_mean_s} | Max={rot_max_s}")
        pref_mean_s = format_optional(tuning.prefix_pos_err_mean_mm, ".3f", " mm")
        pref_max_s = format_optional(tuning.prefix_pos_err_max_mm, ".3f", " mm")
        pref_rot_s = format_optional(tuning.prefix_rot_err_mean_deg, ".3f", " deg")
        lines.append(
            f"  前缀对齐误差 : Pos Mean={pref_mean_s} | Pos Max={pref_max_s} | "
            f"Rot Mean={pref_rot_s}"
        )
        lines.append(
            f"  轨迹平滑度   : Pos Accel(二阶差分) Mean="
            f"{format_optional(tuning.pos_jerk_mean_mm, '.3f', ' mm')} | "
            f"P95={format_optional(tuning.pos_jerk_p95_mm, '.3f', ' mm')}"
        )
        if tuning.gt_pos_mae_mm is not None:
            lines.append(
                f"  数据集真值误差: Pos MAE={tuning.gt_pos_mae_mm:.3f} mm (P95="
                f"{format_optional(tuning.gt_pos_p95_mm, '.3f', ' mm')}) | "
                f"Rot MAE={format_optional(tuning.gt_rot_mae_deg, '.3f', ' deg')} | "
                f"Action MSE={format_optional(tuning.gt_action_mse, '.5f')}"
            )
        if tuning.debug_steps > 0:
            clip_pct = (
                tuning.guidance_clip_ratio * 100.0
                if tuning.guidance_clip_ratio is not None
                else None
            )
            lines.append(
                f"  引导梯度诊断 : tracked={tuning.debug_steps} steps | "
                f"Weight Clip={format_optional(clip_pct, '.1f', '%')} | "
                f"Corr/Vel={format_optional(tuning.correction_to_velocity_ratio, '.3f')} | "
                f"||Corr|| Mean={format_optional(tuning.correction_norm_mean, '.3f')} "
                f"(Max={format_optional(tuning.correction_norm_max, '.3f')})"
            )

    # 4. 多组参数 Sweep 横向对比表
    if sweep_results and len(sweep_results) > 1:
        lines.extend(["", "[4] max_guidance_weight / prefix_attention_schedule 扫描对比", thin])
        lines.append(
            f"  {'Schedule':<8} {'Weight':>6} {'E2E P50':>8} {'Seam mm':>8} "
            f"{'Ratio':>6} {'Pref mm':>8} {'Accel':>7} {'GT MAE':>8} {'Clip%':>6} {'C/V':>6}"
        )
        lines.append(f"  {thin}")
        for item in sweep_results:
            t = item.tuning
            clip = (
                t.guidance_clip_ratio * 100.0
                if t is not None and t.guidance_clip_ratio is not None
                else None
            )
            lines.append(
                f"  {item.prefix_attention_schedule:<8} {item.max_guidance_weight:6.1f} "
                f"{item.e2e_ms.p50:8.2f} "
                f"{format_optional(t.seam_pos_jump_mean_mm if t else None, '.3f'):>8} "
                f"{format_optional(t.seam_jump_ratio if t else None, '.2f', 'x'):>6} "
                f"{format_optional(t.prefix_pos_err_mean_mm if t else None, '.3f'):>8} "
                f"{format_optional(t.pos_jerk_mean_mm if t else None, '.3f'):>7} "
                f"{format_optional(t.gt_pos_mae_mm if t else None, '.3f'):>8} "
                f"{format_optional(clip, '.1f'):>6} "
                f"{format_optional(t.correction_to_velocity_ratio if t else None, '.2f'):>6}"
            )
        lines.append(
            "  读表建议: 优先选 Seam mm 与 Ratio 接近 1.0x、Pref mm 低、Accel 无飙升且 "
            "GT MAE 稳定、C/V 适中(<1.5) 的组合。"
        )

    lines.append(bar)
    return "\n".join(lines)


__all__ = [
    "BenchmarkResult",
    "LatencySummary",
    "RTCRecommendation",
    "RTCTuningMetrics",
    "compute_tuning_metrics",
    "format_benchmark_report",
    "load_dataset_observations",
    "make_synthetic_observations",
    "recommend_rtc_params",
    "run_benchmark",
    "summarize_series",
]
