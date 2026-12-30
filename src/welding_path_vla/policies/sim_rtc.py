"""仿真部署端的异步推理延迟（Sim-RTC）、远端图传压缩与真机伺服滞后模型。

本模块在不污染仿真数据采集环境 ``WeldingEnv`` 的前提下，将真机执行链路的三类关键
动态特性引入闭环仿真部署测试：
  1. 策略端到端推理延迟 ``Δt_infer`` 与异步 ``ActionQueue`` / RTC 前缀重锚定融合；
  2. 远端 ``serve_policy`` 的长边缩放 + JPEG 压缩伪影（可选）；
  3. 华沿 CPS ``ServoP(lookahead=50 ms)`` 的指数平滑前瞻跟踪滞后与 Base 软围栏检测。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from lerobot.policies.rtc import ActionQueue, LatencyTracker
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from scipy.spatial.transform import Rotation, Slerp

from welding_path_vla.core.config import DeploymentConfig
from welding_path_vla.core.domain import Pose
from welding_path_vla.core.geometry import (
    matrix_to_quaternion,
    quaternion_to_matrix,
    rotation_from_6d_rows,
    rotation_to_6d_rows,
)
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.remote import (
    DEFAULT_JPEG_QUALITY,
    decode_rgb_jpeg,
    detect_image_max_side,
    encode_rgb_jpeg,
)
from welding_path_vla.policies.rtc import configure_runtime_rtc, resolve_rtc_plan
from welding_path_vla.robot.cps_servo import is_within_base_fence


def apply_remote_jpeg_compression(
    observation: Observation,
    max_side: int | None,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> Observation:
    """复现远端 ``serve_policy`` 客户端缩放 + JPEG 有损编解码对图像的影响。"""
    compressed = {
        name: decode_rgb_jpeg(encode_rgb_jpeg(image, max_side=max_side, quality=quality))
        for name, image in observation.images.items()
    }
    return Observation(
        timestamp=observation.timestamp,
        images=compressed,
        state=observation.state,
        instruction=observation.instruction,
        direction=observation.direction,
        welding_speed_mps=observation.welding_speed_mps,
        work_angle_deg=observation.work_angle_deg,
        travel_angle_deg=observation.travel_angle_deg,
        tool_roll_deg=observation.tool_roll_deg,
    )


def pose_within_real_base_fence(
    pose: Pose,
    base_rotation: np.ndarray,
    base_position: np.ndarray,
) -> bool:
    """检查世界系 TCP 目标位姿是否满足真机 Elfin Base 坐标系软围栏。"""
    position_mm = 1000.0 * (base_rotation.T @ (pose.position - base_position))
    return is_within_base_fence(position_mm)


@dataclass
class ServoLagFilter:
    """以连续一阶前瞻平滑模拟真机 ``CPS ServoP(lookahead)`` 的稳态跟踪滞后。

    在匀速斜坡目标下，``alpha = 1 - exp(-dt / lookahead_s)`` 的稳态滞后时间恰好等于
    ``lookahead_s``（50 ms 下 40 mm/s 接近滞后 2.0 mm，10 mm/s 跟踪滞后 0.5 mm），
    与真机实测 ``servo_lag_mm`` 高度吻合。
    """

    lookahead_s: float
    step_dt_s: float
    current_pose: Pose | None = None

    def reset(self, initial_pose: Pose) -> None:
        """用当前实测 TCP 位姿初始化伺服滞后状态。"""
        self.current_pose = Pose(
            initial_pose.position.copy(), initial_pose.quaternion_wxyz.copy()
        )

    def apply(self, target_pose: Pose) -> Pose:
        """返回经伺服前瞻平滑后的实际下发位姿；``lookahead_s <= 0`` 时原样透传。"""
        if self.lookahead_s <= 0.0:
            return target_pose
        if self.current_pose is None:
            self.reset(target_pose)
            return target_pose
        alpha = float(1.0 - math.exp(-self.step_dt_s / self.lookahead_s))
        pos = (1.0 - alpha) * self.current_pose.position + alpha * target_pose.position
        rot_cur = Rotation.from_matrix(quaternion_to_matrix(self.current_pose.quaternion_wxyz))
        rot_tgt = Rotation.from_matrix(quaternion_to_matrix(target_pose.quaternion_wxyz))
        rot_next = Slerp([0.0, 1.0], Rotation.concatenate([rot_cur, rot_tgt]))([alpha])[0]
        next_pose = Pose(pos, matrix_to_quaternion(rot_next.as_matrix()))
        self.current_pose = next_pose
        return next_pose


@dataclass
class LatencyProfileSampler:
    """按固定步数或实测延迟分布采样每块推理耗时与延迟步数。"""

    mode: str
    step_period_s: float
    fixed_delay_steps: int = 0
    samples_s: np.ndarray | None = None
    mean_s: float = 0.0
    std_s: float = 0.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    @classmethod
    def from_config(
        cls,
        deployment: DeploymentConfig,
        fps: float,
        seed: int,
        measured_samples_s: list[float] | None = None,
    ) -> LatencyProfileSampler:
        """依据部署配置、可选 JSON 延迟档案或启动预热测速样本构建采样器。"""
        step_period_s = 1.0 / fps
        rng = np.random.default_rng(seed)
        if deployment.sim_delay_mode == "fixed":
            return cls(
                mode="fixed",
                step_period_s=step_period_s,
                fixed_delay_steps=deployment.sim_delay_steps,
                rng=rng,
            )
        if deployment.sim_delay_mode == "profile":
            samples = cls.load_profile_samples(deployment.sim_latency_profile, measured_samples_s)
            if samples is not None and len(samples) > 0:
                return cls(
                    mode="profile",
                    step_period_s=step_period_s,
                    samples_s=np.asarray(samples, dtype=np.float64),
                    mean_s=float(np.mean(samples)),
                    std_s=float(np.std(samples)),
                    rng=rng,
                )
        return cls(mode="off", step_period_s=step_period_s, fixed_delay_steps=0, rng=rng)

    @staticmethod
    def load_profile_samples(
        profile_path: str | None,
        fallback_samples_s: list[float] | None,
    ) -> list[float] | None:
        """解析 ``benchmark_inference.py`` 导出的延迟档案，缺省使用在线预热测速样本。"""
        if not profile_path:
            return fallback_samples_s
        data = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        # 兼容 benchmark_inference JSON 的总耗时列表或 p50/p95 汇总字段。
        if isinstance(data, dict):
            for key in ("total_latencies_ms", "latencies_ms", "samples_ms"):
                values = data.get(key)
                if isinstance(values, list) and values:
                    return [float(v) / 1000.0 for v in values]
            total = data.get("total_ms") or data.get("latency_ms")
            if isinstance(total, dict) and "p50" in total:
                p50 = float(total["p50"]) / 1000.0
                p95 = float(total.get("p95", total["p50"])) / 1000.0
                sigma = max(0.0, (p95 - p50) / 1.645)
                rng = np.random.default_rng(20261227)
                return np.clip(rng.normal(p50, sigma, size=64), 0.001, p95 * 1.3).tolist()
        return fallback_samples_s

    def sample_elapsed_s(self) -> float:
        """采样本次动作块推理的端到端耗时（秒）。"""
        if self.mode == "fixed":
            return self.fixed_delay_steps * self.step_period_s
        if self.mode == "profile" and self.samples_s is not None and len(self.samples_s) > 0:
            return float(self.samples_s[int(self.rng.integers(0, len(self.samples_s)))])
        return 0.0


@dataclass
class PendingSimChunk:
    """仿真后台正在推理的异步动作块快照。"""

    original: torch.Tensor
    absolute: torch.Tensor
    idx_before: int
    estimated_delay: int
    ready_step: int
    infer_ms: float


def compute_chunk_seam_jump(
    absolute: torch.Tensor,
    delay: int,
) -> tuple[float | None, float | None, float | None]:
    """计算动作块交接点 ``delay - 1 -> delay`` 的平移跳变、有符号回拉与姿态跳变。"""
    if delay <= 0 or len(absolute) <= delay:
        return None, None, None
    chunk = absolute[: delay + 1].detach().cpu().numpy().astype(np.float64)
    pos = chunk[:, :3]
    step_vec = pos[delay] - pos[delay - 1]
    jump_mm = float(np.linalg.norm(step_vec) * 1000.0)
    signed_mm = None
    if delay >= 2:
        prefix_dir = pos[delay - 1] - pos[0]
        norm = float(np.linalg.norm(prefix_dir))
        if norm > 1e-6:
            signed_mm = float(np.dot(step_vec, prefix_dir / norm) * 1000.0)
    rot_jump_deg = None
    if chunk.shape[-1] >= 9:
        rotations = rotation_from_6d_rows(chunk[:, 3:9])
        rel = rotations[delay - 1].T @ rotations[delay]
        rot_jump_deg = float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))))
    return jump_mm, signed_mm, rot_jump_deg


class SimRTCDriver:
    """确定性仿真异步 RTC 驱动器，复现真机 ``ActionQueue``、延迟与换块交接逻辑。"""

    def __init__(
        self,
        runtime: Any,
        deployment: DeploymentConfig,
        fps: float,
        seed: int,
    ) -> None:
        self.runtime = runtime
        self.deployment = deployment
        self.fps = float(fps)
        self.step_period_s = 1.0 / self.fps
        self.seed = seed
        self.simulate_remote_jpeg = bool(deployment.simulate_remote_jpeg)
        policy_cfg = getattr(getattr(runtime, "policy", None), "config", None)
        self.jpeg_max_side = deployment.remote_image_size or (
            detect_image_max_side(policy_cfg) if policy_cfg is not None else None
        )
        self.jpeg_quality = deployment.remote_jpeg_quality

        # 若未显式配置 RTC 但在延迟模式下运行，默认启用标准 guided RTC 以对齐真机异步控制。
        rtc_settings = deployment.rtc
        if rtc_settings is not None:
            plan = resolve_rtc_plan(rtc_settings)
        else:
            plan = resolve_rtc_plan(
                None,
                mode="guided" if deployment.sim_delay_mode != "off" else "off",
                execution_horizon=10,
                queue_threshold=12,
                max_guidance_weight=10.0,
                prefix_attention_schedule="EXP",
            )
        self.rtc_enabled = plan.enabled and plan.rtc_config is not None
        self.trained_rtc = plan.mode == "trained"
        self.rtc_config: RTCConfig = plan.rtc_config or RTCConfig(
            enabled=False, execution_horizon=10
        )
        self.queue_threshold = plan.queue_threshold
        self.configured_rtc = False
        if self.rtc_enabled:
            self.rtc_enabled = configure_runtime_rtc(
                runtime, plan, allow_fallback=rtc_settings is None
            )
            self.configured_rtc = self.rtc_enabled
        self.rtc_training_max_delay = int(getattr(policy_cfg, "rtc_training_max_delay", 0))

        self.queue = ActionQueue(self.rtc_config)
        self.latency_tracker = LatencyTracker(maxlen=30)
        self.sampler = LatencyProfileSampler.from_config(deployment, self.fps, seed)
        self.pending: PendingSimChunk | None = None
        self.step_index = 0
        self.last_action: np.ndarray | None = None
        self.last_step_was_boundary = False
        self.chunk_records: list[dict[str, Any]] = []
        self.auto_profiled = False

    def reset(self) -> None:
        """重置内部队列、在途推理快照与延迟追踪器。"""
        self.queue.clear()
        self.latency_tracker.reset()
        self.pending = None
        self.step_index = 0
        self.last_action = None
        self.last_step_was_boundary = False
        self.chunk_records.clear()

    def close(self) -> None:
        """恢复底层运行时 RTC 状态，避免在多阶段评测复用同一运行时时泄漏配置。"""
        if self.configured_rtc:
            configure_rtc = getattr(self.runtime, "configure_rtc", None)
            if callable(configure_rtc):
                configure_rtc(None)
            self.configured_rtc = False

    def delay_steps_from_seconds(self, seconds: float) -> int:
        """将延迟秒数换算为保守整数步数，避免 ``LatencyTracker`` float32 舍入上跳 1 步。"""
        if seconds <= 0.0:
            return 0
        return max(0, math.ceil(seconds / self.step_period_s - 1e-6))

    def ensure_latency_profile(self, sample_obs: Observation) -> None:
        """在 ``profile`` 模式且未指定外部 JSON 时，自动预热测速 8 轮校准真实延迟分布。"""
        if (
            self.deployment.sim_delay_mode != "profile"
            or self.deployment.sim_latency_profile
            or self.auto_profiled
        ):
            return
        measured: list[float] = []
        for idx in range(10):
            started = perf_counter()
            if self.rtc_enabled and hasattr(self.runtime, "predict_rtc_chunk"):
                self.runtime.predict_rtc_chunk(
                    sample_obs,
                    prev_abs=None,
                    prev_orig=None,
                    inference_delay=0,
                    execution_horizon=self.rtc_config.execution_horizon,
                )
            else:
                self.runtime.predict_absolute_chunk(sample_obs)
            elapsed = perf_counter() - started
            if idx >= 2:
                measured.append(elapsed)
        self.sampler = LatencyProfileSampler.from_config(
            self.deployment, self.fps, self.seed, measured_samples_s=measured
        )
        self.auto_profiled = True

    def preprocess_observation(self, observation: Observation) -> Observation:
        """按配置施加远端 JPEG 图像压缩模拟。"""
        if not self.simulate_remote_jpeg:
            return observation
        return apply_remote_jpeg_compression(observation, self.jpeg_max_side, self.jpeg_quality)

    def infer_chunk(
        self,
        observation: Observation,
        prev_abs: torch.Tensor | None,
        prev_orig: torch.Tensor | None,
        delay: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """调用底层运行时预测完整动作块，兼容 RTC 与普通策略。"""
        if self.rtc_enabled and hasattr(self.runtime, "predict_rtc_chunk"):
            original, absolute = self.runtime.predict_rtc_chunk(
                observation,
                prev_abs=prev_abs,
                prev_orig=prev_orig,
                inference_delay=delay,
                execution_horizon=self.rtc_config.execution_horizon,
            )
            if not isinstance(original, torch.Tensor):
                original = torch.tensor(original, dtype=torch.float32)
            if not isinstance(absolute, torch.Tensor):
                absolute = torch.tensor(absolute, dtype=torch.float64)
            return original, absolute
        chunk = np.asarray(self.runtime.predict_absolute_chunk(observation), dtype=np.float64)
        tensor = torch.from_numpy(chunk)
        return tensor.to(torch.float32), tensor

    def commit_pending(self, pending: PendingSimChunk) -> None:
        """按真机一致的消费步数与安全检查将完成推理的新块并入 ``ActionQueue``。"""
        real_delay = self.queue.get_action_index() - pending.idx_before
        discarded = False
        reason: str | None = None
        if self.trained_rtc and real_delay > pending.estimated_delay:
            discarded = True
            reason = "delay_exceeded"
        jump_mm, signed_mm, rot_jump_deg = compute_chunk_seam_jump(
            pending.absolute, pending.estimated_delay
        )
        if not discarded:
            self.queue.merge(pending.original, pending.absolute, real_delay, pending.idx_before)
            self.last_step_was_boundary = True
        self.latency_tracker.add(pending.infer_ms / 1000.0)
        self.chunk_records.append(
            {
                "step": self.step_index,
                "infer_ms": round(pending.infer_ms, 2),
                "estimated_delay": pending.estimated_delay,
                "real_delay": real_delay,
                "discarded": discarded,
                "discard_reason": reason,
                "seam_jump_mm": jump_mm,
                "seam_signed_mm": signed_mm,
                "rot_seam_jump_deg": rot_jump_deg,
            }
        )

    def select_action(self, observation: Observation) -> np.ndarray:
        """推进异步延迟推理时钟并返回本控制周期执行的 9D 世界系目标。"""
        obs = self.preprocess_observation(observation)
        self.last_step_was_boundary = False
        self.ensure_latency_profile(obs)

        record_state = getattr(self.runtime, "record_state", None)
        if callable(record_state):
            record_state(obs)

        # 1. 若在途推理在本步完成，先将新动作块并入队列。
        if self.pending is not None and self.step_index >= self.pending.ready_step:
            self.commit_pending(self.pending)
            self.pending = None

        # 2. 若无在途推理且队列余量达到触发阈值，基于当前因果观测启动新块推理。
        need_chunk = self.queue.empty() or self.queue.qsize() <= self.queue_threshold
        if self.pending is None and need_chunk:
            idx_before = self.queue.get_action_index()
            prev_abs = self.queue.get_processed_left_over()
            prev_orig = self.queue.get_left_over()
            has_prev = prev_abs is not None and prev_abs.numel() > 0

            elapsed_s = self.sampler.sample_elapsed_s()
            # 首块（无前缀）在启动前同步完成，不按中途异步消耗计延迟。
            if not has_prev:
                real_delay = 0
                estimated_delay = 0
            else:
                real_delay = (
                    self.sampler.fixed_delay_steps
                    if self.sampler.mode == "fixed"
                    else self.delay_steps_from_seconds(elapsed_s)
                )
                p95_s = self.latency_tracker.p95()
                est_s = p95_s if p95_s is not None else elapsed_s
                estimated_delay = self.delay_steps_from_seconds(est_s)
            if self.trained_rtc and has_prev and prev_abs is not None:
                cap = min(int(prev_abs.shape[0]), self.rtc_config.execution_horizon)
                if self.rtc_training_max_delay > 0:
                    cap = min(cap, self.rtc_training_max_delay)
                estimated_delay = min(estimated_delay, cap)

            original, absolute = self.infer_chunk(
                obs,
                prev_abs if has_prev else None,
                prev_orig if has_prev else None,
                estimated_delay,
            )
            if self.trained_rtc and estimated_delay > 0 and prev_abs is not None:
                absolute[:estimated_delay] = prev_abs[:estimated_delay]
            chunk_job = PendingSimChunk(
                original=original,
                absolute=absolute,
                idx_before=idx_before,
                estimated_delay=estimated_delay,
                ready_step=self.step_index + real_delay,
                infer_ms=elapsed_s * 1000.0,
            )
            if real_delay <= 0:
                self.commit_pending(chunk_job)
            else:
                self.pending = chunk_job

        action_tensor = self.queue.get()
        self.step_index += 1
        if action_tensor is not None:
            action = action_tensor.detach().to(torch.float64).cpu().numpy()
            self.last_action = action
            return action
        # 极端延迟导致队列暂时耗尽时保持上一目标位姿，与真机 RolloutServo 行为一致。
        if self.last_action is not None:
            return self.last_action.copy()
        tcp_rot = rotation_to_6d_rows(quaternion_to_matrix(obs.state[9:13]))
        return np.r_[obs.state[6:9], tcp_rot].astype(np.float64)

    def discard_pending_actions(self) -> None:
        """限幅触发后清空旧锚点队列，下一周期以最新实测 TCP 重规划。"""
        self.queue.clear()
        self.pending = None

    def telemetry_summary(self) -> dict[str, Any]:
        """汇总本回合的 Sim-RTC 延迟、交接跳变、回拉与丢块统计。"""
        records = self.chunk_records
        if not records:
            return {"chunks": 0, "discarded_chunks": 0, "pullback_chunks": 0}
        jumps = [r["seam_jump_mm"] for r in records if r["seam_jump_mm"] is not None]
        signed = [r["seam_signed_mm"] for r in records if r["seam_signed_mm"] is not None]
        rot_jumps = [r["rot_seam_jump_deg"] for r in records if r["rot_seam_jump_deg"] is not None]
        delays = [r["real_delay"] for r in records]
        return {
            "chunks": len(records),
            "discarded_chunks": sum(1 for r in records if r["discarded"]),
            "pullback_chunks": sum(1 for v in signed if v < -0.5),
            "delay_steps_mean": round(float(np.mean(delays)), 2),
            "delay_steps_max": int(max(delays)),
            "seam_jump_p95_mm": round(float(np.percentile(jumps, 95)), 3) if jumps else None,
            "seam_signed_min_mm": round(float(min(signed)), 3) if signed else None,
            "rot_seam_jump_p95_deg": (
                round(float(np.percentile(rot_jumps, 95)), 3) if rot_jumps else None
            ),
        }


__all__ = [
    "LatencyProfileSampler",
    "ServoLagFilter",
    "SimRTCDriver",
    "apply_remote_jpeg_compression",
    "pose_within_real_base_fence",
]
