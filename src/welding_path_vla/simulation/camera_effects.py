"""双相机 600 Hz 时序延迟采样与真实 RGB 相机光学成像后处理。

时序延迟模型依据实机测量标定：
  - CPS 机器人状态以 ~113 Hz 实时读取（基准 0 ms）；
  - 全局 D435i（30 Hz YUYV）端到端滞后约 47 ms（区间 30–62 ms）；
  - 腕部 Gemini 305（60 Hz YUYV）端到端滞后约 20 ms（区间 10–30 ms）。
光学成像模块模拟真实 RGB 相机的去饱和、独立曝光/白平衡、腕部绿色 LED 泛光、
轻度高斯模糊与传感器读出噪声，并按回合固定随机化参数以避免帧间闪烁。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from welding_path_vla.core.config import AppConfig


@dataclass(slots=True)
class ChannelDelayState:
    """单个相机通道在当前回合内的异步采样时钟状态。

    Attributes:
        low_ms: 配置延迟下界（毫秒）。
        high_ms: 配置延迟上界（毫秒）。
        pipe_ms: 本回合硬件曝光与 USB 传输固定管线延迟（毫秒）。
        period_ms: 异步采样帧龄周期（毫秒）。
        phase_ms: 本回合相机快门时钟相对策略时钟的初始相位（毫秒）。
        jitter_std_ms: 每帧 USB/调度到达抖动标准差（毫秒）。
        clock_drift: 模拟相机晶振相对主机时钟的微小频偏，避免整数倍锁相。
    """

    low_ms: float
    high_ms: float
    pipe_ms: float
    period_ms: float
    phase_ms: float
    jitter_std_ms: float
    clock_drift: float


class CameraDelayModel:
    """在 600 Hz 物理网格上为全局与腕部相机独立采样端到端延迟步数。"""

    def __init__(self, config: AppConfig) -> None:
        """按配置初始化双相机延迟边界与默认回合状态。"""
        self.physics_hz = config.timing.physics_hz
        self.global_name = config.camera.global_name
        self.wrist_name = config.camera.wrist_name
        self.channel_specs = {
            self.global_name: (
                float(config.camera.global_delay_ms_range[0]),
                float(config.camera.global_delay_ms_range[1]),
                float(config.camera.global_fps),
            ),
            self.wrist_name: (
                float(config.camera.wrist_delay_ms_range[0]),
                float(config.camera.wrist_delay_ms_range[1]),
                float(config.camera.wrist_fps),
            ),
        }
        self.rng = np.random.default_rng(0)
        self.rng_seed = 0
        self.channels: dict[str, ChannelDelayState] = {}
        self.reset(np.random.default_rng(0))

    @property
    def enabled(self) -> bool:
        """是否存在任意一路相机配置了非零端到端延迟。"""
        return any(spec[1] > 0.0 for spec in self.channel_specs.values())

    @property
    def max_delay_steps(self) -> int:
        """返回环形关节历史缓冲所需的最大 600 Hz 延迟步数。"""
        max_ms = max(spec[1] for spec in self.channel_specs.values())
        return math.ceil(max_ms * self.physics_hz / 1000.0)

    def reset(self, rng: np.random.Generator) -> dict[str, Any]:
        """在回合开始时独立采样各相机的硬件管线延迟与初始快门相位。

        Args:
            rng: 当前回合的随机数生成器。

        Returns:
            用于写入 episode 元数据的时序延迟参数摘要。
        """
        self.rng_seed = int(rng.integers(0, 2**32))
        self.rng = np.random.default_rng(self.rng_seed)
        summary: dict[str, Any] = {}
        for name, (low_ms, high_ms, cam_fps) in self.channel_specs.items():
            span = max(0.0, high_ms - low_ms)
            if high_ms <= 0.0 or span == 0.0:
                state = ChannelDelayState(
                    low_ms=low_ms,
                    high_ms=high_ms,
                    pipe_ms=low_ms,
                    period_ms=0.0,
                    phase_ms=0.0,
                    jitter_std_ms=0.0,
                    clock_drift=1.0,
                )
            else:
                period_ms = min(1000.0 / cam_fps, span)
                pipe_span = max(0.0, span - period_ms)
                pipe_ms = float(low_ms + rng.uniform(0.0, pipe_span))
                phase_ms = float(rng.uniform(0.0, period_ms))
                jitter_std_ms = min(1.5, 0.08 * span)
                clock_drift = float(1.0 + rng.uniform(-0.003, 0.003))
                state = ChannelDelayState(
                    low_ms=low_ms,
                    high_ms=high_ms,
                    pipe_ms=pipe_ms,
                    period_ms=period_ms,
                    phase_ms=phase_ms,
                    jitter_std_ms=jitter_std_ms,
                    clock_drift=clock_drift,
                )
            self.channels[name] = state
            summary[name] = {
                "range_ms": [low_ms, high_ms],
                "pipe_ms": round(state.pipe_ms, 3),
                "period_ms": round(state.period_ms, 3),
                "phase_ms": round(state.phase_ms, 3),
            }
        return summary

    def sample_delay(self, camera_name: str, sim_time_s: float) -> tuple[int, float]:
        """计算指定相机在当前仿真时刻的滞后 600 Hz 步数与毫秒值。

        Args:
            camera_name: 相机名称（global 或 wrist）。
            sim_time_s: 当前物理仿真时刻（秒）。

        Returns:
            ``(延迟物理步数, 实际延迟毫秒)``。
        """
        state = self.channels.get(camera_name)
        if state is None or state.high_ms <= 0.0:
            return 0, 0.0
        if state.period_ms <= 0.0:
            delay_ms = state.low_ms
        else:
            sim_ms = sim_time_s * 1000.0 * state.clock_drift
            frame_age_ms = (sim_ms + state.phase_ms) % state.period_ms
            jitter_ms = float(self.rng.normal(0.0, state.jitter_std_ms))
            delay_ms = float(
                np.clip(state.pipe_ms + frame_age_ms + jitter_ms, state.low_ms, state.high_ms)
            )
        steps = round(delay_ms * self.physics_hz / 1000.0)
        return steps, delay_ms

    def export_state(self) -> dict[str, Any]:
        """导出当前回合的双相机延迟相位与随机种子，供固定场景精确复现。"""
        return {
            "rng_seed": self.rng_seed,
            "channels": {
                name: {
                    "low_ms": state.low_ms,
                    "high_ms": state.high_ms,
                    "pipe_ms": state.pipe_ms,
                    "period_ms": state.period_ms,
                    "phase_ms": state.phase_ms,
                    "jitter_std_ms": state.jitter_std_ms,
                    "clock_drift": state.clock_drift,
                }
                for name, state in self.channels.items()
            },
        }

    def apply_state(self, state: dict[str, Any]) -> None:
        """从固定场景恢复双相机延迟状态并重置抖动随机流。"""
        self.rng_seed = int(state.get("rng_seed", 0))
        self.rng = np.random.default_rng(self.rng_seed)
        channels = state.get("channels", {})
        for name, values in channels.items():
            self.channels[name] = ChannelDelayState(
                low_ms=float(values["low_ms"]),
                high_ms=float(values["high_ms"]),
                pipe_ms=float(values["pipe_ms"]),
                period_ms=float(values["period_ms"]),
                phase_ms=float(values["phase_ms"]),
                jitter_std_ms=float(values["jitter_std_ms"]),
                clock_drift=float(values["clock_drift"]),
            )


@dataclass(slots=True)
class ChannelOpticalParams:
    """单个相机在当前回合内保持恒定的成像参数。

    Attributes:
        exposure: 曝光缩放增益。
        white_balance: RGB 三通道白平衡增益。
        blur_sigma: 高斯模糊标准差（小于 0.48 时使用 3×3 核）。
        noise_std: 读出噪声标准差（0–255 标度）。
    """

    exposure: float
    white_balance: np.ndarray
    blur_sigma: float
    noise_std: float


class CameraEffects:
    """为渲染后的 RGB 图像叠加真实工业相机的色彩、光学模糊、LED 泛光与读出噪声。"""

    def __init__(self, config: AppConfig) -> None:
        """按配置构建双相机光学后处理器。"""
        self.config = config
        self.global_name = config.camera.global_name
        self.wrist_name = config.camera.wrist_name
        self.enabled = bool(config.camera.effects_enabled)
        self.saturation = float(config.camera.color_saturation)
        self.led_bloom_strength = float(config.camera.led_bloom_strength)
        self.noise_seed = 0
        self.noise_rng = np.random.default_rng(0)
        self.params: dict[str, ChannelOpticalParams] = {}
        self.wrist_shading = self.build_wrist_shading(config.camera.height, config.camera.width)
        # 预分配高分辨率零均值高斯噪声池，逐帧随机偏移切片可将单帧噪声耗时压至 0.1 ms 内。
        tile_h = max(1024, config.camera.height * 2)
        tile_w = max(1024, config.camera.width * 2)
        self.noise_pool = np.random.default_rng(20261230).standard_normal(
            (tile_h, tile_w), dtype=np.float32
        )
        self.set_nominal()

    @staticmethod
    def build_wrist_shading(height: int, width: int) -> np.ndarray:
        """预计算腕部广角镜头的轻微纵向光照衰减分布（固定于画面坐标）。"""
        row = np.arange(height, dtype=np.float32)[:, None]
        # 对应实拍 Gemini 305 画面下方探针侧略暗、上方略亮的柔和渐晕，幅度控制在 ±6 灰度级内。
        profile = 3.5 - 8.5 * np.exp(-(((row - 0.81 * height) / (0.18 * height)) ** 2))
        return np.broadcast_to(profile, (height, width))[..., None].copy()

    def set_nominal(self) -> None:
        """恢复标称（无随机扰动）的相机光学参数。"""
        cam = self.config.camera
        self.saturation = float(cam.color_saturation)
        self.params = {
            self.global_name: ChannelOpticalParams(
                exposure=float(cam.global_exposure),
                white_balance=np.asarray(cam.global_white_balance, dtype=np.float32),
                blur_sigma=float(cam.global_blur_sigma),
                noise_std=float(cam.noise_std),
            ),
            self.wrist_name: ChannelOpticalParams(
                exposure=float(cam.wrist_exposure),
                white_balance=np.asarray(cam.wrist_white_balance, dtype=np.float32),
                blur_sigma=float(cam.wrist_blur_sigma),
                noise_std=float(cam.noise_std),
            ),
        }

    def randomize(self, rng: np.random.Generator) -> dict[str, Any]:
        """在回合开始时围绕标称值轻微随机化双相机曝光、白平衡、模糊与噪声。

        Args:
            rng: 当前回合的随机数生成器。

        Returns:
            记录于 episode 元数据的相机成像参数字典。
        """
        cam = self.config.camera
        rand = self.config.randomization
        self.noise_seed = int(rng.integers(0, 2**32))
        self.noise_rng = np.random.default_rng(self.noise_seed)
        self.saturation = float(
            np.clip(
                cam.color_saturation
                + rng.uniform(-rand.camera_saturation_jitter, rand.camera_saturation_jitter),
                0.15,
                1.0,
            )
        )
        summary: dict[str, Any] = {
            "enabled": self.enabled,
            "saturation": round(self.saturation, 4),
        }
        for name, base_exp, base_wb, base_blur in (
            (
                self.global_name,
                cam.global_exposure,
                cam.global_white_balance,
                cam.global_blur_sigma,
            ),
            (self.wrist_name, cam.wrist_exposure, cam.wrist_white_balance, cam.wrist_blur_sigma),
        ):
            exp_gain = float(
                base_exp
                * (1.0 + rng.uniform(-rand.camera_exposure_jitter, rand.camera_exposure_jitter))
            )
            wb_gain = np.asarray(base_wb, dtype=np.float32) * (
                1.0
                + rng.uniform(
                    -rand.camera_white_balance_jitter,
                    rand.camera_white_balance_jitter,
                    size=3,
                ).astype(np.float32)
            )
            blur_sigma = float(
                max(0.0, base_blur + rng.uniform(-rand.camera_blur_jitter, rand.camera_blur_jitter))
            )
            noise_std = float(
                max(
                    0.0,
                    cam.noise_std
                    + rng.uniform(-rand.camera_noise_jitter, rand.camera_noise_jitter),
                )
            )
            self.params[name] = ChannelOpticalParams(
                exposure=exp_gain,
                white_balance=wb_gain,
                blur_sigma=blur_sigma,
                noise_std=noise_std,
            )
            summary[name] = {
                "exposure": round(exp_gain, 4),
                "white_balance": [round(float(x), 4) for x in wb_gain],
                "blur_sigma": round(blur_sigma, 4),
                "noise_std": round(noise_std, 4),
            }
        return summary

    def export_state(self) -> dict[str, Any]:
        """导出当前回合的相机光学退化参数与噪声随机种子。"""
        return {
            "enabled": self.enabled,
            "saturation": self.saturation,
            "led_bloom_strength": self.led_bloom_strength,
            "noise_seed": self.noise_seed,
            "channels": {
                name: {
                    "exposure": item.exposure,
                    "white_balance": item.white_balance.tolist(),
                    "blur_sigma": item.blur_sigma,
                    "noise_std": item.noise_std,
                }
                for name, item in self.params.items()
            },
        }

    def apply_state(self, state: dict[str, Any]) -> None:
        """恢复固定场景保存的相机光学退化参数并重置读出噪声随机流。"""
        self.enabled = bool(state.get("enabled", self.enabled))
        self.saturation = float(state.get("saturation", self.saturation))
        self.led_bloom_strength = float(state.get("led_bloom_strength", self.led_bloom_strength))
        self.noise_seed = int(state.get("noise_seed", 0))
        self.noise_rng = np.random.default_rng(self.noise_seed)
        channels = state.get("channels", {})
        for name, values in channels.items():
            self.params[name] = ChannelOpticalParams(
                exposure=float(values["exposure"]),
                white_balance=np.asarray(values["white_balance"], dtype=np.float32),
                blur_sigma=float(values["blur_sigma"]),
                noise_std=float(values["noise_std"]),
            )

    def apply(self, image_rgb: np.ndarray, camera_name: str) -> np.ndarray:
        """对单帧 RGB 图像应用真实的相机光学退化与色调模拟。

        Args:
            image_rgb: MuJoCo 渲染的 ``(H, W, 3)`` uint8 RGB 图像。
            camera_name: 相机名称，用于选取独立曝光、白平衡与模糊参数。

        Returns:
            处理后的 ``(H, W, 3)`` uint8 RGB 图像。
        """
        if not self.enabled:
            return image_rgb
        params = self.params.get(camera_name)
        if params is None:
            return image_rgb

        raw = image_rgb.astype(np.float32)
        gray = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)
        out = raw * self.saturation + gray[..., None] * (1.0 - self.saturation)

        if camera_name == self.global_name and self.led_bloom_strength > 0.0:
            # 仅提取腕部青绿色状态 LED 环（高 G-R 且高 B），降采样模糊以兼顾柔光与吞吐。
            led = np.maximum(0.0, raw[:, :, 1] - raw[:, :, 0] - 65.0) * (raw[:, :, 2] > 90.0)
            if float(led.max()) > 0.0:
                h, w = led.shape
                small = cv2.resize(led, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                bloom = cv2.resize(
                    cv2.GaussianBlur(small, (11, 11), 1.6),
                    (w, h),
                    interpolation=cv2.INTER_LINEAR,
                )
                tint = np.array([0.15, 2.35, 1.30], dtype=np.float32) * self.led_bloom_strength
                out += bloom[..., None] * tint[None, None, :]
        elif camera_name == self.wrist_name:
            if self.wrist_shading.shape[:2] == out.shape[:2]:
                out += self.wrist_shading

        channel_gain = (params.exposure * params.white_balance).reshape(1, 1, 3)
        out *= channel_gain

        if params.blur_sigma > 0.05:
            # 结合 MuJoCo 硬件 MSAA 抗锯齿，采用轻量 3×3 高斯核匹配真机清晰度（避免 5×5 过糊）。
            ksize = (3, 3) if params.blur_sigma < 0.48 else (5, 5)
            out = cv2.GaussianBlur(out, ksize, params.blur_sigma)

        if params.noise_std > 0.0:
            h, w = gray.shape
            oy = int(self.noise_rng.integers(0, self.noise_pool.shape[0] - h + 1))
            ox = int(self.noise_rng.integers(0, self.noise_pool.shape[1] - w + 1))
            noise = self.noise_pool[oy : oy + h, ox : ox + w]
            out += noise[..., None] * params.noise_std

        return np.clip(out, 0.0, 255.0).astype(np.uint8)
