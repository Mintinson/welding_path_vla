#!/usr/bin/env python3
"""在独立 GPU 服务器上启动支持任意项目策略（PyTorch 或 JAX）的远端推理服务。"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from common import cli

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.factory import get_policy_pipeline
from welding_path_vla.policies.remote import PolicyInferenceServer

logger = logging.getLogger(__name__)


@dataclass
class ServePolicyConfig:
    """远端策略推理服务端启动参数。

    Attributes:
        app_config: 部署配置文件，提供策略族、默认 checkpoint、精度与 Flow 覆盖参数。
        checkpoint: 可选模型目录，显式传入时覆盖 ``app_config`` 中的 ``policy.checkpoint``。
        host: 服务监听地址，默认 ``0.0.0.0``（可配合 SSH 端口转发使用 ``127.0.0.1``）。
        port: 服务监听端口。
        device: 服务端推理设备（如 ``cuda``、``cuda:0``、``cuda:1``）。
        inference_dtype: 可选推理精度覆盖（``bfloat16`` 或 ``float32``）。
        inference_steps: 可选 Flow 去噪步数覆盖。
        action_steps: 可选同步模式动作前缀执行步数覆盖。
        flow_noise_scale: 可选 Flow 初始噪声缩放系数覆盖。
        flow_num_samples: 可选 Flow 多样本平均份数覆盖。
        rtc: 兼容旧版开关（留空默认尝试 guided；显式传 ``--rtc=true`` 会触发废弃警告）。
        rtc_mode: 可选启动 RTC 模式（``off``/``guided``/``trained``），覆盖 YAML 配置。
        execution_horizon: 可选覆盖的启动预热与默认 RTC 前缀窗口长度。
        max_guidance_weight: 可选覆盖的 ``guided`` 前缀引导权重上限。
        prefix_attention_schedule: 可选覆盖的 ``guided`` 衰减策略（EXP/LINEAR/ZEROS/ONES）。
        warmup: 启动后是否执行一次虚拟观测前向预热 CUDA/XLA 算子。
    """

    app_config: Path = Path("configs/real_deploy_vla_adapter_pipe_top.yaml")
    checkpoint: str | None = None
    host: str = "0.0.0.0"
    port: int = 8765
    device: str = "cuda"
    inference_dtype: str | None = None
    inference_steps: int | None = None
    action_steps: int | None = None
    flow_noise_scale: float | None = None
    flow_num_samples: int | None = None
    rtc: bool | None = None
    rtc_mode: str | None = None
    execution_horizon: int | None = None
    max_guidance_weight: float | None = None
    prefix_attention_schedule: str | None = None
    warmup: bool = True


def warmup_runtime(
    runtime: Any, app: AppConfig, use_rtc: bool, execution_horizon: int, trained_rtc: bool = False
) -> None:
    """按运行时元数据构造虚拟观测执行一次前向预热，不耦合 PyTorch 或 JAX 内部结构。"""
    info = runtime.runtime_info()
    camera_names = info.get("camera_names") or ["global", "wrist"]
    side = int(info.get("image_max_side") or 224)
    dummy_images = {name: np.zeros((side, side, 3), dtype=np.uint8) for name in camera_names}
    state_dim = int(info.get("state_dim", 13))
    dummy_state = np.zeros(state_dim, dtype=np.float64)
    if state_dim >= 13:
        # 单位四元数避免姿态反归一化阶段出现零向量。
        dummy_state[9] = 1.0
    observation = Observation.from_state(0.0, dummy_images, dummy_state, app.task)
    if use_rtc and (trained_rtc or info.get("rtc_supported", False)):
        original, absolute = runtime.predict_rtc_chunk(
            observation,
            inference_delay=0,
            execution_horizon=execution_horizon,
        )
        # 同时预热无前缀与带前缀两条计算图（涵盖 TT-RTC 与 IT-RTC 引导路径）。
        runtime.predict_rtc_chunk(
            observation,
            prev_abs=absolute,
            prev_orig=original,
            inference_delay=1,
            execution_horizon=execution_horizon,
        )
    else:
        runtime.predict_absolute_chunk(observation)
    runtime.reset()


@cli
def main(config: ServePolicyConfig) -> None:
    """通过统一策略工厂加载指定模型并启动 HTTP/1.1 远端推理服务。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = AppConfig.load(config.app_config)
    checkpoint = config.checkpoint or app.policy.checkpoint
    if not checkpoint:
        raise ValueError("必须通过 --checkpoint 或 app_config 中的 policy.checkpoint 指定模型目录")

    pipeline = get_policy_pipeline(app.policy.family)
    runtime = pipeline.load_runtime(
        app,
        checkpoint,
        device=config.device,
        action_steps=config.action_steps or app.policy.action_steps,
        inference_steps=config.inference_steps,
        inference_dtype=config.inference_dtype,
        flow_noise_scale=config.flow_noise_scale,
        flow_num_samples=config.flow_num_samples,
    )
    runtime.reset()
    info = runtime.runtime_info()

    rtc_settings = app.deployment.rtc
    rtc_enabled = False
    trained_rtc = False
    horizon = (
        config.execution_horizon
        if config.execution_horizon is not None
        else (rtc_settings.execution_horizon if rtc_settings is not None else 12)
    )
    effective_rtc = True if config.rtc is None else config.rtc
    if rtc_settings is not None or config.rtc_mode is not None or effective_rtc:
        from welding_path_vla.policies.rtc import (
            configure_runtime_rtc,
            resolve_rtc_plan,
            warn_legacy_rtc_flag,
        )

        rtc_plan = resolve_rtc_plan(
            rtc_settings,
            mode=config.rtc_mode,
            rtc=effective_rtc,
            execution_horizon=config.execution_horizon,
            max_guidance_weight=config.max_guidance_weight,
            prefix_attention_schedule=config.prefix_attention_schedule,
        )
        warn_legacy_rtc_flag(
            rtc_plan,
            rtc=bool(config.rtc),
            mode=config.rtc_mode,
            has_yaml_rtc=rtc_settings is not None,
        )
        # 仅当用户显式设置 YAML deployment.rtc 或命令行 --rtc_mode 时才把不支持视为硬错误。
        explicit_rtc = rtc_settings is not None or config.rtc_mode is not None
        rtc_enabled = configure_runtime_rtc(runtime, rtc_plan, allow_fallback=not explicit_rtc)
        trained_rtc = rtc_enabled and rtc_plan.trained
        if rtc_plan.rtc_config is not None:
            horizon = rtc_plan.rtc_config.execution_horizon
        if rtc_plan.enabled and not rtc_enabled:
            logger.info(
                "当前策略 %s 不支持 %s RTC, 自动以同步模式提供远端服务",
                info.get("policy_type"),
                rtc_plan.mode,
            )

    if config.warmup:
        logger.info("正在执行远端服务算子预热 (%s)...", info.get("policy_type"))
        warmup_runtime(runtime, app, rtc_enabled, horizon, trained_rtc=trained_rtc)
        logger.info("远端服务预热完成 (模型加载 %.2fs)", getattr(runtime, "model_load_s", 0.0))

    server = PolicyInferenceServer(runtime, host=config.host, port=config.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
