#!/usr/bin/env python3
"""在独立 GPU 服务器上启动支持同步与 RTC 的焊接策略推理服务。"""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from common import cli
from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.factory import get_policy_pipeline
from welding_path_vla.policies.remote import PolicyInferenceServer
from welding_path_vla.policies.runtime import LeRobotRuntime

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
        rtc: 启动时是否为支持 RTC 的策略预初始化 RTC 处理器。
        execution_horizon: 启动预热与默认 RTC 前缀引导窗口长度。
        max_guidance_weight: 默认 RTC 前缀引导权重上限。
        prefix_attention_schedule: 默认 RTC 前缀衰减策略（``EXP``/``LINEAR``/``ZEROS``/``ONES``）。
        warmup: 启动后是否执行一次虚拟观测前向预热 CUDA kernel。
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
    rtc: bool = True
    execution_horizon: int = 12
    max_guidance_weight: float = 10.0
    prefix_attention_schedule: str = "EXP"
    warmup: bool = True


def warmup_runtime(runtime: LeRobotRuntime, app: AppConfig, use_rtc: bool) -> None:
    """用合法形状的虚拟观测执行一次前向推理，提前预热 GPU 算子与显存分配。"""
    camera_names = [
        key.removeprefix("observation.images.")
        for key in runtime.policy.config.input_features
        if key.startswith("observation.images.")
    ]
    dummy_images = {
        name: np.zeros((224, 224, 3), dtype=np.uint8)
        for name in (camera_names or ["global", "wrist"])
    }
    state_feature = runtime.policy.config.input_features["observation.state"]
    state_dim = int(state_feature.shape[0])
    dummy_state = np.zeros(state_dim, dtype=np.float64)
    if state_dim >= 13:
        # 单位四元数避免姿态反归一化阶段出现零向量。
        dummy_state[9] = 1.0
    observation = Observation.from_state(0.0, dummy_images, dummy_state, app.task)
    if use_rtc and getattr(runtime.policy, "rtc_processor", None) is not None:
        runtime.predict_rtc_chunk(observation, inference_delay=0, execution_horizon=12)
    else:
        runtime.predict_absolute_chunk(observation)
    runtime.reset()


@cli
def main(config: ServePolicyConfig) -> None:
    """加载指定焊接策略并启动 HTTP/1.1 远端推理服务。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = AppConfig.load(config.app_config)
    checkpoint = config.checkpoint or app.policy.checkpoint
    if not checkpoint:
        raise ValueError("必须通过 --checkpoint 或 app_config 中的 policy.checkpoint 指定模型目录")

    runtime = LeRobotRuntime.from_pretrained(
        checkpoint,
        config.device,
        get_policy_pipeline(app.policy.family).spec,
        action_steps=config.action_steps or app.policy.action_steps,
        inference_steps=config.inference_steps or app.deployment.inference_steps,
        inference_dtype=config.inference_dtype or app.deployment.inference_dtype,
        flow_noise_scale=(
            config.flow_noise_scale
            if config.flow_noise_scale is not None
            else app.deployment.flow_noise_scale
        ),
        flow_num_samples=(
            config.flow_num_samples
            if config.flow_num_samples is not None
            else app.deployment.flow_num_samples
        ),
    )
    runtime.reset()

    if config.rtc and callable(getattr(runtime.policy, "init_rtc_processor", None)):
        schedule_name = config.prefix_attention_schedule.upper()
        rtc_config = RTCConfig(
            enabled=True,
            prefix_attention_schedule=RTCAttentionSchedule[schedule_name],
            max_guidance_weight=config.max_guidance_weight,
            execution_horizon=config.execution_horizon,
        )
        try:
            runtime.configure_rtc(rtc_config)
        except ValueError as error:
            logger.warning("当前策略未启用 RTC: %s", error)

    if config.warmup:
        logger.info("正在执行远端服务 CUDA 预热...")
        warmup_runtime(runtime, app, config.rtc)
        logger.info("远端服务预热完成 (模型加载 %.2fs)", runtime.model_load_s)

    server = PolicyInferenceServer(runtime, host=config.host, port=config.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
