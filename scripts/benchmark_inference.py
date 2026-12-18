#!/usr/bin/env python3
"""测量本地或远端策略的推理延迟分解，并输出 RTC 超参调优统计报告。"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common import cli

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.benchmark import (
    BenchmarkResult,
    format_benchmark_report,
    load_dataset_observations,
    make_synthetic_observations,
    run_benchmark,
)
from welding_path_vla.policies.factory import get_policy_pipeline
from welding_path_vla.policies.rtc import resolve_rtc_plan, warn_legacy_rtc_flag


@dataclass
class BenchmarkInferenceConfig:
    """推理延迟与 RTC 调参基准脚本参数。

    Attributes:
        app_config: 部署 YAML 配置文件，提供策略家族、默认 checkpoint 与推理精度覆盖。
        checkpoint: 本地模型目录，覆盖 ``policy.checkpoint``；SLA 也支持上游 ``SLA_base`` 目录。
        random_weights: 免 checkpoint 随机权重裸测开关（仅用于延迟与显存测速，当前支持 SLA）。
        remote_url: 可选远端推理服务地址（如 ``http://127.0.0.1:8765``）；设置后测远端分解延迟。
        device: 本地模型推理设备（如 ``cuda``、``cuda:0``、``cpu``）。
        inference_dtype: 可选推理精度覆盖（如 ``bfloat16`` 或 ``float32``）。
        inference_steps: 可选 Flow Matching 去噪步数覆盖。
        action_steps: 可选动作前缀执行步数覆盖。
        flow_noise_scale: 可选 Flow 初始噪声缩放系数覆盖。
        flow_num_samples: 可选 Flow 多样本平均份数覆盖。
        use_torch_compile: 本地部署时是否对模型应用 ``torch.compile``。
        compile_mode: ``torch.compile`` 模式（RTX 4060 推荐 ``default``）。
        track_rtc_debug: 记录引导梯度诊断，会影响计时，默认关闭。
        rtc_mode: RTC 模式（``off``/``guided``/``trained``）；留空沿用 YAML ``deployment.rtc``。
        rtc: 兼容旧版开关，传 ``--rtc=true`` 会触发废弃警告并默认落到 ``guided``。
        execution_horizon: RTC 前缀引导窗口长度（步数）。
        max_guidance_weight: IT-RTC（``guided``）伪逆引导权重上限。
        prefix_attention_schedule: IT-RTC 前缀衰减策略（``EXP``/``LINEAR``/``ONES``/``ZEROS``）。
        sweep_weights: 逗号分隔的 ``max_guidance_weight`` 扫描列表（如 ``"1.0,5.0,10.0,20.0"``）。
        sweep_schedules: 逗号分隔的衰减策略扫描列表（如 ``"EXP,LINEAR,ONES,ZEROS"``）。
        fps: 目标控制频率（Hz），用于把毫秒延迟换算为延迟步数并推导推荐参数。
        warmup_iters: 预热轮次（不计入统计）。
        num_iters: 正式采样轮次上限；短回合仅保留完整步幅，尾部延迟宜多次长测。
        simulated_delay: 可选固定模拟延迟步数；留空时自动取预热中位延迟对应步数。
        stride: 可选相邻两次预测之间推进的动作步数；留空自动按 ``n_action_steps`` 确定。
        dataset_root: 可选本地 LeRobot 数据集目录；提供后用真实帧评测并输出真值跟踪误差。
        dataset_repo_id: 可选数据集 repo_id，留空时取目录名。
        episode: 使用数据集时的 episode 编号。
        task_override: 可选自然语言任务覆盖。
        direction_override: 可选方向条件覆盖（``forward``/``reverse``）。
        jpeg_quality: 远端部署 JPEG 压缩质量覆盖。
        image_size: 远端缩放长边或虚拟图像尺寸覆盖。
        seed: 随机种子，保证多组参数扫描在同一噪声轨迹下公平对比。
        json_out: 可选 JSON 完整报告导出路径。
    """

    app_config: Path = Path("configs/real_deploy_vla_adapter_pipe_top.yaml")
    checkpoint: str | None = None
    random_weights: bool = False
    remote_url: str | None = None
    device: str | None = None
    inference_dtype: str | None = None
    inference_steps: int | None = None
    action_steps: int | None = None
    flow_noise_scale: float | None = None
    flow_num_samples: int | None = None
    use_torch_compile: bool = False
    compile_mode: str = "default"
    track_rtc_debug: bool = False
    rtc_mode: str | None = None
    rtc: bool = False
    execution_horizon: int | None = None
    max_guidance_weight: float | None = None
    prefix_attention_schedule: str | None = None
    sweep_weights: str | None = None
    sweep_schedules: str | None = None
    fps: float = 30.0
    warmup_iters: int = 3
    num_iters: int = 20
    simulated_delay: int | None = None
    stride: int | None = None
    dataset_root: Path | None = None
    dataset_repo_id: str | None = None
    episode: int = 0
    task_override: str | None = None
    direction_override: str | None = None
    jpeg_quality: int | None = None
    image_size: int | None = None
    seed: int = 0
    json_out: Path | None = None


def parse_csv_floats(raw: str | None, fallback: float) -> list[float]:
    """解析逗号分隔的浮点列表；留空时返回单元素默认值。"""
    if not raw:
        return [fallback]
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def parse_csv_strings(raw: str | None, fallback: str) -> list[str]:
    """解析逗号分隔的策略名称列表；留空时返回单元素默认值。"""
    if not raw:
        return [fallback.upper()]
    return [item.strip().upper() for item in raw.split(",") if item.strip()]


def load_benchmark_runtime(config: BenchmarkInferenceConfig, app: AppConfig) -> Any:
    """按参数加载本地运行时（含可选 ``torch.compile``）或远端代理客户端。"""
    remote_url = config.remote_url or app.deployment.remote_url
    if config.use_torch_compile and (remote_url or app.policy.family == "sla"):
        raise ValueError("torch.compile requires a local PyTorch policy")
    if remote_url:
        from welding_path_vla.policies.remote import RemoteLeRobotRuntime

        return RemoteLeRobotRuntime(
            base_url=remote_url,
            timeout_s=app.deployment.remote_timeout_s,
            jpeg_quality=(
                config.jpeg_quality
                if config.jpeg_quality is not None
                else app.deployment.remote_jpeg_quality
            ),
            image_size=(
                config.image_size
                if config.image_size is not None
                else app.deployment.remote_image_size
            ),
            action_steps=config.action_steps or app.policy.action_steps,
        )

    if config.random_weights:
        if app.policy.family != "sla":
            raise ValueError(f"--random_weights=true only supports sla, got: {app.policy.family}")
        from welding_path_vla.policies.sla.pipeline import SLAPipeline

        return SLAPipeline().load_runtime(
            app,
            None,
            device=config.device,
            action_steps=config.action_steps or app.policy.action_steps,
            inference_steps=config.inference_steps,
            inference_dtype=config.inference_dtype,
            random_weights=True,
        )

    # 共享的 LeRobot 运行时只对 bfloat16 做降精度。拒绝静默回落到 FP32。
    if app.policy.family != "sla" and config.inference_dtype not in (None, "float32", "bfloat16"):
        raise ValueError("Use float32 or bfloat16 here. For SmolVLA FP16 use benchmark_smolvla.py")
    pipeline = get_policy_pipeline(app.policy.family)

    checkpoint = config.checkpoint or app.policy.checkpoint
    if not checkpoint:
        raise ValueError(
            "必须提供 --checkpoint、--remote_url、--random_weights=true 或配置 policy.checkpoint"
        )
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
    if config.inference_dtype == "float32" and app.policy.family == "smolvla":
        # SmolVLM 初始化可能保留 BF16 参数，显式 FP32 对照必须转换整个策略。
        runtime.policy.float()
    if config.use_torch_compile and hasattr(runtime, "policy"):
        import torch

        model = getattr(runtime.policy, "model", None)
        if model is not None and callable(getattr(model, "sample_actions", None)):
            model.sample_actions = torch.compile(model.sample_actions, mode=config.compile_mode)
        else:
            runtime.policy.predict_action_chunk = torch.compile(
                runtime.policy.predict_action_chunk, mode=config.compile_mode
            )
    return runtime


@cli
def main(config: BenchmarkInferenceConfig) -> None:
    """加载策略或远端连接，执行单组或扫描基准评测并打印易读报告。"""
    if config.num_iters < 1 or (config.stride is not None and config.stride < 1):
        raise ValueError("num_iters and stride must be positive")
    app = AppConfig.load(config.app_config)
    rtc_plan = resolve_rtc_plan(
        app.deployment.rtc,
        mode=config.rtc_mode,
        rtc=config.rtc,
        execution_horizon=config.execution_horizon,
        max_guidance_weight=config.max_guidance_weight,
        prefix_attention_schedule=config.prefix_attention_schedule,
    )
    warn_legacy_rtc_flag(
        rtc_plan,
        rtc=config.rtc,
        mode=config.rtc_mode,
        has_yaml_rtc=app.deployment.rtc is not None,
    )
    horizon = (
        rtc_plan.rtc_config.execution_horizon
        if rtc_plan.rtc_config is not None
        else (config.execution_horizon or 12)
    )
    default_weight = (
        rtc_plan.rtc_config.max_guidance_weight
        if rtc_plan.rtc_config is not None
        else (config.max_guidance_weight or 10.0)
    )
    default_schedule = (
        rtc_plan.rtc_config.prefix_attention_schedule.name
        if rtc_plan.rtc_config is not None
        else (config.prefix_attention_schedule or "EXP")
    )
    weights = parse_csv_floats(config.sweep_weights, default_weight)
    schedules = parse_csv_strings(config.sweep_schedules, default_schedule)
    is_sweep = len(weights) > 1 or len(schedules) > 1
    rtc_mode = "guided" if (is_sweep and rtc_plan.mode == "off") else rtc_plan.mode

    runtime = load_benchmark_runtime(config, app)
    try:
        info = runtime.runtime_info()
        # 真实回放按换块间隔推进，只需为最后一个预测保留一个动作块的标签。
        stride = config.stride or int(info["n_action_steps"])
        frame_budget = (config.num_iters - 1) * stride + int(info["chunk_size"])
        gt_actions = None
        if config.dataset_root is not None:
            observations, gt_actions = load_dataset_observations(
                config.dataset_root,
                config.episode,
                frame_budget,
                dataset_repo_id=config.dataset_repo_id,
                video_backend=app.training.video_backend,
                task_override=config.task_override,
                direction_override=config.direction_override,
            )
            source_label = f"dataset:{config.dataset_root.name}[ep={config.episode}]"
        else:
            observations = make_synthetic_observations(
                info,
                app.task,
                max(config.num_iters + config.warmup_iters, 8),
                config.fps,
                image_size_override=config.image_size,
            )
            source_label = "synthetic"

        sweep_results: list[BenchmarkResult] = []
        for schedule in schedules:
            for weight in weights:
                sweep_results.append(
                    run_benchmark(
                        runtime,
                        observations,
                        rtc_mode=rtc_mode,
                        execution_horizon=horizon,
                        max_guidance_weight=weight,
                        prefix_attention_schedule=schedule,
                        fps=config.fps,
                        warmup_iters=config.warmup_iters,
                        track_rtc_debug=config.track_rtc_debug,
                        compile_mode=config.compile_mode if config.use_torch_compile else None,
                        num_iters=config.num_iters,
                        simulated_delay=config.simulated_delay,
                        stride=config.stride,
                        gt_actions=gt_actions,
                        observation_source=source_label,
                        seed=config.seed,
                    )
                )

        primary = sweep_results[0]
        print(format_benchmark_report(primary, sweep_results if is_sweep else None))
        if config.json_out is not None:
            config.json_out.parent.mkdir(parents=True, exist_ok=True)
            payload: Any = (
                {"primary": primary.as_dict(), "sweep": [item.as_dict() for item in sweep_results]}
                if is_sweep
                else primary.as_dict()
            )
            config.json_out.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    finally:
        close = getattr(runtime, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    main()
