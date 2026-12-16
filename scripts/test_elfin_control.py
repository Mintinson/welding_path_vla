#!/usr/bin/env python3
"""运行一圈八字或 LeRobot checkpoint（支持同步与 RTC），复用同一 ServoP 链路。"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from time import perf_counter, sleep
from typing import Any

import numpy as np
from common import cli, output_json
from draccus.parsers.decoding import decode
from lerobot.robots.config import RobotConfig
from lerobot.utils.feature_utils import hw_to_dataset_features
from lerobot_robot_welding import BlackCamera, ElfinWelding
from lerobot_robot_welding.rollout import WeldingRTCInferenceEngine, refresh_cameras_after_warmup

from welding_path_vla.core.config import AppConfig, PolicyConfig
from welding_path_vla.core.config_files import compose_config
from welding_path_vla.core.geometry import (
    quaternion_to_matrix,
    rotation_to_6d_rows,
)
from welding_path_vla.dataset.actions import ABSOLUTE_ACTION_NAMES
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.rtc import (
    ResolvedRTCPlan,
    configure_runtime_rtc,
    resolve_rtc_plan,
    warn_legacy_rtc_flag,
)
from welding_path_vla.robot.cps_servo import SERVO_LOOKAHEAD_S


@dataclass
class ElfinControlConfig:
    """连接地址默认取录制配置，execute 显式开启运动。

    Attributes:
        record_config: 真机录制配置文件，提供控制器地址、相机配置与默认任务文本。
        app_config: 部署配置文件，提供策略类型、checkpoint 路径及结构化任务条件。
        checkpoint: 可选模型目录，显式传入时覆盖 ``app_config`` 中的配置。
        flexrlt_checkpoint: 可选真机 Actor 推理包，复用训练时的推理设置。
        remote_url: 可选远端推理服务地址（如 ``http://127.0.0.1:8765``）；设置后跳过本地加载模型。
        host: 可选控制器 IP，显式传入时覆盖 ``record_config`` 中的地址。
        execute: 是否真正启动 ServoP 下发运动；``False`` 仅做只读与推理演练。
        duration_s: 计划执行的总动作时长（秒）。
        task: 可选任务指令文本，覆盖 ``record_config`` 中的 ``dataset.single_task``。
        rtc: 兼容旧版开关，``True`` 且未指定 ``rtc_mode`` 时启用 ``guided``（IT-RTC）。
        rtc_mode: 可选 RTC 模式（``off``/``guided``/``trained``），留空沿用 ``deployment.rtc``。
        execution_horizon: 可选覆盖的 RTC 前缀窗口步数（默认沿用 YAML 或 ``12``）。
        max_guidance_weight: 可选覆盖的 ``guided`` 引导权重上限（默认沿用 YAML 或 ``10.0``）。
        prefix_attention_schedule: 可选覆盖的 ``guided`` 衰减策略（默认沿用 YAML 或 ``EXP``）。
        queue_threshold: 可选覆盖的队列余量触发阈值（默认沿用 YAML 或 ``30``）。
        use_torch_compile: 是否启用 ``torch.compile`` 加速推理并在运动前同步预热。
        compile_mode: ``torch.compile`` 编译模式，RTX 4060 Laptop 推荐使用 ``default``。
        compile_warmup_inferences: RTC 编译预热推理次数（至少执行 2 次覆盖无前缀与带前缀图）。
        rtc_log_chunks: 是否在 stderr 逐块打印 RTC 伺服滞后、排队深度与交接跳变遥测。
    """

    record_config: Path | None = None
    app_config: Path | None = None
    checkpoint: str | None = None
    flexrlt_checkpoint: str | None = None
    workcell_path: str = ""
    device: str = "cuda"
    remote_url: str | None = None
    host: str | None = None
    execute: bool = False
    duration_s: float = 26.0
    task: str | None = None
    rtc: bool = False
    rtc_mode: str | None = None
    execution_horizon: int | None = None
    max_guidance_weight: float | None = None
    prefix_attention_schedule: str | None = None
    queue_threshold: int | None = None
    use_torch_compile: bool = False
    compile_mode: str = "default"
    compile_warmup_inferences: int = 3
    rtc_log_chunks: bool = False


def figure_eight_offsets(steps: int) -> np.ndarray:
    """按弧长采样世界系八字，X/Y/Z 总行程为 170/180/100 mm。"""
    phase = np.linspace(0, 2 * np.pi, 4097)
    curve = np.column_stack(
        (0.085 * np.sin(phase), 0.090 * np.sin(2 * phase), 0.050 * (np.cos(3 * phase) - 1))
    )
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    fraction = np.linspace(0, 1, steps + 1)
    # 两端各用 10% 时间平滑起停，其余部分按等弧长速度采样。
    ramp = 0.1
    half = np.minimum(fraction, 1 - fraction)
    edge = np.minimum(half, ramp)
    distance = (edge - ramp / np.pi * np.sin(np.pi * edge / ramp)) / 2
    distance += np.maximum(half - ramp, 0)
    progress = np.where(fraction <= 0.5, distance, 1 - ramp - distance) / (1 - ramp)
    return np.column_stack([np.interp(progress * lengths[-1], lengths, axis) for axis in curve.T])


def figure_eight_policy(
    start: np.ndarray, steps: int, policy: PolicyConfig
) -> Callable[[Observation], np.ndarray]:
    """生成固定轨迹的世界系动作块，返回与 checkpoint 相同的可执行前缀。"""
    positions = start[:3] + figure_eight_offsets(steps)
    plan = np.column_stack((positions, np.broadcast_to(start[3:], (len(positions), 6))))
    first = 0

    def predict(observation: Observation) -> np.ndarray:
        nonlocal first
        indices = np.minimum(np.arange(first + 1, first + 1 + policy.action_horizon), steps)
        first += policy.action_steps
        return plan[indices][: policy.action_steps]

    return predict


def configure_policy_compile(policy: Any, compile_mode: str) -> None:
    """为策略采样入口应用 ``torch.compile``，与 SmolVLA 内置编译路径一致。

    Args:
        policy: 已加载到推理设备的 LeRobot 策略实例。
        compile_mode: ``torch.compile`` 模式（如 ``default``）。
    """
    import torch

    model = getattr(policy, "model", None)
    if model is not None and callable(getattr(model, "sample_actions", None)):
        model.sample_actions = torch.compile(model.sample_actions, mode=compile_mode)
    else:
        policy.predict_action_chunk = torch.compile(policy.predict_action_chunk, mode=compile_mode)


def build_rtc_engine(
    runtime: Any,
    robot: ElfinWelding,
    task: str,
    action_hz: float,
    config: ElfinControlConfig,
    rtc_plan: ResolvedRTCPlan,
    shutdown_event: Event,
) -> WeldingRTCInferenceEngine:
    """按统一 RTC 方案校验并初始化本地或远端策略，构造焊接异步 RTC 引擎。

    Args:
        runtime: 已加载好的本地（PyTorch/JAX）或远端代理运行时。
        robot: 已连接的 ``ElfinWelding`` 实例。
        task: 任务自然语言指令。
        action_hz: 目标动作下发频率（Hz）。
        config: 命令行控制配置。
        rtc_plan: 由 :func:`resolve_rtc_plan` 解析的统一 RTC 运行方案。
        shutdown_event: 后台线程发生致命异常时用于中止主循环的事件。

    Returns:
        就绪的 ``WeldingRTCInferenceEngine`` 实例。
    """
    assert rtc_plan.rtc_config is not None
    configure_runtime_rtc(runtime, rtc_plan)

    hw_features = hw_to_dataset_features(robot.observation_features, "observation")
    action_keys = list(robot.action_features.keys())
    return WeldingRTCInferenceEngine(
        runtime=runtime,
        task=task,
        robot=robot,
        hw_features=hw_features,
        keys=action_keys,
        rtc_config=rtc_plan.rtc_config,
        fps=action_hz,
        queue_threshold=rtc_plan.queue_threshold,
        use_torch_compile=config.use_torch_compile,
        compile_warmup_inferences=config.compile_warmup_inferences,
        shutdown_event=shutdown_event,
    )


def run_rtc_rollout(
    robot: ElfinWelding,
    engine: WeldingRTCInferenceEngine,
    config: ElfinControlConfig,
    action_hz: float,
    steps: int,
    shutdown_event: Event,
) -> int:
    """按固定节拍执行异步 RTC 推理与伺服下发，返回总推理块数。

    Args:
        robot: 已连接的 Elfin 机器人实例。
        engine: 焊接异步 RTC 推理引擎。
        config: 命令行控制配置。
        action_hz: 动作点下发频率（Hz）。
        steps: 计划下发的总动作点数。
        shutdown_event: 用于感知后台推理致命错误的事件。

    Returns:
        本次执行实际完成的 RTC 预测次数。

    Raises:
        RuntimeError: 后台 RTC 推理线程发生不可恢复错误。
    """
    # 进入伺服控制循环前先同步预热无前缀与带前缀路径，避免冷启动耗时污染 RTC 延迟估计。
    engine.warmup_compile(robot.get_observation())
    refresh_cameras_after_warmup(robot)
    if config.execute:
        robot.start_servo(action_hz)

    period_s = 1.0 / action_hz
    played = 0
    engine.reset()
    engine.start()
    engine.resume()
    try:
        while played < steps and not shutdown_event.is_set():
            loop_start = perf_counter()
            engine.notify_observation(robot.get_observation())
            action = engine.get_action(None)
            if action is not None:
                if config.execute:
                    robot.send_action(
                        dict(zip(ABSOLUTE_ACTION_NAMES, action.tolist(), strict=True))
                    )
                played += 1
            sleep(max(0.0, period_s - (perf_counter() - loop_start)))
        if config.execute and not shutdown_event.is_set():
            robot.wait_for_actions()
            sleep(SERVO_LOOKAHEAD_S)
    finally:
        engine.stop()
    if engine.failed:
        raise RuntimeError("Welding RTC 后台推理线程异常中止")
    return engine.inference_count


def run_sync_rollout(
    robot: ElfinWelding,
    predict: Callable[[Observation], np.ndarray],
    task: str,
    config: ElfinControlConfig,
    action_hz: float,
    steps: int,
) -> int:
    """串行预测并执行动作块，当前前缀完成后再采样下一块 TCP 锚点。"""
    if config.execute:
        robot.start_servo(action_hz)
    played = chunks = 0
    while played < steps:
        # 当前前缀完成后才读取新锚点；提前预测却不做时间对齐会造成换块回退。
        targets = predict(robot.policy_observation(task))[: steps - played]
        if not len(targets):
            raise ValueError("策略返回了空动作块")
        played += len(targets)
        tick = perf_counter()
        for target in targets:
            sleep(max(0.0, tick - perf_counter()))
            if config.execute:
                robot.send_action(dict(zip(ABSOLUTE_ACTION_NAMES, target, strict=True)))
            tick = max(tick + 1 / action_hz, perf_counter())
        if config.execute:
            robot.wait_for_actions()
        else:
            sleep(max(0.0, tick - perf_counter()))
        chunks += 1
    if config.execute:
        sleep(SERVO_LOOKAHEAD_S)
    return chunks


@cli
def main(config: ElfinControlConfig) -> None:
    """从录制配置连接设备，从项目配置选择动作块节拍和策略。"""
    # Draccus 通过 YAML 解析 CLI 值，未加内层引号的 off 会被转换成 False。
    mode = config.rtc_mode.lower() if config.rtc_mode else None
    if mode == "false":
        mode = "off"
    if config.flexrlt_checkpoint:
        from welding_path_vla.rl.networks import FlexRLTAgent
        from welding_path_vla.rl.real_run import run_inference

        if config.remote_url or config.checkpoint or config.app_config or config.task:
            raise ValueError("Use the local base, task and processors bound to the Actor")
        agent = FlexRLTAgent.load_actor(config.flexrlt_checkpoint, config.device)
        if (mode and mode != agent.config.rtc_mode) or (
            config.rtc and agent.config.rtc_mode != "guided"
        ):
            raise ValueError("RTC mode conflicts with the exported Actor")
        cfg = replace(
            agent.config,
            execute=config.execute,
            confirm_before_episode=True,
            host=config.host,
            workcell_path=config.workcell_path,
            duration_s=config.duration_s,
            record_config=str(config.record_config or agent.config.record_config),
        )
        run_inference(cfg, agent)
        return
    settings = compose_config(config.record_config or "configs/real_record.yaml")
    recorded = decode(RobotConfig, settings["robot"])
    app = AppConfig.load(config.app_config or recorded.scene_config)
    robot = ElfinWelding(replace(recorded, host=config.host or recorded.host, active=True))
    robot.task = app.task
    task = config.task or settings["dataset"]["single_task"]
    action_hz = recorded.fps / app.policy.action_stride
    steps = round(config.duration_s * action_hz)
    checkpoint = config.checkpoint or app.policy.checkpoint
    remote_url = config.remote_url or app.deployment.remote_url
    if config.rtc_log_chunks:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    rtc_plan = resolve_rtc_plan(
        app.deployment.rtc,
        mode=mode,
        rtc=config.rtc,
        execution_horizon=config.execution_horizon,
        queue_threshold=config.queue_threshold,
        max_guidance_weight=config.max_guidance_weight,
        prefix_attention_schedule=config.prefix_attention_schedule,
    )
    warn_legacy_rtc_flag(
        rtc_plan,
        rtc=config.rtc,
        mode=mode,
        has_yaml_rtc=app.deployment.rtc is not None,
    )
    if rtc_plan.enabled and not checkpoint and not remote_url:
        raise ValueError("RTC 模式需要提供 --checkpoint、--remote_url 或在 app_config 中配置对应项")

    horizon = app.policy.action_horizon
    runtime: Any = None
    if remote_url:
        from welding_path_vla.policies.remote import RemoteLeRobotRuntime

        runtime = RemoteLeRobotRuntime(
            base_url=remote_url,
            timeout_s=app.deployment.remote_timeout_s,
            jpeg_quality=app.deployment.remote_jpeg_quality,
            image_size=app.deployment.remote_image_size,
            action_steps=app.policy.action_steps,
        )
        runtime.reset()
        horizon = runtime.chunk_size
    elif checkpoint:
        from welding_path_vla.policies.factory import get_policy_pipeline

        runtime = get_policy_pipeline(app.policy.family).load_runtime(
            app,
            checkpoint,
            action_steps=app.policy.action_steps,
        )
        runtime.reset()
        info_fn = getattr(runtime, "runtime_info", None)
        horizon = (
            int(info_fn()["chunk_size"])
            if callable(info_fn)
            else int(runtime.policy.config.chunk_size)
        )
        if config.use_torch_compile and hasattr(runtime, "policy"):
            configure_policy_compile(runtime.policy, config.compile_mode)

    try:
        with robot:
            initial = robot.policy_observation(task)
            rtc_telemetry: dict[str, Any] | None = None
            if rtc_plan.enabled:
                assert runtime is not None
                shutdown_event = Event()
                engine = build_rtc_engine(
                    runtime, robot, task, action_hz, config, rtc_plan, shutdown_event
                )
                chunks = run_rtc_rollout(robot, engine, config, action_hz, steps, shutdown_event)
                rtc_telemetry = engine.telemetry_summary()
            else:
                if runtime is not None and not remote_url and config.use_torch_compile:
                    runtime.predict_absolute_chunk(initial)
                    runtime.reset()
                    refresh_cameras_after_warmup(robot)
                position, quaternion = initial.state[6:9], initial.state[9:13]
                start = np.r_[position, rotation_to_6d_rows(quaternion_to_matrix(quaternion))]
                if runtime is not None:
                    predict = runtime.predict_absolute_chunk
                else:
                    predict = figure_eight_policy(start, steps, app.policy)
                chunks = run_sync_rollout(robot, predict, task, config, action_hz, steps)

            report: dict[str, Any] = {
                "host": robot.config.host,
                "execute": config.execute,
                "rtc": rtc_plan.enabled,
                "rtc_mode": rtc_plan.mode,
                "cameras": {
                    name: "black" if isinstance(camera, BlackCamera) else "device"
                    for name, camera in robot.cameras.items()
                },
                "task": initial.instruction,
                "state_size": initial.state.size,
                "checkpoint": checkpoint,
                "remote_url": remote_url,
                "chunks": chunks,
                "action_hz": action_hz,
                "action_horizon": horizon,
                "action_steps": app.policy.action_steps,
            }
            if rtc_plan.enabled and rtc_plan.rtc_config is not None:
                report["execution_horizon"] = rtc_plan.rtc_config.execution_horizon
                report["queue_threshold"] = rtc_plan.queue_threshold
                if rtc_telemetry is not None:
                    report["rtc_telemetry"] = rtc_telemetry
            if remote_url and runtime is not None:
                report["last_rtt_ms"] = round(runtime.last_rtt_ms, 2)
                report["last_server_ms"] = round(runtime.last_server_ms, 2)
                report["last_payload_bytes"] = runtime.last_payload_bytes
            output_json(report)
    finally:
        close = getattr(runtime, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    main()
