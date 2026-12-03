"""在 LeRobot 原生 rollout 中复用焊接模型的整块推理、RTC 与 ServoP。"""

from __future__ import annotations

import logging
import math
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Lock, Thread
from time import perf_counter, sleep
from typing import Any

import torch
from lerobot.policies.rtc import ActionQueue, LatencyTracker
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import NormalizerProcessorStep
from lerobot.processor.converters import TransitionKey, create_transition
from lerobot.rollout import BaseStrategyConfig
from lerobot.rollout.inference import RTCInferenceConfig, SyncInferenceConfig
from lerobot.rollout.inference.base import InferenceEngine
from lerobot.scripts import lerobot_rollout
from lerobot.utils.feature_utils import build_dataset_frame

# 导入项目自定义 processor 模块，确保 lerobot-rollout 反序列化 checkpoint 时完成注册。
from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.geometry import relative_ee_actions_from_absolute
from welding_path_vla.dataset.actions import ABSOLUTE_ACTION_NAMES
from welding_path_vla.policies.action_processors import (
    RelativeEEActionsProcessorStep,
    connect_relative_processors,
)
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.runtime import LeRobotRuntime, apply_inference_overrides
from welding_path_vla.policies.spec import POLICY_SPECS, LeRobotPolicySpec
from welding_path_vla.policies.traj_vla_qwen import (  # noqa: F401
    geometry_grounding,
    processor_traj_vla_qwen,
)
from welding_path_vla.policies.traj_vla_qwen.configuration_traj_vla_qwen import TrajVLAQwenConfig
from welding_path_vla.policies.trajectory_vla.configuration_trajectory_vla import (
    TrajectoryVLAConfig,
)
from welding_path_vla.policies.vla_adapter import processor_vla_adapter  # noqa: F401
from welding_path_vla.policies.vla_adapter.configuration_vla_adapter import VLAAdapterConfig
from welding_path_vla.policies.welding_prompt import configure_welding_prompt_builder

from .adapter import ElfinWelding, ElfinWeldingConfig

logger = logging.getLogger(__name__)

# RTC 后台线程空闲或队列充足时的轮询间隔（秒）。
RTC_IDLE_SLEEP_S = 0.01
# RTC 单次瞬时推理异常后的重试退避时间（秒）。
RTC_ERROR_RETRY_DELAY_S = 0.5
# RTC 允许连续出错的最大次数，达到后中止整次 rollout。
RTC_MAX_CONSECUTIVE_ERRORS = 10
# 退出时等待 RTC 后台线程结束的最长超时时间（秒）。
RTC_JOIN_TIMEOUT_S = 3.0
# 编译预热结束后等待各路物理相机重新输出新帧的超时时间（毫秒）。
CAMERA_REFRESH_TIMEOUT_MS = 2000.0

native_context_builder = lerobot_rollout.build_rollout_context


def refresh_cameras_after_warmup(robot: ElfinWelding) -> None:
    """编译预热结束后等待各路相机产出新帧，避免首帧触发陈旧帧超时。

    ``torch.compile`` 期间 TorchDynamo 与 Inductor 会长时间占用 Python GIL 和 CPU，
    导致 ``OpenCVCamera`` 后台取帧线程暂时饥饿、时间戳超过 500 ms 阈值。同步等待
    每路相机重新采集一帧后再进入控制循环，可确保 ``read_latest`` 首帧即为新鲜图像。

    Args:
        robot: 已连接的 Elfin 机器人实例。
    """
    for camera in robot.cameras.values():
        camera.async_read(timeout_ms=CAMERA_REFRESH_TIMEOUT_MS)


def policy_spec_for_type(policy_type: str) -> LeRobotPolicySpec:
    """按 LeRobot ``config.type`` 或项目 ``family`` 查找策略规格。

    Args:
        policy_type: 模型配置中的策略类型名（如 ``smolvla``、``pi05``）。

    Returns:
        匹配的策略规格对象。

    Raises:
        ValueError: 未注册对应的策略规格。
    """
    for spec in POLICY_SPECS.values():
        if policy_type in (spec.policy_type, spec.family):
            return spec
    raise ValueError(f"policy pipeline is not implemented: {policy_type}")


def reanchor_rtc_prefix(
    prev_actions_absolute: torch.Tensor,
    relative_step: RelativeEEActionsProcessorStep,
    normalizer_step: NormalizerProcessorStep | None,
    device: torch.device,
    execution_horizon: int,
    pad_to_horizon: bool,
) -> torch.Tensor:
    """将上一块剩余的世界系绝对动作重锚定到当前 TCP 坐标系并归一化。

    RTC 在去噪时需要用上一块未执行前缀引导新动作块。由于焊接模型在当前观测 TCP
    坐标系下输出归一化 SE(3) 相对动作，因此必须先把旧块世界系目标转换到本次观测
    缓存的 TCP 锚点下，再经过训练统计量归一化，保证新旧块处于同一模型动作空间。

    Args:
        prev_actions_absolute: 上一块未执行的世界系 9D 绝对目标 ``[T, 9]``。
        relative_step: 已在当前观测上运行过的相对动作处理器，提供最新 TCP 锚点。
        normalizer_step: 模型前置归一化处理器；无归一化时为 ``None``。
        device: 策略推理所在设备。
        execution_horizon: RTC 前缀引导窗口长度（步数）。
        pad_to_horizon: 开启 ``torch.compile`` 时是否零填充到固定长度以避免重编译。

    Returns:
        对齐到当前 TCP 锚点且与模型输出同尺度的前缀张量 ``[T_prefix, 9]``。
    """
    if relative_step.anchor_positions is None or relative_step.anchor_quaternions is None:
        raise RuntimeError("RTC 重锚定缺少当前观测缓存的 TCP 锚点")
    anchor_pos = relative_step.anchor_positions.to(device=device, dtype=torch.float32)
    anchor_quat = relative_step.anchor_quaternions.to(device=device, dtype=torch.float32)
    prev_batch = prev_actions_absolute.detach().unsqueeze(0).to(device=device, dtype=torch.float32)
    relative = relative_ee_actions_from_absolute(prev_batch, anchor_pos, anchor_quat)[0]
    if normalizer_step is not None:
        relative = normalizer_step(create_transition(action=relative))[TransitionKey.ACTION]
    steps, action_dim = relative.shape
    if steps > execution_horizon:
        relative = relative[:execution_horizon]
    elif pad_to_horizon and steps < execution_horizon:
        padded = torch.zeros((execution_horizon, action_dim), dtype=relative.dtype, device=device)
        padded[:steps] = relative
        relative = padded
    return relative.to(device=device)


class WeldingInferenceEngine(InferenceEngine):
    """适配官方观测格式，逐点消费项目运行时的绝对动作队列。"""

    def __init__(
        self,
        runtime: LeRobotRuntime,
        task: str,
        robot: ElfinWelding,
        hw_features: dict[str, Any],
        keys: list[str],
    ):
        self.runtime, self.task, self.robot = runtime, task, robot
        self.hw_features = hw_features
        self.order = [ABSOLUTE_ACTION_NAMES.index(key.removesuffix(".pos")) for key in keys]

    def start(self) -> None:
        """推理在官方调用线程内运行。"""

    def stop(self) -> None:
        """ServoP 由机器人的断开流程停止。"""

    def reset(self) -> None:
        self.runtime.reset()

    def warmup_compile(self, raw_obs: dict[str, Any]) -> None:
        """进入控制循环前同步完成一次前向编译预热，避免首拍阻塞相机线程。

        Args:
            raw_obs: 预热使用的单帧原始硬件观测快照。
        """
        started = perf_counter()
        frame = build_dataset_frame(self.hw_features, raw_obs, prefix="observation")
        observation = Observation.from_state(
            perf_counter(),
            {name: frame[f"observation.images.{name}"] for name in self.robot.cameras},
            frame["observation.state"],
            self.robot.task,
            self.task,
        )
        logger.info("开始 Welding Sync 编译预热...")
        self.runtime.predict_absolute_chunk(observation)
        self.runtime.reset()
        logger.info("Welding Sync 编译预热完成 (%.1fs)", perf_counter() - started)

    def get_action(self, obs_frame: dict | None) -> torch.Tensor | None:
        if obs_frame is None:
            return None
        observation = Observation.from_state(
            perf_counter(),
            {name: obs_frame[f"observation.images.{name}"] for name in self.robot.cameras},
            obs_frame["observation.state"],
            self.robot.task,
            self.task,
        )
        return torch.from_numpy(self.runtime.select_action(observation)[self.order])


class WeldingRTCInferenceEngine(InferenceEngine):
    """适配焊接 SE(3) 相对动作与结构化提示词的异步 RTC 推理引擎。

    在后台线程中异步调用 ``predict_action_chunk``，并把 ``ActionQueue`` 中尚未执行
    的世界系绝对目标重锚定到当前 TCP 坐标系作为 RTC 引导前缀；主控循环通过
    ``notify_observation`` 投递最新观测，并通过 ``get_action`` 无阻塞取点下发。
    """

    def __init__(
        self,
        runtime: LeRobotRuntime,
        task: str,
        robot: ElfinWelding,
        hw_features: dict[str, Any],
        keys: list[str],
        rtc_config: RTCConfig,
        fps: float,
        queue_threshold: int = 30,
        use_torch_compile: bool = False,
        compile_warmup_inferences: int = 2,
        shutdown_event: Event | None = None,
    ) -> None:
        self.runtime = runtime
        self.task = task
        self.robot = robot
        self.hw_features = hw_features
        self.rtc_config = rtc_config
        self.fps = fps
        self.queue_threshold = queue_threshold
        self.use_torch_compile = use_torch_compile
        self.compile_warmup_inferences = compile_warmup_inferences
        self.global_shutdown_event = shutdown_event
        # 从项目统一 9D 动作顺序重排到 LeRobot 期望的 ordered_action_keys 顺序。
        self.order = [ABSOLUTE_ACTION_NAMES.index(key.removesuffix(".pos")) for key in keys]

        self.relative_step = next(
            (
                step
                for step in runtime.preprocessor.steps
                if isinstance(step, RelativeEEActionsProcessorStep)
            ),
            None,
        )
        self.normalizer_step = next(
            (
                step
                for step in runtime.preprocessor.steps
                if isinstance(step, NormalizerProcessorStep)
            ),
            None,
        )

        # 线程间共享的动作队列、最新观测快照与生命周期状态。
        self.action_queue: ActionQueue | None = None
        self.latest_obs: dict[str, Any] | None = None
        self.inference_count = 0
        self.obs_lock = Lock()
        self.inference_lock = Lock()
        self.policy_active = Event()
        self.compile_warmup_done = Event()
        self.shutdown_event = Event()
        self.rtc_error = Event()
        self.worker_thread: Thread | None = None
        if not self.use_torch_compile:
            self.compile_warmup_done.set()

    @property
    def ready(self) -> bool:
        """``torch.compile`` 预热完成后返回 ``True``；未启用编译时始终为 ``True``。"""
        return self.compile_warmup_done.is_set()

    @property
    def failed(self) -> bool:
        """后台 RTC 推理线程发生不可恢复错误时返回 ``True``。"""
        return self.rtc_error.is_set()

    def start(self) -> None:
        """初始化动作队列并启动后台 RTC 推理线程。"""
        self.action_queue = ActionQueue(self.rtc_config)
        self.latest_obs = None
        self.shutdown_event.clear()
        self.rtc_error.clear()
        self.worker_thread = Thread(target=self.run_loop, daemon=True, name="WeldingRTCInference")
        self.worker_thread.start()

    def stop(self) -> None:
        """通知后台 RTC 线程退出并等待收尾。"""
        self.shutdown_event.set()
        self.policy_active.clear()
        if self.worker_thread is not None and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=RTC_JOIN_TIMEOUT_S)
            if self.worker_thread.is_alive():
                logger.warning("Welding RTC 线程在 %.1fs 内未退出", RTC_JOIN_TIMEOUT_S)
            self.worker_thread = None

    def pause(self) -> None:
        """暂停后台推理。"""
        self.policy_active.clear()

    def resume(self) -> None:
        """恢复后台推理。"""
        self.policy_active.set()

    def reset(self) -> None:
        """重置策略、处理器状态及已缓存动作队列。"""
        with self.inference_lock:
            self.runtime.reset()
            if self.action_queue is not None:
                self.action_queue.clear()

    def warmup_compile(self, raw_obs: dict[str, Any]) -> None:
        """在进入 30 Hz 控制循环和启动 ServoP 前同步完成 RTC 编译预热。

        RTC 需要同时编译无前缀首帧图和带 SE(3) 重锚定前缀的引导图。将编译提前到
        控制循环之前执行，既能避免编译期间 GIL/CPU 满载导致 ``OpenCVCamera``
        触发 500 ms 陈旧帧超时，也能防止编译耗时挤占 ``--duration`` 有效运动时长。

        Args:
            raw_obs: 机器人连接后采样的一帧原始硬件观测快照。
        """
        # 至少跑 2 次：第 1 次编译无前缀首帧图，第 2 次起队列非空并编译带前缀引导图。
        warmup_runs = max(2, self.compile_warmup_inferences)
        temp_queue = ActionQueue(self.rtc_config)
        temp_tracker = LatencyTracker()
        step_period_s = 1.0 / self.fps
        total_started = perf_counter()
        logger.info("开始 Welding RTC 同步编译预热 (共 %d 次推理)...", warmup_runs)
        for index in range(warmup_runs):
            elapsed = self.infer_once(raw_obs, temp_queue, temp_tracker, step_period_s)
            logger.info(
                "Welding RTC 编译预热 %d/%d 完成 (%.1fs)",
                index + 1,
                warmup_runs,
                elapsed,
            )
        self.runtime.reset()
        self.inference_count = 0
        self.compile_warmup_done.set()
        logger.info(
            "Welding RTC 同步编译预热全部完成 (总耗时 %.1fs)",
            perf_counter() - total_started,
        )

    def notify_observation(self, obs: dict) -> None:
        """缓存主控循环读取的最新硬件观测供后台推理消费。"""
        with self.obs_lock:
            self.latest_obs = obs

    def get_action(self, obs_frame: dict | None) -> torch.Tensor | None:
        """从动作队列无阻塞弹出下一帧世界系动作，队列为空时返回 ``None``。"""
        if self.action_queue is None:
            return None
        action = self.action_queue.get()
        if action is None:
            return None
        return action[self.order]

    def build_observation(self, raw_obs: dict[str, Any]) -> Observation:
        """把官方原始硬件字典整理为包含焊接任务条件的项目 ``Observation``。"""
        frame = build_dataset_frame(self.hw_features, raw_obs, prefix="observation")
        return Observation.from_state(
            perf_counter(),
            {name: frame[f"observation.images.{name}"] for name in self.robot.cameras},
            frame["observation.state"],
            self.robot.task,
            self.task,
        )

    def infer_once(
        self,
        raw_obs: dict[str, Any],
        queue: ActionQueue,
        latency_tracker: LatencyTracker,
        step_period_s: float,
    ) -> float:
        """执行一次完整的 RTC 预测、SE(3) 解码和队列融合。

        Args:
            raw_obs: 本次推理使用的最新硬件观测快照。
            queue: 主控线程与推理线程共享的动作队列。
            latency_tracker: 历史推理延迟追踪器，用于估计 ``inference_delay``。
            step_period_s: 控制节拍周期 ``1 / fps``（秒）。

        Returns:
            本次推理从预处理到后处理完成的总耗时（秒）。
        """
        started = perf_counter()
        idx_before = queue.get_action_index()
        prev_abs = queue.get_processed_left_over()
        has_prev = prev_abs is not None and prev_abs.numel() > 0
        estimated_latency = latency_tracker.max()
        delay = (
            math.ceil(estimated_latency / step_period_s)
            if (has_prev and estimated_latency)
            else 0
        )
        device = torch.device(self.runtime.device)

        with self.inference_lock:
            observation = self.build_observation(raw_obs)
            processed_obs = self.runtime.preprocessor(self.runtime.observation_sample(observation))
            prev_left_over = None
            if has_prev and prev_abs is not None:
                if self.relative_step is not None:
                    prev_left_over = reanchor_rtc_prefix(
                        prev_abs,
                        self.relative_step,
                        self.normalizer_step,
                        device,
                        self.rtc_config.execution_horizon,
                        pad_to_horizon=self.use_torch_compile,
                    )
                else:
                    prev_orig = queue.get_left_over()
                    if prev_orig is not None and prev_orig.numel() > 0:
                        prev_left_over = prev_orig[: self.rtc_config.execution_horizon].to(device)

            # RTC 内部在 enable_grad 下求引导梯度，不能使用 inference_mode。
            with torch.no_grad():
                with self.runtime.autocast_context():
                    actions = self.runtime.policy.predict_action_chunk(
                        processed_obs,
                        inference_delay=delay,
                        prev_chunk_left_over=prev_left_over,
                    )
                original = actions[0].detach().clone()
                absolute = self.runtime.postprocessor(actions)[0].detach().to(torch.float64).cpu()

        elapsed = perf_counter() - started
        real_delay = math.ceil(elapsed / step_period_s) if has_prev else 0
        queue.merge(original, absolute, real_delay, idx_before)
        self.inference_count += 1
        return elapsed

    def run_loop(self) -> None:
        """后台循环：队列余量低于阈值时异步预测新块并更新延迟估计。"""
        try:
            latency_tracker = LatencyTracker()
            step_period_s = 1.0 / self.fps
            # 若进循环前已完成同步编译预热，则无需在正式控制阶段重复丢弃延迟样本。
            warmup_required = (
                0
                if self.compile_warmup_done.is_set()
                else max(1, self.compile_warmup_inferences)
            )
            inference_count = 0
            consecutive_errors = 0

            while not self.shutdown_event.is_set():
                if not self.policy_active.is_set():
                    sleep(RTC_IDLE_SLEEP_S)
                    continue
                queue = self.action_queue
                with self.obs_lock:
                    raw_obs = self.latest_obs
                if queue is None or raw_obs is None or queue.qsize() > self.queue_threshold:
                    sleep(RTC_IDLE_SLEEP_S)
                    continue

                try:
                    elapsed = self.infer_once(raw_obs, queue, latency_tracker, step_period_s)
                    inference_count += 1
                    consecutive_errors = 0
                    is_warmup = self.use_torch_compile and inference_count <= warmup_required
                    if is_warmup:
                        latency_tracker.reset()
                    else:
                        latency_tracker.add(elapsed)
                    if (
                        is_warmup
                        and inference_count >= warmup_required
                        and not self.compile_warmup_done.is_set()
                    ):
                        self.compile_warmup_done.set()
                        logger.info("Welding RTC 编译预热完成 (%d 次推理)", inference_count)
                except Exception as error:
                    consecutive_errors += 1
                    logger.error(
                        "Welding RTC 推理出错 (%d/%d): %s",
                        consecutive_errors,
                        RTC_MAX_CONSECUTIVE_ERRORS,
                        error,
                    )
                    logger.debug(traceback.format_exc())
                    if consecutive_errors >= RTC_MAX_CONSECUTIVE_ERRORS:
                        raise
                    sleep(RTC_ERROR_RETRY_DELAY_S)
        except Exception as error:
            logger.error("Welding RTC 后台线程发生致命错误: %s", error)
            logger.error(traceback.format_exc())
            self.rtc_error.set()
            self.compile_warmup_done.set()
            if self.global_shutdown_event is not None:
                self.global_shutdown_event.set()


@contextmanager
def elfin_policy_loading(inference_dtype: str | None) -> Iterator[None]:
    """在官方 context 加载策略期间注入本地策略查找、CPU PEFT 合并和推理精度。

    LeRobot 原生 ``build_rollout_context`` 仅内置官方策略表，且加载 PEFT 模型后会
    直接把未合并的双份权重搬运到 GPU。此上下文在不修改 LeRobot 源码的前提下，
    回退到项目策略表、在 CPU 上完成 ``merge_and_unload()`` 并在上卡前转换目标精度；

    Args:
        inference_dtype: 部署配置中的推理精度（``None``、``float32`` 或 ``bfloat16``）。
    """
    import lerobot.rollout.context as rollout_context
    import peft

    original_get_policy_class = rollout_context.get_policy_class
    original_peft_descriptor = peft.PeftModel.__dict__["from_pretrained"]
    original_peft_loader = peft.PeftModel.from_pretrained

    def cast_for_inference(policy: Any) -> Any:
        if inference_dtype == "bfloat16":
            return policy.to(dtype=torch.bfloat16)
        return policy

    def resolve_policy_class(name: str) -> Any:
        try:
            policy_class = original_get_policy_class(name)
        except ValueError:
            policy_class = policy_spec_for_type(name).policy_class()
        if inference_dtype != "bfloat16":
            return policy_class

        class PrecisionPolicyLoader:
            """在搬运到推理设备前按部署配置在 CPU 上转换非 PEFT 权重精度。"""

            @staticmethod
            def from_pretrained(*args: Any, **kwargs: Any) -> Any:
                cfg = kwargs.get("config")
                is_peft = cfg is not None and getattr(cfg, "use_peft", False)
                original_device = (
                    getattr(cfg, "device", None) if (cfg is not None and not is_peft) else None
                )
                if original_device is not None:
                    cfg.device = "cpu"
                try:
                    policy = policy_class.from_pretrained(*args, **kwargs)
                finally:
                    if original_device is not None:
                        cfg.device = original_device
                if is_peft:
                    return policy
                return cast_for_inference(policy)

        return PrecisionPolicyLoader

    def load_and_merge_peft(*args: Any, **kwargs: Any) -> Any:
        merged = original_peft_loader(*args, **kwargs).merge_and_unload()
        return cast_for_inference(merged)

    rollout_context.get_policy_class = resolve_policy_class
    peft.PeftModel.from_pretrained = staticmethod(load_and_merge_peft)
    try:
        yield
    finally:
        rollout_context.get_policy_class = original_get_policy_class
        peft.PeftModel.from_pretrained = original_peft_descriptor


def build_elfin_rollout_context(config, shutdown_event):
    """沿用官方 context，为 Elfin 接好整块解码、RTC 与高频伺服。"""
    if not isinstance(config.robot, ElfinWeldingConfig):
        return native_context_builder(config, shutdown_event)
    if not config.robot.active:
        raise ValueError("Elfin rollout 需要 --robot.active=true")
    if not isinstance(config.strategy, BaseStrategyConfig) or not isinstance(
        config.inference, (SyncInferenceConfig, RTCInferenceConfig)
    ):
        raise ValueError("Elfin rollout 请使用 --strategy.type=base 且 --inference.type=sync|rtc")
    if config.interpolation_multiplier != 1:
        raise ValueError("Elfin 已在 ServoP 线程插值, 请使用 --interpolation_multiplier=1")

    app_config = AppConfig.load(config.robot.scene_config)
    deployment = app_config.deployment
    inference_dtype = deployment.inference_dtype
    with elfin_policy_loading(inference_dtype):
        ctx = native_context_builder(config, shutdown_event)
    robot = ctx.hardware.robot_wrapper.inner
    try:
        policy = ctx.policy.policy
        apply_inference_overrides(
            policy.config,
            action_steps=None,
            inference_steps=deployment.inference_steps,
            flow_noise_scale=deployment.flow_noise_scale,
            flow_num_samples=deployment.flow_num_samples,
        )
        preprocessor, postprocessor = ctx.policy.preprocessor, ctx.policy.postprocessor
        uses_welding_pipeline = isinstance(
            policy.config, (TrajectoryVLAConfig, TrajVLAQwenConfig, VLAAdapterConfig)
        ) or any(
            isinstance(step, RelativeEEActionsProcessorStep) for step in preprocessor.steps
        )
        if uses_welding_pipeline:
            connect_relative_processors(preprocessor, postprocessor, require_saved=True)
            configure_welding_prompt_builder(preprocessor)
            prepare = getattr(policy, "prepare_for_inference", None)
            if callable(prepare):
                prepare()
            spec = policy_spec_for_type(policy.config.type)
            runtime = LeRobotRuntime(
                policy,
                preprocessor,
                postprocessor,
                config.device,
                spec,
                inference_dtype=inference_dtype,
            )
            if isinstance(config.inference, RTCInferenceConfig):
                if (
                    config.inference.rtc.enabled
                    and getattr(policy, "rtc_processor", None) is None
                ):
                    raise ValueError(f"当前策略 {policy.config.type} 不支持 RTC 推理")
                ctx.policy.inference = WeldingRTCInferenceEngine(
                    runtime=runtime,
                    task=config.task,
                    robot=robot,
                    hw_features=ctx.data.hw_features,
                    keys=ctx.data.ordered_action_keys,
                    rtc_config=config.inference.rtc,
                    fps=config.fps,
                    queue_threshold=config.inference.queue_threshold,
                    use_torch_compile=config.use_torch_compile,
                    compile_warmup_inferences=config.compile_warmup_inferences,
                    shutdown_event=shutdown_event,
                )
            else:
                ctx.policy.inference = WeldingInferenceEngine(
                    runtime,
                    config.task,
                    robot,
                    ctx.data.hw_features,
                    ctx.data.ordered_action_keys,
                )
            if config.use_torch_compile:
                ctx.policy.inference.warmup_compile(robot.get_observation())
                refresh_cameras_after_warmup(robot)
        # 官方回初始位按同名关节键构造动作，Elfin 的观测和 TCP 动作键不同。
        ctx.hardware.initial_position = None
        robot.start_servo(config.fps)
        return ctx
    except BaseException:
        robot.disconnect()
        raise


def install_rollout_support() -> None:
    """让 LeRobot 0.6.0 的原生 CLI 采用 Elfin 兼容入口。"""
    lerobot_rollout.build_rollout_context = build_elfin_rollout_context
