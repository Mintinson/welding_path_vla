"""复用真机推理链路的 LeRobot 数据集开环推理与脚本诊断。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import numpy as np
import torch
from lerobot.configs import RTCAttentionSchedule
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.rtc import ActionQueue
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import NormalizerProcessorStep

from welding_path_vla.core.config import AppConfig, SceneConfig
from welding_path_vla.core.geometry import rotation_from_6d_rows, yaw_degrees_to_matrix
from welding_path_vla.dataset.task_parameters import TASK_DIRECTION, TASK_PARAMETERS
from welding_path_vla.policies.action_processors import (
    RelativeEEActionsProcessorStep,
    reanchor_rtc_prefix,
)
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.checkpoint import resolve_checkpoint
from welding_path_vla.policies.data import CAMERA_KEYS, dataset_feature_array, episode_row_ranges
from welding_path_vla.policies.open_loop_plot import (
    plot_open_loop_trajectory,
    show_open_loop_plots,
)
from welding_path_vla.policies.runtime import LeRobotRuntime
from welding_path_vla.policies.spec import POLICY_SPECS, LeRobotPolicySpec
from welding_path_vla.policies.welding_prompt import DIRECTION_PROMPTS

# 与 CPSServo.send_pose 一致的 Elfin Base 坐标系安全边界（单位：毫米）。
BASE_X_MIN_MM, BASE_X_MAX_MM = -400.0, 200.0
BASE_Y_MIN_MM, BASE_Y_MAX_MM = 200.0, 450.0
BASE_Z_MIN_MM = -15.0

type OpenLoopMode = Literal["sync", "rtc"]


@dataclass(frozen=True, slots=True)
class OpenLoopOptions:
    """开环推理诊断参数。

    Attributes:
        dataset_root: 本地 LeRobot 数据集目录。
        dataset_repo_id: LeRobot 数据集标识，未指定时使用目录名。
        episodes: 需要评估的 episode 编号列表；为 ``None`` 时取前 ``max_episodes`` 条。
        max_episodes: ``episodes`` 为空时默认评估的 episode 数量上限。
        stride: 每隔多少动作步重新输入数据集观测并触发推理；``None`` 时复用 ``n_action_steps``。
        action_stride: 单个动作步对应的数据集帧间隔，默认与真机 30 Hz 数据一致为 1。
        mode: 推理路径模式，``sync`` 复现同步换块，``rtc`` 复现 SE(3) 前缀重锚定与队列融合。
        rtc_delay: RTC 模式下模拟的推理延迟步数，需满足 ``0 <= rtc_delay < stride``。
        execution_horizon: RTC 前缀引导窗口长度（步数）。
        max_guidance_weight: RTC 引导梯度权重上限。
        prefix_attention_schedule: RTC 前缀衰减策略（``EXP``/``LINEAR``/``ZEROS``/``ONES``）。
        task_override: 可选任务文本覆盖；``None`` 时使用数据集原始 ``task``。
        direction_override: 可选方向条件覆盖（``forward``/``reverse``）；
            ``None`` 时使用数据集 ``task.direction``。
        seed: 可选随机种子，用于固定 Flow Matching 采样噪声以便对照排查。
        video_backend: LeRobot 视频解码后端。
        output_dir: 可选输出目录，保存每条 episode 的预测/真值轨迹 ``.npz`` 与 3D 对比图。
        plot: 是否绘制 3D 轨迹对比图；提供 ``output_dir`` 时保存 PNG，未提供时直接弹窗显示。
    """

    dataset_root: Path
    dataset_repo_id: str | None = None
    episodes: list[int] | None = None
    max_episodes: int = 3
    stride: int | None = None
    action_stride: int = 1
    mode: Literal["sync", "rtc"] = "sync"
    rtc_delay: int = 0
    execution_horizon: int = 12
    max_guidance_weight: float = 10.0
    prefix_attention_schedule: str = "EXP"
    task_override: str | None = None
    direction_override: str | None = None
    seed: int | None = 0
    video_backend: str = "pyav"
    output_dir: Path | None = None
    plot: bool = True


@dataclass(frozen=True, slots=True)
class EpisodeOpenLoopMetrics:
    """单条 episode 的开环推理误差、换块连续性与边界检查结果。"""

    episode_index: int
    steps: int
    chunks: int
    task: str
    direction: str | None
    pos_error_mean_mm: float
    pos_error_median_mm: float
    pos_error_p95_mm: float
    pos_error_max_mm: float
    axis_mae_mm: list[float]
    axis_bias_mm: list[float]
    rot_error_mean_deg: float
    rot_error_median_deg: float
    rot_error_p95_deg: float
    rot_error_max_deg: float
    pos_error_by_chunk_step_mm: list[float]
    within_chunk_pos_step_mean_mm: float
    within_chunk_pos_step_max_mm: float
    boundary_pos_jump_mean_mm: float
    boundary_pos_jump_p95_mm: float
    boundary_pos_jump_max_mm: float
    gt_pos_step_mean_mm: float
    gt_pos_step_max_mm: float
    boundary_rot_jump_mean_deg: float
    boundary_rot_jump_max_deg: float
    gt_rot_step_mean_deg: float
    pred_out_of_bounds_steps: int
    gt_out_of_bounds_steps: int
    pred_base_min_mm: list[float]
    pred_base_max_mm: list[float]
    inference_mean_ms: float
    inference_p95_ms: float
    inference_max_ms: float
    trajectory_path: str | None = None
    plot_path: str | None = None


@dataclass(frozen=True, slots=True)
class OpenLoopReport:
    """多条 episode 汇总的开环推理诊断报告。"""

    policy: str
    checkpoint: str
    dataset_root: str
    mode: str
    device: str
    inference_dtype: str | None
    chunk_size: int
    n_action_steps: int
    stride: int
    action_stride: int
    rtc_delay: int
    seed: int | None
    total_steps: int
    total_chunks: int
    pos_error_mean_mm: float
    pos_error_p95_mm: float
    pos_error_max_mm: float
    rot_error_mean_deg: float
    rot_error_p95_deg: float
    rot_error_max_deg: float
    boundary_pos_jump_mean_mm: float
    boundary_pos_jump_max_mm: float
    pred_out_of_bounds_steps: int
    inference_mean_ms: float
    episodes: list[EpisodeOpenLoopMetrics]

    def as_dict(self) -> dict[str, Any]:
        """返回可直接序列化为 JSON 的诊断字典。"""
        return asdict(self)


def policy_spec_for_checkpoint(checkpoint: Path, fallback_family: str) -> LeRobotPolicySpec:
    """优先依据 checkpoint 的 ``config.json`` 识别策略规格，再回退到配置家族名。

    Args:
        checkpoint: 已解析到包含 ``config.json`` 的模型目录。
        fallback_family: 配置中声明的策略家族名。

    Returns:
        匹配的 LeRobot 策略规格。

    Raises:
        ValueError: 未找到已注册的策略规格。
    """
    config_path = checkpoint / "config.json"
    policy_type = None
    if config_path.exists():
        policy_type = json.loads(config_path.read_text(encoding="utf-8")).get("type")
    candidates = [item for item in (policy_type, fallback_family) if item]
    for candidate in candidates:
        for spec in POLICY_SPECS.values():
            if candidate in (spec.policy_type, spec.family):
                return spec
    raise ValueError(f"未注册的策略类型: {candidates}")


def rotation_geodesic_deg(first_6d: np.ndarray, second_6d: np.ndarray) -> np.ndarray:
    """计算两组 6D 旋转表示之间的 SO(3) 测地线角度差（度）。

    Args:
        first_6d: 形状为 ``[N, 6]`` 的第一组 rotation-6D。
        second_6d: 形状为 ``[N, 6]`` 的第二组 rotation-6D。

    Returns:
        形状为 ``[N]`` 的旋转角度误差数组（单位：度）。
    """
    first_rot = rotation_from_6d_rows(np.asarray(first_6d, dtype=np.float64))
    second_rot = rotation_from_6d_rows(np.asarray(second_6d, dtype=np.float64))
    relative = np.matmul(first_rot.swapaxes(-1, -2), second_rot)
    trace = np.trace(relative, axis1=-2, axis2=-1)
    cosine = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def world_positions_to_base_mm(positions_m: np.ndarray, scene: SceneConfig) -> np.ndarray:
    """按 ``CPSServo.send_pose`` 相同外参把世界系位置（米）转到示教器 Base 系（毫米）。

    Args:
        positions_m: 形状为 ``[N, 3]`` 的世界系 TCP 位置（米）。
        scene: 包含机器人基座安装位置与偏航角的场景配置。

    Returns:
        形状为 ``[N, 3]`` 的 Base 系坐标（毫米）。
    """
    base_from_world = yaw_degrees_to_matrix(scene.robot_base_yaw_deg).T
    base_origin = np.asarray(scene.robot_base_position_m, dtype=np.float64)
    offset = np.asarray(positions_m, dtype=np.float64) - base_origin
    return (1000.0 * (offset @ base_from_world.T)).round(9)


def count_out_of_bounds_steps(base_xyz_mm: np.ndarray) -> int:
    """统计触发 ``CPSServo.send_pose`` Base 坐标系边界保护的步数。"""
    finite = np.isfinite(base_xyz_mm).all(axis=1)
    x_ok = (base_xyz_mm[:, 0] >= BASE_X_MIN_MM) & (base_xyz_mm[:, 0] <= BASE_X_MAX_MM)
    y_ok = (base_xyz_mm[:, 1] >= BASE_Y_MIN_MM) & (base_xyz_mm[:, 1] <= BASE_Y_MAX_MM)
    z_ok = base_xyz_mm[:, 2] >= BASE_Z_MIN_MM
    return int(np.sum(~(finite & x_ok & y_ok & z_ok)))


def chw_tensor_to_hwc_uint8(image: Any) -> np.ndarray:
    """将 LeRobot 数据集图像转为与实机相机一致的 ``(H, W, 3) uint8`` RGB 数组。

    Args:
        image: 数据集返回的 CHW Tensor 或 NumPy 数组（uint8 ``[0, 255]`` 或 float ``[0, 1]``）。

    Returns:
        与 ``OpenCVCamera.read_latest()`` 格式一致的 HWC uint8 RGB 数组。
    """
    array = image.detach().cpu().numpy() if hasattr(image, "detach") else np.asarray(image)
    if array.ndim == 3 and array.shape[0] == 3 and array.shape[-1] != 3:
        array = np.transpose(array, (1, 2, 0))
    if array.dtype != np.uint8:
        scale = 255.0 if float(np.max(array)) <= 1.0 else 1.0
        array = np.clip(np.rint(array * scale), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def build_dataset_observation(
    sample: dict[str, Any],
    task_override: str | None = None,
    direction_override: str | None = None,
) -> Observation:
    """用单帧 LeRobot 样本构造与真机部署完全同构的 ``Observation``。

    Args:
        sample: ``LeRobotDataset[index]`` 返回的单帧字典。
        task_override: 可选自然语言任务覆盖。
        direction_override: 可选方向条件覆盖（``forward``/``reverse``）。

    Returns:
        可直接送入 ``LeRobotRuntime`` 的统一观测对象。
    """
    images = {
        key.removeprefix("observation.images."): chw_tensor_to_hwc_uint8(sample[key])
        for key in CAMERA_KEYS
        if key in sample
    }
    raw_state = sample["observation.state"]
    state = (
        raw_state.detach().cpu().numpy() if hasattr(raw_state, "detach") else np.asarray(raw_state)
    ).astype(np.float64)
    raw_timestamp = sample["timestamp"]
    timestamp = (
        float(raw_timestamp.item()) if hasattr(raw_timestamp, "item") else float(raw_timestamp)
    )
    instruction = task_override if task_override is not None else str(sample["task"])

    direction = direction_override
    if direction is None and TASK_DIRECTION in sample:
        raw_direction = sample[TASK_DIRECTION]
        code = int(raw_direction.item()) if hasattr(raw_direction, "item") else int(raw_direction)
        direction = DIRECTION_PROMPTS[code]

    welding_speed = work_angle = travel_angle = tool_roll = None
    if TASK_PARAMETERS in sample:
        raw_params = sample[TASK_PARAMETERS]
        params = (
            raw_params.detach().cpu().numpy()
            if hasattr(raw_params, "detach")
            else np.asarray(raw_params)
        ).reshape(-1)
        if params.size == 4:
            welding_speed, work_angle, travel_angle, tool_roll = (float(v) for v in params)

    return Observation(
        timestamp=timestamp,
        images=images,
        state=state,
        instruction=instruction,
        direction=direction,
        welding_speed_mps=welding_speed,
        work_angle_deg=work_angle,
        travel_angle_deg=travel_angle,
        tool_roll_deg=tool_roll,
    )


def configure_rtc(runtime: LeRobotRuntime, options: OpenLoopOptions) -> RTCConfig:
    """按配置初始化策略 RTC 处理器，复用与 ``test_elfin_control.py`` 一致的设置。"""
    schedule_name = options.prefix_attention_schedule.upper()
    if schedule_name not in RTCAttentionSchedule.__members__:
        raise ValueError(f"不支持的 RTC 衰减策略: {options.prefix_attention_schedule}")
    rtc_config = RTCConfig(
        enabled=True,
        prefix_attention_schedule=RTCAttentionSchedule[schedule_name],
        max_guidance_weight=options.max_guidance_weight,
        execution_horizon=options.execution_horizon,
    )
    runtime.policy.config.rtc_config = rtc_config
    init_rtc = getattr(runtime.policy, "init_rtc_processor", None)
    if callable(init_rtc):
        init_rtc()
    if getattr(runtime.policy, "rtc_processor", None) is None:
        raise ValueError(f"当前策略 {runtime.policy.config.type} 不支持 RTC 推理")
    return rtc_config


def record_intermediate_states(
    runtime: LeRobotRuntime,
    states: np.ndarray,
    timestamps: np.ndarray,
    start_row: int,
    end_row: int,
) -> None:
    """在跳帧步进期间补喂轻量机器人状态，保持 ``state_history`` 连续。"""
    if not getattr(runtime.policy.config, "use_state_history", False):
        return
    for row in range(start_row, end_row):
        runtime.record_state(
            Observation(
                timestamp=float(timestamps[row]),
                images={},
                state=states[row].astype(np.float64),
                instruction="",
            )
        )


def infer_rtc_chunk(
    runtime: LeRobotRuntime,
    observation: Observation,
    queue: ActionQueue,
    relative_step: Any,
    normalizer_step: Any,
    delay: int,
    execution_horizon: int,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """执行单次带 SE(3) 重锚定前缀的 RTC 预测，复现 ``WeldingRTCInferenceEngine.infer_once``。"""
    started = perf_counter()
    prev_abs = queue.get_processed_left_over()
    has_prev = prev_abs is not None and prev_abs.numel() > 0
    device = torch.device(runtime.device)
    processed_obs = runtime.preprocessor(runtime.observation_sample(observation))
    prev_left_over = None
    if has_prev and prev_abs is not None:
        if relative_step is not None:
            prev_left_over = reanchor_rtc_prefix(
                prev_abs,
                relative_step,
                normalizer_step,
                device,
                execution_horizon,
                pad_to_horizon=False,
            )
        else:
            prev_orig = queue.get_left_over()
            if prev_orig is not None and prev_orig.numel() > 0:
                prev_left_over = prev_orig[:execution_horizon].to(device)

    with torch.no_grad():
        with runtime.autocast_context():
            actions, _ = runtime.predict_processed(
                observation,
                processed_obs,
                inference_delay=delay,
                prev_chunk_left_over=prev_left_over,
            )
        original = actions[0].detach().clone()
        absolute = runtime.postprocessor(actions)[0].detach().to(torch.float64).cpu()
    elapsed_ms = (perf_counter() - started) * 1000.0
    return original, absolute, elapsed_ms


def summarize_episode(
    episode_index: int,
    task: str,
    direction: str | None,
    pred_actions: np.ndarray,
    gt_actions: np.ndarray,
    chunk_step_offsets: np.ndarray,
    switch_indices: np.ndarray,
    inference_ms: list[float],
    scene: SceneConfig,
    stride: int,
    trajectory_path: Path | None,
) -> EpisodeOpenLoopMetrics:
    """汇总单条 episode 的位姿误差、换块跳变与 Base 安全边界诊断指标。"""
    pos_diff_mm = (pred_actions[:, :3] - gt_actions[:, :3]) * 1000.0
    pos_error_mm = np.linalg.norm(pos_diff_mm, axis=1)
    rot_error_deg = rotation_geodesic_deg(pred_actions[:, 3:9], gt_actions[:, 3:9])

    # 按块内相对步数汇总位置误差，便于区分首步锚点偏移与后半段漂移。
    max_offset = int(np.max(chunk_step_offsets)) + 1 if chunk_step_offsets.size else stride
    pos_error_by_step = [
        float(np.mean(pos_error_mm[chunk_step_offsets == step]))
        for step in range(max_offset)
        if np.any(chunk_step_offsets == step)
    ]

    # 计算相邻步位移与姿态变化，拆分“块内平滑度”与“换块边界跳变”。
    if len(pred_actions) > 1:
        pred_pos_step_mm = np.linalg.norm(np.diff(pred_actions[:, :3], axis=0) * 1000.0, axis=1)
        gt_pos_step_mm = np.linalg.norm(np.diff(gt_actions[:, :3], axis=0) * 1000.0, axis=1)
        pred_rot_step_deg = rotation_geodesic_deg(pred_actions[:-1, 3:9], pred_actions[1:, 3:9])
        gt_rot_step_deg = rotation_geodesic_deg(gt_actions[:-1, 3:9], gt_actions[1:, 3:9])
        boundary_mask = np.zeros(len(pred_pos_step_mm), dtype=bool)
        valid_switches = switch_indices[(switch_indices > 0) & (switch_indices < len(pred_actions))]
        boundary_mask[valid_switches - 1] = True
        within_pos = pred_pos_step_mm[~boundary_mask]
        boundary_pos = pred_pos_step_mm[boundary_mask]
        boundary_rot = pred_rot_step_deg[boundary_mask]
    else:
        within_pos = boundary_pos = gt_pos_step_mm = np.zeros(0, dtype=np.float64)
        boundary_rot = gt_rot_step_deg = np.zeros(0, dtype=np.float64)

    pred_base_mm = world_positions_to_base_mm(pred_actions[:, :3], scene)
    gt_base_mm = world_positions_to_base_mm(gt_actions[:, :3], scene)

    def safe_stat(values: np.ndarray, fn: Any) -> float:
        return float(fn(values)) if values.size else 0.0

    latencies = np.asarray(inference_ms, dtype=np.float64)
    return EpisodeOpenLoopMetrics(
        episode_index=episode_index,
        steps=len(pred_actions),
        chunks=len(inference_ms),
        task=task,
        direction=direction,
        pos_error_mean_mm=float(np.mean(pos_error_mm)),
        pos_error_median_mm=float(np.median(pos_error_mm)),
        pos_error_p95_mm=float(np.percentile(pos_error_mm, 95)),
        pos_error_max_mm=float(np.max(pos_error_mm)),
        axis_mae_mm=[float(v) for v in np.mean(np.abs(pos_diff_mm), axis=0)],
        axis_bias_mm=[float(v) for v in np.mean(pos_diff_mm, axis=0)],
        rot_error_mean_deg=float(np.mean(rot_error_deg)),
        rot_error_median_deg=float(np.median(rot_error_deg)),
        rot_error_p95_deg=float(np.percentile(rot_error_deg, 95)),
        rot_error_max_deg=float(np.max(rot_error_deg)),
        pos_error_by_chunk_step_mm=pos_error_by_step,
        within_chunk_pos_step_mean_mm=safe_stat(within_pos, np.mean),
        within_chunk_pos_step_max_mm=safe_stat(within_pos, np.max),
        boundary_pos_jump_mean_mm=safe_stat(boundary_pos, np.mean),
        boundary_pos_jump_p95_mm=safe_stat(boundary_pos, lambda v: np.percentile(v, 95)),
        boundary_pos_jump_max_mm=safe_stat(boundary_pos, np.max),
        gt_pos_step_mean_mm=safe_stat(gt_pos_step_mm, np.mean),
        gt_pos_step_max_mm=safe_stat(gt_pos_step_mm, np.max),
        boundary_rot_jump_mean_deg=safe_stat(boundary_rot, np.mean),
        boundary_rot_jump_max_deg=safe_stat(boundary_rot, np.max),
        gt_rot_step_mean_deg=safe_stat(gt_rot_step_deg, np.mean),
        pred_out_of_bounds_steps=count_out_of_bounds_steps(pred_base_mm),
        gt_out_of_bounds_steps=count_out_of_bounds_steps(gt_base_mm),
        pred_base_min_mm=[float(v) for v in np.min(pred_base_mm, axis=0)],
        pred_base_max_mm=[float(v) for v in np.max(pred_base_mm, axis=0)],
        inference_mean_ms=safe_stat(latencies, np.mean),
        inference_p95_ms=safe_stat(latencies, lambda v: np.percentile(v, 95)),
        inference_max_ms=safe_stat(latencies, np.max),
        trajectory_path=str(trajectory_path) if trajectory_path is not None else None,
    )


def evaluate_open_loop_episode(
    runtime: LeRobotRuntime,
    dataset: Any,
    episode_index: int,
    start_row: int,
    end_row: int,
    states: np.ndarray,
    actions: np.ndarray,
    timestamps: np.ndarray,
    scene: SceneConfig,
    options: OpenLoopOptions,
    stride: int,
    rtc_config: RTCConfig | None = None,
) -> tuple[EpisodeOpenLoopMetrics, dict[str, np.ndarray]]:
    """在单条 episode 上按固定步长 ``stride`` 执行完整开环推理。

    Args:
        runtime: 已加载好的策略运行时。
        dataset: 打开的 LeRobot 数据集（支持按全局行索引读取单帧图像与任务字段）。
        episode_index: 当前 episode 编号。
        start_row: 当前 episode 在 ``dataset`` 中的起始全局行号。
        end_row: 当前 episode 在 ``dataset`` 中的结束全局行号（不含）。
        states: 数据集全部帧的 ``observation.state`` 数组。
        actions: 数据集全部帧的真值 ``action`` 数组。
        timestamps: 数据集全部帧的时间戳数组。
        scene: 用于 Base 坐标系边界检查的场景外参。
        options: 开环诊断参数。
        stride: 每次推理推进的动作步数。
        rtc_config: RTC 模式下的配置；Sync 模式为 ``None``。

    Returns:
        单条 episode 的诊断指标以及完整逐步轨迹数组字典。
    """
    runtime.reset()
    if options.seed is not None:
        runtime.seed_inference(options.seed + episode_index)

    step_rows = np.arange(start_row, end_row, options.action_stride, dtype=np.int64)
    total_steps = len(step_rows)
    pred_chunks: list[np.ndarray] = []
    chunk_step_offsets: list[int] = []
    chunk_starts: list[int] = []
    switch_indices: list[int] = []
    inference_ms: list[float] = []
    task_text = ""
    direction_text: str | None = None
    diagnostics: dict[str, list[np.ndarray]] = {}

    def record_prediction():
        """诊断数组与 chunk_starts 对齐，额外的 CPU 复制不计入推理耗时。"""
        result = getattr(runtime, "last_prediction", None)
        if result is not None:
            for name in ("phase_logits", "progress", "completion", "view_weights"):
                value = getattr(result, name)
                if value is not None:
                    diagnostics.setdefault(name, []).append(value[0].detach().float().cpu().numpy())

    if options.mode == "rtc":
        assert rtc_config is not None
        queue = ActionQueue(rtc_config)
        relative_step = next(
            (
                step
                for step in runtime.preprocessor.steps
                if isinstance(step, RelativeEEActionsProcessorStep)
            ),
            None,
        )
        normalizer_step = next(
            (
                step
                for step in runtime.preprocessor.steps
                if isinstance(step, NormalizerProcessorStep)
            ),
            None,
        )
        pos = 0
        last_recorded_row = start_row - 1
        while pos < total_steps:
            row = int(step_rows[pos])
            record_intermediate_states(runtime, states, timestamps, last_recorded_row + 1, row)
            observation = build_dataset_observation(
                dataset[row],
                task_override=options.task_override,
                direction_override=options.direction_override,
            )
            task_text = observation.instruction
            direction_text = observation.direction

            idx_before = queue.get_action_index()
            has_prev = not queue.empty()
            delay = options.rtc_delay if has_prev else 0
            original, absolute, elapsed_ms = infer_rtc_chunk(
                runtime,
                observation,
                queue,
                relative_step,
                normalizer_step,
                delay,
                options.execution_horizon,
            )
            inference_ms.append(elapsed_ms)
            chunk_starts.append(pos)
            record_prediction()
            last_recorded_row = row

            # 推理耗时 delay 步期间继续消费旧队列动作，随后用新块替换队列。
            old_take = min(delay, total_steps - pos)
            for old_offset in range(old_take):
                action = queue.get()
                assert action is not None
                pred_chunks.append(action.numpy()[None, :])
                chunk_step_offsets.append(stride + old_offset)
            queue.merge(
                original,
                absolute,
                real_delay=delay,
                action_index_before_inference=idx_before,
            )

            new_start = pos + old_take
            if new_start > 0 and new_start < total_steps:
                switch_indices.append(new_start)
            new_take = min(stride - old_take, total_steps - new_start)
            for step_offset in range(new_take):
                action = queue.get()
                assert action is not None
                pred_chunks.append(action.numpy()[None, :])
                chunk_step_offsets.append(delay + step_offset)
            pos += old_take + new_take
    else:
        pos = 0
        last_recorded_row = start_row - 1
        while pos < total_steps:
            row = int(step_rows[pos])
            record_intermediate_states(runtime, states, timestamps, last_recorded_row + 1, row)
            observation = build_dataset_observation(
                dataset[row],
                task_override=options.task_override,
                direction_override=options.direction_override,
            )
            task_text = observation.instruction
            direction_text = observation.direction

            started = perf_counter()
            chunk = runtime.predict_absolute_chunk(observation)
            inference_ms.append((perf_counter() - started) * 1000.0)
            chunk_starts.append(pos)
            record_prediction()
            if pos > 0:
                switch_indices.append(pos)
            last_recorded_row = row

            take = min(stride, len(chunk), total_steps - pos)
            pred_chunks.append(chunk[:take])
            chunk_step_offsets.extend(range(take))
            pos += take

    pred_actions = np.concatenate(pred_chunks, axis=0)
    gt_actions = actions[step_rows].astype(np.float64)
    offsets = np.asarray(chunk_step_offsets, dtype=np.int64)
    switches = np.asarray(switch_indices, dtype=np.int64)
    pos_error_mm = np.linalg.norm((pred_actions[:, :3] - gt_actions[:, :3]) * 1000.0, axis=1)
    rot_error_deg = rotation_geodesic_deg(pred_actions[:, 3:9], gt_actions[:, 3:9])
    pred_base_mm = world_positions_to_base_mm(pred_actions[:, :3], scene)
    gt_base_mm = world_positions_to_base_mm(gt_actions[:, :3], scene)

    trajectory = {
        "frame_indices": step_rows - start_row,
        "timestamps": timestamps[step_rows].astype(np.float64),
        "gt_actions": gt_actions,
        "pred_actions": pred_actions,
        "chunk_starts": np.asarray(chunk_starts, dtype=np.int64),
        "switch_indices": switches,
        "chunk_step_offsets": offsets,
        "pos_error_mm": pos_error_mm,
        "rot_error_deg": rot_error_deg,
        "pred_base_xyz_mm": pred_base_mm,
        "gt_base_xyz_mm": gt_base_mm,
        **{name: np.stack(values) for name, values in diagnostics.items()},
    }
    trajectory_path = None
    if options.output_dir is not None:
        options.output_dir.mkdir(parents=True, exist_ok=True)
        trajectory_path = options.output_dir / f"episode_{episode_index:04d}_{options.mode}.npz"
        np.savez(trajectory_path, **trajectory)

    metrics = summarize_episode(
        episode_index=episode_index,
        task=task_text,
        direction=direction_text,
        pred_actions=pred_actions,
        gt_actions=gt_actions,
        chunk_step_offsets=offsets,
        switch_indices=switches,
        inference_ms=inference_ms,
        scene=scene,
        stride=stride,
        trajectory_path=trajectory_path,
    )
    if options.plot:
        save_path = (
            options.output_dir / f"episode_{episode_index:04d}_{options.mode}_3d.png"
            if options.output_dir is not None
            else None
        )
        plot_open_loop_trajectory(
            trajectory=trajectory,
            episode_index=episode_index,
            mode=options.mode,
            stride=stride,
            pos_error_mean_mm=metrics.pos_error_mean_mm,
            pos_error_max_mm=metrics.pos_error_max_mm,
            boundary_jump_max_mm=metrics.boundary_pos_jump_max_mm,
            save_path=save_path,
        )
        if save_path is not None:
            metrics = replace(metrics, plot_path=str(save_path))
    return metrics, trajectory


def run_open_loop_evaluation(
    app_config: AppConfig,
    checkpoint: str | Path,
    options: OpenLoopOptions,
    *,
    show_plots: bool = True,
) -> OpenLoopReport:
    """加载策略运行时并在指定真机/仿真 LeRobot 数据集上执行开环轨迹诊断。

    Args:
        app_config: 应用配置，提供设备、部署推理精度、Flow 参数与场景基座外参。
        checkpoint: 策略模型目录路径。
        options: 开环推理步长、模式、数据集与输出设置。

    Returns:
        包含逐条 episode 指标与全局汇总的 ``OpenLoopReport``。

    Raises:
        ValueError: 步长或 RTC 延迟参数不合法，或数据集中没有匹配的 episode。
    """
    if options.action_stride <= 0:
        raise ValueError("action_stride 必须为正整数")

    resolved_checkpoint = resolve_checkpoint(checkpoint)
    spec = policy_spec_for_checkpoint(resolved_checkpoint, app_config.policy.family)
    runtime = LeRobotRuntime.from_pretrained(
        resolved_checkpoint,
        app_config.policy.device,
        spec,
        action_steps=options.stride or app_config.policy.action_steps,
        inference_steps=app_config.deployment.inference_steps,
        inference_dtype=app_config.deployment.inference_dtype,
        flow_noise_scale=app_config.deployment.flow_noise_scale,
        flow_num_samples=app_config.deployment.flow_num_samples,
    )
    chunk_size = int(runtime.policy.config.chunk_size)
    n_action_steps = int(runtime.policy.config.n_action_steps)
    stride = options.stride if options.stride is not None else n_action_steps
    if not (1 <= stride <= chunk_size):
        raise ValueError(f"stride={stride} 超出 chunk_size={chunk_size} 范围 [1, {chunk_size}]")

    rtc_config = None
    if options.mode == "rtc":
        if not (0 <= options.rtc_delay < stride):
            raise ValueError(
                f"RTC 模式要求 0 <= rtc_delay ({options.rtc_delay}) < stride ({stride})"
            )
        if stride + options.rtc_delay > chunk_size:
            raise ValueError(
                "RTC 模式要求 stride + rtc_delay "
                f"({stride + options.rtc_delay}) <= chunk_size ({chunk_size})"
            )
        rtc_config = configure_rtc(runtime, options)
    else:
        runtime.policy.config.n_action_steps = stride

    repo_id = options.dataset_repo_id or options.dataset_root.name
    selected_episodes = options.episodes
    if selected_episodes is None:
        info = json.loads((options.dataset_root / "meta/info.json").read_text(encoding="utf-8"))
        total_episodes = int(info["total_episodes"])
        selected_episodes = list(range(min(total_episodes, options.max_episodes)))
    if not selected_episodes:
        raise ValueError("未选择任何可供开环推理的 episode")

    dataset = LeRobotDataset(
        repo_id,
        root=options.dataset_root,
        episodes=selected_episodes,
        video_backend=options.video_backend,
        return_uint8=True,
    )
    episode_indices = dataset_feature_array(dataset, "episode_index", np.int64)
    states = dataset_feature_array(dataset, "observation.state", np.float32)
    actions = dataset_feature_array(dataset, "action", np.float32)
    timestamps = dataset_feature_array(dataset, "timestamp", np.float32)

    episode_metrics: list[EpisodeOpenLoopMetrics] = []
    all_pos_errors: list[np.ndarray] = []
    all_rot_errors: list[np.ndarray] = []
    all_boundary_jumps: list[np.ndarray] = []
    all_latencies: list[float] = []

    for episode_index, start_row, end_row in episode_row_ranges(episode_indices):
        metrics, trajectory = evaluate_open_loop_episode(
            runtime=runtime,
            dataset=dataset,
            episode_index=episode_index,
            start_row=start_row,
            end_row=end_row,
            states=states,
            actions=actions,
            timestamps=timestamps,
            scene=app_config.scene,
            options=options,
            stride=stride,
            rtc_config=rtc_config,
        )
        episode_metrics.append(metrics)
        all_pos_errors.append(trajectory["pos_error_mm"])
        all_rot_errors.append(trajectory["rot_error_deg"])
        switches = trajectory["switch_indices"]
        pred_actions = trajectory["pred_actions"]
        valid = switches[(switches > 0) & (switches < len(pred_actions))]
        if valid.size:
            jumps = np.linalg.norm(
                (pred_actions[valid, :3] - pred_actions[valid - 1, :3]) * 1000.0, axis=1
            )
            all_boundary_jumps.append(jumps)
        all_latencies.append(metrics.inference_mean_ms)

    pos_concat = np.concatenate(all_pos_errors)
    rot_concat = np.concatenate(all_rot_errors)
    jump_concat = (
        np.concatenate(all_boundary_jumps) if all_boundary_jumps else np.zeros(0, dtype=np.float64)
    )
    report = OpenLoopReport(
        policy=spec.family,
        checkpoint=str(resolved_checkpoint),
        dataset_root=str(options.dataset_root),
        mode=options.mode,
        device=runtime.device,
        inference_dtype=runtime.inference_dtype,
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        stride=stride,
        action_stride=options.action_stride,
        rtc_delay=options.rtc_delay if options.mode == "rtc" else 0,
        seed=options.seed,
        total_steps=len(pos_concat),
        total_chunks=sum(item.chunks for item in episode_metrics),
        pos_error_mean_mm=float(np.mean(pos_concat)),
        pos_error_p95_mm=float(np.percentile(pos_concat, 95)),
        pos_error_max_mm=float(np.max(pos_concat)),
        rot_error_mean_deg=float(np.mean(rot_concat)),
        rot_error_p95_deg=float(np.percentile(rot_concat, 95)),
        rot_error_max_deg=float(np.max(rot_concat)),
        boundary_pos_jump_mean_mm=float(np.mean(jump_concat)) if jump_concat.size else 0.0,
        boundary_pos_jump_max_mm=float(np.max(jump_concat)) if jump_concat.size else 0.0,
        pred_out_of_bounds_steps=sum(item.pred_out_of_bounds_steps for item in episode_metrics),
        inference_mean_ms=float(np.mean(all_latencies)) if all_latencies else 0.0,
        episodes=episode_metrics,
    )
    if options.output_dir is not None:
        options.output_dir.mkdir(parents=True, exist_ok=True)
        (options.output_dir / f"open_loop_{options.mode}_report.json").write_text(
            json.dumps(report.as_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    elif options.plot and show_plots:
        show_open_loop_plots()
    return report


__all__ = [
    "BASE_X_MAX_MM",
    "BASE_X_MIN_MM",
    "BASE_Y_MAX_MM",
    "BASE_Y_MIN_MM",
    "BASE_Z_MIN_MM",
    "EpisodeOpenLoopMetrics",
    "OpenLoopMode",
    "OpenLoopOptions",
    "OpenLoopReport",
    "build_dataset_observation",
    "chw_tensor_to_hwc_uint8",
    "count_out_of_bounds_steps",
    "evaluate_open_loop_episode",
    "policy_spec_for_checkpoint",
    "rotation_geodesic_deg",
    "run_open_loop_evaluation",
    "world_positions_to_base_mm",
]
