"""不同策略共享的 robosuite 闭环 rollout 与轨迹评估。

本模块实现了在 robosuite 焊接环境中运行策略的完整闭环流程：
  1. 采样/回放任务（焊缝几何、初始关节位置、TCP 偏移）；
  2. 逐步执行策略动作，进行安全校验、IK 求解和仿真步进；
  3. 记录每步的 TCP/关节/动作/焊缝进度等轨迹数据；
  4. 保存轨迹为 .npz，并计算覆盖率、到达率、方向率和 tracking CTE；
  5. 汇总多个 episode 的指标，输出 JSON 报告。

设计目标：
  - 不同策略（VLA、专家、基线）共享同一套 rollout 与评估流程；
  - 支持预验证的 scene bank，保证评估可复现；
  - 任何异常（碰撞、安全违规、动作违规）都被记录并计入统计。
"""

from __future__ import annotations

import json
import zlib
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.config_files import compose_config, merge_config
from welding_path_vla.core.deployment_rules import (
    COLLISION_FRAME_HOLD_S,
    deployment_rules_metadata,
)
from welding_path_vla.core.domain import Phase
from welding_path_vla.core.geometry import absolute_ee_action_to_pose
from welding_path_vla.dataset.video import VideoRecorder
from welding_path_vla.evaluation import evaluate_trace
from welding_path_vla.evaluation.adapters import SAFETY_SIGNALS
from welding_path_vla.evaluation.rollout_metrics import evaluate_rollout
from welding_path_vla.evaluation.rollout_summary import rollout_metric_summary
from welding_path_vla.evaluation.rollout_visualizer import compose_preview_frame
from welding_path_vla.evaluation.schema import (
    EvaluationTrace,
    InstructionAssessment,
    SeamReference,
    Termination,
)
from welding_path_vla.policies.base import Observation, Policy
from welding_path_vla.policies.remote import detect_image_max_side
from welding_path_vla.policies.rollout_diagnostics import (
    RolloutCompletion,
    build_rollout_diagnostics,
    new_rollout_arrays,
)
from welding_path_vla.policies.rollout_performance import RolloutPerformance
from welding_path_vla.policies.sim_rtc import (
    ServoLagFilter,
    SimRTCDriver,
    apply_remote_jpeg_compression,
    pose_within_real_base_fence,
)
from welding_path_vla.robot import SafetyMonitor, SafetyViolation
from welding_path_vla.simulation import ExpertTrajectory, WeldingEnv
from welding_path_vla.simulation.evaluation_scenes import (
    config_for_scene,
    load_scene_bank,
    replay_scene,
    scene_metadata,
    scene_task_ids,
)
from welding_path_vla.simulation.task_sampling import (
    TaskSamplingError,
    sample_collision_free_task,
    sample_grouped_task_config,
    sample_initial_tcp_offset,
)

TASK_CONFIG_DIR = Path("configs/tasks")


@dataclass(frozen=True, slots=True)
class SimulationRolloutReport:
    """一次策略仿真 rollout 的产物和终止状态。

    Attributes:
        task: 稳定任务标识，用于跨任务汇总。
        episode: 当前任务内的 episode 编号。
        seed: 本次环境与任务采样使用的随机种子。
        steps: 实际执行的策略步数。
        completed: 是否满足自然完成条件。
        termination_reason: 完成、超时、碰撞或安全终止原因。
        collision: 本次执行是否出现有效碰撞。
        trace_path: 逐步 rollout 数组的保存路径。
        videos: 已保存的相机视频路径。
        diagnostics: 用于排查控制和跟踪问题的统计摘要。
        evaluation: 覆盖率、到达、方向率和 tracking 阶段 CTE 主结果。
        inference_seed: 本次策略推理实际使用的种子；未设置推理种子时为 None。
    """

    task: str
    episode: int
    seed: int
    steps: int
    completed: bool
    termination_reason: str
    collision: bool
    trace_path: str
    videos: tuple[str, ...]
    diagnostics: dict[str, Any]
    evaluation: dict[str, Any] | None
    inference_seed: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def terminal_video_frame_count(
    termination_reason: str,
    fps: int,
) -> int:
    """返回终态需要写入的视频帧数。

    普通完成、超时和安全门终止只写一帧，用于保留最后一次动作后的真实状态；碰撞额外
    按固定时长重复碰撞帧，方便逐帧定位接触发生时的机械臂姿态。

    Args:
        termination_reason: rollout 的终止原因。
        fps: 视频帧率。
    Returns:
        需要追加到动作帧之后的终态帧数量。
    """
    if termination_reason != "collision":
        return 1
    return max(1, round(COLLISION_FRAME_HOLD_S * fps))


def run_track_handoff_warmup(
    simulation: WeldingEnv,
    config: AppConfig,
    runtime: Any,
    expert: ExpertTrajectory,
    rng: np.random.Generator,
) -> tuple[Any, int, float, float]:
    """用专家轨迹走完接近段并因果喂入观测，使记忆、状态历史与相机延迟处于真实预热态。

    Args:
        simulation: 已重置到初始关节角的仿真环境。
        config: 当前回合配置，包含接管点可选的位置与姿态偏置幅值。
        runtime: 待接管的策略运行时。
        expert: 当前场景对应的专家参考轨迹。
        rng: 确定性随机数生成器，用于采样无碰撞接管偏置方向。

    Returns:
        ``(接管时刻观测, 预热步数, 实际位置偏置毫米, 实际姿态偏置度)``。
    """
    suite_observation = simulation.observe()
    observe_warmup = getattr(runtime, "observe_warmup", None)
    record_state = getattr(runtime, "record_state", None)
    warmup_steps = 0
    for frame in expert.frames:
        if frame.phase is not Phase.APPROACH:
            break
        state = simulation.state()
        images = simulation.images_from_observation(suite_observation)
        obs = Observation.from_state(
            warmup_steps / config.timing.policy_hz,
            images,
            np.concatenate(
                (state.joint_position, state.tcp.position, state.tcp.quaternion_wxyz)
            ).astype(np.float32),
            config.task,
        )
        if callable(observe_warmup):
            observe_warmup(obs, warmup_steps)
        elif callable(record_state):
            record_state(obs)
        pose_action = np.concatenate([frame.pose.position, frame.pose.quaternion_wxyz])
        suite_observation = simulation.step(pose_action)[0]
        warmup_steps += 1

    # 在起焊入口可选施加无碰撞受控偏置（T3 纠偏测试），模拟“靠近略不准”。
    pos_off_m = float(config.deployment.handoff_position_offset_m)
    rot_off_deg = float(config.deployment.handoff_rotation_offset_deg)
    applied_pos_mm = 0.0
    applied_rot_deg = 0.0
    if pos_off_m > 0.0 or rot_off_deg > 0.0:
        for _ in range(24):
            pos_vec = np.zeros(3, dtype=np.float64)
            if pos_off_m > 0.0:
                direction = rng.standard_normal(3)
                direction[2] = abs(direction[2])  # 偏向抬高，降低直接插进工件的概率。
                norm = float(np.linalg.norm(direction))
                if norm > 1e-6:
                    pos_vec = direction / norm * pos_off_m
            rot_vec = None
            if rot_off_deg > 0.0:
                axis = rng.standard_normal(3)
                axis_norm = float(np.linalg.norm(axis))
                if axis_norm > 1e-6:
                    rot_vec = axis / axis_norm * np.radians(rot_off_deg)
            if simulation.perturb_tcp(pos_vec, rot_vec):
                applied_pos_mm = float(np.linalg.norm(pos_vec) * 1000.0)
                applied_rot_deg = float(
                    np.degrees(np.linalg.norm(rot_vec)) if rot_vec is not None else 0.0
                )
                suite_observation = simulation.observe()
                break
    return suite_observation, warmup_steps, applied_pos_mm, applied_rot_deg


def rollout_episode(
    config: AppConfig,
    runtime: Policy,
    episode: int,
    output: Path,
    scene: dict[str, Any] | None = None,
) -> SimulationRolloutReport:
    """运行一个带安全门、日志和论文指标的策略 episode。

    执行流程：
      1. 初始化仿真环境、视频录制器、轨迹数组；
      2. 采样/回放任务，构建专家轨迹；
      3. 进入主循环：观察 → 策略动作 → 位移限幅 → IK → 安全校验 → 仿真步进；
      4. 记录每步轨迹数据，检查终止条件（碰撞/违规/完成/超时）；
      5. 收尾：保存轨迹、计算主结果、构建报告。

    Args:
        config: 全局应用配置。
        runtime: 策略运行时；若提供 `seed_inference(seed)`，每场仿真开始时调用。
        episode: 当前 episode 编号（影响输出目录和默认种子）。
        output: 该 episode 的输出目录，必须不存在（避免覆盖）。
        scene: 可选预验证场景字典；提供时使用固定种子和预采样焊缝。

    Returns:
        包含完整轨迹、诊断和主结果的 SimulationRolloutReport。
    """
    # 固定 scene 已保存全部状态；seed 仅用于报告和随机模式的 episode 采样。
    seed = config.deployment.seed + episode

    # 无 scene 时按配置采样任务（方向、速度、角度等），用于随机化评估。
    if scene is None:
        config = sample_grouped_task_config(
            config,
            episode,
            config.deployment.seed,
            config.deployment.task_group_size,
            config.deployment.balance_directions,
        )

    # 初始化随机数生成器、仿真环境和输出目录。
    rng = np.random.default_rng(seed)
    performance = RolloutPerformance(config.deployment.profile)
    with performance.measure("environment_init"):
        # rollout_episode 自行管理终止，避免 track_handoff 预热提前耗尽 robosuite horizon。
        simulation = WeldingEnv(config, seed, ignore_done=True)
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(
        json.dumps(config.as_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 可选视频录制：采用 preview 极速异步编码档位，支持单路双画面+HUD 或双路分文件及抽帧。
    camera_names = (config.camera.global_name, config.camera.wrist_name)
    video_layout = config.deployment.video_layout
    video_stride = config.deployment.video_stride
    video_fps = max(1, round(config.timing.policy_hz / video_stride))
    recorder_channels = ("preview",) if video_layout == "side_by_side" else camera_names
    recorder = (
        VideoRecorder.start(output, recorder_channels, video_fps, profile="preview")
        if config.deployment.record_video
        else None
    )
    meta_for_hud = scene_metadata(scene)
    hud_tier = str(meta_for_hud.get("tier", "sim"))
    hud_dir = "fwd" if config.task.direction == "forward" else "rev"

    def encode_video_payload(
        frame_images: dict[str, np.ndarray],
        step_idx: int,
        status_tag: str,
        dist_mm: float | None,
        prog_val: float | None,
        is_tracking_frame: bool = False,
        is_collision_frame: bool = False,
        coll_text: str = "",
    ) -> dict[str, np.ndarray]:
        """按布局生成送入异步编码器的单步画面字典。"""
        if video_layout != "side_by_side":
            return frame_images
        preview = compose_preview_frame(
            frame_images[camera_names[0]],
            frame_images[camera_names[1]],
            title=f"{config.task.task_id} ep{episode:02d} [{hud_dir}/{hud_tier}] step {step_idx}",
            status=status_tag,
            seam_distance_mm=dist_mm,
            seam_progress=prog_val,
            collision_text=coll_text,
            is_tracking=is_tracking_frame,
            is_collision=is_collision_frame,
        )
        return {"preview": preview}

    # 初始化轨迹数组：所有需要的字段都是 list，便于逐步 append，最后转 np.ndarray。
    arrays = new_rollout_arrays()
    termination_reason = "timeout"
    sim_rtc_driver: SimRTCDriver | None = None
    try:
        # ---------- 任务准备 ----------
        setup_started = performance.start()
        if scene is not None:
            sampled = replay_scene(simulation, scene)  # 回放预验证场景
            seam, expert = sampled.seam, sampled.expert
        else:
            # 随机采样：先采样无碰撞焊缝，再随机化关节位置和初始 TCP 偏移。
            seam, _, _ = sample_collision_free_task(simulation, config, rng)
            simulation.randomize_joint_position(
                rng, config.randomization.joint_degs, config.randomization.max_sampling_attempts
            )
            sample_initial_tcp_offset(simulation, config, rng)
            expert = ExpertTrajectory(config, simulation.tcp_pose(), seam)

        completion = RolloutCompletion()  # 固定完成规则判定器

        # 固定场景不携带部署控制参数，安全限制统一来自用户配置。
        safety = SafetyMonitor(config.safety, simulation.joint_ranges)

        inference_seed = None
        seed_inference = getattr(runtime, "seed_inference", None)
        if seed_inference is not None:
            base_seed = config.deployment.inference_seed
            if base_seed is None:
                base_seed = config.deployment.seed
            # 使用任务标识和场景编号派生种子，避免依赖场景执行顺序或 Python 哈希盐。
            task_key = zlib.crc32(config.task.task_id.encode("utf-8"))
            sequence = np.random.SeedSequence([base_seed, task_key, episode])
            inference_seed = int(sequence.generate_state(1)[0])
            seed_inference(inference_seed)
        # 清空动作队列及历史缓存。
        runtime.reset()

        # 单步最大位移：优先用配置值，否则由速度限制/控制频率推导。
        max_translation = config.deployment.max_target_increment_m or (
            config.safety.tcp_speed_limit_m_s / config.timing.policy_hz
        )
        max_ik_residual = config.deployment.max_ik_residual or config.robot.ik_tolerance * 10
        # 上一帧关节速度（用于加速度超限检测）和上一帧焊缝进度（用于投影单调性）。
        previous_velocity: np.ndarray | None = None
        previous_progress = 0.0
        warmup_steps = 0
        handoff_pos_mm = 0.0
        handoff_rot_deg = 0.0
        history_cleared = False
        if config.deployment.protocol == "track_handoff":
            suite_observation, warmup_steps, handoff_pos_mm, handoff_rot_deg = (
                run_track_handoff_warmup(simulation, config, runtime, expert, rng)
            )
            # 仅成功瞬移才会引入非物理速度。首个策略观测将成为新历史的起点。
            if config.deployment.handoff_clear_state_history and (
                handoff_pos_mm or handoff_rot_deg
            ):
                clear_history = getattr(runtime, "clear_state_history", None)
                if callable(clear_history):
                    history_cleared = clear_history()
        else:
            suite_observation = simulation.observe()

        use_sim_rtc = config.deployment.sim_delay_mode != "off" or (
            config.deployment.rtc is not None and config.deployment.rtc.mode != "off"
        )
        sim_rtc_driver = (
            SimRTCDriver(
                runtime,
                config.deployment,
                config.timing.policy_hz,
                inference_seed if inference_seed is not None else seed,
            )
            if use_sim_rtc
            else None
        )
        if sim_rtc_driver is not None:
            sim_rtc_driver.reset()
        servo_lag = ServoLagFilter(
            config.deployment.sim_servo_lookahead_s,
            1.0 / config.timing.policy_hz,
        )
        servo_lag.reset(simulation.tcp_pose())
        base_rotation = simulation.base_rotation()
        base_position = np.asarray(config.scene.robot_base_position_m, dtype=np.float64)
        base_fence_violations = 0
        chunk_boundaries: list[bool] = []
        policy_cfg = getattr(getattr(runtime, "policy", None), "config", None)
        jpeg_max_side = config.deployment.remote_image_size or (
            detect_image_max_side(policy_cfg) if policy_cfg is not None else None
        )
        performance.record("scene_setup", setup_started)

        # ---------- 主控制循环 ----------
        loop_started = performance.start()
        last_dist_mm: float | None = None
        last_prog: float | None = 0.0
        last_track = False
        for step in range(config.deployment.max_steps):
            # 每步开始时获取当前状态和图像，构造策略输入。
            state = simulation.state()
            images = simulation.images_from_observation(suite_observation)
            if recorder and step % video_stride == 0:
                with performance.measure("video_append"):
                    recorder.append(
                        encode_video_payload(
                            images,
                            step,
                            "TRACK" if last_track else "APPROACH",
                            last_dist_mm,
                            last_prog,
                            is_tracking_frame=last_track,
                        )
                    )

            # 构造统一的 Observation：包含时间、图像、状态向量、任务指令和工艺参数。
            observation = Observation.from_state(
                (warmup_steps + step) / config.timing.policy_hz,
                images,
                np.concatenate(
                    (state.joint_position, state.tcp.position, state.tcp.quaternion_wxyz)
                ).astype(np.float32),
                config.task,
            )
            # 策略推理：返回绝对末端执行器动作（位置 + rotation-6D），同步记录换块时刻。
            with performance.measure("policy"):
                if sim_rtc_driver is not None:
                    action = sim_rtc_driver.select_action(observation)
                    is_boundary = sim_rtc_driver.last_step_was_boundary
                else:
                    policy_obs = (
                        apply_remote_jpeg_compression(
                            observation,
                            jpeg_max_side,
                            config.deployment.remote_jpeg_quality,
                        )
                        if config.deployment.simulate_remote_jpeg
                        else observation
                    )
                    before_preds = int(getattr(runtime, "prediction_count", 0))
                    action = runtime.select_action(policy_obs)
                    is_boundary = int(getattr(runtime, "prediction_count", 0)) > before_preds
            chunk_boundaries.append(is_boundary)

            # 初始化本步诊断变量；若执行失败，这些字段保持默认值（NaN/False/空）。
            command_position = np.full(3, np.nan)
            command_quaternion = np.full(4, np.nan)
            joint_command = np.full_like(state.joint_position, np.nan)
            residual = float("nan")
            collision = False
            collision_pairs: tuple[tuple[str, str], ...] = ()
            joint_limit = False
            action_increment = False
            step_error = ""
            action_started = performance.start()
            try:
                # 将策略输出转换为目标位姿，并检查位移是否超过单步上限。
                command_pose = absolute_ee_action_to_pose(action)
                translation = command_pose.position - state.tcp.position
                translation_norm = float(np.linalg.norm(translation))

                # 位移限幅：若超出上限，按比例缩小到略小于上限（0.999999 倍避免边界）。
                if translation_norm > max_translation:
                    command_pose = type(command_pose)(
                        state.tcp.position
                        + translation * (0.999999 * max_translation / translation_norm),
                        command_pose.quaternion_wxyz,
                    )
                    action_increment = True
                    step_error = (
                        f"clipped absolute target increment {translation_norm:.6f} "
                        f"to {max_translation:.6f}"
                    )
                    # 后续绝对目标仍以旧 TCP 为锚点；限幅后立即丢弃策略缓存的动作，
                    # 以免策略内部仍按未限幅的目标计算，导致误差累积。
                    if sim_rtc_driver is not None:
                        sim_rtc_driver.discard_pending_actions()
                    else:
                        discard_pending = getattr(runtime, "discard_pending_actions", None)
                        if callable(discard_pending):
                            discard_pending()

                if config.deployment.check_real_base_fence and not pose_within_real_base_fence(
                    command_pose, base_rotation, base_position
                ):
                    base_fence_violations += 1

                # 可选施加真机 ServoP 前瞻滞后平滑，复现 50 ms 伺服跟踪滞后。
                executed_pose = servo_lag.apply(command_pose)
                command_position = executed_pose.position
                command_quaternion = executed_pose.quaternion_wxyz

                # IK 求解：从目标位姿求关节指令，残差过大视为安全违规。
                joint_command, residual = simulation.solve_ik(executed_pose)
                if residual > max_ik_residual:
                    raise SafetyViolation(f"IK residual too large: {residual:.6f}")
                safety.validate_state(state)
                safety.validate_joint_command(joint_command)
                pose_action = np.concatenate(
                    [executed_pose.position, executed_pose.quaternion_wxyz]
                )
                with performance.measure("simulation"):
                    suite_observation = simulation.step(pose_action)[0]
                collision_pairs = simulation.last_collision_pairs
                collision = bool(collision_pairs)
                if collision:
                    termination_reason = "collision"
                    step_error = "collision: " + "|".join(
                        f"{first}:{second}" for first, second in collision_pairs
                    )
            except ValueError as error:
                # 动作违规：如四元数非法、动作维度错误等。
                action_increment = True
                termination_reason = "action_violation"
                step_error = str(error)
            except SafetyViolation as error:
                # 安全违规：可能是关节限位或 IK 残差过大。
                joint_limit = "joint command" in str(error)
                termination_reason = f"safety_violation: {error}"
                step_error = str(error)
            finally:
                performance.record("action", action_started)

            # ---------- 记录本步轨迹数据 ----------
            next_state = simulation.state()

            # 将新 TCP 投影到焊缝上，获取进度 alpha 和到焊缝的距离。
            # previous_progress 保证投影沿焊缝单调推进，避免回跳。
            projection = seam.project(next_state.tcp.position, previous_progress)
            alpha = projection.progress
            seam_distance = projection.distance_m

            # 跟踪判定：距离在 tracking_band_m 内视为有效跟踪。
            track = seam_distance <= config.evaluation.tracking_band_m
            # 闭合圆环在进入跟踪带前不更新进度提示，防止高空接近阶段极角提前绕圈误判完成。
            if track or not seam.is_closed:
                previous_progress = alpha
            # 速度/加速度超限检测（用于详细评估的安全信号）。
            velocity_limit = bool(
                np.any(np.abs(next_state.joint_velocity) > config.safety.joint_velocity_limit_rad_s)
            )
            acceleration_limit = False
            if previous_velocity is not None:
                # 用有限差分计算加速度：Δv / Δt，其中 Δt = 1/频率。
                acceleration = (
                    next_state.joint_velocity - previous_velocity
                ) * config.timing.policy_hz
                acceleration_limit = bool(
                    np.any(np.abs(acceleration) > config.evaluation.joint_acceleration_limit_rad_s2)
                )
            previous_velocity = next_state.joint_velocity.copy()

            # 将所有字段追加到轨迹数组。注意区分 observation_*（执行前）和
            # 无前缀（执行后）的两套位姿，便于对比策略输入和实际结果。
            arrays["timestamp"].append((step + 1) / config.timing.policy_hz)
            arrays["observation_tcp_position"].append(state.tcp.position)
            arrays["observation_tcp_quaternion_wxyz"].append(state.tcp.quaternion_wxyz)
            arrays["observation_joint_position"].append(state.joint_position)
            arrays["tcp_position"].append(next_state.tcp.position)
            arrays["tcp_quaternion_wxyz"].append(next_state.tcp.quaternion_wxyz)
            arrays["joint_position"].append(next_state.joint_position)
            arrays["joint_velocity"].append(next_state.joint_velocity)
            arrays["action"].append(action)
            arrays["command_tcp_position"].append(command_position)
            arrays["command_tcp_quaternion_wxyz"].append(command_quaternion)
            arrays["joint_command"].append(joint_command)
            arrays["ik_residual_m"].append(residual)
            arrays["seam_progress"].append(alpha)
            arrays["seam_distance_m"].append(seam_distance)
            arrays["collision"].append(collision)
            arrays["collision_pairs"].append(
                "|".join(f"{first}:{second}" for first, second in collision_pairs)
            )
            arrays["joint_limit"].append(joint_limit)
            arrays["joint_velocity_limit"].append(velocity_limit)
            arrays["joint_acceleration"].append(acceleration_limit)
            arrays["action_increment"].append(action_increment)
            arrays["step_error"].append(step_error)
            arrays["track_mask"].append(track)
            last_dist_mm = float(seam_distance * 1000.0)
            last_prog = float(alpha)
            last_track = bool(track)

            # ---------- 终止判定 ----------
            # 硬失败（碰撞/动作违规/安全违规）立即终止。
            if (
                collision
                or termination_reason == "action_violation"
                or termination_reason.startswith("safety_violation")
            ):
                break

            # 两阶段完成判定：先到达焊缝末端，再等待 TCP 明显离开焊缝。
            # 不约束退出方向，抬枪、侧移或越过终点均可完成。
            if completion.update(alpha, seam_distance):
                termination_reason = "completed"
                break

        performance.record("loop", loop_started)
        finalization_started = performance.start()
        terminal_frames = 0
        if recorder:
            terminal_images = simulation.images_from_observation(suite_observation)
            terminal_frames = terminal_video_frame_count(
                termination_reason,
                video_fps,
            )
            term_collision = termination_reason == "collision"
            term_pairs = str(arrays["collision_pairs"][-1]) if arrays["collision_pairs"] else ""
            term_status = (
                "COLLISION"
                if term_collision
                else (
                    "COMPLETED"
                    if termination_reason == "completed"
                    else ("TIMEOUT" if termination_reason == "timeout" else "STOPPED")
                )
            )
            term_payload = encode_video_payload(
                terminal_images,
                len(arrays["timestamp"]),
                term_status,
                last_dist_mm,
                last_prog,
                is_tracking_frame=last_track,
                is_collision_frame=term_collision,
                coll_text=term_pairs,
            )
            for _ in range(terminal_frames):
                recorder.append(term_payload)
        trajectory = {name: np.asarray(values) for name, values in arrays.items()}
        trace_path = output / "rollout.npz"
        np.savez_compressed(
            trace_path,
            **trajectory,  # pyright: ignore[reportArgumentType]
        )
        track_frames = [frame for frame in expert.frames if frame.phase is Phase.TRACK]
        seam_points = np.stack([frame.pose.position for frame in track_frames])
        seam_quaternions = np.stack([frame.pose.quaternion_wxyz for frame in track_frames])
        seam_normals = np.stack([seam.sample(frame.seam_progress).normal for frame in track_frames])
        # 轨迹包含策略执行前的 TCP，避免第一步跨过起端窗口时误判为从未进入焊缝。
        metric_positions = np.concatenate(
            (trajectory["observation_tcp_position"][:1], trajectory["tcp_position"])
        )
        metric_quaternions = np.concatenate(
            (
                trajectory["observation_tcp_quaternion_wxyz"][:1],
                trajectory["tcp_quaternion_wxyz"],
            )
        )
        metric_timestamps = np.concatenate((np.array([0.0]), trajectory["timestamp"]))
        metric_boundaries = np.concatenate(
            (np.array([False]), np.asarray(chunk_boundaries, dtype=bool))
        )
        evaluation = evaluate_rollout(
            metric_positions,
            seam_points,
            termination_reason,
            config.evaluation,
            np.concatenate((np.array([False]), trajectory["track_mask"])),
            seam_is_closed=seam.is_closed,
            quaternions_wxyz=metric_quaternions,
            seam_quaternions_wxyz=seam_quaternions,
            seam_normals=seam_normals,
            timestamps=metric_timestamps,
            desired_speed_mps=config.task.speed_mps,
            chunk_boundaries=metric_boundaries,
            seam_id=seam.seam_id,
        ).as_dict()
        if config.evaluation.report_detailed_metrics and np.sum(trajectory["track_mask"]) >= 2:
            safety_signals = {
                "collision": trajectory["collision"],
                "joint_limit": trajectory["joint_limit"],
                "joint_velocity": trajectory["joint_velocity_limit"],
                "joint_acceleration": trajectory["joint_acceleration"],
                "action_increment": trajectory["action_increment"],
            }
            trace = EvaluationTrace(
                trajectory["timestamp"],
                trajectory["tcp_position"],
                trajectory["tcp_quaternion_wxyz"],
                trajectory["track_mask"],
                SeamReference(
                    seam_points,
                    np.stack([frame.pose.quaternion_wxyz for frame in track_frames]),
                    config.task.speed_mps,
                    seam.seam_id,
                ),
                InstructionAssessment(True, True, True),
                safety_signals,
                SAFETY_SIGNALS,
                Termination(termination_reason == "completed", termination_reason == "timeout"),
                float(config.timing.policy_hz),
            )
            detailed = evaluate_trace(
                trace, config.evaluation, seam_is_closed=seam.is_closed
            ).as_dict()
        else:
            detailed = None
        diagnostics = (
            build_rollout_diagnostics(
                trajectory,
                config,
                seam.start.position,
                seam.end.position,
                seam.start.normal,
                seam.end.normal,
                expert.post,
                termination_reason,
                terminal_frames,
            )
            if config.evaluation.report_detailed_metrics
            else {
                "termination_reason": termination_reason,
                "step_errors": sorted({str(value) for value in trajectory["step_error"] if value}),
            }
        )
        diagnostics["deployment_rules"] = deployment_rules_metadata()
        diagnostics["protocol"] = config.deployment.protocol
        meta = scene_metadata(scene)
        if meta:
            diagnostics["scene_metadata"] = meta
        if config.deployment.protocol == "track_handoff":
            diagnostics["handoff"] = {
                "warmup_steps": warmup_steps,
                "position_offset_mm": round(handoff_pos_mm, 3),
                "rotation_offset_deg": round(handoff_rot_deg, 3),
                "clear_state_history": config.deployment.handoff_clear_state_history,
                "state_history_cleared": history_cleared,
            }
        if sim_rtc_driver is not None:
            diagnostics["sim_rtc"] = sim_rtc_driver.telemetry_summary()
        if config.deployment.sim_servo_lookahead_s > 0.0:
            diagnostics["sim_servo_lookahead_s"] = config.deployment.sim_servo_lookahead_s
        if config.deployment.check_real_base_fence:
            diagnostics["base_fence_violations"] = base_fence_violations
        if detailed is not None:
            diagnostics["detailed_evaluation"] = detailed
        videos = recorder.finish() if recorder else ()
        if (
            videos
            and config.deployment.video_keep_only_failed
            and bool(evaluation.get("success", False))
        ):
            for video_file in videos:
                Path(video_file).unlink(missing_ok=True)
            videos = ()
        performance.record("finalization", finalization_started)
        if config.deployment.profile:
            from OpenGL.GL import GL_RENDERER, glGetString

            renderer = glGetString(GL_RENDERER)
            diagnostics["performance"] = performance.summary(
                runtime, len(trajectory["timestamp"]), renderer.decode() if renderer else None
            )
        report = SimulationRolloutReport(
            task=config.task.task_id,
            episode=episode,
            seed=seed,
            steps=len(trajectory["timestamp"]),
            completed=termination_reason == "completed",
            termination_reason=termination_reason,
            collision=bool(np.any(trajectory["collision"])),
            trace_path=str(trace_path),
            videos=videos,
            diagnostics=diagnostics,
            evaluation=evaluation,
            inference_seed=inference_seed,
        )
        (output / "summary.json").write_text(
            json.dumps(report.as_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return report
    finally:
        if sim_rtc_driver is not None:
            sim_rtc_driver.close()
        if recorder:
            recorder.close()
        simulation.close()


def deployment_task_configs(config: AppConfig) -> tuple[AppConfig, ...]:
    """按 ``include_tasks`` 展开任务配置；空列表表示全部 v3 任务。"""
    task_ids = config.deployment.include_tasks or sorted(
        path.stem for path in TASK_CONFIG_DIR.glob("*.yaml")
    )
    task_paths = [TASK_CONFIG_DIR / f"{task_id}.yaml" for task_id in task_ids]
    missing = [path for path in task_paths if not path.is_file()]
    if missing:
        raise ValueError(f"unknown task IDs: {[path.stem for path in missing]}")
    if not task_paths:
        raise FileNotFoundError(f"no task YAML files under: {TASK_CONFIG_DIR}")
    configurations: list[AppConfig] = []
    for path in task_paths:
        values = merge_config(config.as_dict(), compose_config(path))
        values["deployment"]["include_tasks"] = [path.stem]
        task_config = AppConfig.from_dict(values)
        task_config.source_config_path = config.source_config_path
        configurations.append(task_config)
    return tuple(configurations)


def checkpoint_experiment_name(checkpoint: str | None) -> str:
    """从 checkpoint 路径提取训练实验目录名。"""
    path = Path(checkpoint or "checkpoint")
    if path.name.isdigit() and (path / "assets/sla.json").is_file():
        return path.parent.name
    if path.name == "pretrained_model" and path.parent.parent.name == "checkpoints":
        return path.parent.parent.parent.name
    return path.name


def deployment_output_dir(config: AppConfig) -> Path:
    """返回 ``output_root/{checkpoint_experiment}/YYYY-MM-DD-HH-MM``。"""
    return (
        Path(config.deployment.output_root)
        / checkpoint_experiment_name(config.policy.checkpoint)
        / datetime.now().strftime("%Y-%m-%d-%H-%M")
    )


def deploy_task_episodes(
    config: AppConfig,
    runtime: Policy,
    scenes: list[dict[str, Any]] | None = None,
    run_root: Path | None = None,
) -> list[SimulationRolloutReport]:
    """在一个任务的自动目录中连续运行多个 episode。

    两种模式：
      - scene 模式：按 scenes 列表依次执行，每个 scene 对应一个 episode。
      - 随机模式：运行 config.deployment.episodes 个 episode。

    采样失败（TaskSamplingError）时：
      - scene 模式下直接抛错（因为预验证场景不应失败）；
      - 随机模式下生成 setup_failure 报告，保证分母正确。

    Args:
        config: 任务配置。
        runtime: 策略运行时。
        scenes: 可选场景列表。
        run_root: 本次部署唯一的时间戳根目录；直接调用时自动创建。

    Returns:
        全部 episode 的报告列表。
    """
    if scenes is not None and not scenes:
        raise ValueError(f"scene bank has no scenes for task: {config.task.task_id}")
    task_config = config_for_scene(config, scenes[0]) if scenes else config
    root = (run_root or deployment_output_dir(task_config)) / task_config.task.task_id
    root.mkdir(parents=True, exist_ok=True)
    reports = []
    episode_items = (
        [(int(scene["episode"]), scene) for scene in scenes]
        if scenes is not None
        else [(episode, None) for episode in range(config.deployment.episodes)]
    )
    for episode, scene in episode_items:
        output = root / f"episode_{episode:06d}"
        episode_config = config_for_scene(config, scene) if scene else config
        try:
            report = (
                rollout_episode(episode_config, runtime, episode, output, scene)
                if scene is not None
                else rollout_episode(episode_config, runtime, episode, output)
            )
        except TaskSamplingError as error:
            if scene is not None:
                raise RuntimeError(
                    "prevalidated scene could not be replayed: "
                    f"{scene['task']['task_id']} {episode}"
                ) from error
            report = SimulationRolloutReport(
                task=config.task.task_id,
                episode=episode,
                seed=config.deployment.seed + episode,
                steps=0,
                completed=False,
                termination_reason="setup_failure",
                collision=False,
                trace_path="",
                videos=(),
                diagnostics={"setup_error": str(error)},
                evaluation=None,
            )
            (output / "summary.json").write_text(
                json.dumps(report.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
        reports.append(report)
    return reports


def deploy_episodes(config: AppConfig, runtime: Policy) -> list[SimulationRolloutReport]:
    """按固定场景或随机模式执行全部任务，或执行指定任务 ID。"""
    root = deployment_output_dir(config)
    root.mkdir(parents=True, exist_ok=True)
    if config.deployment.mode == "scene":
        if not config.deployment.scene_bank_path:
            raise ValueError("scene mode requires deployment.scene_bank_path")
        # 场景库模式：加载银行，按任务与可选分层（T0/T1）筛选后执行。
        bank = load_scene_bank(config.deployment.scene_bank_path)
        tasks = scene_task_ids(config, bank)
        allowed_tiers = set(config.deployment.include_tiers)
        reports = []
        for task in tasks:
            selected = [
                scene
                for scene in bank["scenes"]
                if scene["task"]["task_id"] == task
                and (not allowed_tiers or scene_metadata(scene).get("tier") in allowed_tiers)
            ][: config.deployment.scene_limit]
            if selected:
                reports.extend(deploy_task_episodes(config, runtime, selected, root))
    elif config.deployment.mode == "random":
        reports = [
            report
            for task_config in deployment_task_configs(config)
            for report in deploy_task_episodes(task_config, runtime, run_root=root)
        ]
    else:
        raise ValueError(f"unsupported deployment mode: {config.deployment.mode}")
    (root / "metrics_summary.json").write_text(
        json.dumps(rollout_metric_summary(config, reports), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return reports


__all__ = [
    "SimulationRolloutReport",
    "deploy_episodes",
    "deploy_task_episodes",
    "deployment_output_dir",
    "deployment_task_configs",
    "rollout_episode",
    "rollout_metric_summary",
    "terminal_video_frame_count",
]
