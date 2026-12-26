"""封装 WeldingEnv 的 Chunk-Level 仿真 RL 环境与策略适配器。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.domain import Phase
from welding_path_vla.core.geometry import (
    absolute_ee_action_to_pose,
    pose_to_absolute_action,
)
from welding_path_vla.evaluation import evaluate_trace
from welding_path_vla.evaluation.adapters import SAFETY_SIGNALS
from welding_path_vla.evaluation.rollout_metrics import evaluate_rollout
from welding_path_vla.evaluation.schema import (
    EvaluationTrace,
    InstructionAssessment,
    SeamReference,
    Termination,
)
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.rollout_diagnostics import RolloutCompletion, new_rollout_arrays
from welding_path_vla.rl.buffer import EpisodeFrame
from welding_path_vla.rl.config import FlexRLTRewardConfig
from welding_path_vla.rl.policy import FlexRLTPolicyAdapter
from welding_path_vla.rl.reward import StepRewardInput, WeldingRewardFunction
from welding_path_vla.robot import SafetyMonitor, SafetyViolation
from welding_path_vla.simulation import ExpertTrajectory, WeldingEnv
from welding_path_vla.simulation.evaluation_scenes import replay_scene
from welding_path_vla.simulation.task_sampling import (
    sample_collision_free_task,
    sample_grouped_task_config,
    sample_initial_tcp_offset,
)


@dataclass(frozen=True, slots=True)
class EpisodeSummary:
    """单条仿真 RL 回合的奖励与论文指标汇总。"""

    episode: int
    steps: int
    total_reward: float
    termination_reason: str
    completed: bool
    collision: bool
    evaluation: dict[str, Any]
    detailed: dict[str, Any] | None


class WeldingChunkRLEnv:
    """将 robosuite ``WeldingEnv`` 封装为 Chunk-Level RL 环境。

    复用既有任务采样、安全门、IK 求解、完成判定与论文指标评估，保证与
    ``simulation_rollout.py`` 物理语义完全一致，且可通过替换配置扩展到任意焊接任务。
    """

    def __init__(
        self,
        base_config: AppConfig,
        reward_config: FlexRLTRewardConfig,
        max_steps_override: int | None = None,
    ) -> None:
        self.base_config = base_config
        self.reward_fn = WeldingRewardFunction(reward_config)
        self.max_steps_override = max_steps_override

        self.active_config: AppConfig = base_config
        self.simulation: WeldingEnv | None = None
        self.safety: SafetyMonitor | None = None
        self.completion = RolloutCompletion()
        self.seam: Any = None
        self.expert: ExpertTrajectory | None = None
        self.seam_points: np.ndarray | None = None
        self.seam_quaternions: np.ndarray | None = None
        self.suite_observation: dict[str, Any] = {}
        self.arrays: dict[str, list[Any]] = new_rollout_arrays()

        self.step_count = 0
        self.max_steps = int(max_steps_override or base_config.deployment.max_steps)
        self.max_translation = 0.0
        self.max_ik_residual = 0.0
        self.previous_progress = 0.0
        self.previous_seam_distance = float("inf")
        self.previous_velocity: np.ndarray | None = None
        self.tcp_history: deque[np.ndarray] = deque(maxlen=3)
        self.termination_reason = "running"
        self.done = False
        self.total_reward = 0.0
        self.episode_index = 0

    def close(self) -> None:
        """释放底层 MuJoCo 环境与离屏渲染上下文。"""
        if self.simulation is not None:
            close_fn = getattr(self.simulation, "close", None)
            if callable(close_fn):
                close_fn()
            self.simulation = None

    def current_observation(self) -> Observation:
        """读取当前 MuJoCo 状态与双相机图像，构造统一 ``Observation``。"""
        assert self.simulation is not None
        state = self.simulation.state()
        images = self.simulation.images_from_observation(self.suite_observation)
        vec = np.concatenate(
            (state.joint_position, state.tcp.position, state.tcp.quaternion_wxyz)
        ).astype(np.float32)
        return Observation.from_state(
            self.step_count / self.active_config.timing.policy_hz,
            images,
            vec,
            self.active_config.task,
        )

    def in_critical_phase(self) -> bool:
        """判断当前 TCP 是否已进入焊缝跟踪带（供 ``critical_phase_only`` 路由使用）。"""
        return self.previous_seam_distance <= self.active_config.evaluation.tracking_band_m

    def reset(
        self,
        episode: int,
        seed: int | None = None,
        scene: dict[str, Any] | None = None,
    ) -> Observation:
        """重置仿真环境并采样或回放一条完整焊接任务。"""
        self.close()
        self.episode_index = episode
        actual_seed = int(self.base_config.deployment.seed + episode if seed is None else seed)
        if scene is None:
            config = sample_grouped_task_config(
                self.base_config,
                episode,
                self.base_config.deployment.seed,
                self.base_config.deployment.task_group_size,
                self.base_config.deployment.balance_directions,
            )
        else:
            config = self.base_config
        self.active_config = config
        self.max_steps = int(self.max_steps_override or config.deployment.max_steps)

        rng = np.random.default_rng(actual_seed)
        self.simulation = WeldingEnv(config, actual_seed)
        if scene is not None:
            sampled = replay_scene(self.simulation, scene)
            self.seam, self.expert = sampled.seam, sampled.expert
        else:
            self.seam, _, _ = sample_collision_free_task(self.simulation, config, rng)
            self.simulation.randomize_joint_position(
                rng, config.randomization.joint_degs, config.randomization.max_sampling_attempts
            )
            sample_initial_tcp_offset(self.simulation, config, rng)
            self.expert = ExpertTrajectory(config, self.simulation.tcp_pose(), self.seam)

        track_frames = [frame for frame in self.expert.frames if frame.phase is Phase.TRACK]
        self.seam_points = np.stack([frame.pose.position for frame in track_frames])
        self.seam_quaternions = np.stack([frame.pose.quaternion_wxyz for frame in track_frames])

        self.safety = SafetyMonitor(config.safety, self.simulation.joint_ranges)
        self.completion = RolloutCompletion()
        self.arrays = new_rollout_arrays()
        self.max_translation = config.deployment.max_target_increment_m or (
            config.safety.tcp_speed_limit_m_s / config.timing.policy_hz
        )
        self.max_ik_residual = config.deployment.max_ik_residual or config.robot.ik_tolerance * 10
        self.step_count = 0
        self.previous_progress = 0.0
        self.previous_velocity = None
        self.termination_reason = "running"
        self.done = False
        self.total_reward = 0.0

        self.suite_observation = self.simulation.observe()
        initial_state = self.simulation.state()
        self.tcp_history.clear()
        self.tcp_history.append(initial_state.tcp.position.copy())
        init_proj = self.seam.project(initial_state.tcp.position, 0.0)
        self.previous_seam_distance = float(init_proj.distance_m)
        return self.current_observation()

    def target_quaternion_for_progress(self, progress: float) -> np.ndarray:
        """按归一化进度索引专家轨迹中的参考焊枪四元数。"""
        assert self.seam_quaternions is not None
        last_idx = len(self.seam_quaternions) - 1
        idx = min(round(progress * last_idx), last_idx)
        return self.seam_quaternions[max(0, idx)]

    def step_single(
        self,
        action: np.ndarray,
        in_rl_phase: bool = True,
        is_intervention: bool = False,
    ) -> tuple[Observation, EpisodeFrame, bool]:
        """执行单步（30 Hz）世界系 9D TCP 目标，返回后继观测、帧记录与终止标志。"""
        assert self.simulation is not None and self.safety is not None
        config = self.active_config
        obs_before = self.current_observation()
        state = self.simulation.state()

        command_position = np.full(3, np.nan)
        command_quaternion = np.full(4, np.nan)
        joint_command = np.full_like(state.joint_position, np.nan)
        residual = float("nan")
        collision = False
        collision_pairs: tuple[tuple[str, str], ...] = ()
        joint_limit = False
        action_increment = False
        step_error = ""
        failed = False
        executed_abs = np.asarray(action, dtype=np.float64).copy()

        try:
            command_pose = absolute_ee_action_to_pose(action)
            translation = command_pose.position - state.tcp.position
            translation_norm = float(np.linalg.norm(translation))
            if translation_norm > self.max_translation:
                command_pose = type(command_pose)(
                    state.tcp.position
                    + translation * (0.999999 * self.max_translation / translation_norm),
                    command_pose.quaternion_wxyz,
                )
                action_increment = True
                step_error = (
                    f"clipped absolute target increment {translation_norm:.6f} "
                    f"to {self.max_translation:.6f}"
                )
            command_position = command_pose.position
            command_quaternion = command_pose.quaternion_wxyz
            executed_abs = pose_to_absolute_action(command_position, command_quaternion)

            joint_command, residual = self.simulation.solve_ik(command_pose)
            if residual > self.max_ik_residual:
                raise SafetyViolation(f"IK residual too large: {residual:.6f}")
            self.safety.validate_state(state)
            self.safety.validate_joint_command(joint_command)
            pose_action = np.concatenate([command_pose.position, command_pose.quaternion_wxyz])
            self.suite_observation = self.simulation.step(pose_action)[0]
            collision_pairs = self.simulation.last_collision_pairs
            collision = bool(collision_pairs)
            if collision:
                failed = True
                self.termination_reason = "collision"
                step_error = "collision: " + "|".join(
                    f"{first}:{second}" for first, second in collision_pairs
                )
        except ValueError as error:
            action_increment = True
            failed = True
            self.termination_reason = "action_violation"
            step_error = str(error)
        except SafetyViolation as error:
            joint_limit = "joint command" in str(error)
            failed = True
            self.termination_reason = f"safety_violation: {error}"
            step_error = str(error)

        self.step_count += 1
        next_state = self.simulation.state()
        projection = self.seam.project(next_state.tcp.position, self.previous_progress)
        alpha = float(projection.progress)
        seam_distance = float(projection.distance_m)
        track = seam_distance <= config.evaluation.tracking_band_m

        velocity_limit = bool(
            np.any(np.abs(next_state.joint_velocity) > config.safety.joint_velocity_limit_rad_s)
        )
        acceleration_limit = False
        if self.previous_velocity is not None:
            joint_acc = (
                next_state.joint_velocity - self.previous_velocity
            ) * config.timing.policy_hz
            acceleration_limit = bool(
                np.any(np.abs(joint_acc) > config.evaluation.joint_acceleration_limit_rad_s2)
            )
        self.previous_velocity = next_state.joint_velocity.copy()

        # 计算线速度与位置二阶差分作为平滑度惩罚。
        actual_speed_mps = float(
            np.linalg.norm(next_state.tcp.position - state.tcp.position) * config.timing.policy_hz
        )
        self.tcp_history.append(next_state.tcp.position.copy())
        if len(self.tcp_history) == 3:
            acc_vec = self.tcp_history[2] - 2.0 * self.tcp_history[1] + self.tcp_history[0]
            acceleration_norm_m = float(np.linalg.norm(acc_vec))
        else:
            acceleration_norm_m = 0.0

        completed = (not failed) and self.completion.update(alpha, seam_distance)
        if completed:
            self.termination_reason = "completed"
        terminated = failed or completed
        truncated = (not terminated) and (self.step_count >= self.max_steps)
        if truncated:
            self.termination_reason = "timeout"
        self.done = terminated or truncated

        reward_value, _ = self.reward_fn.compute(
            StepRewardInput(
                previous_progress=self.previous_progress,
                current_progress=alpha,
                seam_distance_m=seam_distance,
                in_tracking_band=track,
                tcp_quaternion_wxyz=next_state.tcp.quaternion_wxyz,
                target_quaternion_wxyz=self.target_quaternion_for_progress(alpha),
                actual_speed_mps=actual_speed_mps,
                desired_speed_mps=config.task.speed_mps,
                acceleration_norm_m=acceleration_norm_m,
                action_clipped=action_increment,
                completed=completed,
                failed=failed,
            )
        )
        self.total_reward += reward_value
        if track or not self.seam.is_closed:
            self.previous_progress = alpha
        self.previous_seam_distance = seam_distance

        self.arrays["timestamp"].append(self.step_count / config.timing.policy_hz)
        self.arrays["observation_tcp_position"].append(state.tcp.position)
        self.arrays["observation_tcp_quaternion_wxyz"].append(state.tcp.quaternion_wxyz)
        self.arrays["observation_joint_position"].append(state.joint_position)
        self.arrays["tcp_position"].append(next_state.tcp.position)
        self.arrays["tcp_quaternion_wxyz"].append(next_state.tcp.quaternion_wxyz)
        self.arrays["joint_position"].append(next_state.joint_position)
        self.arrays["joint_velocity"].append(next_state.joint_velocity)
        self.arrays["action"].append(action)
        self.arrays["command_tcp_position"].append(command_position)
        self.arrays["command_tcp_quaternion_wxyz"].append(command_quaternion)
        self.arrays["joint_command"].append(joint_command)
        self.arrays["ik_residual_m"].append(residual)
        self.arrays["seam_progress"].append(alpha)
        self.arrays["seam_distance_m"].append(seam_distance)
        self.arrays["collision"].append(collision)
        self.arrays["collision_pairs"].append(
            "|".join(f"{first}:{second}" for first, second in collision_pairs)
        )
        self.arrays["joint_limit"].append(joint_limit)
        self.arrays["joint_velocity_limit"].append(velocity_limit)
        self.arrays["joint_acceleration"].append(acceleration_limit)
        self.arrays["action_increment"].append(action_increment)
        self.arrays["step_error"].append(step_error)
        self.arrays["track_mask"].append(track)

        frame = EpisodeFrame(
            observation=obs_before,
            executed_abs_action=executed_abs,
            reward=reward_value,
            terminated=terminated,
            truncated=truncated,
            in_rl_phase=in_rl_phase,
            is_intervention=is_intervention,
        )
        return self.current_observation(), frame, self.done

    def step_chunk(
        self,
        world_targets: np.ndarray,
        in_rl_phase: bool = True,
        is_intervention: bool = False,
    ) -> tuple[Observation, list[EpisodeFrame], bool]:
        """按顺序执行一段世界系绝对 9D 目标块，遇终止或限幅即刻返回。"""
        chunk_frames: list[EpisodeFrame] = []
        next_obs = self.current_observation()
        for target in world_targets:
            next_obs, frame, finished = self.step_single(
                target,
                in_rl_phase=in_rl_phase,
                is_intervention=is_intervention,
            )
            chunk_frames.append(frame)
            if finished:
                break
        return next_obs, chunk_frames, self.done

    def summarize_episode(self) -> EpisodeSummary:
        """复用项目主评估函数汇总当前回合的完成率、CTE、姿态与安全指标。"""
        assert self.seam_points is not None and self.seam_quaternions is not None
        config = self.active_config
        trajectory = {name: np.asarray(values) for name, values in self.arrays.items()}
        metric_positions = np.concatenate(
            (trajectory["observation_tcp_position"][:1], trajectory["tcp_position"])
        )
        evaluation = evaluate_rollout(
            metric_positions,
            self.seam_points,
            self.termination_reason,
            config.evaluation,
            np.concatenate((np.array([False]), trajectory["track_mask"])),
            seam_is_closed=self.seam.is_closed,
        ).as_dict()
        detailed = None
        if np.sum(trajectory["track_mask"]) >= 2:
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
                    self.seam_points,
                    self.seam_quaternions,
                    config.task.speed_mps,
                    self.seam.seam_id,
                ),
                InstructionAssessment(True, True, True),
                safety_signals,
                SAFETY_SIGNALS,
                Termination(
                    self.termination_reason == "completed",
                    self.termination_reason == "timeout",
                ),
                float(config.timing.policy_hz),
            )
            detailed = evaluate_trace(
                trace, config.evaluation, seam_is_closed=self.seam.is_closed
            ).as_dict()
        return EpisodeSummary(
            episode=self.episode_index,
            steps=self.step_count,
            total_reward=self.total_reward,
            termination_reason=self.termination_reason,
            completed=self.termination_reason == "completed",
            collision=bool(np.any(trajectory["collision"])),
            evaluation=evaluation,
            detailed=detailed,
        )


__all__ = [
    "EpisodeSummary",
    "FlexRLTPolicyAdapter",
    "WeldingChunkRLEnv",
    "pose_to_absolute_action",
]
