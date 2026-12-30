"""仿真采集与策略部署共享的轻量任务采样与连续 IK 预检。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import mujoco
import numpy as np

from welding_path_vla.core.config import AppConfig, maximum_seam_length
from welding_path_vla.core.domain import Pose
from welding_path_vla.simulation import ExpertTrajectory, WeldingEnv
from welding_path_vla.simulation.models.workpieces import get_workpiece_spec
from welding_path_vla.simulation.tasks import SeamPath


class StagingPoseError(RuntimeError):
    """预置位姿 IK 求解失败或发生碰撞。"""


class TaskSamplingError(RuntimeError):
    """在重试上限内无法采样到可达且无碰撞的场景。"""


class TrajectoryPlanningError(RuntimeError):
    """完整参考轨迹不存在连续、可达且无碰撞的关节解。"""


@dataclass(slots=True)
class TrajectorySample:
    """完成录制前连续 IK 可行性检查的随机轨迹样本。"""

    seam: SeamPath
    expert: ExpertTrajectory
    joint_trajectory: np.ndarray
    staging_residual_m: float
    planning_max_ik_residual_m: float
    scene_sampling_attempts: int
    motion_sampling_attempts: int
    initial_joint_offset_deg: np.ndarray
    joint_sampling_attempts: int
    initial_tcp_offset_m: np.ndarray
    tcp_sampling_attempts: int
    initial_tcp_offset_applied: bool
    recovery: bool = False


def sample_task_config(
    config: AppConfig,
    rng: np.random.Generator,
    direction: str | None = None,
) -> AppConfig:
    """围绕 YAML 标称参数确定性采样单个 episode 的任务配置。"""
    sampled = deepcopy(config)
    task = sampled.task
    rand = sampled.randomization

    def sample_value(
        center: float,
        radius: float,
        decimals: int,
        lower: float = -float("inf"),
        upper: float = float("inf"),
    ) -> float:
        return round(
            float(rng.uniform(max(lower, center - radius), min(upper, center + radius))), decimals
        )

    def sample_angle(
        center: float,
        radius: float,
        lower: float = -float("inf"),
        upper: float = float("inf"),
    ) -> int:
        return round(float(rng.uniform(max(lower, center - radius), min(upper, center + radius))))

    task.work_angle_deg = sample_angle(
        config.task.work_angle_deg, rand.work_angle_range_deg, 0.0, 90.0
    )
    task.travel_angle_deg = sample_angle(config.task.travel_angle_deg, rand.travel_angle_range_deg)
    task.tool_roll_deg = sample_angle(config.task.tool_roll_deg, rand.tool_roll_range_deg)
    task.speed_mps = sample_value(config.task.speed_mps, rand.speed_range_mps, 5, 0.001)

    seam_limit = maximum_seam_length(sampled.workpiece, task.seam_id)
    if seam_limit is not None and rand.seam_length_range_m > 0:
        task.seam_length_m = sample_value(
            config.task.seam_length_m, rand.seam_length_range_m, 3, 0.03, seam_limit
        )

    if direction is not None:
        if direction not in {"forward", "reverse"}:
            raise ValueError(f"unsupported task direction: {direction}")
        task.direction = direction
    elif rand.reverse_probability > 0:
        task.direction = "reverse" if rng.random() < rand.reverse_probability else "forward"

    get_workpiece_spec(sampled.workpiece.kind).sample_task_overrides(sampled, config, rng)
    return sampled


def sample_grouped_task_config(
    config: AppConfig,
    episode_index: int,
    seed: int,
    group_size: int,
    balance_directions: bool = False,
) -> AppConfig:
    """按分组大小确定性采样任务参数，启用平衡时相邻组严格交替正反向。"""
    group = episode_index // group_size
    direction = None
    if balance_directions and 0.0 < config.randomization.reverse_probability < 1.0:
        direction = "reverse" if group % 2 else "forward"
    return sample_task_config(config, np.random.default_rng(seed + group), direction)


def sample_episode_task_config(config: AppConfig, episode_index: int) -> AppConfig:
    """按 episode 编号确定性采样任务参数，并默认保持正反向 50/50 平衡。"""
    return sample_grouped_task_config(
        config,
        episode_index,
        config.collection.seed,
        config.randomization.task_group_size,
        balance_directions=True,
    )


def stage_for_task(simulation: WeldingEnv, config: AppConfig) -> tuple[SeamPath, float]:
    """求解无碰撞空中预置位姿并返回当前焊缝几何。"""
    seam = simulation.active_seam()
    draft = ExpertTrajectory(config, simulation.tcp_pose(), seam, build_frames=False)
    solution, residual = simulation.solve_ik(Pose(draft.above_pre, draft.welding_quaternion))
    if residual > 0.005:
        raise StagingPoseError(f"cannot solve collision-free staging pose: residual={residual:.6f}")
    simulation.set_joint_position(solution)
    if simulation.collision:
        raise StagingPoseError(f"staging pose collides: {simulation.collision_pairs}")
    return seam, residual


def sample_collision_free_task(
    simulation: WeldingEnv,
    config: AppConfig,
    rng: np.random.Generator,
) -> tuple[SeamPath, float, int]:
    """确定性重采样工件位姿，直到预置位姿可达且无碰撞。"""
    last_error: StagingPoseError | None = None
    for attempt in range(1, config.randomization.max_sampling_attempts + 1):
        if attempt > 1:
            simulation.reset()
        simulation.randomize_workpiece(rng)
        try:
            seam, residual = stage_for_task(simulation, config)
        except StagingPoseError as error:
            last_error = error
            continue
        return seam, residual, attempt
    raise TaskSamplingError(
        "cannot sample a reachable, collision-free task after "
        f"{config.randomization.max_sampling_attempts} attempts: {last_error}"
    ) from last_error


def preflight_trajectory(
    simulation: WeldingEnv,
    expert: ExpertTrajectory,
) -> tuple[np.ndarray, float]:
    """使用上一帧关节解预检完整参考轨迹的连续可达性、限位与无碰撞约束。"""
    seed = simulation.mj_data.qpos[simulation.qpos_ids].copy()
    margin = simulation.config.safety.joint_position_margin_rad
    lower = simulation.joint_ranges[:, 0] + margin
    upper = simulation.joint_ranges[:, 1] - margin
    max_delta = simulation.config.robot.joint_velocity_limit / simulation.config.timing.policy_hz
    solutions: list[np.ndarray] = []
    max_residual = 0.0

    for index, frame in enumerate(expert.frames):
        solution, residual = simulation.solve_ik(frame.pose, seed)
        max_residual = max(max_residual, residual)
        if residual > 0.005:
            raise TrajectoryPlanningError(f"frame {index}: IK residual {residual:.6f} m")
        if np.any(solution < lower) or np.any(solution > upper):
            raise TrajectoryPlanningError(f"frame {index}: joint position margin exceeded")
        if np.max(np.abs(solution - seed)) > max_delta:
            raise TrajectoryPlanningError(f"frame {index}: discontinuous joint solution")
        simulation.ik_data.qvel[:] = 0.0
        mujoco.mj_forward(simulation.mj_model, simulation.ik_data)
        pairs = simulation.collision_pairs_for(simulation.ik_data)
        if pairs:
            raise TrajectoryPlanningError(f"frame {index}: collision {pairs}")
        solutions.append(solution)
        seed = solution
    return np.asarray(solutions), max_residual


def sample_feasible_trajectory(
    simulation: WeldingEnv,
    config: AppConfig,
    rng: np.random.Generator,
) -> TrajectorySample:
    """重采样场景和初态，直到完整专家运动轨迹通过连续 IK 与碰撞预检。"""
    recovery = bool(rng.random() < config.randomization.recovery_probability)
    last_error: RuntimeError | None = None
    for motion_attempt in range(1, config.randomization.max_sampling_attempts + 1):
        simulation.reset()
        try:
            seam, staging_residual, scene_attempts = sample_collision_free_task(
                simulation, config, rng
            )
            joint_offset, joint_attempts = simulation.randomize_joint_position(
                rng,
                config.randomization.joint_degs,
                config.randomization.max_sampling_attempts,
            )
            tcp_offset, tcp_attempts, tcp_applied = sample_initial_tcp_offset(
                simulation, config, rng
            )
            expert = ExpertTrajectory(
                config, simulation.tcp_pose(), seam, rng=rng, recovery=recovery
            )
            joint_trajectory, planning_residual = preflight_trajectory(simulation, expert)
        except RuntimeError as error:
            last_error = error
            continue
        return TrajectorySample(
            seam,
            expert,
            joint_trajectory,
            staging_residual,
            planning_residual,
            scene_attempts,
            motion_attempt,
            joint_offset,
            joint_attempts,
            tcp_offset,
            tcp_attempts,
            tcp_applied,
            recovery,
        )
    raise RuntimeError(
        "cannot sample a continuous collision-free trajectory after "
        f"{config.randomization.max_sampling_attempts} attempts: {last_error}"
    ) from last_error


def sample_initial_tcp_offset(
    simulation: WeldingEnv,
    config: AppConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, bool]:
    """采样可行的初始 TCP 平移微扰；当 ``initial_tcp_m == 0`` 时立即返回零偏移。"""
    if config.randomization.initial_tcp_m <= 0.0:
        return np.zeros(3), 1, True
    for attempt in range(1, config.randomization.max_sampling_attempts + 1):
        offset = rng.uniform(
            -config.randomization.initial_tcp_m,
            config.randomization.initial_tcp_m,
            size=3,
        )
        if simulation.perturb_tcp(offset):
            return offset, attempt, True
    return np.zeros(3), config.randomization.max_sampling_attempts, False


__all__ = [
    "StagingPoseError",
    "TaskSamplingError",
    "TrajectoryPlanningError",
    "TrajectorySample",
    "preflight_trajectory",
    "sample_collision_free_task",
    "sample_episode_task_config",
    "sample_feasible_trajectory",
    "sample_grouped_task_config",
    "sample_initial_tcp_offset",
    "sample_task_config",
    "stage_for_task",
]
