"""焊接轨迹单步几何稠密奖励函数，仿真与固定工装真机共用。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from welding_path_vla.core.geometry import rotation_error
from welding_path_vla.rl.config import FlexRLTRewardConfig


@dataclass(frozen=True, slots=True)
class StepRewardInput:
    """计算单步焊接几何奖励所需的全部状态量。

    Attributes:
        previous_progress: 上一步沿焊缝的归一化进度 ``[0, 1]``。
        current_progress: 本步执行后的归一化进度 ``[0, 1]``。
        seam_distance_m: 本步 TCP 到目标焊缝的欧氏距离（米）。
        in_tracking_band: 是否位于有效跟缝带宽内。
        tcp_quaternion_wxyz: 本步执行后的实际 TCP 四元数 ``(4,)``。
        target_quaternion_wxyz: 当前进度处的参考焊枪姿态四元数 ``(4,)``。
        actual_speed_mps: 本步估算的 TCP 线速度（米/秒）。
        desired_speed_mps: 任务期望焊接速度（米/秒）。
        acceleration_norm_m: 位置二阶差分范数 ``||p_t - 2 p_{t-1} + p_{t-2}||_2``（米）。
        action_clipped: 本步是否触发了单步最大位移限幅。
        completed: 是否在本步达成自然完成条件。
        failed: 是否在本步触发碰撞、IK 残差超限或关节越界等硬失败。
    """

    previous_progress: float
    current_progress: float
    seam_distance_m: float
    in_tracking_band: bool
    tcp_quaternion_wxyz: np.ndarray
    target_quaternion_wxyz: np.ndarray
    actual_speed_mps: float
    desired_speed_mps: float
    acceleration_norm_m: float
    action_clipped: bool
    completed: bool
    failed: bool


class WeldingRewardFunction:
    """基于焊缝几何误差与运动学约束的稠密奖励计算器。"""

    def __init__(self, config: FlexRLTRewardConfig, *, continuous: bool = False) -> None:
        self.continuous = continuous
        self.config = config

    def compute(self, step_input: StepRewardInput) -> tuple[float, dict[str, float]]:
        """返回单步标量奖励及各分项明细，便于日志诊断。"""
        cfg = self.config
        progress_delta = max(0.0, step_input.current_progress - step_input.previous_progress)
        progress_term = cfg.progress_weight * progress_delta
        cte_term = -cfg.cte_weight * min(float(step_input.seam_distance_m), cfg.cte_clip_m)

        if self.continuous and not step_input.in_tracking_band:
            progress_term = 0.0
        if self.continuous or step_input.in_tracking_band:
            rotvec = rotation_error(
                step_input.target_quaternion_wxyz, step_input.tcp_quaternion_wxyz
            )
            ori_err = float(np.linalg.norm(rotvec))
            ori_term = -cfg.orientation_weight * min(ori_err, cfg.orientation_clip_rad)
            speed_term = -cfg.speed_weight * abs(
                float(step_input.actual_speed_mps) - float(step_input.desired_speed_mps)
            )
        else:
            ori_term = 0.0
            speed_term = 0.0

        smooth_term = -cfg.smoothness_weight * float(step_input.acceleration_norm_m)
        clip_term = -cfg.clip_penalty if step_input.action_clipped else 0.0
        terminal_term = 0.0
        if step_input.completed:
            terminal_term += cfg.completion_bonus
        if step_input.failed:
            terminal_term -= cfg.failure_penalty

        total = (
            progress_term
            + cte_term
            + ori_term
            + speed_term
            + smooth_term
            + clip_term
            + terminal_term
        )
        breakdown = {
            "progress": progress_term,
            "cte": cte_term,
            "orientation": ori_term,
            "speed": speed_term,
            "smoothness": smooth_term,
            "clip": clip_term,
            "terminal": terminal_term,
        }
        return float(total), breakdown


__all__ = ["StepRewardInput", "WeldingRewardFunction"]
