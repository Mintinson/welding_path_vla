"""开环推理诊断模块与 CLI 入口的单元测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor.converters import TransitionKey

from welding_path_vla.core.config import SceneConfig
from welding_path_vla.core.geometry import (
    relative_ee_actions_from_absolute,
    rotation_to_6d_rows,
    rpy_degrees_to_quaternion,
)
from welding_path_vla.dataset.task_parameters import TASK_DIRECTION, TASK_PARAMETERS
from welding_path_vla.policies.action_processors import (
    AbsoluteEEActionsProcessorStep,
    RelativeEEActionsProcessorStep,
)
from welding_path_vla.policies.open_loop import (
    OpenLoopOptions,
    build_dataset_observation,
    chw_tensor_to_hwc_uint8,
    count_out_of_bounds_steps,
    evaluate_open_loop_episode,
    rotation_geodesic_deg,
    world_positions_to_base_mm,
)
from welding_path_vla.policies.runtime import LeRobotRuntime
from welding_path_vla.policies.spec import SMOLVLA


def make_synthetic_episode(
    length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """构造带平滑世界系 TCP 轨迹与双相机的合成 episode。"""
    timestamps = np.arange(length, dtype=np.float32) / 30.0
    states = np.zeros((length, 13), dtype=np.float32)
    actions = np.zeros((length, 9), dtype=np.float32)
    identity_6d = rotation_to_6d_rows(np.eye(3, dtype=np.float64)).astype(np.float32)
    for index in range(length):
        pos = np.array([0.0, 0.30 + 0.002 * index, 0.10], dtype=np.float32)
        next_pos = np.array([0.0, 0.30 + 0.002 * (index + 1), 0.10], dtype=np.float32)
        states[index, 6:9] = pos
        states[index, 9:13] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        actions[index, :3] = next_pos
        actions[index, 3:9] = identity_6d

    samples: list[dict[str, Any]] = []
    for index in range(length):
        samples.append(
            {
                "observation.state": torch.from_numpy(states[index]),
                "action": torch.from_numpy(actions[index]),
                "observation.images.global": torch.full((3, 8, 8), index, dtype=torch.uint8),
                "observation.images.wrist": torch.full((3, 8, 8), 255 - index, dtype=torch.uint8),
                "timestamp": torch.tensor(timestamps[index]),
                "task": "Weld along the circular seam around the top rim of the pipe.",
                TASK_DIRECTION: torch.tensor(1, dtype=torch.int64),
            }
        )
    return states, actions, timestamps, samples


class SimpleProcessor:
    """仅串联项目相对/绝对动作处理器的轻量假管道。"""

    def __init__(self, steps: list[Any], is_post: bool = False) -> None:
        self.steps = steps
        self.is_post = is_post

    def reset(self) -> None:
        for step in self.steps:
            if hasattr(step, "reset"):
                step.reset()

    def __call__(self, payload: Any) -> Any:
        if self.is_post:
            transition: dict[Any, Any] = {TransitionKey.ACTION: payload}
            for step in self.steps:
                transition = step(transition)
            return transition[TransitionKey.ACTION]
        transition = {TransitionKey.OBSERVATION: payload}
        for step in self.steps:
            transition = step(transition)
        return transition[TransitionKey.OBSERVATION]


class OracleRelativePolicy:
    """根据真值轨迹精确返回相对动作块，并记录 RTC 调用参数的测试策略。"""

    def __init__(self, gt_actions: np.ndarray, chunk_size: int, n_action_steps: int) -> None:
        self.gt_actions = gt_actions
        self.config = SimpleNamespace(
            type="smolvla",
            chunk_size=chunk_size,
            n_action_steps=n_action_steps,
            use_state_history=False,
        )
        self.calls: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.calls.clear()

    def predict_action_chunk(
        self,
        batch: dict[str, Any],
        inference_delay: int | None = None,
        prev_chunk_left_over: torch.Tensor | None = None,
    ) -> torch.Tensor:
        state = batch["observation.state"][0]
        anchor_pos = state[6:9]
        anchor_quat = state[9:13]
        # 按当前 TCP Y 坐标反推帧号，返回对应真值块的精确 SE(3) 相对动作。
        frame_index = round((float(anchor_pos[1]) - 0.30) / 0.002)
        indices = np.minimum(
            np.arange(frame_index, frame_index + self.config.chunk_size),
            len(self.gt_actions) - 1,
        )
        abs_chunk = torch.from_numpy(self.gt_actions[indices]).unsqueeze(0).to(torch.float32)
        rel_chunk = relative_ee_actions_from_absolute(
            abs_chunk,
            anchor_pos.unsqueeze(0),
            anchor_quat.unsqueeze(0),
        )
        self.calls.append(
            {
                "frame_index": frame_index,
                "inference_delay": inference_delay,
                "has_prev": prev_chunk_left_over is not None,
                "prev_shape": tuple(prev_chunk_left_over.shape)
                if prev_chunk_left_over is not None
                else None,
            }
        )
        return rel_chunk


def make_oracle_runtime(
    gt_actions: np.ndarray,
    chunk_size: int = 10,
    n_action_steps: int = 4,
) -> tuple[LeRobotRuntime, OracleRelativePolicy]:
    """装配带有真实 SE(3) 相对/绝对动作处理器的测试运行时。"""
    relative_step = RelativeEEActionsProcessorStep()
    absolute_step = AbsoluteEEActionsProcessorStep(relative_step=relative_step)
    policy = OracleRelativePolicy(gt_actions, chunk_size=chunk_size, n_action_steps=n_action_steps)
    runtime = LeRobotRuntime(
        policy=policy,
        preprocessor=SimpleProcessor([relative_step], is_post=False),
        postprocessor=SimpleProcessor([absolute_step], is_post=True),
        device="cpu",
        spec=SMOLVLA,
    )
    return runtime, policy


def test_build_dataset_observation_converts_chw_and_task_conditions() -> None:
    """数据集单帧应转为 HWC uint8 图像并保留或覆盖方向与工艺参数。"""
    image_chw = torch.zeros((3, 4, 6), dtype=torch.uint8)
    image_chw[0, :, :] = 120
    hwc = chw_tensor_to_hwc_uint8(image_chw)
    assert hwc.shape == (4, 6, 3)
    assert hwc.dtype == np.uint8
    assert int(hwc[0, 0, 0]) == 120

    sample = {
        "observation.state": torch.arange(13, dtype=torch.float32),
        "observation.images.global": image_chw,
        "observation.images.wrist": torch.ones((3, 4, 6), dtype=torch.float32) * 0.5,
        "timestamp": torch.tensor(0.25),
        "task": "Original task",
        TASK_DIRECTION: torch.tensor(1, dtype=torch.int64),
        TASK_PARAMETERS: torch.tensor([0.02, 45.0, 10.0, -20.0], dtype=torch.float32),
    }
    obs = build_dataset_observation(sample)
    assert obs.instruction == "Original task"
    assert obs.direction == "reverse"
    assert obs.images["global"].shape == (4, 6, 3)
    assert int(obs.images["wrist"][0, 0, 0]) == 128
    assert obs.welding_speed_mps == float(np.float32(0.02))

    overridden = build_dataset_observation(
        sample,
        task_override="Custom task",
        direction_override="forward",
    )
    assert overridden.instruction == "Custom task"
    assert overridden.direction == "forward"


def test_rotation_geodesic_and_base_bounds_match_cps_servo() -> None:
    """测地线角度和 Base 坐标安全门统计应与数学解析值一致。"""
    q_id = np.array([1.0, 0.0, 0.0, 0.0])
    q_z90 = rpy_degrees_to_quaternion(0.0, 0.0, 90.0)
    from welding_path_vla.core.geometry import quaternion_to_matrix

    rot_id = rotation_to_6d_rows(quaternion_to_matrix(q_id))[None, :]
    rot_90 = rotation_to_6d_rows(quaternion_to_matrix(q_z90))[None, :]
    angles = rotation_geodesic_deg(np.vstack((rot_id, rot_id)), np.vstack((rot_id, rot_90)))
    assert np.allclose(angles, [0.0, 90.0], atol=1e-5)

    scene = SceneConfig(robot_base_position_m=(0.0, 0.0, 0.0), robot_base_yaw_deg=0.0)
    world_pts = np.array([[0.0, 0.30, 0.10], [0.50, 0.30, 0.10], [0.0, 0.30, -0.05]])
    base_mm = world_positions_to_base_mm(world_pts, scene)
    assert np.allclose(base_mm[0], [0.0, 300.0, 100.0])
    assert count_out_of_bounds_steps(base_mm) == 2


def test_open_loop_sync_stride_and_npz_export(tmp_path: Path) -> None:
    """Sync 开环推理应按 stride 精确切片、覆盖末段并导出可复查轨迹。"""
    states, actions, timestamps, samples = make_synthetic_episode(length=11)
    runtime, policy = make_oracle_runtime(actions, chunk_size=8, n_action_steps=4)
    scene = SceneConfig(robot_base_position_m=(0.0, 0.0, 0.0), robot_base_yaw_deg=0.0)
    options = OpenLoopOptions(
        dataset_root=tmp_path,
        stride=4,
        mode="sync",
        output_dir=tmp_path / "artifacts",
    )

    metrics, trajectory = evaluate_open_loop_episode(
        runtime=runtime,
        dataset=samples,
        episode_index=0,
        start_row=0,
        end_row=11,
        states=states,
        actions=actions,
        timestamps=timestamps,
        scene=scene,
        options=options,
        stride=4,
    )

    assert metrics.steps == 11
    assert metrics.chunks == 3
    assert [call["frame_index"] for call in policy.calls] == [0, 4, 8]
    assert metrics.pos_error_max_mm < 1e-4
    assert metrics.rot_error_max_deg < 1e-4
    assert metrics.pred_out_of_bounds_steps == 0
    assert np.array_equal(trajectory["chunk_starts"], np.array([0, 4, 8]))
    assert np.array_equal(trajectory["switch_indices"], np.array([4, 8]))
    assert metrics.trajectory_path is not None
    saved = np.load(metrics.trajectory_path)
    assert saved["pred_actions"].shape == (11, 9)
    assert saved["gt_actions"].shape == (11, 9)
    assert metrics.plot_path is not None
    plot_file = Path(metrics.plot_path)
    assert plot_file.exists() and plot_file.stat().st_size > 0


def test_open_loop_rtc_reanchors_prefix_and_applies_delay(tmp_path: Path) -> None:
    """RTC 开环推理应在延迟期间消费旧队列并用重锚定前缀引导新块。"""
    states, actions, timestamps, samples = make_synthetic_episode(length=14)
    runtime, policy = make_oracle_runtime(actions, chunk_size=10, n_action_steps=5)
    scene = SceneConfig(robot_base_position_m=(0.0, 0.0, 0.0), robot_base_yaw_deg=0.0)
    rtc_config = RTCConfig(
        enabled=True,
        prefix_attention_schedule=RTCAttentionSchedule.EXP,
        max_guidance_weight=10.0,
        execution_horizon=6,
    )
    options = OpenLoopOptions(
        dataset_root=tmp_path,
        stride=5,
        mode="rtc",
        rtc_delay=2,
        execution_horizon=6,
        plot=False,
    )

    metrics, trajectory = evaluate_open_loop_episode(
        runtime=runtime,
        dataset=samples,
        episode_index=2,
        start_row=0,
        end_row=14,
        states=states,
        actions=actions,
        timestamps=timestamps,
        scene=scene,
        options=options,
        stride=5,
        rtc_config=rtc_config,
    )

    assert metrics.steps == 14
    assert metrics.chunks == 3
    assert [call["frame_index"] for call in policy.calls] == [0, 5, 10]
    assert policy.calls[0]["has_prev"] is False
    assert policy.calls[0]["inference_delay"] == 0
    assert policy.calls[1]["has_prev"] is True
    assert policy.calls[1]["inference_delay"] == 2
    assert policy.calls[1]["prev_shape"] == (5, 9)
    # 换块生效点在推理触发点 + rtc_delay 处：5+2=7，10+2=12。
    assert np.array_equal(trajectory["switch_indices"], np.array([7, 12]))
    assert metrics.pos_error_max_mm < 1e-4
    assert metrics.rot_error_max_deg < 1e-4


def test_open_loop_plot_window_mode_builds_3d_figure(tmp_path: Path) -> None:
    """未指定 output_dir 且开启 plot 时，应生成包含 GT 与预测轨迹的 3D 画布供弹窗显示。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from welding_path_vla.policies.open_loop_plot import plot_open_loop_trajectory

    states, actions, timestamps, samples = make_synthetic_episode(length=9)
    runtime, _ = make_oracle_runtime(actions, chunk_size=6, n_action_steps=3)
    scene = SceneConfig(robot_base_position_m=(0.0, 0.0, 0.0), robot_base_yaw_deg=0.0)
    options = OpenLoopOptions(dataset_root=tmp_path, stride=3, mode="sync", plot=False)

    metrics, trajectory = evaluate_open_loop_episode(
        runtime=runtime,
        dataset=samples,
        episode_index=1,
        start_row=0,
        end_row=9,
        states=states,
        actions=actions,
        timestamps=timestamps,
        scene=scene,
        options=options,
        stride=3,
    )
    figure = plot_open_loop_trajectory(
        trajectory=trajectory,
        episode_index=1,
        mode="sync",
        stride=3,
        pos_error_mean_mm=metrics.pos_error_mean_mm,
        pos_error_max_mm=metrics.pos_error_max_mm,
        boundary_jump_max_mm=metrics.boundary_pos_jump_max_mm,
        save_path=None,
    )
    try:
        assert figure.axes[0].name == "3d"
        labels = [line.get_label() for line in figure.axes[0].get_lines()]
        assert "Dataset GT" in labels
        assert "Model Pred" in labels
    finally:
        plt.close(figure)
