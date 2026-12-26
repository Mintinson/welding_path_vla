"""测试真机 LeRobot 数据集的离线降频重采样与格式质量校验。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets import LeRobotDataset
from scipy.spatial.transform import Rotation

from welding_path_vla.core.geometry import (
    matrix_to_quaternion,
    pose_to_absolute_action,
    rotation_error,
)
from welding_path_vla.dataset.actions import ABSOLUTE_ACTION_NAMES
from welding_path_vla.dataset.export_lerobot import (
    GLOBAL_IMAGE,
    MANIFEST_PATH,
    OBSERVATION_STATE_NAMES,
    WRIST_IMAGE,
)
from welding_path_vla.dataset.real_capture import CAPTURE_CONTRACT
from welding_path_vla.dataset.resample_real import (
    resample_episode_arrays,
    resample_real_dataset,
    target_episode_length,
)
from welding_path_vla.dataset.task_parameters import TASK_DIRECTION, TASK_FEATURES


def make_synthetic_episode(
    length: int,
    fps: int,
    direction_code: int,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """构造匀速平移与匀速旋转的合成 30 Hz 回合，便于校验插值零误差。"""
    times = np.arange(length + 1, dtype=np.float64) / fps
    joints = np.stack([0.1 * col + 0.2 * times for col in range(6)], axis=1)
    positions = np.column_stack((0.4 + 0.03 * times, -0.1 + 0.02 * times, 0.5 + 0.01 * times))
    angles = 0.4 * times
    rotations = Rotation.from_euler("z", angles[:, None], degrees=False).as_matrix()
    quaternions = matrix_to_quaternion(rotations)

    states = np.hstack((joints[:length], positions[:length], quaternions[:length])).astype(
        np.float32
    )
    actions = np.stack(
        [pose_to_absolute_action(positions[i + 1], quaternions[i + 1]) for i in range(length)]
    ).astype(np.float32)

    # 用帧号编码在像素 R 通道，方便验证因果图像帧对齐下标。
    global_images = [
        np.full((24, 32, 3), [min(255, i * 4), 40, 20], dtype=np.uint8) for i in range(length)
    ]
    wrist_images = [
        np.full((24, 32, 3), [20, min(255, i * 4), 60 + direction_code * 40], dtype=np.uint8)
        for i in range(length)
    ]
    return states, actions, global_images, wrist_images


def test_resample_episode_arrays_exact_linear_and_slerp() -> None:
    """匀速平移与匀速旋转下，30 Hz -> 20 Hz 插值与解析真值精确一致。"""
    states, actions, _, _ = make_synthetic_episode(length=31, fps=30, direction_code=0)
    resampled = resample_episode_arrays(states, actions, source_fps=30, target_fps=20)

    expected_len = target_episode_length(31, 30, 20)
    assert expected_len == 20
    assert target_episode_length(32, 30, 20) == 21
    assert resampled.states.shape == (20, 13)
    assert resampled.actions.shape == (20, 9)
    # 偶数帧精确落在 0, 3, 6...，奇数帧取因果前帧 1, 4, 7...
    assert resampled.image_indices[:6].tolist() == [0, 1, 3, 4, 6, 7]

    # 校验 20 Hz 每步平移速度严格恒定（无 33ms / 67ms 交替抖动）。
    step_deltas = np.diff(resampled.states[:, 6:9], axis=0)
    expected_step = np.array([0.03, 0.02, 0.01]) / 20.0
    np.testing.assert_allclose(
        step_deltas, np.broadcast_to(expected_step, step_deltas.shape), atol=1e-6
    )

    # 校验每帧 action[m] 严格等于第 m+1 帧的实测 TCP 位姿。
    for idx in range(expected_len - 1):
        expected_action = pose_to_absolute_action(
            resampled.states[idx + 1, 6:9], resampled.states[idx + 1, 9:13]
        )
        np.testing.assert_allclose(resampled.actions[idx], expected_action, atol=1e-5)

    # 校验末帧 action 精确等于 t = 20 / 20 = 1.00 s 的旋转和位置（零外推）。
    expected_final_pos = np.array([0.4 + 0.03 * 1.0, -0.1 + 0.02 * 1.0, 0.5 + 0.01 * 1.0])
    np.testing.assert_allclose(resampled.actions[-1, :3], expected_final_pos, atol=1e-5)
    expected_final_quat = matrix_to_quaternion(Rotation.from_euler("z", 0.4 * 1.0).as_matrix())
    rot_diff = float(
        np.linalg.norm(rotation_error(expected_final_quat, resampled.states[-1, 9:13]))
    )
    assert rot_diff == pytest.approx(0.4 / 20.0, abs=1e-4)


def test_resample_real_dataset_end_to_end_without_prepare(tmp_path: Path) -> None:
    """端到端校验多回合 LeRobot 数据集重采样、契约生成、视频解码及不生成 manifest。"""
    source_root = tmp_path / "source_30hz"
    output_root = tmp_path / "target_20hz"
    repo_id = "test/elfin_resample"

    features = {
        "action": {
            "dtype": "float32",
            "shape": (9,),
            "names": list(ABSOLUTE_ACTION_NAMES),
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (13,),
            "names": list(OBSERVATION_STATE_NAMES),
        },
        GLOBAL_IMAGE: {
            "dtype": "video",
            "shape": (24, 32, 3),
            "names": ["height", "width", "channels"],
        },
        WRIST_IMAGE: {
            "dtype": "video",
            "shape": (24, 32, 3),
            "names": ["height", "width", "channels"],
        },
        TASK_DIRECTION: dict(TASK_FEATURES[TASK_DIRECTION]),
    }

    source_ds = LeRobotDataset.create(
        repo_id=repo_id,
        fps=30,
        root=source_root,
        robot_type="elfin_welding",
        features=features,
        use_videos=True,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="fast"),
        streaming_encoding=True,
    )
    try:
        for ep_len, direction in [(31, 0), (26, 1)]:
            states, actions, global_imgs, wrist_imgs = make_synthetic_episode(
                ep_len, fps=30, direction_code=direction
            )
            for idx in range(ep_len):
                source_ds.add_frame(
                    {
                        "observation.state": states[idx],
                        "action": actions[idx],
                        GLOBAL_IMAGE: global_imgs[idx],
                        WRIST_IMAGE: wrist_imgs[idx],
                        "task": "Weld along the pipe top seam.",
                        TASK_DIRECTION: np.asarray([direction], dtype=np.int64),
                    }
                )
            source_ds.save_episode(parallel_encoding=True)
    finally:
        source_ds.finalize()

    contract = {
        "format_version": 1,
        "fps": 30,
        "action_source": "next_measured_tcp",
        "state_names": list(OBSERVATION_STATE_NAMES),
        "action_names": list(ABSOLUTE_ACTION_NAMES),
    }
    (source_root / CAPTURE_CONTRACT).write_text(json.dumps(contract, indent=2), encoding="utf-8")

    report = resample_real_dataset(
        source_root=source_root,
        output_root=output_root,
        target_fps=20,
        repo_id=repo_id,
        encoder_threads=2,
        image_writer_threads=2,
    )

    assert report["source_fps"] == 30
    assert report["target_fps"] == 20
    assert report["episodes"] == 2
    assert report["source_frames"] == 57
    assert report["target_frames"] == target_episode_length(31, 30, 20) + target_episode_length(
        26, 30, 20
    )
    assert report["manifest_created"] is False
    assert not (output_root / MANIFEST_PATH).exists()
    assert report["quality"]["max_successor_pos_err_mm"] < 1e-3
    assert report["quality"]["max_successor_rot_err_deg"] < 1e-3
    assert report["quality"]["max_aligned_pos_err_mm"] < 1e-3
    assert report["quality"]["max_timestamp_err_s"] < 1e-6

    # 确认目标已存在时拒绝覆盖。
    with pytest.raises(FileExistsError):
        resample_real_dataset(source_root=source_root, output_root=output_root, target_fps=20)
