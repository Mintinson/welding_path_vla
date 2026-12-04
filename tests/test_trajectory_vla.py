import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.factory import get_policy_pipeline
from welding_path_vla.policies.rtc import make_trained_rtc_prefix
from welding_path_vla.policies.runtime import LeRobotRuntime
from welding_path_vla.policies.simulation_rollout import deployment_output_dir
from welding_path_vla.policies.spec import TRAJECTORY_VLA
from welding_path_vla.policies.training import TrainingRequest
from welding_path_vla.policies.traj_vla_qwen.modeling_traj_vla_qwen import TrajVLAQwenPolicy
from welding_path_vla.policies.trajectory_vla.configuration_trajectory_vla import (
    TrajectoryVLAConfig,
)
from welding_path_vla.policies.trajectory_vla.flow_matching import (
    TokenSequence,
    TrajectoryFlowModel,
    VelocityPrediction,
    make_attention_masks,
    pad_sequence,
    pad_vector,
    resize_with_pad,
    sinusoidal_time_embedding,
)
from welding_path_vla.policies.trajectory_vla.modeling_trajectory_vla import TrajectoryVLAPolicy


@pytest.mark.parametrize(
    ("path", "seam"),
    [
        ("configs/deploy/trajectory_vla_l_joint.yaml", "straight_fillet"),
        ("configs/deploy/trajectory_vla_pipe_bottom.yaml", "pipe_bottom"),
        ("configs/deploy/trajectory_vla_pipe_top.yaml", "pipe_top"),
        ("configs/deploy/trajectory_vla_curve_plate.yaml", "curve_seam"),
    ],
)
def test_trajectory_vla_configs_switch_complete_tasks(path: str, seam: str) -> None:
    """部署配置应同时切换工件、焊缝并自动生成输出目录。"""
    config = AppConfig.load(path)
    assert config.policy.family == "trajectory_vla"
    assert config.task.seam_id == seam
    assert config.policy.checkpoint is not None
    output = deployment_output_dir(config)
    assert output.parent == Path("outputs/deploy") / "trajectory_vla_weldpath_relative_v1"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}-\d{2}-\d{2}", output.name)


def test_trajectory_vla_uses_local_registered_policy() -> None:
    """训练命令和注册表必须指向本地 policy 类型。"""
    config = AppConfig.load("configs/trajectory_vla.yaml")
    command = TrainingRequest(config.policy, config.training).command()
    assert "--policy.type=trajectory_vla" in command
    assert "--policy.pretrained_path=lerobot/smolvla_base" in command
    assert get_policy_pipeline("trajectory_vla").spec is TRAJECTORY_VLA


def test_attention_mask_preserves_prefix_and_causal_blocks() -> None:
    """上下文不能读取动作，而动作可以读取上下文和过去动作。"""
    padding = torch.tensor([[True, True, True, True]])
    blocks = torch.tensor([[False, False, True, True]])
    mask = make_attention_masks(padding, blocks)
    expected = torch.tensor(
        [
            [
                [True, True, False, False],
                [True, True, False, False],
                [True, True, True, False],
                [True, True, True, True],
            ]
        ]
    )
    assert torch.equal(mask, expected)


def test_public_tensor_helpers_keep_shapes_and_values() -> None:
    """公开的图像、向量和序列 helper 应保持数据含义。"""
    image = torch.ones(1, 3, 4, 8)
    resized = resize_with_pad(image, 8, 8)
    assert resized.shape == (1, 3, 8, 8)
    assert torch.all(resized[:, :, 4:] == 1)
    assert torch.equal(pad_vector(torch.ones(2, 3), 5)[:, :3], torch.ones(2, 3))
    assert pad_sequence(torch.ones(2, 3, 4), 5).shape == (2, 5, 4)
    embedding = sinusoidal_time_embedding(torch.tensor([0.5]), 8, 0.004, 4.0)
    assert embedding.shape == (1, 8)
    assert torch.isfinite(embedding).all()


class CaptureProcessor:
    """记录 runtime 送入 processor 的原始观测。"""

    def __init__(self) -> None:
        self.sample: dict[str, object] = {}

    def __call__(self, sample: dict[str, object]) -> dict[str, object]:
        self.sample = sample
        return sample


class StaticTrajectoryPolicy:
    """返回固定动作的最小本地 policy 替身。"""

    config = type("PolicyConfig", (), {"n_action_steps": 1})()

    def reset(self) -> None:
        pass

    def predict_action_chunk(self, batch: dict[str, Any]) -> torch.Tensor:
        return torch.zeros((1, 1, 9), dtype=torch.float32)


def test_runtime_keeps_language_state_and_dual_cameras() -> None:
    """在线运行时必须保留语言、13D 状态和双相机观测。"""
    processor = CaptureProcessor()
    runtime = LeRobotRuntime(
        cast(Any, StaticTrajectoryPolicy()),
        processor,
        lambda action: action,
        "cpu",
        TRAJECTORY_VLA,
    )
    observation = Observation(
        0.0,
        {
            "global": np.zeros((8, 8, 3), dtype=np.uint8),
            "wrist": np.zeros((8, 8, 3), dtype=np.uint8),
        },
        np.zeros(13, dtype=np.float32),
        "Weld around the top rim of the pipe.",
    )
    action = runtime.select_action(observation)
    assert action.shape == (9,)
    assert processor.sample["task"] == [observation.instruction]
    assert processor.sample["observation.state"].shape == (1, 13)
    assert processor.sample["observation.images.global"].shape == (1, 3, 8, 8)


def test_config_exposes_flow_and_backbone_parameters() -> None:
    """主要研究开关应为公开配置，而不是隐藏常量。"""
    config = TrajectoryVLAConfig(chunk_size=30, n_action_steps=8)
    assert config.num_steps == 10
    assert config.flow_beta_alpha == 1.5
    assert config.attention_mode == "cross_attn"
    assert config.expert_width_multiplier == 0.75
    with pytest.raises(ValueError):
        replace(config, n_action_steps=31)


@pytest.mark.parametrize("policy_class", [TrajectoryVLAPolicy, TrajVLAQwenPolicy])
def test_trained_rtc_preserves_prefix_and_masks_policy_loss(policy_class, monkeypatch, tmp_path):
    """使用小张量验证两个策略均接通逐步时间、损失掩码和硬前缀采样。"""

    class TinyTrajectory(TrajectoryFlowModel):
        def __init__(self, config):
            torch.nn.Module.__init__(self)
            self.config = config
            self.vlm_with_expert = SimpleNamespace(expert_hidden_size=4)
            self.action_in_proj = torch.nn.Linear(4, 4)
            self.action_time_mlp_in = torch.nn.Linear(8, 4)
            self.action_time_mlp_out = torch.nn.Linear(4, 4)

        def encode_context(self, *args):
            return TokenSequence(torch.zeros(1, 1, 4), torch.ones(1, 1), torch.zeros(1, 1))

        def cache_context(self, context):
            return None

        def predict_velocity_output(self, context, action_tokens):
            speed = torch.tensor([10.0, 2.0, 20.0]).reshape(1, 3, 1)
            return VelocityPrediction(speed.expand(1, 3, 4))

    config = policy_class.config_class(
        device="cpu",
        chunk_size=3,
        n_action_steps=2,
        max_action_dim=4,
        num_steps=2,
        rtc_training_max_delay=2,
        input_features={"observation.images.global": PolicyFeature(FeatureType.VISUAL, (3, 4, 4))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
    )
    config.save_pretrained(tmp_path)
    assert PreTrainedConfig.from_pretrained(tmp_path).rtc_training_max_delay == 2
    monkeypatch.setattr(policy_class, "flow_model_class", TinyTrajectory)
    monkeypatch.setattr(
        policy_class, "model_inputs", lambda self, batch: ([], [], None, None, torch.zeros(1, 4))
    )
    monkeypatch.setattr(torch, "randint", lambda high, size, **kwargs: torch.full(size, 2))
    policy = policy_class(config)
    batch = {"action": torch.zeros(1, 3, 2), "action_is_pad": torch.tensor([[False, False, True]])}
    noise = torch.zeros(1, 3, 4)
    loss, _ = policy(batch, noise=noise, time=torch.tensor([0.5]))
    assert loss == 4.0

    prefix = make_trained_rtc_prefix(torch.ones(1, 2), 1, 2, 3)
    steps = []
    actions = policy.predict_action_chunk(
        batch, noise=noise, rtc_prefix=prefix, on_step=steps.append
    )
    assert torch.equal(actions, torch.tensor([[[1.0, 1.0], [-2.0, -2.0], [-20.0, -20.0]]]))
    for step in steps:
        assert step.time[0, 0] == 0
        assert torch.equal(step.actions[0, 0], torch.tensor([1.0, 1.0, 0.0, 0.0]))


@pytest.mark.parametrize("policy_class", [TrajectoryVLAPolicy, TrajVLAQwenPolicy])
def test_guided_it_rtc_pulls_prefix_for_trajectory_and_qwen(policy_class, monkeypatch):
    """Trajectory-VLA 与 TrajVLA-Qwen 均应复用公共 IT-RTC 引导并拉近前缀。"""
    from lerobot.configs import RTCAttentionSchedule
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    class DifferentiableTinyTrajectory(TrajectoryFlowModel):
        def __init__(self, config):
            torch.nn.Module.__init__(self)
            self.config = config
            self.vlm_with_expert = SimpleNamespace(expert_hidden_size=4)
            self.action_in_proj = torch.nn.Linear(4, 4)
            self.action_out_proj = torch.nn.Linear(4, 4)
            self.action_time_mlp_in = torch.nn.Linear(8, 4)
            self.action_time_mlp_out = torch.nn.Linear(4, 4)

        def encode_context(self, *args):
            return TokenSequence(torch.zeros(1, 1, 4), torch.ones(1, 1), torch.zeros(1, 1))

        def cache_context(self, context):
            return None

        def predict_velocity_output(self, context, action_tokens):
            return VelocityPrediction(self.action_out_proj(action_tokens.embeddings))

    config = policy_class.config_class(
        device="cpu",
        chunk_size=4,
        n_action_steps=2,
        max_action_dim=4,
        num_steps=4,
        input_features={"observation.images.global": PolicyFeature(FeatureType.VISUAL, (3, 4, 4))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
    )
    monkeypatch.setattr(policy_class, "flow_model_class", DifferentiableTinyTrajectory)
    monkeypatch.setattr(
        policy_class, "model_inputs", lambda self, batch: ([], [], None, None, torch.zeros(1, 4))
    )
    policy = policy_class(config).eval()
    noise = torch.zeros(1, 4, 4)
    target_prefix = torch.full((3, 2), 2.5)

    plain = policy.predict_action_chunk({}, noise=noise)
    policy.config.rtc_config = RTCConfig(
        enabled=True,
        execution_horizon=3,
        max_guidance_weight=5.0,
        prefix_attention_schedule=RTCAttentionSchedule.EXP,
    )
    policy.init_rtc_processor()
    assert policy.rtc_processor is not None
    guided = policy.predict_action_chunk(
        {}, noise=noise, inference_delay=2, prev_chunk_left_over=target_prefix
    )
    assert guided.shape == plain.shape == (1, 4, 2)
    assert torch.isfinite(guided).all()
    assert (guided[0, :2] - target_prefix[:2]).abs().mean() < (
        plain[0, :2] - target_prefix[:2]
    ).abs().mean()
