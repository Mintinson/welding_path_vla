"""FlexRLT 核心网络、SE(3) 跨步子采样 Buffer、奖励与运行时接口单元测试。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from weakref import ref

import numpy as np
import pytest
import torch
from lerobot.processor.converters import EnvTransition, TransitionKey, create_transition

from welding_path_vla.core.geometry import (
    absolute_ee_actions_from_relative,
    quaternion_to_matrix,
    relative_ee_actions_from_absolute,
    rotation_to_6d_rows,
)
from welding_path_vla.policies.action_processors import (
    AbsoluteEEActionsProcessorStep,
    RelativeEEActionsProcessorStep,
)
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.runtime import LeRobotRuntime, RLReferencePacket, direction_scalar
from welding_path_vla.policies.spec import VLA_ADAPTER
from welding_path_vla.rl import (
    ChunkReplayBuffer,
    EpisodeFrame,
    FlexRLTAgent,
    FlexRLTConfig,
    FlexRLTRewardConfig,
    StepRewardInput,
    WeldingRewardFunction,
    ingest_episode_transitions,
)


def make_dummy_observation(step: int, direction: str = "forward") -> Observation:
    """构造带平滑位姿变化的测试观测。"""
    state = np.zeros(13, dtype=np.float32)
    state[6:9] = np.array([0.4 + 0.005 * step, 0.1, 0.2], dtype=np.float32)
    state[9:13] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    return Observation(
        timestamp=step / 30.0,
        images={"global": image, "wrist": image},
        state=state,
        instruction="Weld along the circular seam around the top rim of the pipe.",
        direction=direction,
    )


class DummyProcessor:
    """用于验证编解码往返精度的最小预/后处理器替身。"""

    def __init__(self, steps: list[Any], mean: np.ndarray, std: np.ndarray) -> None:
        self.steps = steps
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.std = torch.as_tensor(std, dtype=torch.float32)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        # 模拟 postprocessor: 反归一化 -> AbsoluteEEActionsProcessorStep
        unnorm = tensor.to(torch.float32) * self.std + self.mean
        transition = create_transition(action=unnorm)
        for step in self.steps:
            transition = step(transition)
        return transition[TransitionKey.ACTION]


class DummyNormalizerStep:
    """模拟 LeRobot NormalizerProcessorStep（仅实现 MEAN_STD 动作归一化）。"""

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.std = torch.as_tensor(std, dtype=torch.float32)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        action = transition[TransitionKey.ACTION]
        out = transition.copy()
        out[TransitionKey.ACTION] = (action - self.mean) / self.std
        return out


@dataclass
class FakeRLRuntime:
    """模拟冻结 VLA 运行时，记录批量提取调用次数与重锚定行为。"""

    z_dim: int = 16
    proprio_dim: int = 14
    chunk_size: int = 10
    extract_calls: int = 0
    extracted_count: int = 0

    def extract_rl_inputs_batch(
        self,
        observations: list[Observation],
        batch_size: int = 32,
        feature_mode: str = "query_mean",
    ) -> list[RLReferencePacket]:
        del batch_size, feature_mode
        self.extract_calls += 1
        self.extracted_count += len(observations)
        packets: list[RLReferencePacket] = []
        for obs in observations:
            pos = obs.state[6:9].copy()
            quat = obs.state[9:13].copy()
            z_rl = np.full((self.z_dim,), float(obs.timestamp), dtype=np.float32)
            proprio = np.concatenate(
                (obs.state, np.array([direction_scalar(obs.direction)], dtype=np.float32))
            )
            ref_chunk = np.zeros((self.chunk_size, 9), dtype=np.float32)
            packets.append(RLReferencePacket(z_rl, proprio, ref_chunk, pos, quat))
        return packets

    def encode_absolute_chunk(
        self,
        absolute_chunk: np.ndarray,
        anchor_position: np.ndarray,
        anchor_quaternion_wxyz: np.ndarray,
    ) -> np.ndarray:
        abs_t = torch.as_tensor(absolute_chunk, dtype=torch.float32).unsqueeze(0)
        pos_t = torch.as_tensor(anchor_position, dtype=torch.float32).reshape(1, 3)
        quat_t = torch.as_tensor(anchor_quaternion_wxyz, dtype=torch.float32).reshape(1, 4)
        rel = relative_ee_actions_from_absolute(abs_t, pos_t, quat_t)[0]
        return rel.numpy().astype(np.float32)


def test_agent_mean_std_range_safety_clip_and_save_load(tmp_path: Path) -> None:
    """验证 MEAN_STD 超出 [-1, 1] 动作不被截断、偏差安全限幅有效且存取一致。"""
    config = FlexRLTConfig(
        device="cpu",
        chunk_len=4,
        hidden_dims=(32, 32),
        z_proj_dim=16,
        max_delta_std=0.4,
        explore_sigma=0.05,
        critic_actor_ratio=2,
    )
    agent = FlexRLTAgent(z_dim=16, proprio_dim=14, action_dim=9, config=config)

    # 故意把参考动作设到 2.5（超出 [-1, 1]），确认 MEAN_STD 空间不被错误截断。
    z_rl = np.ones(16, dtype=np.float32)
    proprio = np.zeros(14, dtype=np.float32)
    ref_chunk = np.full((4, 9), 2.5, dtype=np.float32)
    chosen = agent.select_action(z_rl, proprio, ref_chunk, explore=True)
    assert chosen.shape == (4, 9)
    assert np.all(np.abs(chosen - ref_chunk) <= config.max_delta_std + 1e-5)
    assert float(np.mean(chosen)) > 1.5

    # 执行两次更新，验证 Critic 延迟与 Actor 更新路径均无 NaN。
    buffer = ChunkReplayBuffer(capacity=64, z_dim=16, proprio_dim=14, flat_action_dim=36)
    for idx in range(12):
        buffer.add(
            z_rl=z_rl,
            proprio=proprio,
            ref_chunk=ref_chunk,
            action_chunk=chosen,
            reward=1.0,
            next_z_rl=z_rl,
            next_proprio=proprio,
            next_ref_chunk=ref_chunk,
            terminated=(idx == 11),
            effective_steps=4,
            is_intervention=(idx % 3 == 0),
        )
    rng = np.random.default_rng(0)
    stats1 = agent.update_step(buffer.sample(8, rng), update_actor=True)
    assert "critic_loss" in stats1 and "actor_loss" not in stats1
    stats2 = agent.update_step(buffer.sample(8, rng), update_actor=True)
    assert "actor_loss" in stats2 and np.isfinite(stats2["actor_loss"])

    ckpt = agent.save(tmp_path / "flexrlt.pt", extra_metadata={"episode": 3})
    loaded, meta = FlexRLTAgent.load(ckpt, device="cpu")
    assert meta["episode"] == 3
    det_orig = agent.select_action(z_rl, proprio, ref_chunk, explore=False)
    det_loaded = loaded.select_action(z_rl, proprio, ref_chunk, explore=False)
    np.testing.assert_allclose(det_orig, det_loaded, atol=1e-6)


def test_stride_subsampling_reanchoring_and_cache() -> None:
    """验证 stride=2 跨步子采样、缓存复用、SE(3) 重锚定与 critical_phase_only 过滤。"""
    runtime = FakeRLRuntime(z_dim=16, proprio_dim=14, chunk_size=4)
    buffer = ChunkReplayBuffer(capacity=64, z_dim=16, proprio_dim=14, flat_action_dim=36)

    frames: list[EpisodeFrame] = []
    for step in range(7):
        obs = make_dummy_observation(step)
        next_pos = obs.state[6:9] + np.array([0.005, 0.0, 0.0], dtype=np.float32)
        rot6d = rotation_to_6d_rows(quaternion_to_matrix(obs.state[9:13]))
        abs_action = np.concatenate((next_pos, rot6d)).astype(np.float64)
        frames.append(
            EpisodeFrame(
                observation=obs,
                executed_abs_action=abs_action,
                reward=1.0,
                terminated=(step == 6),
                truncated=False,
                in_rl_phase=(step >= 2),
            )
        )
    final_obs = make_dummy_observation(7)

    # 预先缓存第 0 和第 4 帧，验证入库不会重复前向提取。
    cached = {
        0: runtime.extract_rl_inputs_batch([frames[0].observation])[0],
        4: runtime.extract_rl_inputs_batch([frames[4].observation])[0],
    }
    runtime.extract_calls = 0
    runtime.extracted_count = 0

    added = ingest_episode_transitions(
        buffer,
        runtime,
        frames,
        final_obs,
        chunk_len=4,
        stride=2,
        gamma=0.9,
        critical_phase_only=True,
        cached_packets=cached,
    )
    # 合法起点：2, 4, 6（跳过 0），共 3 条；需要索引 {2, 4, 6, 7}，其中 4 已缓存，仅补提 3 帧。
    assert added == 3
    assert len(buffer) == 3
    assert runtime.extract_calls == 1
    assert runtime.extracted_count == 3

    # 检查第 0 条入库样本（起点 k=2，有效步数 4，每步步长 +0.005m）：
    # 重锚定到帧 2 后，chunk 内 dx 应为 [0.005, 0.010, 0.015, 0.020]。
    rel_chunk_k2 = buffer.action_chunk[0].reshape(4, 9)
    np.testing.assert_allclose(rel_chunk_k2[:, 0], [0.005, 0.010, 0.015, 0.020], atol=1e-5)
    # 检查折扣累计奖励：1 + 0.9 + 0.81 + 0.729 = 3.439
    assert np.isclose(buffer.reward[0], 1.0 + 0.9 + 0.81 + 0.729, atol=1e-5)
    assert buffer.effective_steps[0] == 4.0
    assert not buffer.terminated[0]

    # 检查末尾样本（起点 k=6，仅 1 有效步且 terminated=True）。
    assert buffer.effective_steps[2] == 1.0
    assert buffer.terminated[2]


def test_reward_function_terms() -> None:
    """验证几何稠密奖励在跟踪带内外的分项行为与终态奖惩。"""
    reward_fn = WeldingRewardFunction(FlexRLTRewardConfig())
    identity_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    good_reward, good_parts = reward_fn.compute(
        StepRewardInput(
            previous_progress=0.10,
            current_progress=0.12,
            seam_distance_m=0.001,
            in_tracking_band=True,
            tcp_quaternion_wxyz=identity_q,
            target_quaternion_wxyz=identity_q,
            actual_speed_mps=0.015,
            desired_speed_mps=0.015,
            acceleration_norm_m=0.0,
            action_clipped=False,
            completed=True,
            failed=False,
        )
    )
    assert good_parts["progress"] > 0.0
    assert good_parts["terminal"] == 10.0
    assert good_reward > 10.0

    bad_reward, bad_parts = reward_fn.compute(
        StepRewardInput(
            previous_progress=0.10,
            current_progress=0.10,
            seam_distance_m=0.03,
            in_tracking_band=False,
            tcp_quaternion_wxyz=identity_q,
            target_quaternion_wxyz=identity_q,
            actual_speed_mps=0.05,
            desired_speed_mps=0.015,
            acceleration_norm_m=0.01,
            action_clipped=True,
            completed=False,
            failed=True,
        )
    )
    assert bad_parts["orientation"] == 0.0
    assert bad_parts["speed"] == 0.0
    assert bad_parts["clip"] < 0.0
    assert bad_parts["terminal"] == -10.0
    assert bad_reward < -10.0


@pytest.mark.parametrize("batch_size", [4, 1])
def test_runtime_extract_rl_inputs_batch_oom(batch_size, monkeypatch, caplog) -> None:
    """模拟 CUDA 显存不足，验证从失败帧减半重试以及单帧失败时抛错。"""
    observations = [make_dummy_observation(step) for step in range(9)]
    for step, observation in enumerate(observations):
        observation.state[0] = step
    attempts = []
    failed_batches = []
    cache_clears = []

    def predict(batch, *, feature_mode):
        assert feature_mode == "query_mean"
        states = batch["observation.state"]
        steps = states[:, 0].tolist()
        attempts.append(steps)
        if steps == [4, 5, 6, 7] or batch_size == 1:
            failed_batches.append(ref(states))
            raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM")
        return torch.zeros(len(steps), 2, 9), states[:, :1]

    def empty_cache():
        # 清理缓存前，失败前向的异常栈已释放输入张量。
        assert failed_batches[-1]() is None
        cache_clears.append(len(attempts))

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    runtime = LeRobotRuntime(
        policy=SimpleNamespace(predict_action_chunk_with_features=predict),
        preprocessor=lambda sample: {"observation.state": sample["observation.state"]},
        postprocessor=None,
        device="cpu",
        spec=VLA_ADAPTER,
    )

    if batch_size == 1:
        with pytest.raises(torch.cuda.OutOfMemoryError, match="Simulated CUDA OOM"):
            runtime.extract_rl_inputs_batch(observations, batch_size=batch_size)
        assert attempts == [[0]] and not cache_clears
    else:
        packets = runtime.extract_rl_inputs_batch(observations, batch_size=batch_size)
        assert attempts == [[0, 1, 2, 3], [4, 5, 6, 7], [4, 5], [6, 7], [8]]
        assert cache_clears == [2]
        assert [packet.z_rl.item() for packet in packets] == list(range(9))
        assert "CUDA out of memory" in caplog.text and "batch size 2" in caplog.text


def test_runtime_encode_decode_roundtrip() -> None:
    """验证 LeRobotRuntime 归一化相对动作编解码往返误差小于 1e-5。"""
    mean = np.array([0.01, -0.02, 0.005, 0.9, 0.0, 0.0, 0.0, 0.9, 0.0], dtype=np.float32)
    std = np.array([0.05, 0.05, 0.05, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)
    rel_step = RelativeEEActionsProcessorStep()
    abs_step = AbsoluteEEActionsProcessorStep(relative_step=rel_step)
    norm_step = DummyNormalizerStep(mean, std)

    class PreStub:
        def __init__(self, steps: list[Any]) -> None:
            self.steps = steps

    post_stub = DummyProcessor([abs_step], mean, std)
    runtime = LeRobotRuntime(
        policy=object(),
        preprocessor=PreStub([rel_step, norm_step]),
        postprocessor=post_stub,
        device="cpu",
        spec=VLA_ADAPTER,
    )
    # 覆盖 relative_action_steps 使用的 normalizer 查找逻辑仅需测试显式 encode/decode。
    anchor_pos = np.array([0.45, -0.12, 0.28], dtype=np.float32)
    anchor_quat = np.array([0.9238795, 0.0, 0.3826834, 0.0], dtype=np.float32)
    # 构造一组合法的相对动作，先变换为世界系绝对动作，再经 runtime 解码校验往返一致。
    raw_rel = torch.zeros((1, 5, 9), dtype=torch.float32)
    raw_rel[0, :, 0] = torch.linspace(0.005, 0.025, 5)
    raw_rel[0, :, 3] = 1.0
    raw_rel[0, :, 7] = 1.0
    abs_actions = absolute_ee_actions_from_relative(
        raw_rel,
        torch.as_tensor(anchor_pos).reshape(1, 3),
        torch.as_tensor(anchor_quat).reshape(1, 4),
    )[0].numpy()

    norm_rel = (raw_rel[0].numpy() - mean) / std
    decoded = runtime.decode_normalized_chunk(norm_rel, anchor_pos, anchor_quat)
    np.testing.assert_allclose(decoded, abs_actions, atol=1e-5)
