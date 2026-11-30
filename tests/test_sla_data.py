"""验证 SLA 的真实维度、训练划分与共享锚点部署契约。"""

from types import SimpleNamespace

import numpy as np
import pytest

from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.sla import data
from welding_path_vla.policies.sla.runtime import SLARuntime


def quantiles(width):
    """提供可直接检查往返变换的非退化训练统计。"""
    return {"q01": [-1.0] * width, "q99": [1.0] * width}


def test_episode_split_and_training_only_statistics(monkeypatch):
    """每个任务尾部留出，验证集不参与统计估计。"""
    monkeypatch.setattr(data, "validate_dataset", lambda *args: None)
    monkeypatch.setattr(data, "filtered_episode_indices", lambda training: [2, 3, 4, 5])
    monkeypatch.setattr(
        data,
        "dataset_task_summaries",
        lambda training: [
            SimpleNamespace(episode_indices=(0, 1, 2, 3)),
            SimpleNamespace(episode_indices=(4, 5)),
        ],
    )
    monkeypatch.setattr(data, "make_dataset", lambda policy, training, episodes: episodes)
    seen = []

    def stats(dataset, policy):
        seen.append(dataset)
        return {"observation.state": quantiles(13), "action": quantiles(9)}

    monkeypatch.setattr(data, "filtered_training_stats", stats)
    train, evaluation, stats, split = data.make_datasets(None, SimpleNamespace(eval_split=0.1))
    assert train == [2, 4] and evaluation == [3, 5]
    assert seen == [train] and split == {"train": train, "eval": evaluation}
    assert isinstance(stats["action"]["q01"], list)


def test_prepare_batch_real_dimensions_and_padding():
    """只有真实状态进入离散 token，动作 padding 不参与损失。"""
    pytest.importorskip("jax")
    pytest.importorskip("augmax")
    pytest.importorskip("flax")

    class Tokenizer:
        def tokenize(self, task, state, *, use_discrete_state_format):
            assert task == "weld" and use_discrete_state_format
            assert state is None or state.shape == (13,)
            return np.arange(8), np.arange(8) < (4 if state is None else 8)

    state = np.zeros((2, 13), np.float32)
    state[:, 9] = 1
    actions = np.zeros((2, 3, 9), np.float32)
    actions[..., 3] = actions[..., 7] = 1
    batch = {
        "observation.state": state,
        "action": actions,
        "action_is_pad": np.array([[0, 0, 1], [0, 1, 1]], bool),
        "task": ["weld", "weld"],
        "observation.images.global": np.zeros((2, 3, 100, 200), np.uint8),
        "observation.images.wrist": np.zeros((2, 3, 100, 200), np.uint8),
    }
    stats = {"observation.state": quantiles(13), "action": quantiles(9)}
    obs, result, mask = data.prepare_batch(batch, stats, (), Tokenizer())
    assert obs.state.shape == (2, 32) and result.shape == (2, 3, 32)
    assert mask.sum() == 27 and not mask[..., 9:].any()
    assert not obs.image_masks["right_wrist_0_rgb"].any()
    assert obs.images["base_0_rgb"].shape == (2, 224, 224, 3)
    assert np.all(obs.images["base_0_rgb"] == -1)
    np.testing.assert_allclose(
        data.unnormalize(result[..., :9], stats["action"]), actions, atol=1e-6
    )
    dropped, dropped_actions, dropped_mask = data.prepare_batch(
        batch, stats, (), Tokenizer(), drop_state=np.array([True, False])
    )
    assert dropped.tokenized_prompt_mask.sum(axis=-1).tolist() == [4, 8]
    np.testing.assert_array_equal(dropped.state, obs.state)
    for name in obs.images:
        np.testing.assert_array_equal(dropped.images[name], obs.images[name])
    np.testing.assert_array_equal(dropped_actions, result)
    np.testing.assert_array_equal(dropped_mask, mask)
    batch.pop("action")
    inference, actions, mask = data.prepare_batch(batch, stats, (), Tokenizer())
    assert actions is None and mask is None
    np.testing.assert_array_equal(inference.tokenized_prompt_mask, obs.tokenized_prompt_mask)


def test_prepare_batch_does_not_roundtrip_images_through_jax(monkeypatch):
    """CPU 数据预处理不能先送 GPU 缩放，再拷回 CPU 交给训练器。"""
    pytest.importorskip("jax")
    from welding_path_vla.policies.sla.core.shared import image_tools

    def forbidden(*args):
        raise AssertionError("unexpected JAX resize in CPU preprocessing")

    monkeypatch.setattr(image_tools, "resize_with_pad", forbidden)
    tokenizer = SimpleNamespace(
        tokenize=lambda *args, **kwargs: (np.zeros(8, np.int32), np.ones(8, bool))
    )
    state = np.zeros((1, 13), np.float32)
    state[:, 9] = 1
    batch = {"observation.state": state, "task": ["weld"]}
    for key in data.CAMERA_KEYS:
        batch[key] = np.zeros((1, 3, 480, 640), np.uint8)
    observation, _, _ = data.prepare_batch(
        batch, {"observation.state": quantiles(13)}, (), tokenizer
    )
    assert observation.images["base_0_rgb"].shape == (1, 224, 224, 3)


def test_cpu_resize_matches_upstream_antialiased_resize():
    """保持上游线性抗锯齿、像素中心和居中黑边，不换成另一种图像采样算法。"""
    jax = pytest.importorskip("jax")
    from welding_path_vla.policies.sla.core.shared.image_tools import resize_with_pad

    image = np.random.default_rng(7).integers(0, 256, (2, 480, 640, 3), dtype=np.uint8)
    with jax.default_device(jax.devices("cpu")[0]):
        reference = np.asarray(resize_with_pad(image.astype(np.float32) / 127.5 - 1, 224, 224))
    actual = data.resize_images_cpu(image).numpy().transpose(0, 2, 3, 1) * 2 - 1
    np.testing.assert_allclose(actual, reference, atol=2e-5, rtol=0)


def test_runtime_decodes_once_and_reuses_shared_anchor():
    """同块第二步不随新观测 TCP 漂移，清空后才重新预测。"""
    stats = quantiles(9)
    actions = np.zeros((3, 9), np.float32)
    actions[:, 3] = actions[:, 7] = 1
    actions[:, 0] = [0.1, 0.2, 0.3]
    runtime = SLARuntime(None, {"stats": {"action": stats}}, None, None, 2, 10, None)
    calls = []

    def predict(batch):
        calls.append(batch)
        return data.normalize(actions, stats)[None]

    runtime.predict_normalized = predict
    state = np.zeros(13)
    state[6:9], state[9] = [1, 2, 3], 1
    obs = Observation(0, {}, state, "weld")
    np.testing.assert_allclose(runtime.select_action(obs)[:3], [1.1, 2, 3])
    changed = state.copy()
    changed[6:9] = [8, 9, 10]
    obs2 = Observation(1, {}, changed, "weld")
    np.testing.assert_allclose(runtime.select_action(obs2)[:3], [1.2, 2, 3])
    assert len(calls) == 1
    np.testing.assert_allclose(runtime.select_action(obs2)[:3], [8.1, 9, 10])
    runtime.discard_pending_actions()
    assert not runtime.action_queue
    runtime.select_action(obs2)
    runtime.reset()
    assert not runtime.action_queue


def test_runtime_inference_overrides(monkeypatch):
    """部署覆盖保留训练 horizon，并拒绝越界的执行步数。"""
    pytest.importorskip("jax")
    from welding_path_vla.policies.sla import checkpoint
    from welding_path_vla.policies.sla import runtime as runtime_module

    assets = {
        "policy": {
            "action_horizon": 30,
            "action_steps": 8,
            "parameters": {"num_inference_steps": 10},
        },
        "tokenizer_path": "unused.model",
    }
    model = SimpleNamespace(eval=lambda: None)
    monkeypatch.setattr(checkpoint, "load_model", lambda path: (model, assets))
    monkeypatch.setattr(runtime_module, "make_tokenizer", lambda path: None)
    runtime = SLARuntime.from_pretrained("unused", "cpu", action_steps=4, inference_steps=3)
    assert runtime.action_steps == 4 and runtime.inference_steps == 3
    assert assets["policy"]["action_horizon"] == 30
    for steps, inference in ((0, None), (31, None), (None, 0)):
        with pytest.raises(ValueError, match="Invalid"):
            SLARuntime.from_pretrained("unused", "cpu", steps, inference)
