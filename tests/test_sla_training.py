# ruff: noqa: E402
"""使用微型 NNX 网络验证真实训练入口与 Orbax 恢复契约。"""

import json
import os
from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
nnx = pytest.importorskip("flax.nnx")
ocp = pytest.importorskip("orbax.checkpoint")

from welding_path_vla.core.config import AppConfig, PolicyConfig, TrainingConfig
from welding_path_vla.policies.sla import checkpoint, data, training


class TinyModel(nnx.Module):
    """仅两个参数，分别代表冻结视觉主干与可训练动作专家。"""

    def __init__(self):
        self.vision = nnx.Param(jnp.asarray(2.0))
        self.action = nnx.Param(jnp.asarray(0.5))
        self.deterministic = True

    def compute_loss(self, rng, obs, actions, *, train=False, action_mask=None):
        """通过真实 NNX 梯度路径计算微型带掩码回归损失。"""
        error = jnp.square(self.vision.value * obs + self.action.value - actions)
        return jnp.sum(jnp.where(action_mask, error, 0)) / action_mask.sum()


class TinyConfig:
    """模拟模型配置，仅替换大模型构建，保留 NNX 状态恢复。"""

    def __init__(self, mode):
        self.mode = mode

    def get_freeze_filter(self):
        """默认冻结模拟视觉参数，全量模式更新两个参数。"""
        return lambda path, value: self.mode == "lora" and path[0] == "vision"

    def load(self, params):
        """按生产路径将 Orbax 纯字典替换回 NNX 状态。"""
        from welding_path_vla.policies.sla.core.models.model import BaseModelConfig

        return BaseModelConfig.load(self, params)

    def create(self, rng):
        """供真实 BaseModelConfig.load 进行 shape-only 建模。"""
        return TinyModel()


@pytest.mark.parametrize("mode", ["lora", "full"])
def test_training_checkpoint_resume_matches_continuous(mode, tmp_path, monkeypatch):
    """间隔和末步 checkpoint 都可加载，恢复后与连续训练一致。"""
    if mode == "full":
        monkeypatch.setattr(checkpoint, "TRAIN_STATE_STREAM_BYTES", 12)
    monkeypatch.setattr(
        checkpoint, "model_config", lambda policy: TinyConfig(policy["parameters"]["finetune_mode"])
    )
    monkeypatch.setattr(checkpoint, "initialize_model", lambda policy, seed: (TinyModel(), {}))
    monkeypatch.setattr(data, "make_datasets", lambda *args: (range(8), None, {}, {"train": [0]}))
    monkeypatch.setattr(data, "make_tokenizer", lambda path: None)
    dropout_masks = []

    def prepare_batch(batch, *args, drop_state=None):
        """记录生产训练器实际传入的状态掩码。"""
        dropout_masks.extend(drop_state.tolist())
        return batch

    monkeypatch.setattr(data, "prepare_batch", prepare_batch)
    starts = []

    def synthetic_batches(dataset, size, workers, seed, start=0):
        """记录实际恢复位置，每个微批提供不同观测以检测游标错误。"""
        starts.append(start)
        index = start
        while True:
            yield (
                jnp.asarray([index + 1.0, index + 2.0]),
                jnp.zeros(2),
                jnp.asarray([True, bool(index % 2)]),
            )
            index += 1

    monkeypatch.setattr(training, "batches", synthetic_batches)
    vocab = tmp_path / "tokenizer.model"
    vocab.write_bytes(b"local tokenizer fixture")
    policy = PolicyConfig(
        parameters={
            "finetune_mode": mode,
            "tokenizer_path": str(vocab),
            "gradient_accumulation_steps": 2,
            "fsdp_devices": 1,
            "warmup_steps": 3,
            "state_dropout_prob": 0.25,
        }
    )
    settings = TrainingConfig(
        output_dir=str(tmp_path / "resumed"),
        steps=3,
        batch_size=1,
        num_workers=0,
        save_freq=2,
        log_freq=1,
        eval_steps=0,
    )
    original_save = checkpoint.save_checkpoint

    def interrupt_after_save(*args, **kwargs):
        """第一次按间隔保存后模拟中断，保持计划训练步数不变。"""
        original_save(*args, **kwargs)
        raise InterruptedError("模拟 checkpoint 后中断")

    monkeypatch.setattr(checkpoint, "save_checkpoint", interrupt_after_save)
    with pytest.raises(InterruptedError):
        training.train(policy, settings)
    monkeypatch.setattr(checkpoint, "save_checkpoint", original_save)
    first = checkpoint.resolve_checkpoint(tmp_path / "resumed")
    assert first.name == "2"
    if mode == "full":
        state_dir = first / "train_state"
        assert len(list(state_dir.glob("*.npy"))) == json.loads(
            (state_dir / "leaves.json").read_text()
        )
    else:
        state = ocp.PyTreeCheckpointer().restore(first / "train_state")
        assert int(state["micro_batch"]) == 4
    resumed = training.train(policy, replace(settings, resume=True))
    assert starts == [0, 4]
    resumed_masks = dropout_masks.copy()
    dropout_masks.clear()
    continuous = training.train(policy, replace(settings, output_dir=str(tmp_path / "continuous")))
    assert dropout_masks == resumed_masks and 0 < sum(dropout_masks) < len(dropout_masks)
    assert {path.name for path in resumed.parent.iterdir() if path.is_dir()} == {"2", "3"}
    earlier_model, earlier_assets = checkpoint.load_model(first)
    assert earlier_assets["step"] == 2
    restored_model, assets = checkpoint.load_model(resumed)
    continuous_model, _ = checkpoint.load_model(continuous)
    np.testing.assert_array_equal(restored_model.action.value, continuous_model.action.value)
    np.testing.assert_array_equal(restored_model.vision.value, continuous_model.vision.value)
    assert bool(restored_model.vision.value == 2.0) == (mode == "lora")
    assert float(restored_model.action.value) != 0.5
    assert float(earlier_model.action.value) != float(restored_model.action.value)
    assert assets["step"] == 3
    assert assets["policy"]["parameters"]["finetune_mode"] == mode
    assert checkpoint.resolve_checkpoint(tmp_path / "resumed") == resumed
    assert (resumed / assets["tokenizer_path"]).read_bytes() == vocab.read_bytes()
    log = (tmp_path / "resumed/train.log").read_text()
    assert "global_micro_batch:1 accumulation:2 effective_batch:2" in log
    assert "step:3 smpl:" in log and "ETA:0:00:00" in log
    assert "Restoring optimizer" in log and "First backward pass" in log
    first_record = json.loads((tmp_path / "continuous/metrics.jsonl").read_text().splitlines()[0])
    if mode == "lora":
        assert first_record["grad_norm"] == pytest.approx(9.0)


def test_full_preset_sets_training_allocator(monkeypatch):
    """全量预设在 JAX 初始化前覆盖启动脚本的按需分配默认值。"""
    monkeypatch.setenv("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")
    monkeypatch.delenv("XLA_CLIENT_MEM_FRACTION", raising=False)
    config = AppConfig.load("configs/sla_a100_full.yaml")
    parameters = config.policy.parameters
    assert parameters["finetune_mode"] == "full"
    assert parameters["fsdp_devices"] == 2
    assert config.training.batch_size * parameters["gradient_accumulation_steps"] == 32

    training.configure_jax(parameters["xla_preallocate_fraction"])
    assert os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] == "true"
    assert os.environ["XLA_CLIENT_MEM_FRACTION"] == "0.95"
    assert "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ


@pytest.mark.parametrize("workers", [0, 1])
def test_batches_resume_across_epoch(workers):
    """真实 DataLoader 的恢复位置跨 epoch 时仍与连续迭代完全相同。"""
    from itertools import islice

    dataset = [{"index": np.asarray(index)} for index in range(10)]
    continuous = list(islice(training.batches(dataset, 2, workers, seed=7), 10))
    resumed = list(islice(training.batches(dataset, 2, workers, seed=7, start=7), 3))
    for expected, actual in zip(continuous[7:], resumed, strict=True):
        np.testing.assert_array_equal(expected["index"], actual["index"])
