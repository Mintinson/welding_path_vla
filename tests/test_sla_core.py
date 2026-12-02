# ruff: noqa: E402
"""SLA JAX 核心的数值契约测试，不创建完整视觉语言模型。"""

from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("flax")
spm = pytest.importorskip("sentencepiece")

from welding_path_vla.policies.sla.core.models import lora, model, pi0, pi0_config, tokenizer


def test_masked_loss_ignores_padding(monkeypatch):
    """实际损失函数仅使用有效动作，补齐维和尾帧不能改变归约值。"""
    monkeypatch.setattr(model, "preprocess_observation", lambda rng, obs, **kwargs: obs)
    tokens = jnp.zeros((2, 3, 32))
    mask = jnp.ones((2, 3), dtype=bool)
    autoregressive = jnp.zeros((3,), dtype=bool)
    stub = SimpleNamespace(
        action_horizon=3,
        embed_prefix=lambda obs: (tokens, mask, autoregressive),
        embed_suffix=lambda obs, actions, time: (tokens, mask, autoregressive, None),
        PaliGemma=SimpleNamespace(llm=lambda inputs, **kwargs: (inputs, None)),
        action_out_proj=lambda hidden: jnp.zeros_like(hidden),
    )
    actions = jnp.ones((2, 3, 32))
    valid = jnp.zeros_like(actions, dtype=bool).at[:, :2, :13].set(True)
    rng = jax.random.key(0)
    loss = pi0.Pi0.compute_loss(stub, rng, None, actions, action_mask=valid)
    modified = jnp.where(valid, actions, 1e6)
    changed_loss = pi0.Pi0.compute_loss(stub, rng, None, modified, action_mask=valid)
    unmasked = pi0.Pi0.compute_loss(stub, rng, None, actions)
    noise_rng = jax.random.split(rng, 3)[1]
    expected = np.square(np.asarray(jax.random.normal(noise_rng, actions.shape)) - 1)[
        np.asarray(valid)
    ].mean()
    assert loss.shape == ()
    assert unmasked.shape == (2, 3)
    np.testing.assert_allclose(loss, expected, rtol=1e-6)
    np.testing.assert_array_equal(loss, changed_loss)
    assert pi0.Pi0.compute_loss(stub, rng, None, actions, action_mask=jnp.zeros_like(valid)) == 0


@pytest.mark.parametrize("kind", ["einsum", "feedforward"])
def test_lora_initial_output_matches_base(kind):
    """LoRA 首步输出严格等于同一主干，所有 B 因子初始为零。"""
    adapter = lora.LoRAConfig(rank=2)
    if kind == "einsum":
        base, tuned = lora.Einsum((4, 5)), lora.Einsum((4, 5), lora_config=adapter)
        args = ("bd,df->bf", jnp.ones((2, 4)))
    else:
        base, tuned = lora.FeedForward(4, 8), lora.FeedForward(4, 8, lora_config=adapter)
        args = (jnp.ones((2, 4)),)
    weights = tuned.init(jax.random.key(1), *args)
    base_weights = {
        "params": {name: value for name, value in weights["params"].items() if "lora" not in name}
    }
    np.testing.assert_array_equal(tuned.apply(weights, *args), base.apply(base_weights, *args))
    for name, value in weights["params"].items():
        if "lora_b" in name:
            np.testing.assert_array_equal(value, np.zeros(value.shape))


@pytest.mark.parametrize("use_lora", [False, True])
@pytest.mark.parametrize("train_vision", [False, True])
def test_freeze_filter_controls_vision_and_trains_expert(use_lora, train_vision):
    """解冻视觉塔不改变语言 LoRA 和动作专家的训练范围。"""
    config = pi0_config.Pi0Config(
        paligemma_variant="gemma_2b_lora" if use_lora else "gemma_2b",
        train_vision_encoder=train_vision,
    )
    frozen = config.get_freeze_filter()
    assert bool(frozen(("PaliGemma", "img", "embedding", "kernel"), None)) != train_vision
    assert not frozen(("PaliGemma", "llm", "layers", "attn", "q_einsum_1", "w"), None)
    assert not frozen(("PaliGemma", "llm", "layers", "attn", "q_einsum", "lora_b"), None)
    assert bool(frozen(("PaliGemma", "llm", "layers", "attn", "q_einsum", "w"), None)) == use_lora


def test_local_tokenizer_uses_thirteen_state_values(tmp_path):
    """真实本地词表保留 13 维状态文本，不向语言提示填充至 32 维。"""
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "Task: Weld the seam, State: " + " ".join(map(str, range(256))) + ";\nAction: \n"
    )
    prefix = tmp_path / "tokenizer"
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(prefix), vocab_size=64, hard_vocab_limit=False
    )
    local_path = prefix.with_suffix(".model")
    processor = spm.SentencePieceProcessor(model_file=str(local_path))
    state = np.linspace(-0.8, 0.8, 13)
    discrete = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
    expected = processor.encode(
        f"Task: Weld the seam, State: {' '.join(map(str, discrete))};\nAction: ", add_bos=True
    )
    tokens, valid = tokenizer.PaligemmaTokenizer(max_len=200, tokenizer_path=local_path).tokenize(
        "Weld the seam", state
    )
    np.testing.assert_array_equal(tokens[valid], expected)
    assert tokens.shape == valid.shape == (200,)
    assert not np.any(tokens[~valid])


@pytest.mark.parametrize("mode", ["lora", "full"])
def test_real_checkpoint_shapes_match_vendored_model(mode):
    """仅 trace 完整 Pi0.5，用 Orbax 元数据核对真实权重，不分配大参数。"""
    from pathlib import Path

    import orbax.checkpoint as ocp
    from flax import nnx, traverse_util

    from welding_path_vla.policies.sla.checkpoint import model_config

    source = Path(__file__).resolve().parents[1] / "checkpoints/SLA_base/params"
    if not (source / "_METADATA").is_file():
        pytest.skip("未下载 SLA_base Orbax 元数据")
    config = model_config({"action_horizon": 30, "parameters": {"finetune_mode": mode}})
    shape_model = nnx.eval_shape(config.create, jax.random.key(0))
    state = nnx.state(shape_model)
    expected = traverse_util.flatten_dict(state.to_pure_dict(), sep="/")
    with ocp.PyTreeCheckpointer() as checkpointer:
        metadata = checkpointer.metadata(source)["params"]
    loaded = {
        key.removesuffix("/value"): value
        for key, value in traverse_util.flatten_dict(metadata, sep="/").items()
    }
    assert len(loaded) == 57
    missing = set(expected) - set(loaded)
    extra = set(loaded) - set(expected)
    if mode == "full":
        assert not missing
        assert not jax.tree.leaves(state.filter(config.get_freeze_filter()))
        assert sum(value.size for value in expected.values()) == 3_353_433_872
    else:
        assert missing and all("lora" in key for key in missing)
    assert extra and all(key.startswith("align_projector/") for key in extra)
    for key in set(expected) & set(loaded):
        assert isinstance(expected[key], jax.ShapeDtypeStruct)
        assert expected[key].shape == loaded[key].shape, key
