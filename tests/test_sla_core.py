# ruff: noqa: E402
"""SLA JAX 核心的数值契约测试，不创建完整视觉语言模型。"""

from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("flax")
spm = pytest.importorskip("sentencepiece")

from welding_path_vla.policies.sla.core.models import gemma, lora, model, pi0, pi0_config, tokenizer


def test_masked_loss_ignores_padding(monkeypatch):
    """实际损失函数仅使用有效动作，补齐维和尾帧不能改变归约值。"""
    monkeypatch.setattr(model, "preprocess_observation", lambda rng, obs, **kwargs: obs)
    tokens = jnp.zeros((2, 3, 32))
    mask = jnp.ones((2, 3), dtype=bool)
    autoregressive = jnp.zeros((3,), dtype=bool)
    stub = SimpleNamespace(
        action_horizon=3,
        rtc_training_max_delay=0,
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


def test_sla_trained_rtc_masks_loss_and_fixes_prefix(monkeypatch):
    """验证前缀保留、尾帧掩码与 JAX 去噪循环，无需构建 VLM。"""
    monkeypatch.setattr(model, "preprocess_observation", lambda rng, obs, **kwargs: obs)
    monkeypatch.setattr(jax.random, "normal", lambda rng, shape: jnp.ones(shape))
    monkeypatch.setattr(jax.random, "randint", lambda rng, shape, low, high: jnp.full(shape, 2))
    tokens = jnp.zeros((1, 3, 4))
    mask = jnp.ones((1, 3), dtype=bool)
    attention = jnp.zeros((3,), dtype=bool)
    stub = SimpleNamespace(
        action_horizon=3,
        action_dim=4,
        rtc_training_max_delay=2,
        embed_prefix=lambda obs: (tokens, mask, attention),
        embed_suffix=lambda obs, actions, time: (actions, mask, attention, time),
        PaliGemma=SimpleNamespace(llm=lambda inputs, **kwargs: (inputs, None)),
        action_out_proj=lambda hidden: jnp.zeros_like(hidden),
    )
    actions = jnp.asarray([[[10.] * 4, [3.] * 4, [20.] * 4]])
    valid = mask.at[:, -1].set(False)[..., None]
    rng = jax.random.key(0)
    assert pi0.Pi0.compute_loss(stub, rng, None, actions, action_mask=valid) == 4
    stub.action_out_proj = jnp.ones_like
    predicted = pi0.Pi0.sample_actions(
        stub,
        rng,
        SimpleNamespace(state=jnp.zeros((1, 4))),
        num_steps=2,
        noise=jnp.zeros_like(actions),
        action_prefix=actions,
        action_prefix_mask=jnp.array([[True, False, False]]),
    )
    np.testing.assert_array_equal(predicted[0, :, 0], [10, -1, -1])


@pytest.mark.parametrize("use_guidance_vjp", [False, True])
def test_sla_guided_it_rtc_pulls_prefix_via_vjp(monkeypatch, use_guidance_vjp):
    """验证 SLA 的直接前缀引导与完整 VJP 两种 IT-RTC 路径均将前缀拉向目标动作。"""
    monkeypatch.setattr(model, "preprocess_observation", lambda rng, obs, **kwargs: obs)
    tokens = jnp.zeros((1, 3, 4))
    mask = jnp.ones((1, 3), dtype=bool)
    attention = jnp.zeros((3,), dtype=bool)
    stub = SimpleNamespace(
        action_horizon=3,
        action_dim=4,
        rtc_training_max_delay=0,
        embed_prefix=lambda obs: (tokens, mask, attention),
        embed_suffix=lambda obs, actions, time: (actions, mask, attention, time),
        PaliGemma=SimpleNamespace(llm=lambda inputs, **kwargs: (inputs, None)),
        action_out_proj=lambda hidden: 0.25 * hidden,
    )
    rng = jax.random.key(0)
    obs = SimpleNamespace(state=jnp.zeros((1, 4)))
    noise = jnp.zeros((1, 3, 4))
    target = jnp.full((1, 3, 4), 2.0)
    weights = jnp.array([[[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]])

    plain = pi0.Pi0.sample_actions(stub, rng, obs, num_steps=4, noise=noise)
    guided = pi0.Pi0.sample_actions(
        stub,
        rng,
        obs,
        num_steps=4,
        noise=noise,
        guided_prefix=target,
        guided_weights=weights,
        max_guidance_weight=5.0,
        use_guidance_vjp=use_guidance_vjp,
    )
    assert float(jnp.mean(jnp.abs(guided[0, :2, :2] - target[0, :2, :2]))) < float(
        jnp.mean(jnp.abs(plain[0, :2, :2] - target[0, :2, :2]))
    )
    np.testing.assert_allclose(guided[0, :, 2:], plain[0, :, 2:], atol=1e-6)


def test_sla_ada_rms_broadcast_preserves_checkpoint_weights():
    """同样的 Dense 参数同时支持整块与逐动作步调制。"""
    layer = gemma.RMSNorm()
    tokens = jnp.ones((1, 3, 4))
    condition = jnp.ones((1, 4))
    variables = layer.init(jax.random.key(0), tokens, condition)
    variables["params"]["Dense_0"]["kernel"] = jnp.ones((4, 12))
    legacy, old_gate = layer.apply(variables, tokens, condition)
    repeated, gates = layer.apply(variables, tokens, jnp.broadcast_to(condition[:, None], tokens.shape))
    np.testing.assert_array_equal(legacy, repeated)
    np.testing.assert_array_equal(jnp.broadcast_to(old_gate, gates.shape), gates)
    _, mixed = layer.apply(variables, tokens, jnp.ones_like(tokens).at[:, 0].set(0))
    np.testing.assert_array_equal(mixed[0, :, 0], [0, 4, 4])


def test_sla_small_action_expert_accepts_token_time():
    """用一层小专家验证逐步条件能通过实际的 Flax block 和 KV cache。"""
    from flax import linen as nn

    config = gemma.Config(width=8, depth=1, mlp_dim=16, num_heads=2, num_kv_heads=1, head_dim=4)
    expert = gemma.Module(configs=[config, config], embed_dtype="float32", adarms=True)
    state = jnp.ones((1, 1, 8))
    actions = jnp.ones((1, 2, 8))
    positions = jnp.arange(3, dtype=jnp.int32)[None]
    mask = jnp.ones((1, 3, 3), dtype=bool)
    condition = jnp.ones((1, 2, 8))
    weights = nn.Module.init(
        expert, jax.random.key(0), [state, actions], positions, mask, [None, condition]
    )
    _, cache = expert.apply(weights, [state, None], positions[:, :1], mask[:, :1, :1])
    (_, result), _ = expert.apply(
        weights, [None, actions], positions[:, 1:], mask[:, 1:], [None, condition], kv_cache=cache
    )
    assert result.shape == actions.shape
    assert jnp.isfinite(result).all()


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


@pytest.mark.parametrize("mode", ["lora", "full", "action_expert"])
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
        raw_metadata = checkpointer.metadata(source)
        tree = (
            raw_metadata.item_metadata if hasattr(raw_metadata, "item_metadata") else raw_metadata
        )
        metadata = tree["params"]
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
    elif mode == "action_expert":
        assert not missing
        trainable = state.filter(nnx.All(nnx.Param, nnx.Not(config.get_freeze_filter())))
        assert sum(value.size for value in jax.tree.leaves(trainable)) == 430_098_464
        names = traverse_util.flatten_dict(trainable.to_pure_dict(), sep="/")
        assert all(
            (name.startswith("PaliGemma/llm/") and "_1/" in name)
            or name.startswith(("action_in_proj/", "action_out_proj/", "time_mlp_"))
            for name in names
        )
    else:
        assert missing and all("lora" in key for key in missing)
    assert extra and all(key.startswith("align_projector/") for key in extra)
    for key in set(expected) & set(loaded):
        assert isinstance(expected[key], jax.ShapeDtypeStruct)
        assert expected[key].shape == loaded[key].shape, key
