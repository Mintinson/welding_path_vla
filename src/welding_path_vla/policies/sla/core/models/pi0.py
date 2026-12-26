import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

import welding_path_vla.policies.sla.core.models.gemma as _gemma
import welding_path_vla.policies.sla.core.models.siglip as _siglip
from welding_path_vla.policies.sla.core.models import model as _model
from welding_path_vla.policies.sla.core.models import pi0_config
from welding_path_vla.policies.sla.core.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"] | at.Real[at.Array, "b t"],
    embedding_dim: int,
    min_period: float,
    max_period: float,
) -> at.Float[at.Array, "b {embedding_dim}"] | at.Float[at.Array, "b t {embedding_dim}"]:
    """对整块时间或逐动作步时间计算正弦余弦编码。"""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "...i,j->...ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.rtc_training_max_delay = config.rtc_training_max_delay
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_suffix(
        self,
        obs: _model.Observation,
        noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, " b"] | at.Float[at.Array, "b ah"],
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | at.Float[at.Array, "b ah emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = (
                einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
                if time_emb.ndim == 2 else time_emb
            )
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        *,
        train: bool = False,
        action_mask: at.Bool[at.Array, "*b ah ad"] | None = None,
    ) -> at.Float[at.Array, "*b ah"] | at.Float[at.Array, ""]:
        """计算 Flow Matching 损失，仅归约显式有效的动作元素。

        Args:
            rng: 增强、噪声和时间采样的随机种子。
            observation: 上游格式的图像、状态与语言观测。
            actions: 补齐为 32 维的归一化动作块。
            train: 是否启用上游训练图像增强。
            action_mask: 可广播到动作块的布尔掩码，同时屏蔽补齐维度与尾帧。

        Returns:
            无掩码时返回上游逐时刻损失；有掩码时返回有效元素的标量均值。
        """
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        conditioned = None
        if self.rtc_training_max_delay:
            delays = jax.random.randint(
                jax.random.fold_in(time_rng, 1), batch_shape, 0, self.rtc_training_max_delay + 1
            )
            if action_mask is not None:
                # 保留至少一个有效后缀动作供监督，补齐维度仍由原掩码屏蔽。
                valid_steps = jnp.any(jnp.broadcast_to(action_mask, actions.shape), axis=-1)
                delays = jnp.minimum(delays, jnp.maximum(valid_steps.sum(axis=-1) - 1, 0))
            conditioned = jnp.arange(self.action_horizon) < delays[..., None]
            time = jnp.where(conditioned, 0, time[..., None])
        time_expanded = time[..., None, None]
        if conditioned is not None:
            time_expanded = time[..., None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        squared_error = jnp.square(v_t - u_t)
        if action_mask is None:
            per_step = jnp.mean(squared_error, axis=-1)
            return per_step if conditioned is None else jnp.where(conditioned, 0, per_step)
        valid = jnp.broadcast_to(action_mask, squared_error.shape)
        if conditioned is not None:
            valid = valid & ~conditioned[..., None]
        return jnp.sum(jnp.where(valid, squared_error, 0.0)) / jnp.maximum(valid.sum(), 1)

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        action_prefix: at.Float[at.Array, "b ah ad"] | None = None,
        action_prefix_mask: at.Bool[at.Array, "b ah"] | None = None,
        guided_prefix: at.Float[at.Array, "b ah ad"] | None = None,
        guided_weights: at.Float[at.Array, "b ah ad"] | None = None,
        max_guidance_weight: float | at.Float[at.Array, ""] = 10.0,
        use_guidance_vjp: bool = False,
    ) -> _model.Actions:
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))
        if action_prefix is not None:
            noise = jnp.where(action_prefix_mask[..., None], action_prefix, noise)

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            timestep = jnp.broadcast_to(time, batch_size)
            if action_prefix is not None:
                timestep = jnp.where(action_prefix_mask, 0, timestep[:, None])

            def predict_velocity(current_x):
                suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                    observation, current_x, timestep
                )
                suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
                prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
                full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
                assert full_attn_mask.shape == (
                    batch_size,
                    suffix_tokens.shape[1],
                    prefix_tokens.shape[1] + suffix_tokens.shape[1],
                )
                suffix_positions = (
                    jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
                )

                (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                    [None, suffix_tokens],
                    mask=full_attn_mask,
                    positions=suffix_positions,
                    kv_cache=kv_cache,
                    adarms_cond=[None, adarms_cond],
                )
                assert prefix_out is None
                return self.action_out_proj(suffix_out[:, -self.action_horizon :])

            if action_prefix is None and guided_prefix is not None and guided_weights is not None:
                if use_guidance_vjp:
                    # 论文原版 IT-RTC 伪逆引导：沿动作专家后缀计算完整 VJP，适合多峰任务跨分支对齐。
                    def clean_prediction(current_x):
                        velocity = predict_velocity(current_x)
                        return current_x - time * velocity, velocity

                    clean_estimate, vjp_fn, v_t = jax.vjp(clean_prediction, x_t, has_aux=True)
                    error = (guided_prefix - clean_estimate) * guided_weights
                    correction = vjp_fn(error)[0]
                else:
                    # 与 LeRobot RTCProcessor（SmolVLA/Pi05）一致的直接前缀引导，避免单峰任务
                    # 下 I - t*(dv/dx_t) ≈ 0 的雅可比抵消，并省去反向传播延迟。
                    v_t = predict_velocity(x_t)
                    clean_estimate = x_t - time * v_t
                    correction = (guided_prefix - clean_estimate) * guided_weights
                tau = 1.0 - time
                one_minus_tau = 1.0 - tau
                inv_r2 = (one_minus_tau**2 + tau**2) / jnp.maximum(one_minus_tau**2, 1e-8)
                scale = jnp.where(
                    tau <= 0.0,
                    max_guidance_weight,
                    jnp.where(
                        one_minus_tau <= 0.0,
                        0.0,
                        (one_minus_tau / jnp.maximum(tau, 1e-8)) * inv_r2,
                    ),
                )
                v_t = v_t - jnp.minimum(scale, max_guidance_weight) * correction
            else:
                v_t = predict_velocity(x_t)

            updated = x_t + dt * v_t
            if action_prefix is not None:
                updated = jnp.where(action_prefix_mask[..., None], action_prefix, updated)
            return updated, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0
