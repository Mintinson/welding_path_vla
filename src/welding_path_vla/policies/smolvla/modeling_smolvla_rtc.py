"""保留原生 SmolVLA 主干和权重布局的 TT-RTC 动作头。"""

from dataclasses import replace

import torch
import torch.nn.functional as F
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
    VLAFlowMatching,
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
)
from lerobot.utils.constants import ACTION
from lerobot.utils.import_utils import require_package

from welding_path_vla.policies.rtc import TrainedRTCPrefix, rtc_training_time
from welding_path_vla.policies.smolvla.configuration_smolvla_rtc import SmolVLARTCConfig


class SmolVLAFlowRTC(VLAFlowMatching):
    """增加逐动作步时间条件，复用原生观测编码和单步去噪。"""

    def embed_suffix(self, noisy_actions, timestep):
        """将干净前缀和带噪后缀编码成原生动作专家 token。"""
        if timestep.ndim == 1:
            return super().embed_suffix(noisy_actions, timestep)
        actions = self.action_in_proj(noisy_actions)
        time = (
            create_sinusoidal_pos_embedding(
                timestep.flatten(),
                self.vlm_with_expert.expert_hidden_size,
                self.config.min_period,
                self.config.max_period,
                device=actions.device,
            )
            .reshape_as(actions)
            .to(actions)
        )
        tokens = self.action_time_mlp_out(
            F.silu(self.action_time_mlp_in(torch.cat((actions, time), -1)))
        )
        mask = torch.ones_like(timestep, dtype=torch.bool)
        return tokens, mask, torch.ones_like(timestep, dtype=tokens.dtype)

    def forward(
        self, images, img_masks, lang_tokens, lang_masks, state, actions, noise=None, time=None
    ):
        """逐动作步插值后仍按原生速度场目标计算逐元素损失。"""
        if time is None or time.ndim == 1:
            return super().forward(
                images, img_masks, lang_tokens, lang_masks, state, actions, noise, time
            )
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        x_t = time[..., None] * noise + (1 - time[..., None]) * actions
        prefix, prefix_valid, prefix_att = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        suffix, suffix_valid, suffix_att = self.embed_suffix(x_t, time)
        valid = torch.cat((prefix_valid, suffix_valid), dim=1)
        attention = make_att_2d_masks(valid, torch.cat((prefix_att, suffix_att), dim=1))
        (_, output), _ = self.vlm_with_expert.forward(
            attention_mask=attention,
            position_ids=valid.cumsum(dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[prefix, suffix],
            use_cache=False,
            fill_kv_cache=False,
        )
        velocity = self.action_out_proj(output[:, -self.config.chunk_size :].float())
        return F.mse_loss(noise - actions, velocity, reduction="none")

    def sample_actions(
        self, images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs
    ):
        """复用原生 KV cache，仅在 TT-RTC 推理时固定前缀。"""
        rtc_prefix: TrainedRTCPrefix | None = kwargs.pop("rtc_prefix", None)
        if rtc_prefix is None:
            return super().sample_actions(
                images, img_masks, lang_tokens, lang_masks, state, noise, **kwargs
            )
        batch_size = state.shape[0]
        if noise is None:
            noise = self.sample_noise(
                (batch_size, self.config.chunk_size, self.config.max_action_dim), state.device
            )
        prefix, valid, attention = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        _, cache = self.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(valid, attention),
            position_ids=valid.cumsum(dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[prefix, None],
            use_cache=self.config.use_cache,
            fill_kv_cache=True,
        )
        step_size = -1.0 / self.config.num_steps
        actions = rtc_prefix.freeze(noise)
        for step in range(self.config.num_steps):
            time = torch.full(
                (batch_size,), 1.0 + step * step_size, device=state.device, dtype=torch.float32
            )
            velocity = self.denoise_step(valid, cache, actions, rtc_prefix.time(time))
            actions = rtc_prefix.freeze(actions + step_size * velocity)
        return actions


class SmolVLARTCPolicy(SmolVLAPolicy):
    """原生 SmolVLA 策略与处理器的 TT-RTC 扩展。"""

    config_class = SmolVLARTCConfig
    name = "smolvla_rtc"

    def __init__(self, config, **kwargs):
        require_package("transformers", extra="smolvla")
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.init_rtc_processor()
        self.model = SmolVLAFlowRTC(config, rtc_processor=self.rtc_processor)
        self.reset()

    def forward(self, batch, noise=None, time=None, reduction="mean"):
        """用合并后的前缀与 padding 掩码复用原生损失归约。"""
        if self.config.rtc_training_max_delay:
            actions = batch[ACTION]
            if time is None:
                time = self.model.sample_time(actions.shape[0], actions.device)
            time, mask = rtc_training_time(
                time, actions, batch.get("action_is_pad"), self.config.rtc_training_max_delay
            )
            batch = {**batch, "action_is_pad": mask}
        return super().forward(batch, noise, time, reduction)

    def _get_action_chunk(self, batch, noise=None, **kwargs):
        """在 PI-Aloha 模式下把条件动作转换回动作专家内部表示。"""
        rtc_prefix = kwargs.get("rtc_prefix")
        if rtc_prefix is not None and self.config.adapt_to_pi_aloha:
            actions = self._pi_aloha_encode_actions_inv(rtc_prefix.actions[None].clone())[0]
            kwargs["rtc_prefix"] = replace(rtc_prefix, actions=actions)
        return super()._get_action_chunk(batch, noise, **kwargs)
