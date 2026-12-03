"""保留原生 xVLA 权重与动作空间的 TT-RTC 策略。"""

import torch
from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
from lerobot.policies.xvla.soft_transformer import timestep_embedding
from lerobot.utils.constants import ACTION

from welding_path_vla.policies.rtc import TrainedRTCPrefix, rtc_training_time
from welding_path_vla.policies.xvla.configuration_xvla_rtc import XVLARTCConfig


def predict_clean_actions(
    transformer, domain_id, vlm_features, aux_visual_inputs, actions, proprio, time
):
    """复用 SoftPromptedTransformer 的各层，为动作 token 传入独立时间。

    原生 forward 以整块时间组装 token。这里沿用相同的编码频率、位置和 soft prompt，
    只把时间嵌入从每样本扩展到每个动作步。
    """
    batch_size, steps = actions.shape[:2]
    times = timestep_embedding(time.flatten(), transformer.dim_time).reshape(batch_size, steps, -1)
    proprio = proprio[:, None].expand(-1, steps, -1)
    tokens = transformer.action_encoder(torch.cat((actions, proprio, times), dim=-1), domain_id)
    if transformer.use_hetero_proj:
        vlm_features = transformer.vlm_proj(vlm_features, domain_id)
        aux_visual_inputs = transformer.aux_visual_proj(aux_visual_inputs, domain_id)
    else:
        vlm_features = transformer.vlm_proj(vlm_features)
        aux_visual_inputs = transformer.aux_visual_proj(aux_visual_inputs)
    tokens = torch.cat((tokens, vlm_features, aux_visual_inputs), dim=1)
    if tokens.shape[1] > transformer.pos_emb.shape[1]:
        raise ValueError("xVLA sequence length exceeds max_len_seq")
    tokens = tokens + transformer.pos_emb[:, : tokens.shape[1]]
    if transformer.len_soft_prompts:
        prompts = transformer.soft_prompt_hub(domain_id).view(
            batch_size, -1, transformer.hidden_size
        )
        tokens = torch.cat((tokens, prompts), dim=1)
    for block in transformer.blocks:
        tokens = block(tokens)
    return transformer.action_decoder(transformer.norm(tokens[:, :steps]), domain_id)


def masked_action_losses(action_space, predicted, target, valid):
    """把有效动作步交给原生损失，保留各动作空间自己的归约和缩放。"""
    # 整批都没有有效步时用一条零目标占位，仍返回同名、可反传的零损失。
    flat_valid = valid.flatten()
    has_valid = flat_valid.any()
    selected = flat_valid | (
        ~has_valid & (torch.arange(flat_valid.numel(), device=valid.device) == 0)
    )
    predicted = predicted.flatten(0, 1)[selected][None]
    target = target.flatten(0, 1)[selected][None].masked_fill(~has_valid, 0)
    losses = action_space.compute_loss(predicted, target)
    return {name: loss * has_valid for name, loss in losses.items()}


class XVLARTCPolicy(XVLAPolicy):
    """将 xVLA 的干净动作预测接入训练期与推理期硬前缀。"""

    config_class = XVLARTCConfig
    name = "xvla_rtc"

    def rtc_context(self, batch):
        """按原生精度编码观测，并保留后续动作空间预处理的输入。"""
        inputs = self._build_model_inputs(batch)
        dtype = self.model._get_target_dtype()
        encoded = self.model.forward_vlm(
            inputs["input_ids"], inputs["image_input"].to(dtype), inputs["image_mask"]
        )
        return inputs["domain_id"], inputs["proprio"].to(dtype), encoded

    def rtc_prediction(self, domain_id, proprio, encoded, actions, time):
        """使用原生动作空间转换和逐动作步时间条件预测干净动作。"""
        proprio, actions = self.model.action_space.preprocess(proprio, actions)
        return predict_clean_actions(
            self.model.transformer,
            domain_id,
            **encoded,
            actions=actions,
            proprio=proprio,
            time=time,
        )

    def forward(self, batch):
        """沿用原生时间与噪声分布，仅监督有效后缀动作。"""
        if not self.config.rtc_training_max_delay:
            return super().forward(batch)
        domain_id, proprio, encoded = self.rtc_context(batch)
        actions = self._prepare_action_targets(batch).to(proprio)
        batch_size, horizon = actions.shape[:2]
        time = (
            torch.rand(1, device=actions.device, dtype=actions.dtype)
            + torch.arange(batch_size, device=actions.device, dtype=actions.dtype) / batch_size
        ) % (1 - 1e-5)
        actual_steps = batch[ACTION].shape[1] if batch[ACTION].ndim == 3 else 1
        padding = batch.get("action_is_pad")
        if padding is None:
            padding = (torch.arange(horizon, device=actions.device) >= actual_steps).expand(
                batch_size, -1
            )
        else:
            padding = torch.nn.functional.pad(
                padding[:, :horizon], (0, max(0, horizon - padding.shape[1])), value=True
            )
        time, mask = rtc_training_time(time, actions, padding, self.config.rtc_training_max_delay)
        noisy = torch.randn_like(actions) * time[..., None] + actions * (1 - time[..., None])
        predicted = self.rtc_prediction(domain_id, proprio, encoded, noisy, time)
        losses = masked_action_losses(self.model.action_space, predicted, actions, ~mask)
        loss = sum(losses.values())
        return loss, {
            **{key: value.detach().item() for key, value in losses.items()},
            "loss": loss.detach().item(),
        }

    @torch.no_grad()
    def predict_action_chunk(
        self, batch, noise=None, *, rtc_prefix: TrainedRTCPrefix | None = None
    ):
        """在每次原生插值和预测后固定已承诺的动作。"""
        if rtc_prefix is None:
            return super().predict_action_chunk(batch, noise=noise)
        self.eval()
        domain_id, proprio, encoded = self.rtc_context(batch)
        batch_size = proprio.shape[0]
        if noise is None:
            noise = torch.randn(
                (batch_size, self.config.chunk_size, self.model.dim_action),
                device=proprio.device,
                dtype=proprio.dtype,
            )
        steps = max(1, self.config.num_denoising_steps)
        actions = rtc_prefix.freeze(torch.zeros_like(noise))
        for step in range(steps, 0, -1):
            time = rtc_prefix.time(noise.new_full((batch_size,), step / steps))
            noisy = noise * time[..., None] + actions * (1 - time[..., None])
            actions = rtc_prefix.freeze(
                self.rtc_prediction(domain_id, proprio, encoded, noisy, time)
            )
        return rtc_prefix.freeze(self.model.action_space.postprocess(actions).float())
