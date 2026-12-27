"""MS-VLA 的观测编码、递归任务状态和训练期辅助监督。"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from welding_path_vla.policies.traj_vla_qwen.control_readout import ControlReadout


@dataclass
class PolicyOutput:
    """单次决策的归一化动作和诊断。记忆的提交由 Runtime 负责。"""

    action_chunk: Tensor
    rl_features: Tensor | None = None
    phase_logits: Tensor | None = None
    progress: Tensor | None = None
    completion: Tensor | None = None
    view_weights: Tensor | None = None
    next_memory: Tensor | None = None


def masked_mean(tokens: Tensor, mask: Tensor) -> Tensor:
    """仅池化有效 token，整路缺失时返回零。"""
    weights = mask[..., None].to(tokens.dtype)
    return (tokens * weights).sum(-2) / weights.sum(-2).clamp_min(1)


class TaskMemory(nn.Module):
    """用历史查询读取本次观测，门控融合后保留固定数量的任务 token。"""

    def __init__(self, config):
        super().__init__()
        width = config.memory_dim
        self.queries = nn.Parameter(torch.randn(config.memory_tokens, width) * 0.02)
        self.attention = nn.MultiheadAttention(width, config.geometry_num_heads, batch_first=True)
        self.gate = nn.Linear(2 * width, width)
        # 初始写入率约 0.12，减少刚开始训练时对跨块历史的遗忘。
        nn.init.constant_(self.gate.bias, -2.0)
        self.norm = nn.LayerNorm(width)
        # 前四维是阶段 logits，末两维分别用于进度回归和完成判断。
        self.head = nn.Linear(width, 6)

    def forward(self, tokens, mask, previous, valid):
        """在 [B,T] 有效位上递归，返回展平的逐步状态与监督预测。

        Args:
            tokens: 按序列展平的 [B*T,N,D] 观测。
            mask: [B*T,N] 有效 token。
            previous: 上个窗口或上次在线决策的 [B,K,D] 状态。
            valid: [B,T] 真实观测标志，补帧不推进状态。None 仅复读当前状态。
        """
        # 同帧 RTC 重新采样时直接读取先前提交的状态。
        if valid is None:
            return self.read(previous, previous)
        state = tokens.new_zeros(len(valid), *self.queries.shape) if previous is None else previous
        states = []
        for observation, visible, active in zip(
            tokens.unflatten(0, valid.shape).unbind(1),
            mask.unflatten(0, valid.shape).unbind(1),
            valid.unbind(1),
            strict=True,
        ):
            update, _ = self.attention(
                state + self.queries,
                observation,
                observation,
                key_padding_mask=~visible,
                need_weights=False,
            )
            gate = self.gate(torch.cat((state, update), -1)).sigmoid()
            candidate = state + gate * (update - state)
            state = torch.where(active[:, None, None], candidate, state)
            states.append(state)
        return self.read(torch.stack(states, 1).flatten(0, 1), state)

    def read(self, states, state):
        """从给定状态读出阶段、进度及完成信号，不改变记忆。"""
        pooled = self.norm(states.mean(1))
        prediction = self.head(pooled)
        return pooled, {
            "next_memory": state,
            "phase_logits": prediction[:, :4],
            "progress": prediction[:, 4:5].sigmoid(),
            "completion_logits": prediction[:, 5:],
        }


class SpatialCondition(nn.Module):
    """同一观测只计算一次，供动作专家、分视角路由和 FlexRLT 共享。"""

    def __init__(self, config, semantic_dim, patch_dim, expert_dim):
        super().__init__()
        width = config.memory_dim
        self.semantic = nn.Sequential(nn.LayerNorm(semantic_dim), nn.Linear(semantic_dim, width))
        self.visual = nn.Sequential(nn.LayerNorm(patch_dim), nn.Linear(patch_dim, width))
        # 分别表示全局、腕部、语言、当前状态和可选的实测运动。
        self.modality = nn.Parameter(torch.randn(5, width) * 0.02)
        self.memory = TaskMemory(config) if config.use_task_memory else None
        self.control = ControlReadout(config, patch_dim) if config.use_control_readout else None
        if self.memory or self.control:
            self.action = nn.Linear(512 if self.control else width, expert_dim)
        self.route = nn.Linear(2 * width, expert_dim) if config.use_view_router else None

    def forward(self, context, previous, valid, memory_only=False):
        """只从观测读取信息，清洁动作和监督标签不进入递归。"""
        geometry = context.expert_context
        patches, mask = geometry.patch_tokens, geometry.patch_mask
        views = self.visual(masked_mean(patches, mask).to(self.modality.dtype))
        language = masked_mean(context.embeddings, geometry.language_mask)
        # 当前状态和实测运动分别池化，二者不与文本共享 padding。
        state_indices = geometry.state_mask.long().argmax(1)
        rows = torch.arange(len(views), device=views.device)
        state = context.embeddings[rows, state_indices]
        motion = context.embeddings[rows, geometry.state_mask.long().cumsum(1).argmax(1)]
        task = self.semantic(torch.stack((language, state, motion), 1).to(self.modality.dtype))
        tokens = torch.cat((views, task), 1) + self.modality
        visible = torch.stack(
            (
                mask[:, 0].any(1),
                mask[:, 1].any(1),
                geometry.language_mask.any(1),
                geometry.state_mask.any(1),
                geometry.state_mask.sum(1) > 1,
            ),
            1,
        )
        summary = masked_mean(tokens, visible)
        belief, outputs = summary, {}
        if self.memory:
            belief, outputs = self.memory(tokens, visible, previous, valid)
        if memory_only:
            return None, None, outputs
        condition = belief
        if self.control:
            features = self.control(geometry, summary, belief, task[:, 0])
            outputs.update(features)
            condition = features["rl_features"]
        action = self.action(condition)[:, None] if self.memory or self.control else None
        route = self.route(torch.cat((task[:, 0], belief), 1)) if self.route else None
        return action, route, outputs


def auxiliary_losses(outputs, targets, actions, padding):
    """逐帧计算监督，控制损失仅使用有效的归一化专家动作。"""
    losses = {}
    if targets is not None:
        phase, progress, completed = targets.unbind(1)
        losses["phase"] = F.cross_entropy(outputs["phase_logits"], phase.long(), reduction="none")
        losses["progress"] = F.huber_loss(outputs["progress"][:, 0], progress, reduction="none")
        losses["completion"] = F.binary_cross_entropy_with_logits(
            outputs["completion_logits"][:, 0], completed, reduction="none"
        )
    if "control_actions" in outputs:
        error = F.smooth_l1_loss(outputs["control_actions"], actions, reduction="none").mean(-1)
        losses["control"] = (
            error.mean(1)
            if padding is None
            else (error.masked_fill(padding, 0).sum(1) / (~padding).sum(1).clamp_min(1))
        )
    return losses
