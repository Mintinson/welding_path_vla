"""VLA-Adapter Pro 的逐层 Bridge Attention。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn


def rotate_pairs(value: Tensor) -> Tensor:
    """把偶数/奇数通道组成的二维向量旋转九十度。"""
    even, odd = value[..., ::2], value[..., 1::2]
    return torch.stack((-odd, even), dim=-1).flatten(-2)


class RotaryPositionEmbedding(nn.Module):
    """为三路 attention 独立生成标准 RoPE 正余弦表。"""

    frequency: Tensor

    def __init__(self, dimension: int, base: float = 10_000) -> None:
        super().__init__()
        if dimension % 2:
            raise ValueError("RoPE head dimension must be even")
        frequency = 1 / base ** (torch.arange(0, dimension, 2).float() / dimension)
        self.register_buffer("frequency", frequency, persistent=False)

    def forward(
        self, length: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[Tensor, Tensor]:
        """返回可广播到 ``[B,H,L,D]`` 的正余弦张量。"""
        position = torch.arange(length, device=device, dtype=self.frequency.dtype)
        phase = torch.outer(position, self.frequency).repeat_interleave(2, dim=-1)  # (T, dim)
        return phase.cos().to(dtype)[None, None], phase.sin().to(dtype)[None, None]


def apply_rope(
    value: Tensor,
    rope: RotaryPositionEmbedding,
    position: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """沿 token 维对 Q 或 K 应用 RoPE。"""
    cosine, sine = position or rope(value.shape[2], value.device, value.dtype)
    return value * cosine + rotate_pairs(value) * sine


@dataclass(frozen=True, slots=True)
class BridgeCondition:
    """一个动作块内不变的条件投影，不保存为模型权重。

    Attributes:
        keys: 已施加 RoPE 的 adapter 和 raw key。
        values: adapter 和 raw value。
        action_position: 动作 query/self-key 共享的位置正余弦表。
        valid: 三路 attention 的有效 token mask；None 表示全部有效。
    """

    keys: tuple[Tensor, Tensor]
    values: tuple[Tensor, Tensor]
    action_position: tuple[Tensor, Tensor]
    valid: Tensor | None


class ProBridgeBlock(nn.Module):
    """融合动作自身、ActionQuery+状态和 raw patch 的 Pro Bridge 层。

    三路 K/V 使用独立投影。raw patch 的 attention logits 乘以零初始化的
    ``tanh(g)``，与官方当前 Pro 实现保持一致；三路 logits 拼接后只做一次
    softmax，避免原仓库重复拼接 adapter logits 的明显错误。
    """

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("bridge hidden size must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.self_key = nn.Linear(hidden_size, hidden_size)
        self.self_value = nn.Linear(hidden_size, hidden_size)
        self.adapter_key = nn.Linear(hidden_size, hidden_size)
        self.adapter_value = nn.Linear(hidden_size, hidden_size)
        self.raw_key = nn.Linear(hidden_size, hidden_size)
        self.raw_value = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)
        self.raw_gate = nn.Parameter(torch.zeros(()))
        self.rope = RotaryPositionEmbedding(self.head_size)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

    def split_heads(self, value: Tensor) -> Tensor:
        """把 ``[B,L,D]`` 改排为 ``[B,H,L,D/H]``。"""
        batch, length, _ = value.shape
        return value.view(batch, length, self.num_heads, self.head_size).transpose(1, 2)

    def prepare_condition(
        self,
        action_query: Tensor,
        raw: Tensor,
        state: Tensor,
        raw_mask: Tensor | None,
        action: Tensor,
    ) -> BridgeCondition:
        """投影不随 Flow 时间变化的条件，保留梯度和 autocast 语义。

        Args:
            action_query: 当前 VLM 层的 ActionQuery 条件。
            raw: 当前 VLM 层的视觉 patch 条件。
            state: 已投影的机器人状态 token。
            raw_mask: 视觉 token 的有效位。
            action: 只读取长度、设备和 dtype，不使用随积分变化的动作数值。

        Returns:
            仅可在同一次观测、相同动作长度与精度下复用的条件投影。
        """
        adapter = torch.cat((action_query.to(action.dtype), state.to(action.dtype)), dim=1)
        raw = raw.to(action.dtype)
        keys = (
            apply_rope(self.split_heads(self.adapter_key(adapter)), self.rope),
            apply_rope(self.split_heads(self.raw_key(raw)), self.rope),
        )
        values = (
            self.split_heads(self.adapter_value(adapter)),
            self.split_heads(self.raw_value(raw)),
        )
        valid = None
        if raw_mask is not None:
            always = torch.ones(
                raw.shape[0],
                action.shape[1] + adapter.shape[1],
                dtype=torch.bool,
                device=raw.device,
            )
            valid = torch.cat((always, raw_mask), dim=1)
        position = self.rope(action.shape[1], action.device, keys[0].dtype)
        return BridgeCondition(keys, values, position, valid)

    def forward(
        self,
        action: Tensor,
        action_query: Tensor,
        raw: Tensor,
        state: Tensor,
        raw_mask: Tensor | None = None,
        condition: BridgeCondition | None = None,
    ) -> Tensor:
        """执行一层三路联合 attention 与残差 FFN。"""
        condition = condition or self.prepare_condition(action_query, raw, state, raw_mask, action)
        query = apply_rope(
            self.split_heads(self.query(action)), self.rope, condition.action_position
        )
        keys = [
            apply_rope(
                self.split_heads(self.self_key(action)), self.rope, condition.action_position
            ),
            *condition.keys,
        ]
        values = [
            self.split_heads(self.self_value(action)),
            *condition.values,
        ]
        scores = [torch.matmul(query.float(), key.float().transpose(-2, -1)) for key in keys]
        scores[-1] = scores[-1] * torch.tanh(self.raw_gate.float())
        attention_scores = torch.cat(scores, dim=-1) / math.sqrt(self.head_size)
        if condition.valid is not None:
            attention_scores = attention_scores.masked_fill(
                ~condition.valid[:, None, None],
                torch.finfo(attention_scores.dtype).min,
            )
        probabilities = torch.softmax(attention_scores, dim=-1).to(values[0].dtype)
        attended = torch.matmul(probabilities, torch.cat(values, dim=2))
        attended = attended.transpose(1, 2).contiguous().flatten(2)
        return self.feed_forward(action + self.output(attended))


class ProBridgePolicy(nn.Module):
    """把 Qwen 各层条件与同深度 Bridge 层一一对齐。"""

    def __init__(self, hidden_size: int, num_layers: int, num_heads: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            ProBridgeBlock(hidden_size, num_heads) for _ in range(num_layers)
        )

    def forward(
        self,
        action: Tensor,
        raw_layers: tuple[Tensor, ...],
        query_layers: tuple[Tensor, ...],
        state: Tensor,
        raw_mask: Tensor,
        conditions: list[BridgeCondition] | None = None,
    ) -> Tensor:
        """逐层注入对应深度的条件。

        Args:
            action: 当前动作 latent。
            raw_layers: 每层视觉条件。
            query_layers: 每层 ActionQuery 条件。
            state: 已投影的状态 token。
            raw_mask: 视觉有效位。
            conditions: 当前 Flow 调用的局部缓存，首次填充；None 表示不缓存。

        Returns:
            完成全部 Bridge 层计算的动作 latent。
        """
        if len(raw_layers) != len(self.layers) or len(query_layers) != len(self.layers):
            raise ValueError("VLM and Bridge layer counts must match")
        for index, (layer, raw, action_query) in enumerate(
            zip(
                self.layers,
                raw_layers,
                query_layers,
                strict=True,
            )
        ):
            bridge_layer = cast(ProBridgeBlock, layer)
            condition = None
            if conditions is not None:
                if index == len(conditions):
                    # 静态视觉/状态投影在推理块内不变，脱离梯度图以兼容 RTC 引导反传。
                    with torch.no_grad():
                        conditions.append(
                            bridge_layer.prepare_condition(
                                action_query, raw, state, raw_mask, action
                            )
                        )
                condition = conditions[index]
            action = bridge_layer(action, action_query, raw, state, raw_mask, condition)
        return action


__all__ = [
    "BridgeCondition",
    "ProBridgeBlock",
    "ProBridgePolicy",
    "RotaryPositionEmbedding",
    "apply_rope",
]
