"""从腕部原图 ROI 或腕部全图读取局部控制信息。"""

import torch
from torch import nn


class ControlReadout(nn.Module):
    """用任务条件化查询保留局部几何，动作监督同时训练 512 维公开表征。"""

    def __init__(self, config, patch_dim):
        super().__init__()
        width = config.control_query_dim or config.memory_dim
        self.queries = nn.Parameter(torch.randn(config.control_queries, width) * 0.02)
        self.condition = nn.Linear(2 * config.memory_dim, width)
        # 腕部专属残差适配器，与全局相机共享 DINO 主干。
        self.adapter = nn.Sequential(
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, width),
            nn.SiLU(),
            nn.Linear(width, patch_dim),
        )
        self.attention = nn.MultiheadAttention(
            width, config.geometry_num_heads, kdim=patch_dim, vdim=patch_dim, batch_first=True
        )
        self.semantic = nn.Linear(config.memory_dim, 128)
        self.history = nn.Linear(config.memory_dim, 128)
        self.local = nn.Linear(width, 256)
        self.predict = None
        if config.control_loss_weight:
            horizon, size = config.chunk_size, config.action_feature.shape[0]
            self.predict = nn.Sequential(
                nn.Linear(512, horizon * size), nn.Unflatten(1, (horizon, size))
            )

    def forward(self, geometry, summary, belief, language):
        """读取腕部 patch。缺失整路图像时明确清零局部特征。"""
        patches, mask = geometry.wrist_roi_tokens, geometry.wrist_roi_mask
        if patches is None:
            patches, mask = geometry.patch_tokens[:, 1], geometry.patch_mask[:, 1]
        patches = patches.to(self.queries.dtype)
        patches = patches + self.adapter(patches)
        query = self.queries + self.condition(torch.cat((belief, language), 1))[:, None]
        local, _ = self.attention(
            query, patches, patches, key_padding_mask=~mask, need_weights=False
        )
        local = self.local(local.mean(1)).masked_fill(~mask.any(1, keepdim=True), 0)
        features = torch.cat((self.semantic(summary), self.history(belief), local), 1)
        output = {"rl_features": features}
        if self.predict is not None:
            output["control_actions"] = self.predict(features)
        return output
