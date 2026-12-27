"""逐动作、逐层选择全局与腕部几何特征。"""

import torch
from torch import nn


class ViewRouter(nn.Module):
    """以当前动作隐状态、任务和记忆生成双视角权重，所有 CA 层共享。"""

    def __init__(self, width):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 2),
        )

    def forward(self, action, condition, patch_mask):
        """屏蔽缺失相机，全遮挡时两路权重均为零。"""
        inputs = torch.cat((action, condition[:, None].expand_as(action)), -1)
        logits = self.score(inputs.to(self.score[0].weight.dtype))
        visible = patch_mask.unflatten(1, (2, -1)).any(2)[:, None]
        weights = logits.masked_fill(~visible, torch.finfo(logits.dtype).min).softmax(-1)
        return weights.masked_fill(~visible, 0)
