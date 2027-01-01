"""将完整的决策窗口交给 LeRobot 分片，保留逐帧图像、语言和相对动作处理。"""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# 前缀使 LeRobot 的 batch/transition 转换保留标注。模型输入仅按显式白名单读取。
VALID = "observation.memory_valid"
TARGETS = "observation.memory_targets"
WINDOW = "observation.memory_length"


class DecisionWindows(Dataset):
    """按回合切分，窗口内步距与部署时动作块消费步数一致。

    每个起始偏移独立遍历一遍轨迹，保证原始每帧恰好贡献一次监督。
    窗口前附加历史，越界处仅补齐形状，既不更新记忆也不参与损失。
    """

    def __init__(self, dataset, config, labels):
        self.dataset = dataset
        self.meta, self.episodes = dataset.meta, dataset.episodes
        self.absolute_to_relative_idx = dataset.absolute_to_relative_idx
        self.num_episodes = dataset.num_episodes
        self.labels = labels
        self.stride = stride = config.n_action_steps
        self.burn, self.steps = config.memory_burn_in, config.memory_unroll
        self.windows = []
        for index in range(self.meta.total_episodes) if self.episodes is None else self.episodes:
            episode = self.meta.episodes[index]
            start, end = int(episode["dataset_from_index"]), int(episode["dataset_to_index"])
            for offset in range(stride):
                for anchor in range(start + offset, end, stride * config.memory_unroll):
                    self.windows.append((start, anchor, end))
        # LeRobot 按采样窗口数计算训练轮次，原始帧数仍可从底层数据集读取。
        self.num_frames = len(self.windows)

    def __len__(self):
        return len(self.windows)

    def window(self, index, burn):
        """独立加载一个序列，动作锚点仍为各帧自身的 TCP。"""
        start, anchor, end = self.windows[index]
        rows = []
        for position in anchor + np.arange(-burn, self.steps) * self.stride:
            absolute = int(np.clip(position, start, end - 1))
            relative = self.absolute_to_relative_idx
            row = self.dataset[absolute if relative is None else relative[absolute]]
            rows.append(
                {
                    **row,
                    WINDOW: burn + self.steps,
                    VALID: bool(start <= position < end),
                    TARGETS: self.labels[absolute],
                }
            )
        return rows

    def __getitem__(self, index):
        """单窗口与 DataLoader 共用相同的历史采样规则。"""
        return self.__getitems__([index])

    def __getitems__(self, indices):
        """DataLoader 已按窗口分片，按 [序列, 时间] 展平后交给原 collate。"""
        burn = self.burn
        if burn is None:
            # 仅向左补齐到本批的最长前缀，避免全数据集按最长回合补图。
            burn = max((self.windows[i][1] - self.windows[i][0]) // self.stride for i in indices)
        return [row for index in indices for row in self.window(index, burn)]


@contextmanager
def decision_windows(config, phase_sampling):
    """只在记忆实验中替换采样单位，复用官方随机顺序、DDP 分片和断点恢复。"""
    if not getattr(config.policy, "use_task_memory", False):
        yield
        return
    if phase_sampling.enabled:
        raise ValueError("Temporal windows cannot use per-frame phase sampling")
    from lerobot.scripts import lerobot_train

    original = lerobot_train.make_train_eval_datasets
    sampler = lerobot_train.EpisodeAwareSampler

    def datasets(cfg):
        train, evaluation = original(cfg)
        path = Path(cfg.dataset.root) / "meta/memory_targets.npz"
        with np.load(path) as data:
            labels = torch.tensor(
                np.stack([data[key] for key in ("phase", "progress", "completion")], axis=1),
                dtype=torch.float32,
            )
        if len(labels) != train.meta.total_frames or not torch.isfinite(labels).all():
            raise ValueError(f"Invalid memory targets: {path}")
        train = DecisionWindows(train, cfg.policy, labels)
        if evaluation is not None:
            evaluation = DecisionWindows(evaluation, cfg.policy, labels)

        def sample_windows(*args, shuffle, seed, **kwargs):
            """回合筛选和全局索引映射已由 DecisionWindows 处理。"""
            return sampler([0], [len(train)], shuffle=shuffle, seed=seed)

        lerobot_train.EpisodeAwareSampler = sample_windows
        return train, evaluation

    lerobot_train.make_train_eval_datasets = datasets
    try:
        yield
    finally:
        lerobot_train.make_train_eval_datasets = original
        lerobot_train.EpisodeAwareSampler = sampler
