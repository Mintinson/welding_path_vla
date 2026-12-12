"""SLA 的 LeRobot 数据边界、分位数归一化与双相机输入。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from welding_path_vla.core.geometry import relative_ee_actions_from_absolute
from welding_path_vla.policies.data import (
    CAMERA_KEYS,
    dataset_task_summaries,
    filtered_episode_indices,
    filtered_training_stats,
    make_dataset,
    validate_dataset,
)
from welding_path_vla.policies.welding_prompt import WeldingPromptBuilder, numpy_value


def make_datasets(policy: Any, training: Any) -> tuple[Any, Any, dict, dict]:
    """按每个任务尾部留出 episode，仅使用训练集计算统计。

    Args:
        policy: 包含动作 horizon 和 stride 的策略配置。
        training: 包含任务过滤和留出比例的训练配置。

    Returns:
        训练集、可选验证集、JSON 可序列化统计和 episode 划分。
    """
    validate_dataset(training, policy)
    selected = filtered_episode_indices(training)
    selected = set(selected) if selected is not None else None
    train_ids, eval_ids = [], []
    for task in dataset_task_summaries(training):
        episodes = sorted(i for i in task.episode_indices if selected is None or i in selected)
        count = math.ceil(len(episodes) * training.eval_split)
        train_ids.extend(episodes[:-count] if count else episodes)
        eval_ids.extend(episodes[-count:] if count else [])
    if not train_ids:
        raise ValueError("No training episodes remain after filtering and validation split")
    train = make_dataset(policy, training, sorted(train_ids))
    evaluation = make_dataset(policy, training, sorted(eval_ids)) if eval_ids else None
    raw_stats = filtered_training_stats(train, policy)
    stats = {
        key: {name: numpy_value(value).tolist() for name, value in raw_stats[key].items()}
        for key in ("observation.state", "action")
    }
    return train, evaluation, stats, {"train": sorted(train_ids), "eval": sorted(eval_ids)}


def normalize(values: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    """用训练集 q01/q99 将真实维度映射到 [-1, 1] 附近。"""
    low, high = np.asarray(stats["q01"]), np.asarray(stats["q99"])
    return (2 * (values - low) / (high - low + 1e-6) - 1).astype(np.float32)


def unnormalize(values: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    """按相同分母逆变换，保留分位数之外的模型输出。"""
    low, high = np.asarray(stats["q01"]), np.asarray(stats["q99"])
    return ((values + 1) / 2 * (high - low + 1e-6) + low).astype(np.float32)


def make_tokenizer(path: str | Path, max_len: int = 200) -> Any:
    """从显式本地 SentencePiece 词表构造上游 tokenizer。"""
    from welding_path_vla.policies.sla.core.models.tokenizer import PaligemmaTokenizer

    return PaligemmaTokenizer(max_len=max_len, tokenizer_path=path)


class SyntheticTokenizer:
    """免词表文件的轻量占位 tokenizer，仅用于无 checkpoint 裸测延迟。

    Args:
        max_len: 提示词和离散状态的最大 token 数量。
        vocab_size: 合法词表上限，保证生成的 token id 落在嵌入表范围内。
    """

    def __init__(self, max_len: int = 200, vocab_size: int = 256_000) -> None:
        self.max_len = max_len
        self.vocab_size = vocab_size

    def tokenize(
        self,
        prompt: str,
        state: np.ndarray | None = None,
        *,
        use_discrete_state_format: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """将文本与离散状态稳定映射为与真实 prompt 长度相近的 token 序列。"""
        del use_discrete_state_format
        pieces = prompt.strip().split()
        if state is not None:
            discretized = np.digitize(state, bins=np.linspace(-1, 1, 257)[:-1]) - 1
            pieces.extend(str(int(v)) for v in discretized)
        ids = [2] + [1 + (sum(ord(ch) for ch in token) % (self.vocab_size - 2)) for token in pieces]
        ids = ids[: self.max_len]
        tokens = np.zeros(self.max_len, dtype=np.int32)
        mask = np.zeros(self.max_len, dtype=bool)
        tokens[: len(ids)] = ids
        mask[: len(ids)] = True
        return tokens, mask


def resolve_tokenizer(path: str | Path | None, max_len: int = 200) -> Any:
    """优先加载本地 SentencePiece 词表，缺失时回退到占位 tokenizer。"""
    if path is not None and Path(path).is_file():
        return make_tokenizer(path, max_len=max_len)
    return SyntheticTokenizer(max_len=max_len)


def resize_images_cpu(images, height=224, width=224):
    """在 CPU 使用等价的抗锯齿双线性缩放，返回 [B,C,H,W]、[0,1] 图像。"""
    import torch
    import torch.nn.functional as functional

    tensor = torch.as_tensor(images)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[-1] == 3:
        tensor = tensor.permute(0, 3, 1, 2)
    tensor = tensor.float() / 255 if tensor.dtype == torch.uint8 else tensor.float()
    h, w = tensor.shape[-2:]
    if (h, w) == (height, width):
        return tensor
    ratio = max(w / width, h / height)
    rh, rw = int(h / ratio), int(w / ratio)
    tensor = functional.interpolate(
        tensor, (rh, rw), mode="bilinear", align_corners=False, antialias=True
    )
    ph, pw = height - rh, width - rw
    return functional.pad(tensor.clamp(0, 1), (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))


def collate_sla_batch(samples):
    """复用 LeRobot collate，并让 DataLoader worker 预先完成双相机缩放。"""
    from lerobot.utils.collate import lerobot_collate_fn

    batch = lerobot_collate_fn(samples)
    for key in CAMERA_KEYS:
        if key in batch:
            batch[key] = resize_images_cpu(batch[key])
    return batch


def prepare_batch(
    batch: dict[str, Any],
    stats: dict,
    prompt_fields: tuple,
    tokenizer: Any,
    *,
    drop_state: np.ndarray | None = None,
) -> tuple[Any, np.ndarray | None, np.ndarray | None]:
    """把 LeRobot batch 转为 SLA 观测和带有效维度掩码的动作。

    Args:
        batch: 状态、双 RGB、任务及可选绝对动作和时间 padding。
        stats: 训练集真实 13D 状态与 9D 相对动作的分位数。
        prompt_fields: 追加到原任务的焊接参数字段。
        tokenizer: 上游 PaliGemma tokenizer。
        drop_state: 按样本标记是否省略整段状态文本。相对动作仍使用原始 TCP。

    Returns:
        Observation、32D 动作和布尔 mask；推理时后两项为 None。
    """
    from welding_path_vla.policies.sla.core.models.model import Observation

    state = numpy_value(batch["observation.state"]).astype(np.float32)
    if state.ndim == 1:
        state = state[None]
    normalized_state = normalize(state, stats["observation.state"])
    tasks = WeldingPromptBuilder(tuple(prompt_fields)).complementary_data(batch)["task"]
    tasks = [tasks] if isinstance(tasks, str) else tasks
    if drop_state is None:
        drop_state = np.zeros(len(state), dtype=bool)
    tokens, token_masks = zip(
        *(
            tokenizer.tokenize(task, None if dropped else row, use_discrete_state_format=True)
            for task, row, dropped in zip(tasks, normalized_state, drop_state, strict=True)
        ),
        strict=True,
    )
    images = {}
    for source, target in zip(CAMERA_KEYS, ("base_0_rgb", "left_wrist_0_rgb"), strict=True):
        image = resize_images_cpu(batch[source]).numpy().transpose(0, 2, 3, 1)
        images[target] = np.ascontiguousarray(image * 2 - 1, dtype=np.float32)
    images["right_wrist_0_rgb"] = np.zeros_like(images["left_wrist_0_rgb"])
    masks = {key: np.full(len(state), key != "right_wrist_0_rgb", dtype=bool) for key in images}
    observation = Observation(
        images=images,
        image_masks=masks,
        state=np.pad(normalized_state, ((0, 0), (0, 19))),
        tokenized_prompt=np.asarray(tokens, dtype=np.int32),
        tokenized_prompt_mask=np.asarray(token_masks, dtype=bool),
    )
    if "action" not in batch:
        return observation, None, None
    actions = numpy_value(batch["action"]).astype(np.float32)
    if actions.ndim == 2:
        actions = actions[None]
    relative = relative_ee_actions_from_absolute(actions, state[:, 6:9], state[:, 9:13])
    actions = np.pad(normalize(relative, stats["action"]), ((0, 0), (0, 0), (0, 23)))
    padding = numpy_value(batch.get("action_is_pad", np.zeros(actions.shape[:2], dtype=bool)))
    valid = np.broadcast_to(
        ~padding.astype(bool).reshape(actions.shape[:2])[..., None], actions.shape
    )
    valid = valid & (np.arange(32) < 9)
    return observation, actions, valid
