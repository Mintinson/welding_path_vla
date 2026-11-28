"""在 LeRobot 0.6 的训练迭代器中接入 GPU 增强，保留原有评估与部署流程。"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from accelerate import PartialState

from welding_path_vla.core.config import TrainingConfig
from welding_path_vla.policies.checkpoint import find_resume_checkpoint
from welding_path_vla.policies.color_transforms import BatchedColorTransforms


class TrainingImageAugmenter:
    """按全局训练 step 与 rank 采样，恢复训练无需另外保存 RNG 状态。

    Args:
        transform: 批量颜色增强算子。
        image_keys: 数据集的 RGB 相机键；不包含深度图或 padding mask。
        state: Accelerate 的设备与进程状态。
        seed: 实验种子。
        start_step: 已完成的训练更新数。
    """

    def __init__(
        self,
        transform: BatchedColorTransforms,
        image_keys: list[str],
        state: Any,
        seed: int,
        start_step: int = 0,
    ) -> None:
        self.transform = transform
        self.image_keys = image_keys
        self.device = state.device
        self.rank = state.process_index
        self.world_size = state.num_processes
        self.seed = seed
        self.step = start_step
        self.generator = torch.Generator(device=self.device)

    @torch.no_grad()
    def __call__(self, batch: dict[str, Any]) -> dict[str, Any]:
        """只替换 RGB 图像；动作、状态、任务和自定义列保留原对象。"""
        self.generator.manual_seed((self.seed + self.step * self.world_size + self.rank) % (2**63))
        result = dict(batch)
        for key in self.image_keys:
            if key in result:
                images = result[key].to(self.device, non_blocking=self.device.type == "cuda")
                result[key] = self.transform(images, generator=self.generator)
        self.step += 1
        return result


@contextmanager
def gpu_image_augmentation(training: TrainingConfig, transform_config: Any) -> Iterator[None]:
    """仅包装官方训练 batch 来源，并在正常或异常退出时恢复原函数。

    LeRobot 0.6 只有训练集使用 cycle；留出集独立迭代。增强发生在原有
    uint8 转换、归一化与 ROI 裁剪之前，不写入保存的 policy processor。

    Args:
        training: 项目训练设置；默认 CPU 路径与关闭增强时不作修改。
        transform_config: 现有四种颜色增强的参数配置。
    """
    if not training.image_aug or training.image_aug_backend != "gpu":
        yield
        return
    train_module = import_module("lerobot.scripts.lerobot_train")
    original_cycle = train_module.cycle

    def augmented_cycle(loader: Any) -> Iterator[dict[str, Any]]:
        """在官方配置校验之后创建增强器和实验元数据。"""
        state = PartialState()
        meta = loader.dataset.meta
        image_keys = [key for key in meta.camera_keys if key not in meta.depth_keys]
        start_step = find_resume_checkpoint(training.output_dir).step if training.resume else 0
        augmenter = TrainingImageAugmenter(
            BatchedColorTransforms(
                transform_config,
                chunk_size=training.image_aug_gpu_chunk_size,
                compile_model=training.image_aug_gpu_compile,
            ),
            image_keys,
            state,
            training.seed,
            start_step,
        )
        if state.is_main_process:
            settings = {
                "backend": "gpu",
                "source": "huggingface/lerobot v0.7.0 (410c095), color transforms only",
                "transforms": asdict(transform_config),
                "compile": training.image_aug_gpu_compile,
                "chunk_size": training.image_aug_gpu_chunk_size,
                "camera_keys": image_keys,
                "camera_parameters": "independent; history frames share photometric parameters",
                "seed": training.seed,
                "seed_formula": "(seed + global_step * world_size + rank) % 2**63",
                "world_size": state.num_processes,
                "start_step": start_step,
            }
            path = Path(training.output_dir) / "image_augmentation.json"
            path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
            logging.info("GPU image augmentation on %s for %s", state.device, image_keys)
        for batch in original_cycle(loader):
            yield augmenter(batch)

    train_module.cycle = augmented_cycle
    try:
        yield
    finally:
        train_module.cycle = original_cycle
