# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
"""从 LeRobot v0.7.0 移植的逐样本批量颜色增强。

来源：huggingface/lerobot，v0.7.0（410c095），transforms/transforms.py。
保留上游颜色计算，只支持本项目固定顺序的四种增强；不依赖新版 LeRobot。
uint8 图像只在全部增强完成后取整，因此与旧 CPU 路径的逐次取整略有差异。
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


def rgb_to_grayscale(frames: Tensor) -> Tensor:
    """按 torchvision 的通道权重生成灰度图，保留通道维。"""
    red, green, blue = frames.unbind(dim=-3)
    return (red * 0.2989 + green * 0.587 + blue * 0.114).unsqueeze(-3)


def rgb_to_hsv(frames: Tensor) -> Tensor:
    """将 RGB 转为 HSV；灰度像素的色相和饱和度置零。"""
    red, green, _ = frames.unbind(dim=-3)
    minimum, maximum = torch.aminmax(frames, dim=-3)
    equal = maximum == minimum
    span = maximum - minimum
    ones = torch.ones_like(maximum)
    saturation = span / torch.where(equal, ones, maximum)
    divisor = torch.where(equal, ones, span).unsqueeze(-3)
    red_distance, green_distance, blue_distance = (
        (maximum.unsqueeze(-3) - frames) / divisor
    ).unbind(dim=-3)
    other_than_red = maximum != red
    maximum_is_green = maximum == green
    green_hue = (red_distance + 2.0 - blue_distance) * (maximum_is_green & other_than_red)
    red_hue = (blue_distance - green_distance) * ~other_than_red
    blue_hue = (green_distance + 4.0 - red_distance) * (other_than_red & ~maximum_is_green)
    hue = ((red_hue + green_hue + blue_hue) / 6.0 + 1.0).fmod_(1.0)
    return torch.stack((hue, saturation, maximum), dim=-3)


def hsv_to_rgb(frames: Tensor) -> Tensor:
    """按色相所在的六个区间将 HSV 转回 RGB。"""
    hue, saturation, value = frames.unbind(dim=-3)
    hue6 = hue * 6.0
    sector = torch.floor(hue6)
    fraction = hue6 - sector
    sector = sector.to(torch.int32).remainder_(6)
    product = saturation * fraction
    complement = 1.0 - saturation
    falling = ((1.0 - product) * value).clamp_(0.0, 1.0)
    rising = ((product + complement) * value).clamp_(0.0, 1.0)
    low = (complement * value).clamp_(0.0, 1.0)
    candidates = torch.stack((value, low, falling, rising), dim=-3)
    selection = torch.tensor(
        [[0, 2, 1, 1, 3, 0], [3, 0, 0, 2, 1, 1], [1, 1, 3, 0, 0, 2]],
        dtype=torch.long,
        device=frames.device,
    )
    return candidates.gather(-3, selection[:, sector].moveaxis(0, -3))


class BatchedColorTransforms(nn.Module):
    """独立采样每个样本的颜色参数，同一相机的历史帧共享参数。

    Args:
        config: 现有 LeRobot 配置，仅接受四种颜色增强且全部按固定顺序执行。
        chunk_size: 每次计算的样本数；None 表示整批计算。
        compile_model: 是否编译纯张量计算；随机采样始终在编译函数外执行。
    """

    def __init__(
        self, config: Any, chunk_size: int | None = 32, compile_model: bool = False
    ) -> None:
        super().__init__()
        self.names = ("brightness", "contrast", "saturation", "hue")
        if (
            tuple(config.tfs) != self.names
            or config.max_num_transforms != 4
            or config.random_order
            or any(tf.type != "ColorJitter" or tf.weight <= 0 for tf in config.tfs.values())
        ):
            raise ValueError("GPU augmentation requires the four fixed photometric transforms")
        if chunk_size is not None and chunk_size < 1:
            raise ValueError("chunk_size must be positive or None")
        self.ranges = [config.tfs[name].kwargs[name] for name in self.names]
        self.chunk_size = chunk_size
        self.run_transform = torch.compile(self.transform) if compile_model else self.transform

    def transform(self, frames: Tensor, parameters: Tensor) -> Tensor:
        """对 [B,T,C,H,W] 浮点图像依次执行亮度、对比度、饱和度和色相增强。

        Args:
            frames: 取值在 [0,1] 的图像。
            parameters: [4,B] 参数；每行依次对应一种颜色增强。

        Returns:
            同形状、取值在 [0,1] 的增强图像。
        """
        brightness, contrast, saturation, hue = parameters.unbind()
        frames = (frames * brightness[:, None, None, None, None]).clamp_(0.0, 1.0)
        gray = rgb_to_grayscale(frames) if frames.shape[-3] == 3 else frames
        mean = gray.mean(dim=(-3, -2, -1), keepdim=True)
        factor = contrast[:, None, None, None, None]
        frames = (frames * factor + mean * (1.0 - factor)).clamp_(0.0, 1.0)
        if frames.shape[-3] == 3:
            factor = saturation[:, None, None, None, None]
            frames = (frames * factor + rgb_to_grayscale(frames) * (1.0 - factor)).clamp_(0.0, 1.0)
            hue_channel, saturation_channel, value = rgb_to_hsv(frames).unbind(dim=-3)
            hue_channel = (hue_channel + hue[:, None, None, None]).remainder_(1.0)
            frames = hsv_to_rgb(torch.stack((hue_channel, saturation_channel, value), dim=-3))
        return frames

    def forward(self, images: Tensor, generator: torch.Generator) -> Tensor:
        """增强 BCHW 或 BTCHW 图像，并保持输入形状和 dtype。

        Args:
            images: uint8 [0,255] 或浮点 [0,1] 图像，通道数为 1 或 3。
            generator: 与图像位于同一设备的独立随机数生成器。

        Returns:
            增强图像；分块大小不改变同一随机种子对应的结果。
        """
        if images.ndim not in (4, 5) or images.shape[-3] not in (1, 3):
            raise ValueError("expected BCHW or BTCHW images with 1 or 3 channels")
        if images.dtype != torch.uint8 and not images.is_floating_point():
            raise TypeError("expected uint8 or floating point images")
        frames = images.unsqueeze(1) if images.ndim == 4 else images
        # 在切块之前采样整批参数，使显存调优不改变增强结果。
        parameters = torch.stack(
            [
                torch.empty(frames.shape[0], device=frames.device).uniform_(
                    low, high, generator=generator
                )
                for low, high in self.ranges
            ]
        )
        work = frames.to(torch.float32)
        if images.dtype == torch.uint8:
            work = work / 255.0
        size = self.chunk_size or frames.shape[0]
        if frames.shape[0] <= size:
            result = self.run_transform(work, parameters)
        else:
            result = torch.cat(
                [
                    self.run_transform(
                        work[start : start + size], parameters[:, start : start + size]
                    )
                    for start in range(0, frames.shape[0], size)
                ]
            )
        if images.dtype == torch.uint8:
            result = (result * 255.0).round_().clamp_(0, 255)
        result = result.to(images.dtype)
        return result.squeeze(1) if images.ndim == 4 else result
