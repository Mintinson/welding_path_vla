#!/usr/bin/env python3
"""将已采集的高频真机 LeRobot 数据集离线重采样为目标控制频率并校验质量。"""

from dataclasses import dataclass
from pathlib import Path

from common import cli, output_json

from welding_path_vla.dataset.resample_real import resample_real_dataset


@dataclass
class ResampleRealConfig:
    """真机数据集离线降频转换参数。

    Attributes:
        source: 源真机 LeRobot 数据集目录（例如 30 Hz 数据集）。
        output: 目标新数据集目录，必须尚不存在。
        target_fps: 目标控制频率（Hz），默认 20。
        repo_id: LeRobot 数据集标识，默认与真机录制配置一致。
        encoder_threads: 每路流式视频编码器使用的线程数。
        encoder_queue_maxsize: 流式编码帧队列上限。
        image_writer_threads: 图像写入线程数。
        require_task_labels: 是否要求包含 ``task.direction`` 标签。
    """

    source: Path = Path("datasets/real/elfin_welding_pipe_top_v2")
    output: Path = Path("datasets/real/elfin_welding_pipe_top_v3")
    target_fps: int = 20
    repo_id: str = "huayan/elfin_welding_path_v1"
    encoder_threads: int = 4
    encoder_queue_maxsize: int = 30
    image_writer_threads: int = 8
    require_task_labels: bool = True


@cli
def main(config: ResampleRealConfig) -> None:
    """执行离线重采样、生成真机契约文件并输出格式与质量校验报告。"""
    report = resample_real_dataset(
        source_root=config.source,
        output_root=config.output,
        target_fps=config.target_fps,
        repo_id=config.repo_id,
        encoder_threads=config.encoder_threads,
        encoder_queue_maxsize=config.encoder_queue_maxsize,
        image_writer_threads=config.image_writer_threads,
        require_task_labels=config.require_task_labels,
    )
    output_json(report)


if __name__ == "__main__":
    main()
