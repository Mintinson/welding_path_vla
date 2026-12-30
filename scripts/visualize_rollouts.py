#!/usr/bin/env python3
"""从已保存的 rollout.npz 离线高保真还原双相机预览视频与轨迹诊断总览图。"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from common import cli, output_json

os.environ.setdefault("MUJOCO_GL", "egl")

from welding_path_vla.evaluation.rollout_visualizer import reconstruct_rollout_visualizations


@dataclass
class VisualizeRolloutsConfig:
    """离线 rollout 可视化还原 CLI 配置。

    Attributes:
        root: rollout 根目录，可指向整套 suite、单个 Tier（如 ``T0/smolvla_sim_all_v3/...``）、
            单个任务目录或单条 ``episode_XXXXXX`` 目录。
        output_dir: 可选独立输出目录；为 ``None`` 时将视频原地写回各 ``episode_XXXXXX/``，
            总览图写入 ``{root}/visualizations/``。
        layout: 视频布局；``side_by_side`` 输出单文件双画面+HUD ``preview.mp4``，
            ``split`` 分别输出 ``global.mp4`` 与 ``wrist.mp4``。
        stride: 抽帧步长（默认 ``2``，20 Hz 回合输出 10 Hz 流畅预览，速度与体积翻倍优化；
            设为 ``1`` 输出原帧率）。
        only_failed: 是否只还原未达到精焊主标准（``success=false``）的回合。
        tasks: 可选任务过滤列表（如 ``'["pipe_top","path_plate"]'``）；空列表处理全部任务。
        episodes: 可选回合编号过滤列表（如 ``'[0,3]'``）；空列表处理全部回合。
        skip_existing: 目标视频已存在时是否跳过重复渲染。
        render_videos: 是否渲染 MP4 视频。
        render_plots: 是否生成按任务汇总的轨迹与误差曲线诊断总览 PNG。
        workers: 按任务并行的渲染进程数（默认 ``2``，4 个任务最高可设 ``4``）。
    """

    root: Path
    output_dir: Path | None = None
    layout: str = "side_by_side"
    stride: int = 2
    only_failed: bool = False
    tasks: list[str] = field(default_factory=list)
    episodes: list[int] = field(default_factory=list)
    skip_existing: bool = True
    render_videos: bool = True
    render_plots: bool = True
    workers: int = 2


@cli
def main(config: VisualizeRolloutsConfig) -> None:
    """执行离线视频还原与轨迹诊断图生成并输出 JSON 汇总。"""
    report = reconstruct_rollout_visualizations(
        config.root,
        output_dir=config.output_dir,
        layout=config.layout,
        stride=config.stride,
        only_failed=config.only_failed,
        tasks=config.tasks or None,
        episodes=config.episodes or None,
        skip_existing=config.skip_existing,
        render_videos=config.render_videos,
        render_plots=config.render_plots,
        workers=config.workers,
    )
    output_json(report.as_dict())


if __name__ == "__main__":
    main()
