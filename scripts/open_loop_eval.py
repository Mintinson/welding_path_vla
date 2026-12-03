#!/usr/bin/env python3
"""复用真机推理链路在 LeRobot 数据集上执行固定步长开环推理与诊断。"""

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from common import cli, output_json

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.open_loop import (
    OpenLoopMode,
    OpenLoopOptions,
    run_open_loop_evaluation,
)
from welding_path_vla.policies.open_loop_plot import show_open_loop_plots


@dataclass
class OpenLoopArguments(AppConfig):
    """开环推理诊断入口参数。

    Attributes:
        dataset_root: LeRobot 数据集本地目录；未传时回退到 ``training.dataset_root``。
        dataset_repo_id: 数据集标识；未传时回退到 ``training.dataset_repo_id`` 或目录名。
        checkpoint: 策略模型目录；未传时回退到 ``policy.checkpoint``。
        episodes: 指定评估的 episode 编号列表；为 ``None`` 时按 ``max_episodes`` 取前若干条。
        max_episodes: 未指定 ``episodes`` 时默认评估的 episode 数量上限。
        stride: 每隔多少动作步重新输入数据集观测并推理；为 ``None`` 时复用策略 ``action_steps``。
        mode: 推理模式，``sync`` 对应同步换块，``rtc`` 对应 SE(3) 前缀重锚定与队列融合。
        rtc_delay: RTC 模式下模拟的推理延迟步数。
        execution_horizon: RTC 前缀引导窗口长度（步数）。
        max_guidance_weight: RTC 引导梯度权重上限。
        prefix_attention_schedule: RTC 前缀衰减策略（``EXP``/``LINEAR``/``ZEROS``/``ONES``）。
        task_override: 可选任务文本覆盖；默认读取数据集帧自带 ``task``。
        direction_override: 可选方向条件覆盖（``forward``/``reverse``）；
            默认读取数据集 ``task.direction``。
        seed: 可选随机种子，便于固定 Flow 采样噪声做对照实验。
        output: 可选 JSON 报告保存路径；未传时打印到终端。
        output_dir: 可选目录，保存每条 episode 的 ``.npz`` 轨迹、3D 对比图与完整 JSON 报告。
        plot: 是否可视化 3D 轨迹；未指定 ``output_dir`` 时直接弹出交互窗格。
    """

    dataset_root: Path | None = None
    dataset_repo_id: str | None = None
    checkpoint: str | None = None
    episodes: list[int] | None = None
    max_episodes: int = 3
    stride: int | None = None
    mode: str = "sync"
    rtc_delay: int = 0
    execution_horizon: int = 12
    max_guidance_weight: float = 10.0
    prefix_attention_schedule: str = "EXP"
    task_override: str | None = None
    direction_override: str | None = None
    seed: int | None = 0
    output: Path | None = None
    output_dir: Path | None = None
    plot: bool = True


@cli
def main(config: OpenLoopArguments) -> None:
    """加载配置与模型，执行开环轨迹推理并输出诊断 JSON。"""
    checkpoint = config.checkpoint or config.policy.checkpoint
    if not checkpoint:
        raise ValueError("需要提供 --checkpoint 或在配置中设置 policy.checkpoint")
    dataset_root = config.dataset_root or (
        Path(config.training.dataset_root) if config.training.dataset_root else None
    )
    if dataset_root is None:
        raise ValueError("需要提供 --dataset_root 或在配置中设置 training.dataset_root")
    dataset_repo_id = config.dataset_repo_id or config.training.dataset_repo_id

    if config.mode not in ("sync", "rtc"):
        raise ValueError(f"不支持的推理模式: {config.mode}, 仅支持 sync 或 rtc")

    options = OpenLoopOptions(
        dataset_root=dataset_root,
        dataset_repo_id=dataset_repo_id,
        episodes=config.episodes,
        max_episodes=config.max_episodes,
        stride=config.stride,
        action_stride=config.policy.action_stride,
        mode=cast(OpenLoopMode, config.mode),
        rtc_delay=config.rtc_delay,
        execution_horizon=config.execution_horizon,
        max_guidance_weight=config.max_guidance_weight,
        prefix_attention_schedule=config.prefix_attention_schedule,
        task_override=config.task_override,
        direction_override=config.direction_override,
        seed=config.seed,
        video_backend=config.training.video_backend,
        output_dir=config.output_dir,
        plot=config.plot,
    )
    report = run_open_loop_evaluation(config, checkpoint, options, show_plots=False)
    output_json(report.as_dict(), config.output)
    if options.plot and options.output_dir is None:
        show_open_loop_plots()


if __name__ == "__main__":
    main()
