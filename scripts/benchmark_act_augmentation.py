#!/usr/bin/env python3
"""用官方 ACT 训练循环测量增强后端；每次调用运行一个独立实验。

所有模式保持模型、数据、精度和采样种子相同。预热与首次编译单独记录，
稳态计时包含取 batch、设备传输、增强、预处理、前后向及优化器更新。
短跑的留出 loss 仅用于数值检查，不能代替收敛或闭环性能评估。
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import time
from dataclasses import asdict, replace
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psutil
import torch

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.spec import ACT


def process_cpu_times() -> dict[int, float]:
    """读取主进程和存活 DataLoader worker 的累计 CPU 秒数。

    Returns:
        PID 到 user+system CPU 时间的映射；只在预热结束和测量结束读取。
    """
    process = psutil.Process()
    result = {}
    for child in [process, *process.children(recursive=True)]:
        try:
            usage = child.cpu_times()
            result[child.pid] = usage.user + usage.system
        except psutil.NoSuchProcess:
            continue
    return result


def arguments() -> argparse.Namespace:
    """解析单次实验设置，避免把性能测试选项引入产品训练配置。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["none", "cpu", "gpu", "gpu_compile"], required=True)
    parser.add_argument("--dataset-root", default="datasets/weldpath_lerobot_relative_small")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=40, help="预热后计入统计的 optimizer step 数")
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4, help="固定主进程 PyTorch CPU 线程数")
    return parser.parse_args()


def main() -> None:
    """运行一次实验并保存逐 step 原始数据、配置和汇总结果。"""
    args = arguments()
    torch.set_num_threads(args.threads)
    app = AppConfig.load("configs/act.yaml")
    # ACT 不消费语言；避免旧数据缺少结构化 prompt 列影响这次性能比较。
    policy = replace(app.policy, welding_prompt_fields=[])
    total_steps = args.warmup + args.steps
    training = replace(
        app.training,
        dataset_repo_id="local/act_gpu_benchmark",
        dataset_root=str(Path(args.dataset_root).resolve()),
        output_dir=str(args.output_dir.resolve()),
        batch_size=args.batch_size,
        num_workers=args.workers,
        steps=total_steps,
        seed=args.seed,
        resume=False,
        image_aug=args.mode != "none",
        image_aug_backend="gpu" if args.mode.startswith("gpu") else "dataloader",
        image_aug_gpu_compile=args.mode == "gpu_compile",
        image_aug_gpu_chunk_size=args.chunk_size,
        wandb=False,
        log_freq=0,
        eval_steps=total_steps if args.eval_samples else 0,
        max_eval_samples=args.eval_samples,
    )
    train_module = import_module("lerobot.scripts.lerobot_train")
    project_training = import_module("welding_path_vla.policies.lerobot_training")
    original_config = project_training.make_train_config
    original_cycle = train_module.cycle
    original_update = train_module.update_policy
    rows = []
    timing = {}
    cpu_start = {}
    cpu_end = {}

    def benchmark_config(*parameters, **kwargs):
        """保留官方训练配置，只关闭测量无关的模型 checkpoint 写盘。"""
        config = original_config(*parameters, **kwargs)
        config.save_checkpoint = False
        return config

    def measured_cycle(loader):
        """GPU 适配器会包装此迭代器，起点因此位于增强与数据读取之前。"""
        nonlocal cpu_start
        iterator = original_cycle(loader)
        while True:
            if len(rows) == args.warmup:
                cpu_start = process_cpu_times()
            torch.cuda.reset_peak_memory_stats()
            timing["start"] = time.perf_counter()
            batch = next(iterator)
            timing["loader_ready"] = time.perf_counter()
            yield batch

    def measured_update(*parameters, **kwargs):
        """用 CUDA 同步界定预处理和更新，避免把异步提交时间当执行时间。

        官方 update_policy 会重置显存峰值，所以先保存预处理阶段的峰值。
        两次边界同步可能改变重叠，报告中的吞吐量明确属于同步计时协议。
        """
        nonlocal cpu_end
        torch.cuda.synchronize()
        prepared = time.perf_counter()
        preparation_peak = torch.cuda.max_memory_allocated()
        preparation_reserved = torch.cuda.max_memory_reserved()
        tracker, output = original_update(*parameters, **kwargs)
        torch.cuda.synchronize()
        finished = time.perf_counter()
        rows.append(
            {
                "step": len(rows),
                "step_s": finished - timing["start"],
                "loader_wait_s": timing["loader_ready"] - timing["start"],
                "preparation_s": prepared - timing["start"],
                "update_s": finished - prepared,
                "loss": tracker.loss.val,
                "grad_norm": tracker.grad_norm.val,
                "peak_allocated_bytes": max(preparation_peak, torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": max(preparation_reserved, torch.cuda.max_memory_reserved()),
            }
        )
        if len(rows) == total_steps:
            cpu_end = process_cpu_times()
        return tracker, output

    started = time.perf_counter()
    try:
        with (
            patch.object(project_training, "make_train_config", benchmark_config),
            patch.object(train_module, "cycle", measured_cycle),
            patch.object(train_module, "update_policy", measured_update),
        ):
            project_training.train(policy, training, ACT)
        steady = rows[args.warmup :]
        duration = sum(row["step_s"] for row in steady)
        cpu_seconds = sum(value - cpu_start.get(pid, 0) for pid, value in cpu_end.items())
        log = (args.output_dir / "train.log").read_text()
        evaluation = re.findall(r"eval_loss=([\d.eE+-]+)", log)
        summary = {
            "status": "ok",
            "mode": args.mode,
            "batch_size": args.batch_size,
            "workers": args.workers,
            "seed": args.seed,
            "measured_steps": len(steady),
            "samples_per_s": args.batch_size * len(steady) / duration,
            "step_mean_ms": duration * 1000 / len(steady),
            "step_p50_ms": float(np.percentile([row["step_s"] for row in steady], 50) * 1000),
            "step_p95_ms": float(np.percentile([row["step_s"] for row in steady], 95) * 1000),
            "loader_wait_mean_ms": float(np.mean([row["loader_wait_s"] for row in steady]) * 1000),
            "preparation_mean_ms": float(np.mean([row["preparation_s"] for row in steady]) * 1000),
            "update_mean_ms": float(np.mean([row["update_s"] for row in steady]) * 1000),
            "cpu_core_equivalents": cpu_seconds / duration,
            "peak_allocated_gib": max(row["peak_allocated_bytes"] for row in steady) / 1024**3,
            "peak_reserved_gib": max(row["peak_reserved_bytes"] for row in steady) / 1024**3,
            "first_step_s": rows[0]["step_s"],
            "warmup_s": sum(row["step_s"] for row in rows[: args.warmup]),
            "wall_s": time.perf_counter() - started,
            "eval_loss": float(evaluation[-1]) if evaluation else None,
            "all_losses_finite": all(np.isfinite(row["loss"]) for row in rows),
        }
    except torch.OutOfMemoryError as error:
        summary = {"status": "oom", "mode": args.mode, "error": str(error)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "summary": summary,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "policy": asdict(policy),
        "training": asdict(training),
        "environment": {
            "gpu": torch.cuda.get_device_name(),
            "python": platform.python_version(),
            "versions": {name: version(name) for name in ["torch", "torchvision", "lerobot"]},
        },
        "measurement": "CUDA synchronized preparation/update boundaries; excludes eval/checkpoint",
        "rows": rows,
    }
    (args.output_dir / "benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
