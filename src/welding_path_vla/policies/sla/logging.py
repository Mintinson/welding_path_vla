"""SLA 的阶段日志和排除首次编译的训练时间估计。"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timedelta
from statistics import mean


@contextmanager
def training_log(path):
    """复用 LeRobot 格式同步输出控制台与 train.log，退出时恢复原 handlers。"""
    from lerobot.utils.utils import init_logging

    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    init_logging(log_file=path, file_level="INFO")
    # LeRobot 默认把 root 设为 NOTSET，会触发 JAX 自带 handler 输出大量 DEBUG。
    root.setLevel(logging.INFO)
    try:
        yield
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers[:] = handlers
        root.setLevel(level)


def duration(seconds):
    """把秒转换为易读时长；未形成稳定速度时明确显示待估算。"""
    return "pending" if seconds is None else str(timedelta(seconds=round(seconds)))


@contextmanager
def phase(name):
    """记录阶段起止与实际耗时，长阶段每30秒报告一次仍在执行。"""
    start = time.perf_counter()
    stopped = threading.Event()

    def heartbeat():
        while not stopped.wait(30):
            logging.info("%s: running elapsed:%s", name, duration(time.perf_counter() - start))

    logging.info("%s: started", name)
    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    try:
        yield
    except BaseException:
        logging.error("%s: interrupted elapsed:%s", name, duration(time.perf_counter() - start))
        raise
    else:
        logging.info("%s: completed elapsed:%s", name, duration(time.perf_counter() - start))
    finally:
        stopped.set()
        worker.join()


class TrainingProgress:
    """基于最近20个稳定优化步估算剩余时间，单独计入验证与保存成本。

    Args:
        total: 本次实验计划的总优化步数。
        start: 从 checkpoint 恢复的步数。
        batch_size: 每个优化步包含梯度累积在内的全局样本数。
        frames: 训练集帧数，用于计算采样遍历次数；未知时为零。
        eval_freq: 验证间隔，零表示不验证。
        save_freq: checkpoint 保存间隔。
        started_at: 本次进程开始初始化的单调时钟时间。
    """

    def __init__(
        self, total, start, batch_size, frames, eval_freq, save_freq, started_at, episodes=1
    ):
        from lerobot.utils.logging_utils import AverageMeter, MetricsTracker

        self.total, self.start, self.batch_size, self.frames = total, start, batch_size, frames
        self.eval_freq, self.save_freq, self.started_at = eval_freq, save_freq, started_at
        self.steps = deque(maxlen=20)
        self.evaluations = deque(maxlen=3)
        self.saves = deque(maxlen=3)
        self.tracker = MetricsTracker(
            batch_size,
            frames or 1,
            episodes or 1,
            {
                "loss": AverageMeter("loss", ":.3f"),
                "grad_norm": AverageMeter("grdn", ":.3f"),
                "learning_rate": AverageMeter("lr", ":0.1e"),
                "update_s": AverageMeter("updt_s", ":.3f"),
                "data_s": AverageMeter("data_s", ":.3f"),
                "samples_per_s": AverageMeter("smp/s", ":.0f"),
                "gpu_mem_gb": AverageMeter("mem_gb", ":.2f"),
            },
            initial_step=start,
        )

    def record(self, step, step_s, data_s, update_s, eval_s=None, save_s=None):
        """记录同步后的计时；本次进程首步含编译，不参与后续速度外推。"""
        if step > self.start + 1:
            self.steps.append(step_s)
        if eval_s is not None:
            self.evaluations.append(eval_s)
        if save_s is not None:
            self.saves.append(save_s)
        remaining = self.total - step
        validations = self.total // self.eval_freq - step // self.eval_freq if self.eval_freq else 0
        saves = self.total // self.save_freq - step // self.save_freq
        saves += int(self.total % self.save_freq != 0 and remaining > 0)
        complete_io = (not validations or bool(self.evaluations)) and (
            not saves or bool(self.saves)
        )
        eta = mean(self.steps) * remaining if self.steps else None
        if remaining == 0:
            eta = 0.0
        if eta is not None:
            eta += validations * (mean(self.evaluations) if self.evaluations else 0)
            eta += saves * (mean(self.saves) if self.saves else 0)
        return {
            "step_s": step_s,
            "data_s": data_s,
            "update_s": update_s,
            "elapsed_s": time.perf_counter() - self.started_at,
            "samples": step * self.batch_size,
            "epoch": step * self.batch_size / self.frames if self.frames else None,
            "samples_per_s": self.batch_size / mean(self.steps) if self.steps else None,
            "eta_s": eta,
            "eta_includes_io": complete_io,
            "estimated_finish_at": (
                datetime.now().astimezone() + timedelta(seconds=eta)
            ).isoformat()
            if eta is not None
            else None,
        }

    def track(self, record):
        """逐步累积 LeRobot 原生窗口指标，避免只显示最后一个 batch 的数值。"""
        self.tracker.step()
        for key in self.tracker.metrics:
            value = record.get(key)
            if value is not None:
                setattr(self.tracker, key, value)

    def log(self, record):
        """直接使用 LeRobot MetricsTracker 的格式、缩写和窗口平均值。"""
        logging.info(
            "%s elapsed:%s ETA:%s%s",
            self.tracker,
            duration(record["elapsed_s"]),
            duration(record["eta_s"]),
            " (validation/checkpoint overhead pending)" if not record["eta_includes_io"] else "",
        )
        self.tracker.reset_averages()
        if "eval_loss" in record:
            logging.info(
                "Evaluation step:%d loss:%.6f eval_s:%.3f",
                record["step"],
                record["eval_loss"],
                record["eval_s"],
            )
