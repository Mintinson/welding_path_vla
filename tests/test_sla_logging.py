"""使用固定时钟验证 ETA 不包含首次编译，并正确覆盖恢复及验证保存成本。"""

import logging
import time

from welding_path_vla.policies.sla.logging import TrainingProgress, duration, phase, training_log


def test_eta_excludes_compilation_and_accounts_for_io(monkeypatch):
    """首次编译不能污染速度，验证保存开销在实测后计入剩余时间。"""
    monkeypatch.setattr(time, "perf_counter", lambda: 50)
    progress = TrainingProgress(10, 0, 8, 80, 5, 5, 0)
    first = progress.record(1, 1000, 1, 999)
    assert first["eta_s"] is None
    steady = progress.record(2, 2, 0.4, 1.6)
    assert steady["eta_s"] == 16
    assert steady["samples_per_s"] == 4
    assert steady["epoch"] == 0.2
    assert not steady["eta_includes_io"]
    measured = progress.record(5, 2, 0.4, 1.6, eval_s=4, save_s=6)
    assert measured["eta_s"] == 20
    assert measured["eta_includes_io"]
    assert measured["elapsed_s"] == 50
    assert measured["estimated_finish_at"] is not None
    assert progress.record(10, 2, 0.4, 1.6)["eta_s"] == 0


def test_resumed_eta_only_uses_remaining_updates():
    """恢复进程首步重新编译时不计入步速，也不外推已经完成的步数。"""
    progress = TrainingProgress(100, 90, 32, 320, 0, 100, time.perf_counter())
    assert progress.record(91, 500, 1, 499)["eta_s"] is None
    assert progress.record(92, 3, 1, 2)["eta_s"] == 24
    assert duration(None) == "pending"


def test_eta_counts_final_checkpoint_outside_save_interval():
    """总步数不整除保存间隔时，不能漏掉最后一步的额外 checkpoint。"""
    progress = TrainingProgress(11, 0, 1, 11, 0, 5, time.perf_counter())
    progress.record(1, 100, 0, 100)
    progress.record(2, 1, 0, 1)
    assert progress.record(5, 1, 0, 1, save_s=4)["eta_s"] == 14


def test_training_log_appends_and_restores_handlers(tmp_path, capsys):
    """控制台与文件同时可见阶段信息，恢复追加且不泄漏 root logger handlers。"""
    root = logging.getLogger()
    previous = root.handlers[:]
    path = tmp_path / "train.log"
    for run in range(2):
        with training_log(path), phase("Test phase"):
            assert root.getEffectiveLevel() == logging.INFO
            logging.info("run:%d", run)
            assert root.handlers[0].formatter.format.__name__ == "custom_format"
    contents = path.read_text()
    assert "run:0" in contents and "run:1" in contents
    assert "Test phase: completed" in contents and "elapsed:" in contents
    assert "run:1" in capsys.readouterr().err
    assert root.handlers == previous


def test_progress_uses_native_lerobot_window_format(tmp_path):
    """直接验证缩写、窗口平均、字段顺序以及英语日志，防止再次自定义输出。"""
    progress = TrainingProgress(30000, 2000, 32, 100000, 0, 5000, time.perf_counter(), episodes=100)
    record = None
    for step, loss in ((2001, 1.0), (2002, 3.0)):
        record = {
            "step": step,
            "loss": loss,
            "grad_norm": 0.5,
            "learning_rate": 1e-4,
            "gpu_mem_gb": 12.5,
        }
        record.update(progress.record(step, 2, 0.1, 1.9))
        progress.track(record)
    path = tmp_path / "native.log"
    with training_log(path):
        progress.log(record)
    text = path.read_text()
    assert "step:2K smpl:64K ep:64 epch:0.64 loss:2.000" in text
    assert "updt_s:1.900 data_s:0.100" in text
    assert "mem_gb:12.50" in text and "ETA:" in text
