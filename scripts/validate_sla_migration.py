#!/usr/bin/env python3
"""在权重和 GPU 依赖就绪后，串行执行 SLA 首期验收并记录状态。"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    """等待完整资产后依次短训、恢复、离线评价和仿真。

    状态及子命令日志写入 outputs/validation，失败时停止后续阶段。
    --wait-manifest 指向 HF 文件清单，仅等待已经授权的下载，不安装依赖。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-manifest", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    output = root / "outputs/validation"
    output.mkdir(parents=True, exist_ok=True)
    status = output / "sla_execution.json"

    def record(stage, **values):
        """将当前阶段原子写入可随时查看的状态文件。"""
        temporary = status.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {"pid": os.getpid(), "stage": stage, "updated_at": time.time(), **values},
                ensure_ascii=False,
                indent=2,
            )
        )
        temporary.replace(status)

    try:
        probe = [
            sys.executable,
            "-c",
            "import jax; assert len(jax.devices('gpu')) >= 2; "
            "assert float((jax.numpy.ones((2,2)) @ jax.numpy.ones((2,2)))[0,0]) == 2",
        ]
        if args.wait_manifest:
            manifest = json.loads(args.wait_manifest.read_text())
            expected = root / "checkpoints/SLA_base"
            deadline = time.monotonic() + 12 * 3600
            while True:
                missing = [
                    row["path"]
                    for row in manifest
                    if not (expected / row["path"]).is_file()
                    or (expected / row["path"]).stat().st_size != row["size"]
                ]
                gpu = subprocess.run(probe, capture_output=True, text=True, timeout=60)
                if not missing and gpu.returncode == 0:
                    break
                record(
                    "waiting_for_assets",
                    missing_weight_files=len(missing),
                    gpu_ready=gpu.returncode == 0,
                    gpu_error=gpu.stderr[-2000:],
                )
                if time.monotonic() > deadline:
                    raise TimeoutError("等待官方权重或 CUDA 依赖超过12小时")
                time.sleep(30)
        else:
            subprocess.run(probe, check=True, timeout=60)
        # 固定场景模式不使用 deployment.episodes；显式保留三条曲板场景。
        from welding_path_vla.core.config import AppConfig
        from welding_path_vla.simulation.evaluation_scenes import load_scene_bank

        deployment = AppConfig.load("configs/deploy/sla_curve_plate.yaml")
        bank = load_scene_bank(deployment.deployment.scene_bank_path)
        bank["scenes"] = [s for s in bank["scenes"] if s["task"]["task_id"] == "curve_plate"][:3]
        smoke_scenes = output / "sla_smoke_scenes.json"
        smoke_scenes.write_text(json.dumps(bank, ensure_ascii=False))
        commands = [
            ("training", ["scripts/train_policy.py", "--config_path=configs/sla_smoke.yaml"]),
            (
                "resume",
                [
                    "scripts/train_policy.py",
                    "--config_path=configs/sla_smoke.yaml",
                    "--training.resume=true",
                ],
            ),
            (
                "offline_evaluation",
                [
                    "scripts/evaluate_policy.py",
                    "--config_path=configs/sla_smoke.yaml",
                    "--policy.checkpoint=outputs/train/sla_curve_plate_smoke",
                    "--output=outputs/validation/sla_offline.json",
                ],
            ),
            (
                "simulation",
                [
                    "scripts/deploy_simulation_policy.py",
                    "--config_path=configs/deploy/sla_curve_plate.yaml",
                    f"--deployment.scene_bank_path={smoke_scenes}",
                ],
            ),
        ]
        for stage, command in commands:
            record(stage, command=command)
            environment = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
            with (output / f"sla_{stage}.log").open("a") as log:
                subprocess.run(
                    [sys.executable, *command],
                    check=True,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        record("complete")
    except Exception as error:
        record("failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
