#!/usr/bin/env python3
"""运行分层 Sim2Real 闭环评测套件（T0/T1/T2/T3）与真机跟踪段开环锚点校准。"""

import os

from common import cli, output_json

os.environ.setdefault("MUJOCO_GL", "egl")

from welding_path_vla.evaluation.sim2real_suite import Sim2RealSuiteConfig, run_sim2real_suite


@cli
def main(config: Sim2RealSuiteConfig) -> None:
    """加载一次模型并顺序执行所选分层仿真与真机开环锚点评测。"""
    output_json(run_sim2real_suite(config))


if __name__ == "__main__":
    main()
