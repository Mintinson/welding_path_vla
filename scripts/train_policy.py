#!/usr/bin/env python3
"""根据统一 YAML 启动 LeRobot 策略训练。"""

from dataclasses import dataclass

from common import cli, output_json

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.training import TrainingRequest


@dataclass
class TrainArguments(AppConfig):
    """策略配置和非破坏性预览开关。"""

    dry_run: bool = False
    # 只覆盖历史分支的指定字段，保留 YAML 中的视觉、动作和优化器参数。
    use_state_history: bool | None = None
    state_history_dropout: float | None = None


@cli
def main(config: TrainArguments) -> None:
    """预览训练计划或启动训练。"""
    for name in ("use_state_history", "state_history_dropout"):
        value = getattr(config, name)
        if value is not None:
            if config.training.resume:
                raise ValueError("Resume restores state history settings from the checkpoint")
            config.policy.parameters[name] = value
    request = TrainingRequest(config.policy, config.training)
    if config.dry_run:
        output_json(request.plan())
        return
    print(f"training output: {request.run()}")


if __name__ == "__main__":
    main()
