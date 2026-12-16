#!/usr/bin/env python3
"""独立真机评测。无推理包时评测同一推理路径下的冻结基座。"""

from dataclasses import dataclass, replace

from common import cli

from welding_path_vla.rl.config import FlexRLTRealConfig
from welding_path_vla.rl.networks import FlexRLTAgent
from welding_path_vla.rl.real_run import run_inference


@dataclass
class EvaluationConfig(FlexRLTRealConfig):
    """评测只允许从命令行提供本次工位、执行授权和外部评分文件。"""

    flexrlt_checkpoint: str | None = None
    output_dir: str = "outputs/flexrlt/evaluation"
    confirm_before_episode: bool = True


@cli
def main(config: EvaluationConfig) -> None:
    agent = None
    if config.flexrlt_checkpoint:
        agent = FlexRLTAgent.load_actor(config.flexrlt_checkpoint, config.device)
        fields = [
            "host",
            "execute",
            "workcell_path",
            "reference_seam_path",
            "output_dir",
            "duration_s",
            "eval_episodes",
            "confirm_before_episode",
            "projection_window_mm",
            "seam_mode",
            "completion_tolerance_mm",
            "orientation_tolerance_deg",
        ]
        config = replace(agent.config, **{k: getattr(config, k) for k in fields})
    run_inference(config, agent, evaluate=True)


if __name__ == "__main__":
    main()
