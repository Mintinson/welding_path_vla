#!/usr/bin/env python3
"""从 VLA-Adapter Flow 的 LoRA checkpoint 派生零初始化旁路续训目录。"""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from welding_path_vla.policies.checkpoint import resolve_checkpoint


def initialize(source: Path, output_dir: Path) -> Path:
    """复制模型与训练状态，仅为旁路增加权重和 AdamW 参数登记。

    Args:
        source: LeRobot checkpoint 步数目录或其 pretrained_model 子目录。
        output_dir: 新实验目录。

    Returns:
        可通过 checkpoints/last 恢复的新 checkpoint 目录。
    """
    model = resolve_checkpoint(source)
    state = model.parent / "training_state"
    config = json.loads((model / "config.json").read_text())
    if config["type"] != "vla_adapter" or config["action_head"] != "flow_matching":
        raise ValueError("source must be a VLA-Adapter Flow checkpoint")
    if not config["use_peft"] or config.get("flow_input_skip", False):
        raise ValueError("source must be a LoRA checkpoint with flow_input_skip disabled")
    if output_dir.exists():
        raise FileExistsError(output_dir)

    groups_file = "optimizer_param_groups.json"
    groups = json.loads((state / groups_file).read_text())
    if len(groups) != 1 or groups[0]["params"] != list(range(len(groups[0]["params"]))):
        raise ValueError("source must use the standard single-group AdamW optimizer")
    # 旁路是最后注册的可训练参数。AdamW 会在第一次 update 时初始化它的状态。
    groups[0]["params"].append(len(groups[0]["params"]))
    adapter = json.loads((model / "adapter_config.json").read_text())
    adapter["modules_to_save"].append("model.flow_input_skip")
    train = json.loads((model / "train_config.json").read_text())
    train["policy"]["flow_input_skip"] = config["flow_input_skip"] = True
    train["output_dir"] = str(output_dir)
    train["checkpoint_path"] = None
    train["wandb"]["run_id"] = None

    weights_file = "adapter_model.safetensors"
    weights = load_file(model / weights_file)
    suffix = "flow_output.1.weight"
    output_weight = next(key for key in weights if key.endswith(suffix))
    action_dim = weights[output_weight].shape[0]
    weights[output_weight.removesuffix(suffix) + "flow_input_skip.weight"] = torch.zeros(
        action_dim, action_dim, dtype=weights[output_weight].dtype
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        run = Path(temporary) / "run"
        checkpoint = run / "checkpoints" / model.parent.name
        target = checkpoint / "pretrained_model"
        shutil.copytree(model, target, ignore=shutil.ignore_patterns(weights_file))
        shutil.copytree(state, checkpoint / "training_state")
        save_file(weights, target / weights_file, metadata={"format": "pt"})
        for path, value in (
            (target / "config.json", config),
            (target / "train_config.json", train),
            (target / "adapter_config.json", adapter),
            (checkpoint / "training_state" / groups_file, groups),
        ):
            path.write_text(json.dumps(value, indent=2) + "\n")
        (checkpoint.parent / "last").symlink_to(checkpoint.name, target_is_directory=True)
        run.rename(output_dir)
    return output_dir / "checkpoints" / checkpoint.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(initialize(args.source, args.output_dir))
