#!/usr/bin/env python3
"""离线重建未开始在线更新的真机预热回合。复用原始提案和人工 BC，重置双 Q。"""

import argparse
import json
import logging
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from lerobot.utils.utils import init_logging
from train_flexrlt_real import save_training_state, training_label_digest, write_metrics

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.config_files import compose_config
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.runtime import RLReferencePacket
from welding_path_vla.rl.buffer import ChunkReplayBuffer, EpisodeFrame
from welding_path_vla.rl.networks import FlexRLTAgent
from welding_path_vla.rl.real_env import RealWeldingChunkEnv, TerminalKeyMonitor
from welding_path_vla.rl.real_replay import ingest_decisions, score_episode
from welding_path_vla.rl.real_run import base_digest
from welding_path_vla.rl.reference_seam import RealReferenceSeam
from welding_path_vla.rl.session import Decision

logger = logging.getLogger(__name__)


def restore_episode(env, path):
    """按真实回执还原自主段，不重采样基座，也不把人工终点当自主后继。"""
    with np.load(path) as archive:
        data = dict(archive)
    meta = json.loads(str(data["metadata"]))
    if meta["base_digest"] != env.config.base_digest or meta["workcell"] != env.workcell:
        raise ValueError(f"Base or workcell mismatch in {path}")
    env.reason, env.empty_ticks = meta["reason"], meta["empty_ticks"]
    observations = [
        Observation.from_state(t, {}, state, env.app.task, meta["instruction"])
        for t, state in zip(data["timestamps"], data["states"], strict=True)
    ]
    env.frames = [
        EpisodeFrame(
            obs,
            action,
            0.0,
            False,
            False,
            phase in env.config.rl_phases,
            phase=str(phase),
            decision_id=int(origin),
            slot=int(slot),
            submitted=submitted,
            completed=completed,
            partial=bool(partial),
        )
        for obs, action, phase, (origin, slot), (submitted, completed, partial) in zip(
            observations[:-1],
            data["actions"],
            data["phases"],
            data["origins"],
            data["receipts"],
            strict=True,
        )
    ]
    if env.reason == "human_end":
        env.apply_intervention_penalty()
    env.decisions = []
    for (index, delay, consumed), phase, z, state, base, anchor, behavior in zip(
        data["timing"],
        data["decision_phase"],
        data["z_rl"],
        data["proprio"],
        data["base"],
        data["anchors"],
        data["behavior"],
        strict=True,
    ):
        packet = RLReferencePacket(z, state, base, anchor[:3], anchor[3:])
        expected = base[delay : delay + env.config.chunk_len]
        if not np.array_equal(behavior[: len(expected)], expected):
            raise ValueError(f"Expected frozen base decisions in {path}")
        env.decisions.append(
            Decision(int(index), str(phase), packet, expected, int(delay), int(consumed))
        )
    return observations[-1]


def demo_phase(proprio: np.ndarray) -> str:
    """从示范本体的末尾两位阶段编码解析所属公开阶段。"""
    align, track = float(proprio[-2]) > 0.5, float(proprio[-1]) > 0.5
    if align == track:
        raise ValueError(f"Ambiguous demonstration phase bits: {proprio[-2:].tolist()}")
    return "alignment" if align else "tracking"


def rebuild(source: Path, output: Path, mode: str, rl_phases: tuple[str, ...] | None = None):
    """从完整预热快照迁移到新目录，训练与推理均不访问机器人设备。"""
    if output.exists() or source.resolve() in output.resolve().parents:
        raise ValueError("Choose a new output directory outside the source run")
    old, metadata = FlexRLTAgent.load(source / "latest_flexrlt.pt", device="cpu")
    bc = FlexRLTAgent.load_actor(source / "actor_bc.pt", "cpu")
    records = [json.loads(line) for line in (source / "metrics.jsonl").read_text().splitlines()]
    episode = metadata["episode"]
    if (
        not metadata["critic_ready"]
        or len(records) != episode
        or any(
            row.get("stage") != "warmup" or row["episode"] != i for i, row in enumerate(records, 1)
        )
        or any(
            not torch.equal(v, bc.actor.state_dict()[k]) for k, v in old.actor.state_dict().items()
        )
    ):
        raise ValueError("Expected a complete warmup-only run with unchanged BC weights")
    phases = old.config.rl_phases if rl_phases is None else tuple(dict.fromkeys(rl_phases))
    cfg = replace(
        old.config,
        seam_mode=mode,
        rl_phases=phases,
        execute=False,
        output_dir=str(output),
        workcell_path=str(output / "workcell.json"),
        reference_seam_path=None,
        hil_dataset_dir=None,
        resume=False,
    )
    app = AppConfig.load(cfg.app_config)
    hz = compose_config(cfg.record_config)["robot"]["fps"] / app.policy.action_stride
    if base_digest(cfg.base_checkpoint, app, hz) != cfg.base_digest:
        raise ValueError("Frozen base digest mismatch")
    # 仅调用离线标注方法，不构造控制器或相机，不启动键盘线程。
    env = RealWeldingChunkEnv(
        SimpleNamespace(servo=object()),
        app,
        cfg,
        None,
        TerminalKeyMonitor(),
        app.task.instruction,
        hz,
    )
    env.workcell = json.loads((source / "workcell.json").read_text())
    env.reference = RealReferenceSeam.load(
        source / "reference_seam.npz", projection_window_m=cfg.projection_window_mm / 1000
    )
    digest = training_label_digest(env)
    if metadata["label_digest"] not in (training_label_digest(env, legacy=True), digest):
        raise ValueError("Reference or training labels do not match the source")
    with np.load(source / "buffer.npz") as archive:
        data = dict(archive)
    if int(data["snapshot_id"]) != episode or int(data["size"]) != sum(
        row["transitions"] for row in records
    ):
        raise ValueError("Expected a matching replay without overwritten transitions")
    buffer = ChunkReplayBuffer(*data["shape"])
    torch.manual_seed(cfg.seed)
    agent = FlexRLTAgent(old.z_dim, old.proprio_dim, old.action_dim, cfg)
    agent.actor.load_state_dict(bc.actor.state_dict())
    agent.actor_target.load_state_dict(agent.actor.state_dict())
    agent.actor_optimizer.load_state_dict(old.actor_optimizer.state_dict())
    rng = np.random.default_rng()
    rng.bit_generator.state = metadata["sample_rng"]
    offset = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)
        for row in records:
            name = f"episode_{row['episode']:04d}.npz"
            final = restore_episode(env, source / "episodes" / name)
            if len(env.frames) != row["steps"] or env.reason != row["reason"]:
                raise ValueError(f"Unexpected episode mapping for {name}")
            labels = score_episode(env, final)
            count = ingest_decisions(env, buffer, env.decisions, labels)
            # 保持原始 BC 的可达掩码和基座采样完全一致，切换阶段时只保留目标阶段示范。
            end = offset + row["transitions"]
            demos = np.flatnonzero(data["is_intervention"][offset:end]) + offset
            if len(demos) != sum(row["bc_windows"].values()):
                raise ValueError(f"BC count mismatch in {name}")
            if cfg.rl_phases != old.config.rl_phases:
                demos = [i for i in demos if demo_phase(data["proprio"][i]) in cfg.rl_phases]
                expected_demos = sum(row["bc_windows"].get(p, 0) for p in cfg.rl_phases)
                if len(demos) != expected_demos:
                    raise ValueError(f"Filtered BC count mismatch in {name}")
            bc_windows = {
                phase: (value if phase in cfg.rl_phases else 0)
                for phase, value in row["bc_windows"].items()
            }
            for i in demos:
                buffer.add(
                    **{k: data[k][i] for k, v in vars(buffer).items() if isinstance(v, np.ndarray)}
                )
            offset = end
            row.update(
                env.scores,
                bc_windows=bc_windows,
                transitions=count + len(demos),
                buffer_size=len(buffer),
                demo_source="preserved_bc",
                updates=0,
            )
            logger.info(
                "Episode %d | TD=%d BC=%d reward=%.2f",
                row["episode"],
                count,
                len(demos),
                row["reward"],
            )
        if not cfg.td_enabled or not 0 < buffer.is_intervention[: len(buffer)].sum() < len(buffer):
            raise ValueError("Expected BC and autonomous TD samples")
        for _ in range(cfg.warmup_critic_steps):
            losses = agent.update_step(
                buffer.sample(cfg.batch_size, rng, demos=False), update_actor=False
            )
        records[-1].update(losses, updates=agent.total_updates)
        for row in records:
            write_metrics(dest, **row)
        for filename in ("reference_seam.npz", "workcell.json"):
            shutil.copy2(source / filename, dest / filename)
        for folder in ("episodes", "hil_episodes"):
            shutil.copytree(source / folder, dest / folder)
        # 用当前重建配置重新导出 BC 推理包，保证阶段门控与最新快照一致。
        agent.export_actor(dest / "actor_bc.pt")
        save_training_state(dest, agent, buffer, episode, True, rng, digest)
        dest.rename(output)
    logger.info(
        "Rebuilt warmup in %s | buffer=%d critic_updates=%d",
        output,
        len(buffer),
        agent.total_updates,
    )


if __name__ == "__main__":
    init_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--seam-mode", choices=["closed_local", "closed_fixed", "open"], required=True
    )
    parser.add_argument(
        "--rl-phases",
        nargs="+",
        choices=["alignment", "tracking"],
        default=None,
    )
    args = parser.parse_args()
    rebuild(args.source, args.output, args.seam_mode, args.rl_phases)
