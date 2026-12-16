#!/usr/bin/env python3
"""冻结基座策略，执行 Elfin5-Pro FlexRLT 与示教器 HIL 在线训练。"""

import json
import logging
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from common import cli
from lerobot.utils.utils import format_big_number

from welding_path_vla.policies.runtime import LeRobotRuntime, RLReferencePacket
from welding_path_vla.rl.buffer import ChunkReplayBuffer
from welding_path_vla.rl.config import FlexRLTRealConfig
from welding_path_vla.rl.networks import FlexRLTAgent
from welding_path_vla.rl.real_env import RealWeldingChunkEnv
from welding_path_vla.rl.real_replay import ingest_episode, save_episode
from welding_path_vla.rl.real_run import real_hardware, wait_episode_start
from welding_path_vla.rl.reference_seam import RealReferenceSeam
from welding_path_vla.rl.session import run_episode

logger = logging.getLogger(__name__)


def prepare_reference(env: RealWeldingChunkEnv, path: Path) -> None:
    """加载固定工装参考；首次录制完成后回到录制时的初始关节角。"""
    was_recorded = not path.exists()
    if was_recorded:
        path.parent.mkdir(parents=True, exist_ok=True)
        if env.workcell is not None and not env.at_initial():
            raise RuntimeError("Reference recording requires workcell initial pose")
        reference = env.record_reference_seam()
    else:
        reference = RealReferenceSeam.load(
            path,
            projection_window_m=env.config.projection_window_mm / 1000,
        )
        logger.info(
            "Loaded existing reference seam %s (%d points, %.1f mm; delete it to re-record)",
            path,
            len(reference.positions),
            reference.length_m * 1000,
        )
    env.reference = reference
    if was_recorded:
        if env.workcell is None:
            env.workcell = dict(
                calibration=env.calibration(),
                initial_joints_deg=reference.initial_joints_deg.tolist(),
            )
            with (path.parent / "workcell.json").open("x") as handle:
                json.dump(env.workcell, handle, indent=2)
        reference.save(path)
        if not env.at_initial():
            env.reset_to_initial()
    env.initial_joints()


def training_label_digest(env, *, legacy=False):
    """锁定离线标签语义，旧版摘要只用于校验重建输入，不能直接续训。"""
    cfg = env.config
    labels = [
        env.workcell,
        cfg.completion_tolerance_mm,
        cfg.orientation_tolerance_deg,
        cfg.projection_window_mm,
        cfg.recovery_radius_mm,
        cfg.intervention_penalty,
        cfg.approach_bonus,
        env.app.evaluation.tracking_band_m,
        env.app.evaluation.pcr_min,
    ]
    if not legacy:
        mode = env.reference.resolve_mode(cfg.seam_mode, cfg.completion_tolerance_mm / 1000)
        labels.extend(["phase-terminal-v2", mode, cfg.motion_gate_mm])
    return sha256(
        env.reference.positions.tobytes()
        + env.reference.quaternions.tobytes()
        + json.dumps(labels, sort_keys=True).encode()
    ).hexdigest()


def save_training_state(
    output: Path,
    agent: FlexRLTAgent,
    buffer: ChunkReplayBuffer,
    episode: int,
    critic_ready: bool,
    rng: np.random.Generator,
    label_digest: str,
) -> None:
    """保存回合快照，用回合号发现断电导致的权重与回放文件不同步。"""
    metadata = {
        "episode": episode,
        "critic_ready": critic_ready,
        "sample_rng": rng.bit_generator.state,
        "label_digest": label_digest,
    }
    temporary = output / "latest_flexrlt.tmp"
    agent.save(temporary, metadata)
    buffer.save(output / "buffer.npz", snapshot_id=episode)
    temporary.replace(output / "latest_flexrlt.pt")
    if critic_ready:
        agent.export_actor(output / "actor.pt")


def write_metrics(output: Path, **record) -> None:
    """每次尝试只追加一行，作废和故障不提交训练快照。"""
    with (output / "metrics.jsonl").open("a", encoding="utf-8") as metrics:
        metrics.write(json.dumps(record) + "\n")


def train(
    env: RealWeldingChunkEnv,
    runtime: LeRobotRuntime,
    probe: RLReferencePacket,
    output: Path,
    hil_dir: Path,
    reference_path: Path | None = None,
) -> None:
    """纯在线预热、Critic 预热和回合末 UTD 更新均在停稳后集中完成。"""
    cfg = env.config
    dims = (probe.z_rl.size, probe.proprio.size + 2, probe.ref_chunk.shape[-1])
    rng = np.random.default_rng(cfg.seed + 1)
    episode, critic_ready = 0, False
    if cfg.resume:
        buffer = ChunkReplayBuffer.load(output / "buffer.npz")
        checkpoint = output / "latest_flexrlt.pt"
        temporary = output / "latest_flexrlt.tmp"
        source = checkpoint if checkpoint.exists() else temporary
        agent, metadata = FlexRLTAgent.load(source, device=runtime.device)
        if buffer.snapshot_id != metadata["episode"] and temporary.is_file():
            source = temporary
            agent, metadata = FlexRLTAgent.load(source, device=runtime.device)
        episode, critic_ready = metadata["episode"], metadata["critic_ready"]
        if buffer.snapshot_id != episode:
            raise ValueError("FlexRLT checkpoint and replay buffer are from different episodes")
        if (
            dims != (agent.z_dim, agent.proprio_dim, agent.action_dim)
            or any(getattr(cfg, key) != value for key, value in agent.inference_config().items())
            or cfg.td_enabled != agent.config.td_enabled
            or cfg.gamma != agent.config.gamma
            or cfg.reward != agent.config.reward
        ):
            raise ValueError("FlexRLT resume requires matching base model and replay dimensions")
        rng.bit_generator.state = metadata["sample_rng"]
        if source == temporary:
            source.replace(checkpoint)
    else:
        agent = FlexRLTAgent(*dims, replace(cfg, device=runtime.device))
        buffer = ChunkReplayBuffer(cfg.buffer_capacity, *dims[:2], cfg.chunk_len * dims[2])
    if reference_path is not None:
        if cfg.resume and not reference_path.is_file():
            raise FileNotFoundError(f"Resume requires the recorded reference: {reference_path}")
        prepare_reference(env, reference_path)
    if env.reference is None:
        raise ValueError("Real training requires reference labels")
    # 摘要只存于训练快照，阻止续训时混合不同标定或奖励标签。
    label_digest = training_label_digest(env)
    if cfg.resume and metadata.get("label_digest") != label_digest:
        raise ValueError(
            "Reference, workcell or labels changed. Rebuild the replay before resuming."
        )
    output.mkdir(parents=True, exist_ok=True)
    hil_dir.mkdir(parents=True, exist_ok=True)
    total = cfg.warmup_episodes + cfg.total_episodes
    index = episode
    while index < total:
        warmup = index < cfg.warmup_episodes
        stage = "warmup" if warmup or not critic_ready else ("online" if cfg.td_enabled else "bc")
        if not wait_episode_start(env, index + 1, total, stage):
            break
        # 预热回合没有可用跟缝样本时继续用基座采集，直到 Critic 能安全预热。
        runtime.seed_inference(cfg.seed + index)
        observation, cache = run_episode(
            env,
            runtime,
            None if warmup or not critic_ready else agent,
            hil_dir,
            index + 1,
            explore=cfg.td_enabled,
        )
        # 原始记录优先于自动复位和 GPU 特征重算，失败时仍可离线恢复。
        save_episode(env, observation, output / "episodes", index + 1)
        attempt = dict(episode=index + 1, reason=env.reason, steps=len(env.frames))
        if env.failed or env.reason in {"operator_reset", "quit"}:
            write_metrics(output, **attempt, transitions=0, discarded=True, error=env.error)
            if env.reason != "operator_reset" or not env.can_reset:
                break
            env.reset_to_initial()
            continue
        reset_error = None
        if not env.keys.quit.is_set() and env.can_reset:
            try:
                started = perf_counter()
                logger.info("Resetting robot to initial pose (+Z lift -> MoveJ)...")
                env.reset_to_initial()
                logger.info("Robot reset finished in %.2fs", perf_counter() - started)
            except (OSError, RuntimeError, ValueError) as error:
                reset_error = str(error)
                logger.error("Automatic reset aborted: %s", error)
        if reset_error or not env.can_reset:
            write_metrics(output, **attempt, reset_error=reset_error, transitions=0, discarded=True)
            break
        added = ingest_episode(env, buffer, runtime, observation, cache)
        if not added:
            logger.warning(
                "No eligible demonstrations or decisions, ending without advancing warmup"
            )
            write_metrics(output, **attempt, **env.scores, discarded=True, transitions=0)
            break
        updates, losses = 0, {}
        demos = int(buffer.is_intervention[: len(buffer)].sum())
        has_td = len(buffer) > demos
        preheat = not critic_ready and index + 1 >= cfg.warmup_episodes
        reliable = env.scores["played_fraction"] >= cfg.min_played_fraction
        ready = bool(demos and (not cfg.td_enabled or (has_td and reliable)))
        if ready and (preheat or (critic_ready and not cfg.td_enabled)):
            for _ in range(cfg.bc_steps):
                if env.keys.quit.is_set():
                    return
                losses = agent.bc_step(buffer.sample(cfg.batch_size, rng, demos=True))
            agent.actor_target.load_state_dict(agent.actor.state_dict())
            if preheat:
                agent.export_actor(output / "actor_bc.pt")
        if ready and cfg.td_enabled and (preheat or critic_ready):
            budget = (
                cfg.warmup_critic_steps
                if preheat
                else min(env.scores["td_count"] * cfg.utd_ratio, cfg.max_updates_per_episode)
            )
            while updates < budget and not env.keys.quit.is_set():
                losses = agent.update_step(
                    buffer.sample(cfg.batch_size, rng, demos=False),
                    update_actor=not preheat,
                    demos=None if preheat else buffer.sample(cfg.batch_size, rng, demos=True),
                )
                updates += 1
            critic_ready = updates == budget
        elif ready and not cfg.td_enabled and preheat:
            critic_ready = True
        elif not ready:
            # 低播放率时不继续自动探索，也不反复从头做 BC。
            if cfg.td_enabled and not reliable and env.scores["decisions"]:
                logger.warning("Insufficient RTC playback, suspending online updates")
            logger.info(
                "Collecting more data with frozen base: demos=%d, autonomous=%d",
                demos,
                len(buffer) - demos,
            )
        record = dict(
            episode=index + 1,
            stage=stage,
            steps=len(env.frames),
            hil_steps=len(env.hil_samples),
            failed=env.failed,
            reason=env.reason,
            **env.scores,
            transitions=added,
            buffer_size=len(buffer),
            updates=updates,
            reset_error=reset_error,
            **losses,
        )
        save_training_state(output, agent, buffer, index + 1, critic_ready, rng, label_digest)
        write_metrics(output, **record)
        logger.info(
            "Episode %d | %s | reason=%s | reward=%.2f | added=%s | buffer=%s | updates=%s",
            index + 1,
            record["stage"],
            env.reason,
            record["reward"],
            format_big_number(added),
            format_big_number(len(buffer)),
            format_big_number(updates),
        )
        index += 1
        if cfg.td_enabled and not reliable and env.scores["decisions"]:
            break


@cli
def main(config: FlexRLTRealConfig) -> None:
    """默认仅检查设备，执行时固定工作目录和独立工位配置。"""
    output = Path(config.output_dir)
    station = output / "workcell.json"
    if not config.workcell_path and station.exists():
        config.workcell_path = str(station)
    with real_hardware(config) as (env, runtime, probe):
        if config.execute:
            output = Path(config.output_dir)
            if not config.resume and any(
                (output / name).exists() for name in ("latest_flexrlt.pt", "buffer.npz")
            ):
                raise ValueError("Output already contains FlexRLT state. Use --resume=true")
            try:
                train(
                    env,
                    runtime,
                    probe,
                    output,
                    Path(config.hil_dataset_dir or output / "hil_episodes"),
                    Path(config.reference_seam_path or output / "reference_seam.npz"),
                )
            except InterruptedError as error:
                logger.info("%s", error)


if __name__ == "__main__":
    main()
