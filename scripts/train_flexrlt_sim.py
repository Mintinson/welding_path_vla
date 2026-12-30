#!/usr/bin/env python3
"""基于冻结策略的 FlexRLT 仿真在线强化学习训练脚本。"""

import json
import logging
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from common import cli

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.runtime import LeRobotRuntime, RLReferencePacket
from welding_path_vla.policies.spec import get_policy_spec
from welding_path_vla.rl.buffer import ChunkReplayBuffer, EpisodeFrame, ingest_episode_transitions
from welding_path_vla.rl.config import FlexRLTConfig
from welding_path_vla.rl.networks import FlexRLTAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)


def format_count(value: int) -> str:
    """按原生 K/M/B 缩写格式化计数。"""
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.2f}K"
    return str(value)


def set_global_seeds(seed: int) -> None:
    """固定 NumPy 与 PyTorch 随机种子。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_chunk_episode(
    env: Any,
    runtime: LeRobotRuntime,
    agent: FlexRLTAgent | None,
    config: FlexRLTConfig,
    *,
    episode: int,
    seed: int,
    explore: bool,
    use_base_only: bool,
    scene: dict[str, Any] | None = None,
) -> tuple[Any, list[EpisodeFrame], Any, dict[int, RLReferencePacket]]:
    """按动作块推进单条仿真回合，返回汇总指标、逐帧轨迹与已提取特征缓存。"""
    runtime.reset()
    obs = env.reset(episode=episode, seed=seed, scene=scene)
    frames: list[EpisodeFrame] = []
    cached_packets: dict[int, RLReferencePacket] = {}
    done = False

    while not done:
        frame_index = len(frames)
        packet = runtime.extract_rl_inputs(obs, feature_mode=config.feature_mode)
        cached_packets[frame_index] = packet
        in_rl_phase = (not config.critical_phase_only) or env.in_critical_phase()

        if use_base_only or agent is None or not in_rl_phase:
            chosen_chunk = packet.ref_chunk[: config.chunk_len]
        else:
            chosen_chunk = agent.select_action(
                packet.z_rl,
                packet.proprio,
                packet.ref_chunk,
                explore=explore,
            )

        world_targets = runtime.decode_normalized_chunk(
            chosen_chunk,
            packet.anchor_position,
            packet.anchor_quaternion_wxyz,
        )
        obs, chunk_frames, done = env.step_chunk(
            world_targets,
            in_rl_phase=in_rl_phase,
            is_intervention=False,
        )
        # 动作复用期间仍保留实际 TCP 历史，不能用提案末端替代执行结果。
        if getattr(runtime.policy.config, "use_state_history", False):
            for frame in chunk_frames:
                runtime.record_state(frame.observation)
        frames.extend(chunk_frames)

    summary = env.summarize_episode()
    return summary, frames, obs, cached_packets


def aggregate_eval_summaries(summaries: list[Any]) -> dict[str, float]:
    """汇总评测回合的成功率、几何跟踪误差与平均回报。"""
    count = max(1, len(summaries))
    ctes_rmse = [
        float(item.detailed["tracking"]["cte_rmse_m"]) * 1000.0
        for item in summaries
        if item.detailed is not None
        and item.detailed.get("tracking", {}).get("cte_rmse_m") is not None
    ]
    ctes_p95 = [
        float(item.evaluation["cte_p95_m"]) * 1000.0
        for item in summaries
        if item.evaluation.get("cte_p95_m") is not None
    ]
    ori_p95 = [
        float(item.detailed["tracking"]["orientation_p95_deg"])
        for item in summaries
        if item.detailed is not None
        and item.detailed.get("tracking", {}).get("orientation_p95_deg") is not None
    ]
    return {
        "episodes": float(len(summaries)),
        "completion_rate": sum(1 for item in summaries if item.completed) / count,
        "collision_rate": sum(1 for item in summaries if item.collision) / count,
        "mean_reward": float(np.mean([item.total_reward for item in summaries])),
        "mean_steps": float(np.mean([item.steps for item in summaries])),
        "mean_cte_rmse_mm": float(np.mean(ctes_rmse)) if ctes_rmse else float("nan"),
        "mean_cte_p95_mm": float(np.mean(ctes_p95)) if ctes_p95 else float("nan"),
        "mean_ori_p95_deg": float(np.mean(ori_p95)) if ori_p95 else float("nan"),
    }


def evaluate_policy(
    app_config: AppConfig,
    runtime: LeRobotRuntime,
    agent: FlexRLTAgent | None,
    config: FlexRLTConfig,
    *,
    use_base_only: bool,
    scenes: list[dict[str, Any]] | None,
) -> dict[str, float]:
    """在固定种子或预验证场景库上执行确定性评测。"""
    from welding_path_vla.rl.sim_env import WeldingChunkRLEnv
    from welding_path_vla.simulation.evaluation_scenes import config_for_scene

    summaries: list[Any] = []
    if scenes:
        selected = scenes[: config.eval_episodes]
        for idx, scene in enumerate(selected):
            scene_cfg = config_for_scene(app_config, scene)
            env = WeldingChunkRLEnv(scene_cfg, config.reward, config.max_steps_per_episode)
            try:
                summary, _, _, _ = run_chunk_episode(
                    env,
                    runtime,
                    agent,
                    config,
                    episode=idx,
                    seed=int(scene.get("seed", config.seed + 10_000 + idx)),
                    explore=False,
                    use_base_only=use_base_only,
                    scene=scene,
                )
                summaries.append(summary)
            finally:
                env.close()
    else:
        env = WeldingChunkRLEnv(app_config, config.reward, config.max_steps_per_episode)
        try:
            for idx in range(config.eval_episodes):
                summary, _, _, _ = run_chunk_episode(
                    env,
                    runtime,
                    agent,
                    config,
                    episode=idx,
                    seed=config.seed + 10_000 + idx,
                    explore=False,
                    use_base_only=use_base_only,
                )
                summaries.append(summary)
        finally:
            env.close()
    return aggregate_eval_summaries(summaries)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """将单条结构化训练或评测日志追加写入 JSONL 文件。"""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


@cli
def main(config: FlexRLTConfig) -> None:
    """启动基于冻结策略的 FlexRLT 仿真训练主流程。"""
    set_global_seeds(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    (output_dir / "flexrlt_config.json").write_text(
        json.dumps(config.as_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    app_config = AppConfig.load(config.app_config)
    os.environ.setdefault("MUJOCO_GL", app_config.camera.offscreen_backend)
    if config.render_gpu_device_id is not None:
        app_config.camera.render_gpu_device_id = config.render_gpu_device_id
    elif (
        torch.cuda.is_available()
        and app_config.camera.render_gpu_device_id >= torch.cuda.device_count()
    ):
        # 单卡机器（如笔记本 RTX 4060）自动回退到 GPU 0，避免 EGL 查找不存在的 GPU 1。
        app_config.camera.render_gpu_device_id = 0

    from welding_path_vla.rl.sim_env import WeldingChunkRLEnv
    from welding_path_vla.simulation.evaluation_scenes import load_scene_bank

    checkpoint_path = config.base_checkpoint or app_config.policy.checkpoint
    if not checkpoint_path:
        raise ValueError("必须通过 base_checkpoint 或 app_config.policy.checkpoint 指定基座权重")

    logger.info(
        "Loading frozen policy from %s (device=%s, dtype=%s, noise_scale=%.2f)",
        checkpoint_path,
        config.device,
        config.inference_dtype,
        config.flow_noise_scale,
    )
    runtime = LeRobotRuntime.from_pretrained(
        checkpoint=checkpoint_path,
        device=config.device,
        spec=get_policy_spec(app_config.policy.family),
        action_steps=config.chunk_len,
        inference_steps=config.inference_steps,
        inference_dtype=config.inference_dtype,
        flow_noise_scale=config.flow_noise_scale,
        flow_num_samples=1,
    )
    # 彻底冻结基座模型参数，显存仅用于前向推理。
    runtime.policy.requires_grad_(False)
    runtime.policy.eval()

    scenes: list[dict[str, Any]] | None = None
    if config.eval_scene_bank:
        bank = load_scene_bank(config.eval_scene_bank)
        scenes = [
            scene for scene in bank["scenes"] if scene.get("task_id") == app_config.task.task_id
        ]
        logger.info("Loaded %d fixed eval scenes for task=%s", len(scenes), app_config.task.task_id)

    # 通过单帧探测动态确定 z_dim 与 proprio_dim，天然兼容不同特征模式与任务。
    env = WeldingChunkRLEnv(app_config, config.reward, config.max_steps_per_episode)
    probe_obs = env.reset(episode=0, seed=config.seed)
    probe_packet = runtime.extract_rl_inputs(probe_obs, feature_mode=config.feature_mode)
    z_dim = int(probe_packet.z_rl.shape[-1])
    proprio_dim = int(probe_packet.proprio.shape[-1])
    action_dim = int(probe_packet.ref_chunk.shape[-1])

    agent = FlexRLTAgent(z_dim=z_dim, proprio_dim=proprio_dim, action_dim=action_dim, config=config)
    buffer = ChunkReplayBuffer(
        capacity=config.buffer_capacity,
        z_dim=z_dim,
        proprio_dim=proprio_dim,
        flat_action_dim=config.chunk_len * action_dim,
    )
    sample_rng = np.random.default_rng(config.seed + 1)
    logger.info(
        "Initialized FlexRLTAgent (z_dim=%d, proprio_dim=%d, chunk=%dx%d, device=%s)",
        z_dim,
        proprio_dim,
        config.chunk_len,
        action_dim,
        agent.device,
    )

    try:
        # 0. 记录冻结基座评测基准，便于直接对比在线 RL 收益。
        if config.eval_episodes > 0:
            base_eval = evaluate_policy(
                app_config,
                runtime,
                agent=None,
                config=config,
                use_base_only=True,
                scenes=scenes,
            )
            logger.info(
                "Eval [Base VLA] | comp=%.2f | coll=%.2f | reward=%.2f"
                " | cte_rmse=%.2fmm | cte_p95=%.2fmm | ori_p95=%.2fdeg",
                base_eval["completion_rate"],
                base_eval["collision_rate"],
                base_eval["mean_reward"],
                base_eval["mean_cte_rmse_mm"],
                base_eval["mean_cte_p95_mm"],
                base_eval["mean_ori_p95_deg"],
            )
            append_jsonl(metrics_path, {"stage": "eval_base", "episode": 0, **base_eval})

        # 1. 纯在线 Warmup：用冻结基座采集初始轨迹并预热 Critic。
        for warm_ep in range(config.warmup_episodes):
            ep_started = perf_counter()
            summary, frames, final_obs, cached = run_chunk_episode(
                env,
                runtime,
                agent=None,
                config=config,
                episode=warm_ep,
                seed=config.seed + warm_ep,
                explore=False,
                use_base_only=True,
            )
            added = ingest_episode_transitions(
                buffer,
                runtime,
                frames,
                final_obs,
                chunk_len=config.chunk_len,
                stride=config.subsample_stride,
                gamma=config.gamma,
                feature_batch_size=config.feature_batch_size,
                feature_mode=config.feature_mode,
                critical_phase_only=config.critical_phase_only,
                cached_packets=cached,
            )
            logger.info(
                "Warmup ep=%d/%d | steps=%d | reward=%.2f | reason=%s | +trans=%d | buf=%s | %.1fs",
                warm_ep + 1,
                config.warmup_episodes,
                summary.steps,
                summary.total_reward,
                summary.termination_reason,
                added,
                format_count(len(buffer)),
                perf_counter() - ep_started,
            )
            append_jsonl(
                metrics_path,
                {
                    "stage": "warmup",
                    "episode": warm_ep + 1,
                    "steps": summary.steps,
                    "reward": summary.total_reward,
                    "termination_reason": summary.termination_reason,
                    "buffer_size": len(buffer),
                },
            )

        if len(buffer) > 0 and config.warmup_critic_steps > 0:
            critic_losses: list[float] = []
            for _ in range(config.warmup_critic_steps):
                batch = buffer.sample(min(config.batch_size, len(buffer)), sample_rng)
                stats = agent.update_step(batch, update_actor=False)
                critic_losses.append(stats["critic_loss"])
            logger.info(
                "Warmup Critic done | steps=%d | mean_critic_loss=%.4f",
                config.warmup_critic_steps,
                float(np.mean(critic_losses)),
            )

        # 2. 在线 FlexRLT 主循环（Episode-End 同步集中更新）。
        best_eval_reward = -float("inf")
        for episode in range(1, config.total_episodes + 1):
            ep_started = perf_counter()
            summary, frames, final_obs, cached = run_chunk_episode(
                env,
                runtime,
                agent=agent,
                config=config,
                episode=config.warmup_episodes + episode,
                seed=config.seed + config.warmup_episodes + episode,
                explore=True,
                use_base_only=False,
            )
            added = ingest_episode_transitions(
                buffer,
                runtime,
                frames,
                final_obs,
                chunk_len=config.chunk_len,
                stride=config.subsample_stride,
                gamma=config.gamma,
                feature_batch_size=config.feature_batch_size,
                feature_mode=config.feature_mode,
                critical_phase_only=config.critical_phase_only,
                cached_packets=cached,
            )

            update_count = max(1, added * config.utd_ratio) if len(buffer) > 0 else 0
            recent_stats: dict[str, list[float]] = {}
            for _ in range(update_count):
                batch = buffer.sample(min(config.batch_size, len(buffer)), sample_rng)
                stats = agent.update_step(batch, update_actor=True)
                for key, value in stats.items():
                    recent_stats.setdefault(key, []).append(value)

            mean_stats = {key: float(np.mean(values)) for key, values in recent_stats.items()}
            logger.info(
                "Train ep=%d/%d | steps=%d | reward=%.2f | reason=%s"
                " | buf=%s | upd=%s | q=%.3f | bc=%.4f | %.1fs",
                episode,
                config.total_episodes,
                summary.steps,
                summary.total_reward,
                summary.termination_reason,
                format_count(len(buffer)),
                format_count(agent.total_updates),
                mean_stats.get("q_mean", float("nan")),
                mean_stats.get("bc_loss", float("nan")),
                perf_counter() - ep_started,
            )
            append_jsonl(
                metrics_path,
                {
                    "stage": "train",
                    "episode": episode,
                    "steps": summary.steps,
                    "reward": summary.total_reward,
                    "completed": summary.completed,
                    "collision": summary.collision,
                    "termination_reason": summary.termination_reason,
                    "added_transitions": added,
                    "buffer_size": len(buffer),
                    "total_updates": agent.total_updates,
                    **mean_stats,
                },
            )

            should_eval = (
                config.eval_interval > 0
                and episode % config.eval_interval == 0
                and config.eval_episodes > 0
            )
            if should_eval:
                eval_metrics = evaluate_policy(
                    app_config,
                    runtime,
                    agent=agent,
                    config=config,
                    use_base_only=False,
                    scenes=scenes,
                )
                logger.info(
                    "Eval [ep=%d] | comp=%.2f | coll=%.2f | reward=%.2f"
                    " | cte_rmse=%.2fmm | cte_p95=%.2fmm | ori_p95=%.2fdeg",
                    episode,
                    eval_metrics["completion_rate"],
                    eval_metrics["collision_rate"],
                    eval_metrics["mean_reward"],
                    eval_metrics["mean_cte_rmse_mm"],
                    eval_metrics["mean_cte_p95_mm"],
                    eval_metrics["mean_ori_p95_deg"],
                )
                append_jsonl(metrics_path, {"stage": "eval", "episode": episode, **eval_metrics})
                if eval_metrics["mean_reward"] >= best_eval_reward:
                    best_eval_reward = eval_metrics["mean_reward"]
                    agent.save(
                        output_dir / "best_flexrlt.pt",
                        extra_metadata={"episode": episode, **eval_metrics},
                    )

            if config.save_interval > 0 and episode % config.save_interval == 0:
                agent.save(
                    output_dir / f"flexrlt_ep{episode:04d}.pt",
                    extra_metadata={"episode": episode},
                )
                agent.save(output_dir / "latest_flexrlt.pt", extra_metadata={"episode": episode})

        agent.save(
            output_dir / "latest_flexrlt.pt",
            extra_metadata={"episode": config.total_episodes},
        )
        logger.info("FlexRLT training finished. Checkpoints saved in %s", output_dir)
    finally:
        env.close()


if __name__ == "__main__":
    main()
