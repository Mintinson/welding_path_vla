"""SLA 使用公共留出采样与报告 schema 的离线评价。"""

from dataclasses import asdict, replace

import numpy as np


def evaluate_checkpoint(config, checkpoint):
    """只评价有效的九维动作，不把 padding 纳入指标。"""
    import jax
    from lerobot.utils.collate import lerobot_collate_fn
    from torch.utils.data import DataLoader, Subset

    from welding_path_vla.policies.data import (
        balanced_frame_indices,
        held_out_episode_indices,
        make_dataset,
        validate_dataset,
    )
    from welding_path_vla.policies.offline_evaluation import (
        PolicyEvaluationReport,
        task_distribution,
    )

    from .core.shared.nnx_utils import module_jit
    from .data import prepare_batch
    from .runtime import SLARuntime

    runtime = SLARuntime.from_pretrained(checkpoint, config.policy.device)
    compute_loss = module_jit(runtime.model.compute_loss, static_argnames=("train",))
    saved = runtime.assets["policy"]
    policy = replace(
        config.policy, action_horizon=saved["action_horizon"], action_stride=saved["action_stride"]
    )
    episodes = held_out_episode_indices(config.training, config.policy_evaluation.held_out_episodes)
    dataset = make_dataset(policy, config.training, episodes)
    indices = balanced_frame_indices(
        dataset, config.policy_evaluation.max_batches * config.policy_evaluation.batch_size
    )
    counts, sample_counts = task_distribution(config, episodes, dataset, indices)
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=config.policy_evaluation.batch_size,
        collate_fn=lerobot_collate_fn,
        num_workers=0,
    )
    losses, errors, samples = [], [], 0
    for index, batch in enumerate(loader):
        obs, actions, mask = prepare_batch(
            batch, runtime.assets["stats"], saved["welding_prompt_fields"], runtime.tokenizer
        )
        with jax.default_device(runtime.device):
            loss = compute_loss(jax.random.key(index), obs, actions, train=False, action_mask=mask)
        predicted = runtime.predict_normalized(batch)
        valid = np.asarray(mask)[..., :9]
        errors.append((np.abs(predicted - np.asarray(actions)[..., :9]) * valid).sum())
        losses.append((float(loss), int(valid.sum())))
        samples += len(predicted)
    denominator = sum(count for _, count in losses)
    return PolicyEvaluationReport(
        policy="sla",
        checkpoint=str(checkpoint),
        episodes=len(episodes),
        episode_indices=episodes,
        task_counts=counts,
        sample_task_counts=sample_counts,
        batches=len(losses),
        samples=samples,
        loss=sum(loss * count for loss, count in losses) / max(denominator, 1),
        normalized_action_mae=float(sum(errors) / max(denominator, 1)),
        dataset=asdict(validate_dataset(config.training, policy)),
    )
