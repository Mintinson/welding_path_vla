"""使用项目数据与原生 NNX/Optax 的 SLA 后训练。"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from pprint import pformat

from .logging import TrainingProgress, phase, training_log


def configure_jax(preallocate_fraction: float | None = None):
    """在导入 JAX 前设置显存池；未指定比例时默认按需申请。"""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if preallocate_fraction is not None:
        if not 0 < preallocate_fraction <= 1:
            raise ValueError("SLA xla_preallocate_fraction must be in (0, 1]")
        # 避免 JAX 同时读取新旧上限变量时拒绝启动。
        os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
        os.environ["XLA_CLIENT_MEM_FRACTION"] = str(preallocate_fraction)
        os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"


def initialize_optimizer_state(tx, params, mesh):
    """显式设置整个优化器状态的布局，确保恢复后的标量也属于双卡 mesh。"""
    import jax

    from .core.training.sharding import fsdp_sharding

    shapes = jax.eval_shape(tx.init, params)
    layout = fsdp_sharding(shapes, mesh)
    return jax.jit(tx.init, out_shardings=layout)(params)


def batches(dataset, size, workers, seed, start=0):
    """按确定性 epoch 排列读取 CPU 数据；从微批次位置精确恢复。"""
    import numpy as np
    from torch.utils.data import DataLoader

    from .data import collate_sla_batch

    per_epoch = len(dataset) // size
    if not per_epoch:
        raise ValueError("Training dataset is smaller than one full batch")
    epoch, offset = divmod(start, per_epoch)
    indices = []
    loader = DataLoader(
        dataset,
        sampler=indices,
        batch_size=size,
        num_workers=workers,
        drop_last=True,
        collate_fn=collate_sla_batch,
        persistent_workers=workers > 0,
        **({"multiprocessing_context": "spawn", "prefetch_factor": 4} if workers else {}),
    )
    while True:
        order = np.random.default_rng(seed + epoch).permutation(len(dataset))
        indices[:] = order[offset * size : per_epoch * size].tolist()
        yield from loader
        epoch, offset = epoch + 1, 0


def train(policy, training):
    """同步控制台与 train.log，记录未捕获异常并保留恢复时的历史日志。"""
    root = Path(training.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with training_log(root / "train.log"):
        logging.info(
            "SLA JAX training configuration\n%s",
            pformat({"policy": asdict(policy), "training": asdict(training)}, sort_dicts=False),
        )
        logging.info("Output dir: %s; log file: %s", root, root / "train.log")
        try:
            return train_model(policy, training)
        except Exception:
            logging.exception("SLA training failed")
            raise


def train_model(policy, training):
    """训练 SLA 策略，记录验证指标并保存完整恢复状态。

    Args:
        policy: SLA 策略及原生模型参数配置。
        training: 公共数据、输出和训练步数配置。

    Returns:
        最后一个完整 checkpoint 的路径。
    """
    started_at = time.perf_counter()
    parameters = policy.parameters
    configure_jax(parameters.get("xla_preallocate_fraction"))
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    import orbax.checkpoint as ocp
    from flax import nnx

    from .checkpoint import (
        initialize_model,
        load_model,
        model_config,
        resolve_checkpoint,
        save_checkpoint,
        validate_checkpoint_storage,
    )
    from .core.shared import nnx_utils
    from .core.training.sharding import fsdp_sharding, make_mesh, set_mesh
    from .data import make_datasets, make_tokenizer, prepare_batch

    if training.phase_sampling.enabled or training.peft:
        raise ValueError("SLA does not support PEFT or phase sampling")
    devices = int(parameters.get("fsdp_devices", jax.device_count()))
    logging.info("JAX:%s devices:%s FSDP:%d", jax.__version__, jax.devices(), devices)
    if training.batch_size % jax.device_count():
        raise ValueError("Global batch_size must be divisible by the total device count")
    if training.eval_steps and not 0 < training.eval_split < 1:
        raise ValueError("eval_split must be in (0, 1) when evaluation is enabled")
    root = Path(training.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    validate_checkpoint_storage(root)
    accumulation = int(parameters.get("gradient_accumulation_steps", 8))
    state_dropout_prob = float(parameters.get("state_dropout_prob", 0.0))
    if not 0.0 <= state_dropout_prob <= 1.0:
        raise ValueError("SLA state_dropout_prob must be in [0, 1]")
    logging.info("State dropout probability: %g", state_dropout_prob)
    config = model_config(asdict(policy))
    trainable = nnx.All(nnx.Param, nnx.Not(config.get_freeze_filter()))
    logging.info(
        "global_micro_batch:%d accumulation:%d effective_batch:%d steps:%d",
        training.batch_size,
        accumulation,
        training.batch_size * accumulation,
        training.steps,
    )
    with phase("Loading dataset, episode split and training statistics"):
        train_data, eval_data, stats, split = make_datasets(policy, training)
    logging.info(
        "Train frames:%d eval frames:%d episodes:%s RGB views:2 state:13 action:9 "
        "horizon:%d stride:%d",
        len(train_data),
        len(eval_data) if eval_data is not None else 0,
        {k: len(v) for k, v in split.items()},
        policy.action_horizon,
        policy.action_stride,
    )
    assets = {
        "policy": asdict(policy),
        "training": asdict(training),
        "stats": stats,
        "split": split,
        "tokenizer_path": str(Path(parameters["tokenizer_path"]).resolve()),
    }
    if training.resume:
        previous = resolve_checkpoint(root)
        with phase(f"Restoring model from {previous}"):
            model, saved = load_model(previous)
        if saved["split"] != split or saved["policy"] != json.loads(json.dumps(assets["policy"])):
            raise ValueError("Resume requires matching policy configuration and episode split")
        for field in ("batch_size", "seed", "steps", "lr", "image_aug", "dataset_root"):
            if saved["training"][field] != assets["training"][field]:
                raise ValueError(f"Resume configuration mismatch: {field}")
        assets = saved
        if stats != saved["stats"]:
            raise ValueError("Training statistics changed; check the source dataset")
        stats = saved["stats"]
    else:
        if any(p.name.isdigit() for p in root.iterdir()):
            raise FileExistsError("Checkpoints already exist; use resume or a new output_dir")
        with phase("Loading SLA pretrained weights"):
            model, report = initialize_model(asdict(policy), training.seed)
        logging.info("Pretrained weight import: %s", report)
        (root / "weight_import.json").write_text(json.dumps(report, indent=2))
        assets["weight_import"] = report
    graph, params = nnx.split(model)
    del model
    mesh = make_mesh(int(parameters.get("fsdp_devices", jax.device_count())))
    logging.info("Device mesh: %s", dict(mesh.shape))
    with phase("Casting and sharding model parameters"):
        params = nnx_utils.state_map(
            params,
            config.get_freeze_filter(),
            lambda value: value.replace(value.value.astype(jnp.bfloat16)),
        )
        params = jax.device_put(params, fsdp_sharding(params, mesh))
        jax.block_until_ready(params)
    peak = training.lr or 2.5e-5
    warmup = int(parameters.get("warmup_steps", 1000))
    schedule = optax.warmup_cosine_decay_schedule(
        peak / (warmup + 1), peak, warmup, max(training.steps, warmup + 1), 2.5e-6
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adamw(schedule, b1=0.9, b2=0.95, weight_decay=1e-10)
    )
    with phase("Initializing sharded optimizer state"):
        optimizer = initialize_optimizer_state(tx, params.filter(trainable), mesh)
    total_parameters = sum(math.prod(v.shape) for v in jax.tree.leaves(params))
    trainable_parameters = sum(
        math.prod(v.shape) for v in jax.tree.leaves(params.filter(trainable))
    )
    from lerobot.utils.utils import format_big_number

    logging.info(
        "num_learnable_params=%d (%s)",
        trainable_parameters,
        format_big_number(trainable_parameters),
    )
    logging.info("num_total_params=%d (%s)", total_parameters, format_big_number(total_parameters))
    start, micro_batch = 0, 0
    if training.resume:
        template = {"optimizer": optimizer, "step": 0, "micro_batch": 0}
        restore_args = jax.tree.map(
            lambda value: (
                ocp.ArrayRestoreArgs(sharding=value.sharding)
                if isinstance(value, jax.Array)
                else ocp.RestoreArgs()
            ),
            template,
        )
        with phase("Restoring optimizer state, training step and data cursor"):
            state = ocp.PyTreeCheckpointer().restore(
                previous / "train_state", item=template, restore_args=restore_args
            )
        optimizer, start = state["optimizer"], int(state["step"])
        micro_batch = int(state["micro_batch"])
    tokenizer = make_tokenizer(assets["tokenizer_path"])
    iterator = batches(
        train_data, training.batch_size, training.num_workers, training.seed, micro_batch
    )
    audit = {"trainable": [], "frozen": []}
    from flax.traverse_util import flatten_dict

    for category, selected in (
        ("trainable", params.filter(trainable)),
        ("frozen", params.filter(config.get_freeze_filter())),
    ):
        audit[category] = list(flatten_dict(selected.to_pure_dict(), sep="/"))
    (root / "parameter_audit.json").write_text(json.dumps(audit, indent=2))

    @jax.jit
    def gradients(params, rng, obs, actions, mask):
        network = nnx.merge(graph, params)
        network.train()

        def objective(network):
            return network.compute_loss(
                rng, obs, actions, train=training.image_aug, action_mask=mask
            )

        return nnx.value_and_grad(objective, argnums=nnx.DiffState(0, trainable))(network)

    from functools import partial

    # 在编译图内累积大梯度树，避免每个 micro-batch 在 Python 中逐叶发射缩放/相加 kernel。
    accumulator_layout = fsdp_sharding(params.filter(trainable), mesh)
    initialize_accumulator = jax.jit(
        lambda selected: jax.tree.map(jnp.zeros_like, selected),
        out_shardings=accumulator_layout,
    )

    @partial(jax.jit, donate_argnums=(0,))
    def accumulate(accumulator, params, rng, obs, actions, mask):
        loss, grads = gradients(params, rng, obs, actions, mask)
        count = jnp.sum(mask)
        return jax.tree.map(lambda a, g: a + g * count, accumulator, grads), loss

    @partial(jax.jit, donate_argnums=(0,))
    def average_gradients(accumulator, weight):
        grads = jax.tree.map(lambda x: x / jnp.maximum(weight, 1), accumulator)
        return grads, optax.global_norm(grads)

    @partial(jax.jit, donate_argnums=(0, 1))
    def update(params, optimizer, grads):
        selected = params.filter(trainable)
        updates, optimizer = tx.update(grads, optimizer, selected)
        network = nnx.merge(graph, params)
        nnx.update(network, optax.apply_updates(selected, updates))
        return nnx.state(network), optimizer

    @jax.jit
    def validate(params, rng, obs, actions, mask):
        network = nnx.merge(graph, params)
        network.eval()
        return network.compute_loss(rng, obs, actions, train=False, action_mask=mask)

    destination = resolve_checkpoint(root) if training.resume else None
    progress = TrainingProgress(
        training.steps,
        start,
        training.batch_size * accumulation,
        len(train_data),
        training.eval_steps,
        training.save_freq,
        started_at,
        episodes=len(split["train"]),
    )
    logging.info(
        "Start offline training step:%d/%d; exclude the first compiled update from ETA",
        start,
        training.steps,
    )
    for step in range(start, training.steps):
        step_started = time.perf_counter()
        data_s, eval_s, save_s = 0.0, None, None
        total_grads = initialize_accumulator(params.filter(trainable))
        losses, weight = [], 0
        for micro in range(accumulation):
            micro_step = step * accumulation + micro
            data_started = time.perf_counter()
            data_phase = (
                phase("Loading and preprocessing the first batch")
                if step == start and micro == 0
                else nullcontext()
            )
            with data_phase:
                # 按样本独立采样，全局微批次索引保证断点恢复后掩码可复现。
                drop_state = None
                if state_dropout_prob:
                    state_rng = np.random.default_rng([micro_step, training.seed])
                    drop_state = state_rng.random(training.batch_size) < state_dropout_prob
                obs, actions, mask = prepare_batch(
                    next(iterator),
                    stats,
                    policy.welding_prompt_fields,
                    tokenizer,
                    drop_state=drop_state,
                )
            data_s += time.perf_counter() - data_started
            rng = jax.random.fold_in(jax.random.key(training.seed), micro_step)
            compilation = (
                phase("First backward pass (JAX compilation/cache loading)")
                if step == start and micro == 0
                else nullcontext()
            )
            with set_mesh(mesh), compilation:
                total_grads, loss = accumulate(total_grads, params, rng, obs, actions, mask)
                if step == start and micro == 0:
                    jax.block_until_ready(loss)
            losses.append(loss)
            weight += int(mask.sum())
        # 一个优化步只回读一次 loss；数据加载可与前一个 micro-batch 的 GPU 计算重叠。
        grads, norm = average_gradients(total_grads, weight)
        losses = jax.device_get(jnp.stack(losses)).tolist()
        if not all(math.isfinite(loss) for loss in losses):
            raise FloatingPointError(f"Non-finite SLA loss: step={step}")
        grad_norm = float(norm)
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite SLA gradient: step={step}")
        params, optimizer = update(params, optimizer, grads)
        jax.block_until_ready((params, optimizer))
        # 梯度已用完，释放显存后再为下一步分配累积缓冲。
        del grads
        step_s = time.perf_counter() - step_started
        record = {
            "step": step + 1,
            "loss": sum(losses) / accumulation,
            "grad_norm": grad_norm,
            "learning_rate": float(schedule(step)),
        }
        if training.eval_steps and (step + 1) % training.eval_steps == 0:
            eval_started = time.perf_counter()
            count = max(
                1, (training.max_eval_samples + training.batch_size - 1) // training.batch_size
            )
            evaluation = batches(eval_data, training.batch_size, 0, training.seed)
            values = []
            with phase(f"Evaluation step {step + 1}, {count} batches"):
                for index in range(count):
                    obs, actions, mask = prepare_batch(
                        next(evaluation), stats, policy.welding_prompt_fields, tokenizer
                    )
                    with set_mesh(mesh):
                        values.append(
                            float(validate(params, jax.random.key(index), obs, actions, mask))
                        )
            record["eval_loss"] = sum(values) / len(values)
            eval_s = time.perf_counter() - eval_started
            record["eval_s"] = eval_s
        if (step + 1) % training.save_freq == 0 or step + 1 == training.steps:
            save_started = time.perf_counter()
            with phase(f"Saving checkpoint step {step + 1}"):
                destination = save_checkpoint(
                    root,
                    step + 1,
                    params,
                    {
                        "optimizer": optimizer,
                        "step": step + 1,
                        "micro_batch": (step + 1) * accumulation,
                    },
                    assets,
                )
            save_s = time.perf_counter() - save_started
            record["save_s"] = save_s
            logging.info("checkpoint:%s", destination)
        record.update(progress.record(step + 1, step_s, data_s, step_s - data_s, eval_s, save_s))
        memory = {str(d): d.memory_stats() for d in jax.local_devices()}
        record["memory_gb"] = {
            d: s.get("peak_bytes_in_use", s["bytes_in_use"]) / 2**30
            for d, s in memory.items()
            if s and "bytes_in_use" in s
        }
        record["gpu_mem_gb"] = max(record["memory_gb"].values(), default=0.0)
        progress.track(record)
        if (
            step < start + 2
            or (step + 1) % training.log_freq == 0
            or "eval_loss" in record
            or save_s is not None
        ):
            progress.log(record)
            with (root / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
    logging.info("End of training; checkpoint:%s", destination)
    return destination
