"""SLA 原生 Orbax 权重导入和可离线加载的项目产物。"""

from __future__ import annotations

import errno
import fcntl
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

TRAIN_STATE_STREAM_BYTES = 2 * 2**30


def validate_checkpoint_storage(root):
    """训练前检查 Orbax 所需文件锁，避免计算完成后才发现存储不兼容。"""
    try:
        with tempfile.TemporaryFile(dir=root) as probe:
            fcntl.lockf(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno == errno.ENOLCK:
            raise ValueError(
                f"SLA checkpoint directory does not support file locks: {root}; "
                "set training.output_dir to local storage or a symlink to a local directory"
            ) from error
        raise


def model_config(policy):
    """从项目配置构造保留 32D 参数布局的原生模型。"""
    from .core.models.pi0_config import Pi0Config

    parameters = policy.get("parameters", {})
    mode = parameters.get("finetune_mode", "lora")
    if mode not in ("lora", "full", "action_expert"):
        raise ValueError("SLA finetune_mode must be lora, full or action_expert")

    return Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora" if mode == "lora" else "gemma_2b",
        action_expert_variant="gemma_300m",
        train_vision_encoder=mode == "full"
        or (mode == "lora" and parameters.get("train_vision_encoder", False)),
        action_expert_only=mode == "action_expert",
        action_dim=32,
        action_horizon=policy["action_horizon"],
        rtc_training_max_delay=parameters.get("rtc_training_max_delay", 0),
        max_token_len=200,
    )


def resolve_checkpoint(path):
    """接受 run 或单个已完整写出的 step 目录。"""
    root = Path(path).resolve()
    if (root / "assets" / "sla.json").is_file():
        return root
    steps = sorted(
        (p for p in root.iterdir() if p.name.isdigit() and (p / "assets" / "sla.json").is_file()),
        key=lambda p: int(p.name),
    )
    if not steps:
        raise FileNotFoundError(f"No complete SLA checkpoint found under: {root}")
    return steps[-1]


def initialize_model(policy, seed=0):
    """完整校验主干，只初始化新增 LoRA，并报告排除的对齐投影参数。"""
    import jax
    from flax import nnx, traverse_util

    from .core.models.model import restore_params

    config = model_config(policy)
    model = nnx.eval_shape(config.create, jax.random.key(seed))
    state = nnx.state(model)
    expected = traverse_util.flatten_dict(state.to_pure_dict(), sep="/")
    source = (
        resolve_checkpoint(policy["checkpoint"])
        if policy.get("checkpoint")
        else Path(policy["parameters"]["pretrained_model"]).resolve()
    )
    loaded = traverse_util.flatten_dict(
        restore_params(source / "params", restore_type=np.ndarray), sep="/"
    )
    missing = sorted(set(expected) - set(loaded))
    extra = sorted(set(loaded) - set(expected))
    if any("lora" not in key for key in missing) or any(
        not key.startswith("align_projector/") for key in extra
    ):
        raise ValueError(f"Incomplete SLA parameters: missing={missing}, unexpected={extra}")
    random = np.random.default_rng(seed)
    for key in missing:
        shape = expected[key].shape
        expected[key] = (
            np.zeros(shape, dtype=np.float32)
            if key.endswith("lora_b")
            else random.normal(0, 0.01, shape).astype(np.float32)
        )
    for key in set(expected) & set(loaded):
        if expected[key].shape != loaded[key].shape:
            raise ValueError(f"SLA parameter shape mismatch: {key}")
        expected[key] = loaded[key]
    state.replace_by_pure_dict(traverse_util.unflatten_dict(expected, sep="/"))
    nnx.update(model, state)
    report = {
        "source": str(source),
        "loaded_leaves": len(loaded) - len(extra),
        "new_lora": missing,
        "excluded": extra,
        "revision": "5bbdf3012ab643554aa2eb83ddeae9ace3dce476",
    }
    return model, report


def save_train_state(checkpointer, path, train_state):
    """逐张量保存大型优化器状态，避免 Orbax 批量复制整棵树。"""
    import jax

    leaves = jax.tree.leaves(train_state)
    if sum(getattr(leaf, "nbytes", 0) for leaf in leaves) <= TRAIN_STATE_STREAM_BYTES:
        checkpointer.save(path, train_state)
        return

    path.mkdir()
    # 直接读取 GPU 分片到同一块 CPU 缓冲，避免 JAX 为每个原数组保留主机副本。
    gpu_leaves = [
        leaf
        for leaf in leaves
        if isinstance(leaf, jax.Array)
        and any(device.platform == "gpu" for device in leaf.devices())
    ]
    if gpu_leaves:
        import torch

        shard_bytes = max(
            shard.data.nbytes for leaf in gpu_leaves for shard in leaf.addressable_shards
        )
        buffer = torch.empty(shard_bytes, dtype=torch.uint8, device="cpu")
    gpu_ids = {id(leaf) for leaf in gpu_leaves}
    for index, leaf in enumerate(leaves):
        target = path / f"{index}.npy"
        if id(leaf) in gpu_ids:
            if not leaf.is_fully_addressable:
                raise ValueError("SLA checkpoint streaming requires all optimizer shards locally")
            mapped = np.lib.format.open_memmap(
                target, mode="w+", dtype=np.uint8, shape=(leaf.nbytes,)
            )
            array = mapped.view(leaf.dtype).reshape(leaf.shape)
            for shard in leaf.addressable_shards:
                if shard.replica_id == 0:
                    source = torch.from_dlpack(shard.data)
                    staging = buffer[: shard.data.nbytes]
                    staging.view(source.dtype).reshape(source.shape).copy_(source)
                    array[shard.index] = staging.numpy().view(leaf.dtype).reshape(source.shape)
            mapped.flush()
            del array, mapped
        elif isinstance(leaf, jax.Array):
            # 按原始字节保存，保留完整精度和扩展 dtype。
            np.save(target, np.asarray(leaf).reshape(-1).view(np.uint8), allow_pickle=False)
        else:
            np.save(target, leaf, allow_pickle=False)
    (path / "leaves.json").write_text(json.dumps(len(leaves)))


def restore_train_state(path, template):
    """按优化器模板逐张量恢复，兼容既有 Orbax 状态。"""
    import jax
    import orbax.checkpoint as ocp

    def restore_arg(value):
        if isinstance(value, jax.Array):
            return ocp.ArrayRestoreArgs(sharding=value.sharding)
        return ocp.RestoreArgs()

    manifest = path / "leaves.json"
    if not manifest.is_file():
        with ocp.PyTreeCheckpointer() as checkpointer:
            restore_args = jax.tree.map(restore_arg, template)
            return checkpointer.restore(path, item=template, restore_args=restore_args)

    leaves, layout = jax.tree.flatten(template)
    if json.loads(manifest.read_text()) != len(leaves):
        raise ValueError("SLA checkpoint optimizer state does not match the template")
    restored = []
    for index, leaf in enumerate(leaves):
        host = np.load(path / f"{index}.npy", mmap_mode="r", allow_pickle=False)
        if isinstance(leaf, jax.Array):
            value = host.view(leaf.dtype).reshape(leaf.shape)
            restored.append(jax.device_put(value, leaf.sharding).block_until_ready())
        else:
            restored.append(host.item())
    return jax.tree.unflatten(layout, restored)


def save_checkpoint(root, step, params, train_state, assets):
    """原子提交当前步的 Orbax checkpoint，保留此前已保存的各步。"""
    import orbax.checkpoint as ocp

    target = Path(root).resolve() / str(step)
    if target.exists():
        raise FileExistsError(target)
    staging = target.with_name(f".saving-{step}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    # 保留设备分片供 Orbax 直接序列化，避免在主机拼接整棵参数树。
    handler = ocp.PyTreeCheckpointHandler(save_concurrent_gb=4)
    with ocp.Checkpointer(handler) as checkpointer:
        args = ocp.args.PyTreeSave(
            {"params": params.to_pure_dict()}, enable_pinned_host_transfer=True
        )
        checkpointer.save(staging / "params", args=args)
        save_train_state(checkpointer, staging / "train_state", train_state)
    asset_dir = staging / "assets"
    asset_dir.mkdir()
    shutil.copyfile(assets["tokenizer_path"], asset_dir / "paligemma_tokenizer.model")
    saved = {**assets, "tokenizer_path": "assets/paligemma_tokenizer.model", "step": step}
    (asset_dir / "sla.json").write_text(json.dumps(saved, ensure_ascii=False, indent=2))
    staging.rename(target)
    return target


def load_model(path):
    """仅依靠 checkpoint 参数和资产重建模型，不访问预训练来源。"""
    from .core.models.model import restore_params

    target = resolve_checkpoint(path)
    assets = json.loads((target / "assets/sla.json").read_text())
    assets["tokenizer_path"] = str(target / assets["tokenizer_path"])
    model = model_config(assets["policy"]).load(
        restore_params(target / "params", restore_type=np.ndarray)
    )
    model.eval()
    return model, assets
