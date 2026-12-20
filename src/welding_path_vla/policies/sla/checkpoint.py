"""SLA 原生 Orbax 权重导入和可离线加载的项目产物。"""

from __future__ import annotations

import errno
import fcntl
import inspect
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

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


def resolve_jax_dtype(inference_dtype: str | None) -> tuple[str | None, Any]:
    """解析推理精度字符串为标准名称与对应的 JAX dtype。

    Args:
        inference_dtype: 精度名称（支持 ``bfloat16``、``float32``、``float16`` 及简写）。

    Returns:
        ``(标准精度名, jax.numpy.dtype)`` 二元组；未指定时返回 ``(None, None)``。
    """
    if not inference_dtype:
        return None, None
    import jax.numpy as jnp

    aliases = {
        "bfloat16": ("bfloat16", jnp.bfloat16),
        "bf16": ("bfloat16", jnp.bfloat16),
        "float32": ("float32", jnp.float32),
        "fp32": ("float32", jnp.float32),
        "float16": ("float16", jnp.float16),
        "fp16": ("float16", jnp.float16),
    }
    key = inference_dtype.strip().lower()
    if key not in aliases:
        raise ValueError(
            f"Unsupported SLA inference_dtype: {inference_dtype!r} "
            "(expected bfloat16, float32, or float16)"
        )
    return aliases[key]


def model_config(policy, *, dtype: str | None = None):
    """从项目配置构造保留 32D 参数布局的原生模型。"""
    from .core.models.pi0_config import Pi0Config

    parameters = policy.get("parameters", {})
    mode = parameters.get("finetune_mode", "lora")
    if mode not in ("lora", "full", "action_expert"):
        raise ValueError("SLA finetune_mode must be lora, full or action_expert")

    return Pi0Config(
        dtype=dtype or "bfloat16",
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


def default_synthetic_stats() -> dict[str, dict[str, list[float]]]:
    """构造免 checkpoint 裸测使用的恒等分位数统计，避免归一化产生异常值。"""
    return {
        "observation.state": {"q01": [-1.0] * 13, "q99": [1.0] * 13},
        "action": {"q01": [-1.0] * 9, "q99": [1.0] * 9},
    }


def is_raw_pretrained_dir(path: str | Path) -> bool:
    """判断路径是否为不含 ``assets/sla.json`` 的上游裸权重目录（如 ``SLA_base``）。"""
    root = Path(path).resolve()
    return (root / "params").is_dir() and not (root / "assets" / "sla.json").is_file()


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
    # Orbax 0.12.8 在处理器上配置锁页内存传输，旧版在单次保存参数中配置。
    transfer = {"enable_pinned_host_transfer": True}
    per_save = "enable_pinned_host_transfer" in inspect.signature(ocp.args.PyTreeSave).parameters
    handler = ocp.PyTreeCheckpointHandler(save_concurrent_gb=4, **({} if per_save else transfer))
    with ocp.Checkpointer(handler) as checkpointer:
        args = ocp.args.PyTreeSave(
            {"params": params.to_pure_dict()}, **(transfer if per_save else {})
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


def load_model(path, *, inference_dtype: str | None = None):
    """仅依靠 checkpoint 参数和资产重建模型，不访问预训练来源。

    Args:
        path: 完整 SLA checkpoint 根目录或指定步数目录。
        inference_dtype: 可选推理精度覆盖（如 ``bfloat16``），直接按目标精度恢复权重以节省显存。

    Returns:
        ``(eval 模式模型, 资产字典)``。
    """
    from .core.models.model import restore_params

    target = resolve_checkpoint(path)
    assets = json.loads((target / "assets/sla.json").read_text())
    assets["tokenizer_path"] = str(target / assets["tokenizer_path"])
    dtype_name, jax_dtype = resolve_jax_dtype(inference_dtype)
    config = (
        model_config(assets["policy"])
        if dtype_name is None
        else model_config(assets["policy"], dtype=dtype_name)
    )
    model = config.load(restore_params(target / "params", restore_type=np.ndarray, dtype=jax_dtype))
    model.eval()
    return model, assets


def create_random_model(policy, *, inference_dtype: str | None = "bfloat16", seed: int = 0):
    """按目标精度直接生成随机权重模型，避免先创建 float32 导致 16GB 显存峰值溢出。

    Args:
        policy: SLA 策略配置字典。
        inference_dtype: 权重与计算精度，默认 ``bfloat16``（约 6.7 GB）。
        seed: 权重初始化随机种子。

    Returns:
        可直接执行推理测速的 eval 模式模型。
    """
    import jax
    import jax.numpy as jnp
    from flax import nnx

    dtype_name, jax_dtype = resolve_jax_dtype(inference_dtype or "bfloat16")
    target_dtype = jax_dtype if jax_dtype is not None else jnp.bfloat16
    config = model_config(policy, dtype=dtype_name)
    abstract_model = nnx.eval_shape(config.create, jax.random.key(seed))
    graphdef, state = nnx.split(abstract_model)
    leaves, treedef = jax.tree.flatten(state.to_pure_dict())
    keys = jax.random.split(jax.random.key(seed), max(len(leaves), 1))
    scale = jnp.asarray(0.02, dtype=target_dtype)
    arrays = [
        (
            jax.random.normal(key, leaf.shape, dtype=target_dtype) * scale
            if jnp.issubdtype(leaf.dtype, jnp.floating)
            else jnp.zeros(leaf.shape, dtype=leaf.dtype)
        )
        for key, leaf in zip(keys, leaves, strict=False)
    ]
    state.replace_by_pure_dict(jax.tree.unflatten(treedef, arrays))
    model = nnx.merge(graphdef, state)
    model.eval()
    return model


def load_pretrained_model(
    path,
    policy,
    *,
    inference_dtype: str | None = "bfloat16",
    seed: int = 0,
):
    """直接加载上游裸权重目录（如 ``checkpoints/SLA_base``）用于免微调延迟基准。

    Args:
        path: 含 ``params/`` 子目录的上游预训练权重路径。
        policy: SLA 策略配置字典。
        inference_dtype: 恢复权重与计算的精度，默认 ``bfloat16``。
        seed: 缺失 LoRA 权重初始化种子。

    Returns:
        可直接执行推理测速的 eval 模式模型。
    """
    import jax
    import jax.numpy as jnp
    from flax import nnx, traverse_util

    from .core.models.model import restore_params

    dtype_name, jax_dtype = resolve_jax_dtype(inference_dtype)
    config = model_config(policy, dtype=dtype_name)
    abstract_model = nnx.eval_shape(config.create, jax.random.key(seed))
    graphdef, state = nnx.split(abstract_model)
    expected: dict[str, Any] = dict(traverse_util.flatten_dict(state.to_pure_dict(), sep="/"))
    restored = restore_params(
        Path(path).resolve() / "params", restore_type=np.ndarray, dtype=jax_dtype
    )
    loaded: dict[str, Any] = dict(traverse_util.flatten_dict(restored, sep="/"))
    missing = sorted(set(expected) - set(loaded))
    extra = sorted(set(loaded) - set(expected))
    if any("lora" not in key for key in missing) or any(
        not key.startswith("align_projector/") for key in extra
    ):
        raise ValueError(f"Incomplete SLA parameters: missing={missing}, unexpected={extra}")
    rng = np.random.default_rng(seed)
    fill_dtype = jax_dtype if jax_dtype is not None else jnp.float32
    for key in missing:
        shape = expected[key].shape
        values = (
            np.zeros(shape, dtype=np.float32)
            if key.endswith("lora_b")
            else rng.normal(0.0, 0.01, shape).astype(np.float32)
        )
        expected[key] = jnp.asarray(values, dtype=fill_dtype)
    for key in set(expected) & set(loaded):
        if expected[key].shape != loaded[key].shape:
            raise ValueError(f"SLA parameter shape mismatch: {key}")
        expected[key] = loaded[key]
    state.replace_by_pure_dict(traverse_util.unflatten_dict(expected, sep="/"))
    model = nnx.merge(graphdef, state)
    model.eval()
    return model
