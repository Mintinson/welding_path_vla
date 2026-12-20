"""检查 Orbax 本地存储与 NFS 无锁错误的真实调用边界。"""

import errno
from types import SimpleNamespace

import numpy as np
import pytest

from welding_path_vla.policies.sla.checkpoint import save_checkpoint, validate_checkpoint_storage


def test_checkpoint_storage_supports_local_locks(tmp_path):
    """正常本机文件系统应通过真实文件锁探针。"""
    validate_checkpoint_storage(tmp_path)


def test_checkpoint_storage_reports_missing_locks(tmp_path, monkeypatch):
    """捕获 NFS 实际出现的 ENOLCK，给出可执行的本机磁盘修复路径。"""

    def unavailable(*args):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr("fcntl.lockf", unavailable)
    with pytest.raises(ValueError, match=r"training\.output_dir"):
        validate_checkpoint_storage(tmp_path)


def test_checkpoint_passes_device_arrays_to_orbax(tmp_path, monkeypatch):
    """保存时保留原始 JAX 数组，让 Orbax 管理分片传输和写入。"""
    jax = pytest.importorskip("jax")
    ocp = pytest.importorskip("orbax.checkpoint")
    tokenizer = tmp_path / "tokenizer.model"
    tokenizer.write_bytes(b"test tokenizer")
    values = jax.device_put(np.asarray([1.0, 2.0], dtype=np.float32))
    params = SimpleNamespace(to_pure_dict=lambda: {"weights": values})
    wrapped_save = ocp.Checkpointer.save
    saved_items = []

    def verify_device_arrays(self, directory, *positional, **keywords):
        args = keywords.get("args")
        payload = args.item if args is not None else positional[0]
        array = payload["params"]["weights"] if "params" in payload else payload["optimizer"]
        assert array is values
        saved_items.append(directory.name)
        return wrapped_save(self, directory, *positional, **keywords)

    monkeypatch.setattr(ocp.Checkpointer, "save", verify_device_arrays)
    path = save_checkpoint(
        tmp_path, 1, params, {"optimizer": values}, {"tokenizer_path": str(tokenizer)}
    )
    assert saved_items == ["params", "train_state"]
    assert (path / "assets/sla.json").is_file()
