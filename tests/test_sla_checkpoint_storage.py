"""检查 Orbax 本地存储与 NFS 无锁错误的真实调用边界。"""

import errno

import pytest

from welding_path_vla.policies.sla.checkpoint import validate_checkpoint_storage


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
