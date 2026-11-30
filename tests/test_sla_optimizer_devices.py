"""使用双虚拟 CPU 设备复现真实双卡优化器恢复布局问题。"""

import os
import subprocess
import sys

import pytest


def test_optimizer_resume_preserves_mesh(tmp_path):
    """真实 Orbax 恢复后，计数器与模型必须共享同一多设备 mesh。"""
    pytest.importorskip("jax")
    code = '''
import sys
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from welding_path_vla.policies.sla.training import initialize_optimizer_state
mesh = jax.sharding.Mesh(np.array(jax.devices()).reshape(1, 2), ('batch', 'fsdp'))
layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
params = {'weight': jax.device_put(jnp.ones((4, 4)), layout)}
tx = optax.adam(1e-3)
state = initialize_optimizer_state(tx, params, mesh)
args = jax.tree.map(lambda x: ocp.ArrayRestoreArgs(sharding=x.sharding), state)
cp = ocp.PyTreeCheckpointer()
cp.save(sys.argv[1], jax.device_get(state))
restored = cp.restore(sys.argv[1], item=state, restore_args=args)
assert all(len(x.devices()) == 2 for x in jax.tree.leaves(restored))
updates, state = jax.jit(tx.update)(params, restored, params)
assert all(np.isfinite(x).all() for x in jax.tree.leaves(updates))
'''
    environment = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
    }
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "optimizer")],
        env=environment, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
