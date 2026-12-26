"""验证固定场景的动作采样与前序场景的预测次数无关。"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.geometry import quaternion_to_matrix, rotation_to_6d_rows
from welding_path_vla.policies.runtime import LeRobotRuntime
from welding_path_vla.policies.simulation_rollout import rollout_episode
from welding_path_vla.policies.sla import runtime as sla_runtime
from welding_path_vla.policies.spec import ACT
from welding_path_vla.simulation import WeldingEnv
from welding_path_vla.simulation.evaluation_scenes import config_for_scene


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_fixed_scene_restarts_action_sampling(backend, tmp_path, monkeypatch):
    """重用真实运行时，在不同长度的前序 rollout 后比较同一场景的噪声。"""
    base = AppConfig.load("configs/act.yaml")
    base.camera.width = base.camera.height = 32
    base.deployment.record_video = False
    scenes = []
    env = WeldingEnv(AppConfig.load("configs/pipe_top.yaml"), seed=7, camera_observations=False)
    try:
        for episode in range(2):
            env.reset(seed=7 + episode)
            env.randomize_workpiece(np.random.default_rng(7 + episode))
            scenes.append({**env.scene_state(), "episode": episode})
    finally:
        env.close()
    lead_in, target = scenes

    if backend == "jax":
        jax = pytest.importorskip("jax")
        pytest.importorskip("flax")
        device = jax.devices("cpu")[0]
        runtime = sla_runtime.SLARuntime(
            None, {"stats": {}, "policy": {}}, None, device, 1, 1, jax.random.key(0)
        )
        monkeypatch.setattr(sla_runtime, "prepare_batch", lambda *args: (None, None, None))
        runtime.sample_actions = lambda key, obs, num_steps: jax.random.normal(key, (1, 1, 9))

        def sample():
            return runtime.predict_normalized({})

    else:
        resettable = SimpleNamespace(reset=lambda: None)
        runtime = LeRobotRuntime(resettable, resettable, resettable, "cpu", ACT)

        def sample():
            return torch.randn(1, 1, 9).numpy()

    draws = []

    def predict_chunk(self, observation):
        draws.append(np.asarray(sample()).copy())
        state = observation.state
        rotation = quaternion_to_matrix(state[9:13])
        return np.concatenate((state[6:9], rotation_to_6d_rows(rotation)))[None]

    monkeypatch.setattr(type(runtime), "predict_absolute_chunk", predict_chunk)

    def play(scene, steps, label):
        config = config_for_scene(base, scene)
        config.deployment.max_steps = steps
        draws.clear()
        report = rollout_episode(config, runtime, scene["episode"], tmp_path / label, scene)
        assert report.steps == len(draws) == steps
        return report, np.stack(draws)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        preceding, _ = play(lead_in, 1, "short")
        first, first_draws = play(target, 2, "after_short")
        play(lead_in, 3, "long")
        second, second_draws = play(target, 2, "after_long")
        np.testing.assert_array_equal(first_draws, second_draws)
        assert first.inference_seed is not None
        assert first.inference_seed == second.inference_seed
        assert first.inference_seed != preceding.inference_seed
        assert not np.array_equal(first_draws[0], first_draws[1])

        base.deployment.inference_seed = 43
        resampled, resampled_draws = play(target, 2, "another_inference_seed")
        assert resampled.seed == first.seed
        assert resampled.inference_seed != first.inference_seed
        assert not np.array_equal(resampled_draws, first_draws)
