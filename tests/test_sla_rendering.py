"""SLA 推理与 EGL 阴影渲染的设备隔离回归测试。"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.sla.pipeline import SLAPipeline


@pytest.mark.parametrize("visible", [None, "0,1"])
def test_deployment_keeps_render_gpu_visible(monkeypatch, visible):
    """JAX 按运行时设备选卡，不能把配置中的 EGL GPU 从可见列表中隐藏。"""
    from welding_path_vla.policies import simulation_rollout
    from welding_path_vla.policies.sla.runtime import SLARuntime

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    if visible is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.setattr(SLARuntime, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(simulation_rollout, "deploy_episodes", lambda *args: [])
    config = AppConfig.load("configs/deploy/sla_curve_plate.yaml")
    config.camera.render_gpu_device_id = 1

    SLAPipeline().deploy_simulation(config, "unused")

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == visible
    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"


def test_deployment_preserves_explicit_egl_device(monkeypatch):
    """显式环境变量仍优先于配置，避免覆盖调用方的设备选择。"""
    from welding_path_vla.policies import simulation_rollout
    from welding_path_vla.policies.sla.runtime import SLARuntime

    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "0")
    monkeypatch.setattr(SLARuntime, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(simulation_rollout, "deploy_episodes", lambda *args: [])
    SLAPipeline().deploy_simulation(AppConfig.load("configs/deploy/sla_curve_plate.yaml"), "unused")
    assert os.environ["MUJOCO_EGL_DEVICE_ID"] == "0"


@pytest.mark.skipif(
    not os.environ.get("SLA_RENDER_CHECKPOINT"),
    reason="Requires a trained SLA checkpoint and two EGL/CUDA GPUs",
)
def test_real_sla_inference_preserves_camera_pixels(monkeypatch):
    """固定场景和关节状态下，真实推理不能污染后续相机原始像素。

    使用 SLA_RENDER_CHECKPOINT 指向已训练权重后可执行真实双卡验收；
    保留原有阴影，并在推理后连续渲染两次以捕获延迟出现的花屏。
    """
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("MUJOCO_EGL_DEVICE_ID", raising=False)
    from welding_path_vla.policies import simulation_rollout
    from welding_path_vla.policies.base import Observation
    from welding_path_vla.simulation.evaluation_scenes import config_for_scene
    from welding_path_vla.simulation.welding_env import WeldingEnv

    def verify(config, runtime):
        """在实际部署入口加载的运行时旁创建同一固定场景。"""
        bank = json.loads(Path(config.deployment.scene_bank_path).read_text())
        scene = next(s for s in bank["scenes"] if s["task"]["task_id"] == "curve_plate")
        config = config_for_scene(config, scene)
        simulation = WeldingEnv(config, config.deployment.seed)
        try:
            simulation.reset()
            simulation.apply_scene_state(scene)
            before = simulation.images_from_observation(simulation.observe())
            state = simulation.state()
            observation = Observation.from_state(
                0,
                before,
                np.r_[state.joint_position, state.tcp.position, state.tcp.quaternion_wxyz],
                config.task,
            )
            runtime.predict_absolute_chunk(observation)
            for _ in range(2):
                after = simulation.images_from_observation(simulation.observe())
                for name in before:
                    error = np.abs(before[name].astype(float) - after[name]).mean()
                    assert error < 0.1, f"{name}: inference changed static RGB pixels, MAE={error}"
        finally:
            simulation.close()
        return []

    monkeypatch.setattr(simulation_rollout, "deploy_episodes", verify)
    SLAPipeline().deploy_simulation(
        AppConfig.load("configs/deploy/sla_curve_plate.yaml"),
        os.environ["SLA_RENDER_CHECKPOINT"],
    )
