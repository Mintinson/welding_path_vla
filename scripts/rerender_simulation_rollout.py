#!/usr/bin/env python3
"""使用固定场景和已保存关节轨迹重建部署视频，不重新运行策略。"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from common import cli, output_json

from welding_path_vla.core.config import AppConfig


@dataclass
class RerenderArguments:
    """指定待修复的 episode 和独立输出目录，保留原始视频供对照。"""

    episode: Path
    output: Path


@cli
def main(config: RerenderArguments) -> None:
    """从策略执行前状态恢复双相机帧，并补齐原 rollout 的终态帧。"""
    episode = config.episode
    settings = AppConfig.from_dict(json.loads((episode / "config.json").read_text()))
    if settings.deployment.mode != "scene":
        raise ValueError("Rerendering requires a fixed scene bank")
    os.environ.setdefault("MUJOCO_GL", settings.camera.offscreen_backend)
    if settings.camera.offscreen_backend == "egl" and settings.camera.render_gpu_device_id >= 0:
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", str(settings.camera.render_gpu_device_id))

    from welding_path_vla.dataset.video import VideoRecorder
    from welding_path_vla.policies.simulation_rollout import terminal_video_frame_count
    from welding_path_vla.simulation.evaluation_scenes import load_scene_bank
    from welding_path_vla.simulation.welding_env import WeldingEnv

    summary = json.loads((episode / "summary.json").read_text())
    bank = load_scene_bank(settings.deployment.scene_bank_path)
    scene = next(
        scene
        for scene in bank["scenes"]
        if scene["task"]["task_id"] == summary["task"] and scene["episode"] == summary["episode"]
    )
    # 独立目录避免覆盖源视频或把旧视频误认为重建结果。
    config.output.mkdir(parents=True, exist_ok=False)
    simulation = WeldingEnv(settings, summary["seed"])
    names = (settings.camera.global_name, settings.camera.wrist_name)
    recorder = VideoRecorder.start(config.output, names, settings.timing.policy_hz)
    try:
        simulation.reset()
        simulation.apply_scene_state(scene)
        with np.load(episode / "rollout.npz") as trace:
            for index, joints in enumerate(trace["observation_joint_position"]):
                simulation.set_joint_position(joints)
                # rollout 在执行动作后更新焊缝颜色，下一观测帧才包含这次更新。
                if index:
                    simulation.update_weld_visuals()
                recorder.append(simulation.images_from_observation(simulation.observe()))
            simulation.set_joint_position(trace["joint_position"][-1])
            simulation.update_weld_visuals()
            images = simulation.images_from_observation(simulation.observe())
            for _ in range(
                terminal_video_frame_count(summary["termination_reason"], settings.timing.policy_hz)
            ):
                recorder.append(images)
        videos = recorder.finish()
        output_json({"source_episode": str(episode), "videos": videos})
    finally:
        recorder.close()
        simulation.close()


if __name__ == "__main__":
    main()
