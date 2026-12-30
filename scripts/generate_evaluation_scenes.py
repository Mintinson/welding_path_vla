#!/usr/bin/env python3
"""预生成 v3 四任务共用的分层固定评价场景库（T0 标称 + T1 视觉/位姿 OOD）。"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import mujoco
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.config_files import compose_config, merge_config
from welding_path_vla.simulation import WeldingEnv
from welding_path_vla.simulation.evaluation_scenes import SCENE_BANK_VERSION
from welding_path_vla.simulation.task_sampling import (
    sample_feasible_trajectory,
    sample_task_config,
)

# 桌面 Y 坐标三分区阈值（世界系米）：左侧往往位于初始腕部盲区，中/右区位于腕部视野内。
ZONE_LEFT_MAX_Y_M = -0.08
ZONE_RIGHT_MIN_Y_M = 0.08


def workspace_zone_for_y(y_m: float) -> str:
    """根据工件世界系 Y 坐标划分左、中、右三个工作分区。"""
    if y_m < ZONE_LEFT_MAX_Y_M:
        return "left"
    if y_m > ZONE_RIGHT_MIN_Y_M:
        return "right"
    return "center"


def target_zone_for_episode(episode: int, t0_count: int) -> str | None:
    """为 T0 场景均匀分配左/中/右工作区，保证盲区与可见区均被稳定覆盖。"""
    if episode >= t0_count:
        return None
    zones = ("left", "center", "right")
    return zones[episode % len(zones)]


def point_visible_in_camera(
    env: WeldingEnv,
    camera_name: str,
    world_point: np.ndarray,
    fovy_deg: float,
    margin: float = 0.92,
) -> bool:
    """按针孔相机模型判断三维世界点是否落在指定相机当前画面内。"""
    cam_id = env.name_id(mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    cam_pos = env.mj_data.cam_xpos[cam_id]
    cam_rot = env.mj_data.cam_xmat[cam_id].reshape(3, 3)
    local = cam_rot.T @ (world_point - cam_pos)
    depth = float(-local[2])
    if depth <= 0.02:
        return False
    half_y = depth * math.tan(math.radians(fovy_deg) * 0.5) * margin
    aspect = env.config.camera.width / float(env.config.camera.height)
    half_x = half_y * aspect
    return abs(float(local[0])) <= half_x and abs(float(local[1])) <= half_y


def configure_tier_randomization(config: AppConfig, tier: str, bright: bool) -> None:
    """按 T0（标称分布）或 T1（温和视觉/位姿 OOD）调整场景随机化范围。"""
    rand = config.randomization
    rand.max_sampling_attempts = max(30, rand.max_sampling_attempts)
    rand.task_group_size = 1
    if tier == "T1":
        # T1 围绕 v3 实拍标定光照 [0.90, 1.10] 温和外推，检验抗光照/曝光/位姿漂移能力。
        rand.lighting_intensity_range = [1.05, 1.22] if bright else [0.78, 0.95]
        rand.lighting_count_range = [2, 2]
        for name in (
            "workpiece_color_jitter",
            "workpiece_finish_jitter",
            "background_color_jitter",
            "lighting_azimuth_range_deg",
            "lighting_elevation_range_deg",
            "camera_exposure_jitter",
            "camera_white_balance_jitter",
            "camera_saturation_jitter",
            "camera_blur_jitter",
            "camera_noise_jitter",
        ):
            setattr(rand, name, getattr(rand, name) * 1.35)
        for name in ("xy_m", "yaw_deg"):
            setattr(rand, name, getattr(rand, name) * 1.15)
        rand.joint_degs = [min(13.0, value * 1.15) for value in rand.joint_degs]
    config.validate()


def save_bank(path: Path, bank: dict) -> None:
    """原子写入清单，使中断后可从已完成场景继续。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    """为每个 v3 任务采样分层可行场景（默认每任务 12 条 = 8 T0 + 4 T1）。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--task-dir", default="configs/tasks")
    parser.add_argument("--output", default="configs/evaluation_scenes_v3.json")
    parser.add_argument("--per-task", type=int, default=12)
    parser.add_argument("--t0-per-task", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--max-candidates", type=int, default=40)
    parser.add_argument("--tasks", nargs="*", help="只生成指定任务: 用于小规模验证")
    args = parser.parse_args()
    if args.per_task < 1 or not 0 <= args.t0_per_task <= args.per_task or args.max_candidates < 1:
        raise ValueError("invalid per-task, t0-per-task, or max-candidates arguments")

    base = AppConfig.load(args.base_config)
    task_paths = sorted(Path(args.task_dir).glob("*.yaml"))
    if args.tasks:
        task_paths = [path for path in task_paths if path.stem in args.tasks]
    if not task_paths:
        raise ValueError("no task YAML files selected")

    output = Path(args.output)
    if output.exists():
        bank = json.loads(output.read_text(encoding="utf-8"))
        if bank.get("version") != SCENE_BANK_VERSION or bank.get("complete"):
            raise ValueError(f"existing scene bank cannot be resumed: {output}")
    else:
        bank = {"version": SCENE_BANK_VERSION, "complete": False, "scenes": []}
    existing = {(scene["task"]["task_id"], scene["episode"]) for scene in bank["scenes"]}

    for task_index, task_path in enumerate(task_paths):
        task_base = AppConfig.from_dict(merge_config(base.as_dict(), compose_config(task_path)))
        for episode in range(args.per_task):
            if (task_path.stem, episode) in existing:
                continue
            tier = "T0" if episode < args.t0_per_task else "T1"
            desired_zone = target_zone_for_episode(episode, args.t0_per_task)
            direction = "forward" if episode % 2 == 0 else "reverse"
            last_error = ""
            for candidate in range(args.max_candidates):
                seed = args.seed + task_index * 1_000_000 + episode * 1_000 + candidate
                config = AppConfig.from_dict(task_base.as_dict())
                configure_tier_randomization(config, tier, bright=(episode // 2) % 2 == 0)
                config = sample_task_config(config, np.random.default_rng(seed + 17), direction)
                simulation = None
                try:
                    simulation = WeldingEnv(config, seed, camera_observations=False)
                    sample = sample_feasible_trajectory(
                        simulation, config, np.random.default_rng(seed)
                    )
                    if not sample.initial_tcp_offset_applied:
                        raise RuntimeError("initial TCP offset was not applied")
                    wp_pos = simulation.mj_model.body_pos[simulation.workpiece_id]
                    zone = workspace_zone_for_y(float(wp_pos[1]))
                    if desired_zone is not None and zone != desired_zone and candidate < 25:
                        last_error = f"zone {zone} != target {desired_zone}"
                        continue
                    mujoco.mj_kinematics(simulation.mj_model, simulation.mj_data)
                    mujoco.mj_camlight(simulation.mj_model, simulation.mj_data)
                    seam_mid = sample.seam.sample(0.5).position
                    wrist_visible = point_visible_in_camera(
                        simulation,
                        config.camera.wrist_name,
                        seam_mid,
                        config.camera.wrist_fovy_deg,
                    )
                    state = simulation.scene_state()
                    scene = {
                        "task": state["task"],
                        "episode": episode,
                        "scene": state["scene"],
                        "robot": state["robot"],
                        "workpiece": state["workpiece"],
                        "metadata": {
                            "tier": tier,
                            "workspace_zone": zone,
                            "wrist_visible_at_start": wrist_visible,
                        },
                    }
                    bank["scenes"].append(scene)
                    save_bank(output, bank)
                    print(
                        f"{task_path.stem} {episode + 1:2d}/{args.per_task} "
                        f"tier={tier} dir={direction:7s} zone={zone:6s} "
                        f"wrist_vis={wrist_visible!s:5s} seed={seed}",
                        flush=True,
                    )
                    break
                except (RuntimeError, ValueError) as error:
                    last_error = str(error)
                finally:
                    if simulation is not None:
                        simulation.close()
            else:
                raise RuntimeError(
                    f"no feasible scene for {task_path.stem} episode {episode} "
                    f"after {args.max_candidates} candidate seeds: {last_error}"
                )

    bank["scenes"].sort(key=lambda scene: (scene["task"]["task_id"], scene["episode"]))
    bank["complete"] = True
    save_bank(output, bank)
    print(f"Wrote {len(bank['scenes'])} feasible scenes to {output}", flush=True)


if __name__ == "__main__":
    main()
