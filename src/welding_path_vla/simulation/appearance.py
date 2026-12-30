"""工位外观域随机化与固定评价场景（scene bank）状态序列化。

将渲染外观随机化、顶灯方向/色温扰动、示教器显隐切换及 scene bank 导出/恢复
从 ``WeldingEnv`` 核心物理循环中独立出来，使环境类专注于运动学、控制与接触判断。
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from welding_path_vla.simulation.welding_env import WeldingEnv


def randomize_scene_appearance(env: WeldingEnv, rng: np.random.Generator) -> dict[str, Any]:
    """围绕 v3 实拍工位基准轻微随机化工件色调、顶灯、背景、示教器与相机光学参数。

    Args:
        env: 已完成模型与引用初始化的焊接环境。
        rng: 当前回合专用随机数生成器。

    Returns:
        写入 episode 元数据的视觉随机化参数字典。
    """
    rand = env.config.randomization
    model = env.mj_model

    # 1. 工件整件同向微偏色 + 局部表面微扰，保留各部件间原有金属明暗层次。
    shift = float(rng.uniform(-rand.workpiece_color_jitter, rand.workpiece_color_jitter))
    finish = rng.uniform(
        -rand.workpiece_finish_jitter,
        rand.workpiece_finish_jitter,
        size=len(env.workpiece_visual_geom_ids),
    )
    metal = env.nominal_workpiece_rgb + shift
    model.geom_rgba[env.workpiece_visual_geom_ids, :3] = np.clip(metal + finish[:, None], 0.05, 1.0)
    specular = float(rng.uniform(0.16, 0.26))
    shininess = float(rng.uniform(0.20, 0.60))
    model.mat_specular[env.workpiece_material_id] = specular
    model.mat_shininess[env.workpiece_material_id] = shininess
    model.mat_reflectance[env.workpiece_material_id] = 0.0

    # 2. 工作台与地面中性色调微扰。
    bg_jitter = rand.background_color_jitter
    table_shift = float(rng.uniform(-bg_jitter, bg_jitter))
    floor_shift = float(rng.uniform(-bg_jitter, bg_jitter))
    model.geom_rgba[env.table_visual_id, :3] = np.clip(
        env.nominal_table_rgba[:3] + table_shift, 0.15, 1.0
    )
    model.geom_rgba[env.floor_visual_id, :3] = np.clip(
        env.nominal_floor_rgba[:3] + floor_shift, 0.08, 0.45
    )

    # 3. 顶灯亮度、色温、位置、启用数量及照射方向扰动。
    light_low, light_high = rand.lighting_intensity_range
    light_scale = float(rng.uniform(light_low, light_high))
    color_temperature = float(rng.uniform(-0.08, 0.08))
    tint = np.array([1.0 + color_temperature, 1.0, 1.0 - color_temperature])
    model.light_diffuse[:] = np.clip(env.nominal_light_diffuse * light_scale * tint, 0.05, 1.0)
    model.light_pos[:] = env.nominal_light_pos + rng.uniform(
        [-0.08, -0.08, -0.05], [0.08, 0.08, 0.08], size=env.nominal_light_pos.shape
    )
    count_low, count_high = rand.lighting_count_range
    light_count = min(int(rng.integers(count_low, count_high + 1)), model.nlight)
    model.light_active[:] = False
    model.light_active[:light_count] = True

    nominal_azimuth = np.arctan2(env.nominal_light_dir[:, 1], env.nominal_light_dir[:, 0])
    nominal_elevation = np.arctan2(
        -env.nominal_light_dir[:, 2], np.linalg.norm(env.nominal_light_dir[:, :2], axis=1)
    )
    azimuth_offsets = rng.uniform(
        -rand.lighting_azimuth_range_deg, rand.lighting_azimuth_range_deg, size=model.nlight
    )
    elevation_offsets = rng.uniform(
        -rand.lighting_elevation_range_deg, rand.lighting_elevation_range_deg, size=model.nlight
    )
    azimuth = nominal_azimuth + np.radians(azimuth_offsets)
    elevation = np.clip(
        nominal_elevation + np.radians(elevation_offsets), np.radians(45.0), np.radians(89.0)
    )
    model.light_dir[:] = np.column_stack(
        (
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            -np.sin(elevation),
        )
    )
    model.vis.headlight.ambient[:] = np.clip(env.nominal_headlight_ambient * light_scale, 0.1, 0.6)
    model.vis.headlight.diffuse[:] = np.clip(
        env.nominal_headlight_diffuse * light_scale * tint, 0.2, 1.0
    )

    # 4. 示教器按实拍频次随机摆放或移出桌面，并同步更新动态不锈钢台面光照。
    has_pendant = bool(rng.random() < 0.65)
    pendant_pos = env.nominal_pendant_pos.copy()
    if has_pendant:
        pendant_pos[:2] += rng.uniform(-0.025, 0.025, size=2)
        pendant_yaw = float(rng.uniform(-0.18, 0.18))
        model.body_quat[env.pendant_id] = [
            np.cos(pendant_yaw / 2.0),
            0.0,
            0.0,
            np.sin(pendant_yaw / 2.0),
        ]
    else:
        pendant_pos[2] = -5.0
    model.body_pos[env.pendant_id] = pendant_pos
    if env.steel_table is not None:
        env.steel_table.set_lighting_variation(
            light_scale * (1.0 + table_shift), tint, has_pendant=has_pendant
        )
    env.table_lighting_scale = light_scale * (1.0 + table_shift)
    env.table_lighting_tint = tint.tolist()
    env.has_pendant = has_pendant

    # 5. 双相机延迟相位与光学退化按回合固定随机化。
    env.camera_delay_params = env.camera_delay.reset(rng)
    env.camera_effect_params = env.camera_effects.randomize(rng)
    return {
        "workpiece_rgb": metal[-1].tolist(),
        "workpiece_finish_offsets": finish.tolist(),
        "material_specular": specular,
        "material_shininess": shininess,
        "material_reflectance": 0.0,
        "table_color_shift": table_shift,
        "floor_color_shift": floor_shift,
        "light_scale": light_scale,
        "light_count": light_count,
        "light_azimuth_offsets_deg": azimuth_offsets.tolist(),
        "light_elevation_offsets_deg": elevation_offsets.tolist(),
        "light_color_temperature": color_temperature,
        "has_pendant": has_pendant,
        "camera_delay": env.camera_delay_params,
        "camera_effects": env.camera_effect_params,
    }


def export_scene_state(env: WeldingEnv) -> dict[str, Any]:
    """导出固定评价 scene bank 所需的完整场景、光照、机器人与工件状态。"""
    model = env.mj_model
    scene_cfg = env.config.scene
    return {
        "scene": {
            "layout": {
                "table_center_m": scene_cfg.table_center_m,
                "table_half_size_m": scene_cfg.table_half_size_m,
                "robot_base_position_m": scene_cfg.robot_base_position_m,
                "robot_base_yaw_deg": scene_cfg.robot_base_yaw_deg,
                "global_camera_position_table_m": scene_cfg.global_camera_position_table_m,
                "global_camera_target_table_m": scene_cfg.global_camera_target_table_m,
                "global_camera_up_table": scene_cfg.global_camera_up_table,
            },
            "camera": {
                "global_fovy_deg": env.config.camera.global_fovy_deg,
                "wrist_fovy_deg": env.config.camera.wrist_fovy_deg,
                "delay": env.camera_delay.export_state(),
                "effects": env.camera_effects.export_state(),
            },
            "lighting": {
                "diffuse": model.light_diffuse.tolist(),
                "position": model.light_pos.tolist(),
                "direction": model.light_dir.tolist(),
                "active": model.light_active.tolist(),
                "headlight_ambient": model.vis.headlight.ambient.tolist(),
                "headlight_diffuse": model.vis.headlight.diffuse.tolist(),
            },
            "background": {
                "table_rgb": model.geom_rgba[env.table_visual_id, :3].tolist(),
                "floor_rgb": model.geom_rgba[env.floor_visual_id, :3].tolist(),
                "pendant_pos": model.body_pos[env.pendant_id].tolist(),
                "pendant_quat": model.body_quat[env.pendant_id].tolist(),
                "has_pendant": bool(
                    getattr(env, "has_pendant", model.body_pos[env.pendant_id][2] > -1.0)
                ),
                "table_lighting_scale": float(getattr(env, "table_lighting_scale", 1.0)),
                "table_lighting_tint": list(getattr(env, "table_lighting_tint", [1.0, 1.0, 1.0])),
            },
        },
        "robot": {
            "joint_position_rad": env.mj_data.qpos[env.qpos_ids].tolist(),
            "joint_velocity_rad_s": env.mj_data.qvel[env.dof_ids].tolist(),
        },
        "workpiece": {
            "geometry": asdict(env.config.workpiece),
            "pose": {
                "position_m": model.body_pos[env.workpiece_id].tolist(),
                "quaternion_wxyz": model.body_quat[env.workpiece_id].tolist(),
            },
            "surface": {
                "visual_rgb": model.geom_rgba[env.workpiece_visual_geom_ids, :3].tolist(),
                "material_specular": float(model.mat_specular[env.workpiece_material_id]),
                "material_shininess": float(model.mat_shininess[env.workpiece_material_id]),
                "material_reflectance": float(model.mat_reflectance[env.workpiece_material_id]),
            },
        },
        "task": asdict(env.config.task),
    }


def apply_scene_state(env: WeldingEnv, state: dict[str, Any]) -> None:
    """将 scene bank 中保存的光照、外观、工件位姿和机器人状态恢复到环境。"""
    model = env.mj_model
    lighting = state["scene"]["lighting"]
    background = state["scene"]["background"]
    workpiece = state["workpiece"]
    surface = workpiece["surface"]

    model.light_diffuse[:] = lighting["diffuse"]
    model.light_pos[:] = lighting["position"]
    model.light_dir[:] = lighting["direction"]
    model.light_active[:] = lighting["active"]
    model.vis.headlight.ambient[:] = lighting["headlight_ambient"]
    model.vis.headlight.diffuse[:] = lighting["headlight_diffuse"]
    model.geom_rgba[env.table_visual_id, :3] = background["table_rgb"]
    model.geom_rgba[env.floor_visual_id, :3] = background["floor_rgb"]
    if "pendant_pos" in background:
        model.body_pos[env.pendant_id] = background["pendant_pos"]
    if "pendant_quat" in background:
        model.body_quat[env.pendant_id] = background["pendant_quat"]
    has_pendant = bool(
        background.get("has_pendant", float(model.body_pos[env.pendant_id][2]) > -1.0)
    )
    table_scale = float(background.get("table_lighting_scale", 1.0))
    raw_tint = background.get("table_lighting_tint", [1.0, 1.0, 1.0])
    table_tint = np.asarray(raw_tint, dtype=np.float32)
    env.has_pendant = has_pendant
    env.table_lighting_scale = table_scale
    env.table_lighting_tint = table_tint.tolist()
    if env.steel_table is not None:
        env.steel_table.set_lighting_variation(table_scale, table_tint, has_pendant=has_pendant)

    camera_state = state["scene"].get("camera", {})
    if "delay" in camera_state:
        env.camera_delay.apply_state(camera_state["delay"])
    if "effects" in camera_state:
        env.camera_effects.apply_state(camera_state["effects"])

    model.body_pos[env.workpiece_id] = workpiece["pose"]["position_m"]
    model.body_quat[env.workpiece_id] = workpiece["pose"]["quaternion_wxyz"]
    model.geom_rgba[env.workpiece_visual_geom_ids, :3] = surface["visual_rgb"]
    model.mat_specular[env.workpiece_material_id] = surface["material_specular"]
    model.mat_shininess[env.workpiece_material_id] = surface["material_shininess"]
    model.mat_reflectance[env.workpiece_material_id] = surface["material_reflectance"]

    joints = np.asarray(state["robot"]["joint_position_rad"], dtype=np.float64)
    env.set_joint_position(joints)
    env.mj_data.qvel[env.dof_ids] = state["robot"]["joint_velocity_rad_s"]
    env.robosuite_sim.forward()
