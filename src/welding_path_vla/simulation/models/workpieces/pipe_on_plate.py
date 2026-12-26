"""任务 1：方形底板上的竖直空心圆管顶口焊缝规格（``pipe_on_plate``）。"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from welding_path_vla.core.config import AppConfig, TaskConfig, WorkpieceConfig
from welding_path_vla.simulation.models.mesh_builders import (
    PLATE_RGBA,
    STEEL_RGBA,
    append_geom_pair,
    append_pipe_ring_mesh,
    element,
    register_texture_material,
    visual,
)
from welding_path_vla.simulation.models.workpieces.base import WorkpieceSpec
from welding_path_vla.simulation.robosuite_compat import array_to_string
from welding_path_vla.simulation.tasks import CircularSeamPath, SeamPath


class PipeOnPlateSpec(WorkpieceSpec):
    """方形钢底板 + 空心氧化圆管顶口整周焊缝。"""

    kind = "pipe_on_plate"
    allowed_seams = ("pipe_top",)
    table_shadow_geom = "pipe_base_plate_visual"
    tilt_range_deg = 1.0

    def build_body(self, asset: ET.Element, body: ET.Element, config: AppConfig) -> None:
        del asset
        wp = config.workpiece
        plate = np.asarray(wp.pipe_plate_size_m) / 2.0
        append_geom_pair(
            body,
            {
                "name": "pipe_base_plate",
                "type": "box",
                "size": array_to_string(plate),
                "rgba": PLATE_RGBA,
            },
        )
        radius = wp.pipe_outer_radius_m - wp.pipe_wall_thickness_m / 2.0
        tangent_half = radius * np.tan(np.pi / wp.pipe_segments)
        z = plate[2] + wp.pipe_height_m / 2.0
        for idx in range(wp.pipe_segments):
            angle = 2.0 * np.pi * idx / wp.pipe_segments
            append_geom_pair(
                body,
                {
                    "name": f"pipe_wall_{idx:02d}",
                    "type": "box",
                    "pos": array_to_string([radius * np.cos(angle), radius * np.sin(angle), z]),
                    "size": array_to_string(
                        [wp.pipe_wall_thickness_m / 2.0, tangent_half, wp.pipe_height_m / 2.0]
                    ),
                    "quat": array_to_string([np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)]),
                    "rgba": STEEL_RGBA,
                },
            )

    def decorate_visuals(self, root: ET.Element, config: AppConfig) -> None:
        asset = element(root, "asset")
        body = element(root, ".//body[@name='workpiece']")
        register_texture_material(
            asset, "plate_finish", "plate_steel", 512, 512, specular="0.62", shininess="0.36"
        )
        ET.SubElement(
            asset,
            "texture",
            name="pipe_rust",
            type="cube",
            builtin="flat",
            width="256",
            height="256",
        )
        register_texture_material(
            asset, "pipe_rim_surface", "pipe_rim_mat", 512, 64, specular="0.24", shininess="0.22"
        )
        register_texture_material(
            asset,
            "pipe_inner_surface",
            "pipe_inner_mat",
            128,
            128,
            tex_type="cube",
            specular="0.06",
            shininess="0.10",
        )
        register_texture_material(
            asset,
            "pipe_foot_weld",
            "pipe_foot_weld_mat",
            512,
            64,
            specular="0.58",
            shininess="0.36",
        )
        element(root, "./asset/material[@name='workpiece_metal_material']").attrib.update(
            texture="pipe_rust", specular="0.22", shininess="0.28", reflectance="0"
        )
        element(body, "geom[@name='pipe_base_plate_visual']").attrib.update(
            rgba="0.48 0.49 0.50 1", material="plate_steel"
        )

        wp = config.workpiece
        bottom = wp.pipe_plate_size_m[2] / 2.0
        radius = wp.pipe_outer_radius_m
        inner = radius - wp.pipe_wall_thickness_m
        half_angle = np.pi / wp.pipe_segments
        for idx in range(wp.pipe_segments):
            wall = element(body, f"geom[@name='pipe_wall_{idx:02d}_visual']")
            wall.set("rgba", "0.42 0.35 0.31 1")
            angle = idx * 2.0 * half_angle
            radial = np.array([np.cos(angle), np.sin(angle), 0.0])
            visual(
                body,
                "box",
                inner * radial + [0.0, 0.0, bottom + wp.pipe_height_m / 2.0],
                [0.00012, (inner + 0.00012) * np.tan(half_angle), wp.pipe_height_m / 2.0],
                "0.22 0.18 0.19 1",
                quat=wall.get("quat"),
                material="pipe_inner_mat",
            )
        # 管内底阴影盘抬高 0.6 mm，避免与底板顶面共面 Z-fighting。
        visual(
            body,
            "cylinder",
            [0, 0, bottom + 0.0006],
            [inner - 0.0002, 0.0001],
            "0.04 0.032 0.036 1",
        )
        # 管口暗灰褐切口端面环（外→内轮廓确保法向朝 +Z 俯视可见）。
        z_top = bottom + wp.pipe_height_m + 0.00018
        append_pipe_ring_mesh(
            asset,
            body,
            "pipe_top_cut_rim",
            [(radius + 0.0001, z_top), (inner - 0.0001, z_top)],
            material="pipe_rim_mat",
            rgba="0.52 0.48 0.47 1",
            segments=wp.pipe_segments,
        )
        foot_profile = [
            (radius + 0.0052, bottom + 0.0002),
            (radius + 0.0041, bottom + 0.0017),
            (radius + 0.0023, bottom + 0.0033),
            (radius + 0.0002, bottom + 0.0046),
        ]
        append_pipe_ring_mesh(
            asset,
            body,
            "pipe_foot_fillet_weld",
            foot_profile,
            material="pipe_foot_weld_mat",
            rgba="0.54 0.56 0.59 1",
            segments=wp.pipe_segments,
        )

    def build_seam(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        config: AppConfig,
        task: TaskConfig,
    ) -> SeamPath:
        wp = config.workpiece
        height = wp.pipe_plate_size_m[2] / 2.0 + wp.pipe_height_m
        # 真机 forward 从 +Z 俯视为顺时针，起点相对世界系固定不随方板旋转。
        sweep = -np.radians(abs(task.arc_sweep_deg))
        start = np.radians(task.arc_start_deg) - np.arctan2(rotation[1, 0], rotation[0, 0])
        if task.direction == "reverse":
            sweep = -sweep
        return CircularSeamPath(
            task.seam_id,
            position,
            rotation,
            wp.pipe_outer_radius_m,
            height,
            start,
            sweep,
            np.radians(abs(task.work_angle_deg)),
            task.tcp_clearance_m,
        )

    def asset_id(self, workpiece: WorkpieceConfig) -> str:
        diameter = round(2.0 * workpiece.pipe_outer_radius_m * 1000)
        height = round(workpiece.pipe_height_m * 1000)
        plate = "x".join(str(round(v * 1000)) for v in workpiece.pipe_plate_size_m)
        return f"pipe_d{diameter}_h{height}_plate_{plate}"

    def bottom_offset(self, workpiece: WorkpieceConfig) -> np.ndarray:
        return np.array([0.0, 0.0, -workpiece.pipe_plate_size_m[2] / 2.0])

    def top_offset(self, workpiece: WorkpieceConfig) -> np.ndarray:
        return np.array([0.0, 0.0, workpiece.pipe_plate_size_m[2] / 2.0 + workpiece.pipe_height_m])

    def horizontal_radius(self, workpiece: WorkpieceConfig) -> float:
        return float(np.linalg.norm(workpiece.pipe_plate_size_m[:2]) / 2.0)

    def sample_task_overrides(
        self,
        sampled: AppConfig,
        base: AppConfig,
        rng: np.random.Generator,
    ) -> None:
        rand = sampled.randomization
        task = sampled.task
        nominal_sweep = abs(base.task.arc_sweep_deg)
        task.arc_sweep_deg = round(
            float(
                rng.uniform(
                    max(1.0, nominal_sweep - rand.arc_sweep_range_deg),
                    min(360.0, nominal_sweep + rand.arc_sweep_range_deg),
                )
            )
        )
        geo_start = round(
            float(
                rng.uniform(
                    base.task.arc_start_deg - rand.arc_start_range_deg,
                    base.task.arc_start_deg + rand.arc_start_range_deg,
                )
            )
        )
        raw_start = geo_start + task.arc_sweep_deg if task.direction == "reverse" else geo_start
        task.arc_start_deg = round((raw_start + 180.0) % 360.0 - 180.0)
        task.approach_distance_m = float(
            np.clip(rng.normal(base.task.approach_distance_m, 0.005), 0.020, 0.042)
        )
        task.retreat_distance_m = float(
            np.clip(rng.normal(base.task.retreat_distance_m, 0.006), 0.015, 0.042)
        )
