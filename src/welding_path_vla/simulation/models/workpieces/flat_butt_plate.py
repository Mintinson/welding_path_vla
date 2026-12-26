"""任务 2：130 × 101 mm 平板对接直焊缝规格（``flat_butt_plate``）。"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig, TaskConfig, WorkpieceConfig
from welding_path_vla.core.geometry import matrix_to_quaternion
from welding_path_vla.simulation.models.mesh_builders import (
    PLATE_RGBA,
    append_bead_mesh,
    append_geom_pair,
    collision,
    element,
    register_texture_material,
    visual,
)
from welding_path_vla.simulation.models.workpieces.base import WorkpieceSpec
from welding_path_vla.simulation.robosuite_compat import array_to_string
from welding_path_vla.simulation.tasks import SeamFrame, SeamPath, StraightSeamPath


class FlatButtPlateSpec(WorkpieceSpec):
    """130 × 101 mm 对接钢板 + 隆起直焊道 + 四点直线轨迹。"""

    kind = "flat_butt_plate"
    allowed_seams = ("butt_seam",)
    table_shadow_geom = "flat_butt_plate_visual"
    ramp_pair_s = (0.28, 0.22)
    before_dwell_s = (1.30, 0.35, 0.65, 2.3)
    after_dwell_s = (0.86, 0.35, 0.30, 1.6)

    def build_body(self, asset: ET.Element, body: ET.Element, config: AppConfig) -> None:
        del asset
        wp = config.workpiece
        plate = np.asarray(wp.flat_plate_size_m) / 2.0
        append_geom_pair(
            body,
            {
                "name": "flat_butt_plate",
                "type": "box",
                "size": array_to_string(plate),
                "rgba": PLATE_RGBA,
            },
        )
        bead_radius = 0.0035
        bead_z = float(plate[2] + wp.flat_plate_bead_height_m - bead_radius)
        bead_half_len = max(0.01, float(plate[1]) - 0.0065)
        collision(
            body,
            "flat_butt_bead",
            "capsule",
            fromto=array_to_string([0.0, -bead_half_len, bead_z, 0.0, bead_half_len, bead_z]),
            size=str(bead_radius),
        )

    def decorate_visuals(self, root: ET.Element, config: AppConfig) -> None:
        asset = element(root, "asset")
        body = element(root, ".//body[@name='workpiece']")
        register_texture_material(
            asset,
            "butt_plate_surface",
            "butt_plate_steel",
            512,
            512,
            specular="0.68",
            shininess="0.42",
        )
        register_texture_material(
            asset,
            "weld_bead_bright",
            "butt_weld_bead",
            256,
            256,
            specular="0.72",
            shininess="0.44",
        )
        element(body, "geom[@name='flat_butt_plate_visual']").attrib.update(
            rgba="0.56 0.57 0.58 1", material="butt_plate_steel"
        )
        half_x, half_y, half_z = [v / 2.0 for v in config.workpiece.flat_plate_size_m]
        bead_h = config.workpiece.flat_plate_bead_height_m
        for sign in (-1.0, 1.0):
            # 侧边暗锈贴片外移且高度略内收，避免与平板顶面或端面共面闪烁。
            visual(
                body,
                "box",
                [sign * (half_x + 0.00025), 0.0, 0.0],
                [0.00012, half_y - 0.0002, half_z - 0.0002],
                "0.20 0.16 0.14 1",
                material="satin",
            )
            visual(
                body,
                "box",
                [0.0, sign * (half_y + 0.00025), 0.0],
                [half_x - 0.0002, 0.00012, half_z - 0.0002],
                "0.20 0.16 0.14 1",
                material="satin",
            )
        bead_radius = 0.0036
        bead_z = half_z + bead_h - bead_radius
        bead_half_len = half_y - 0.0055
        append_bead_mesh(
            asset,
            body,
            "butt_weld_bead_visual",
            np.array([0.0, -bead_half_len, bead_z]),
            np.array([0.0, bead_half_len, bead_z]),
            radius=bead_radius,
            material="butt_weld_bead",
            rgba="0.58 0.62 0.65 1",
        )

    def build_seam(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        config: AppConfig,
        task: TaskConfig,
    ) -> SeamPath:
        wp = config.workpiece
        z_height = (
            wp.flat_plate_size_m[2] / 2.0 + wp.flat_plate_bead_height_m + task.tcp_clearance_m
        )
        half_length = task.seam_length_m / 2.0
        start_local = np.array([0.0, -half_length, z_height])
        end_local = np.array([0.0, half_length, z_height])
        if task.direction == "reverse":
            start_local, end_local = end_local, start_local
        normal_world = rotation @ np.array([0.0, 0.0, 1.0])
        return StraightSeamPath(
            task.seam_id,
            position + rotation @ start_local,
            position + rotation @ end_local,
            normal_world,
            normal_world,
        )

    def asset_id(self, workpiece: WorkpieceConfig) -> str:
        dims = "x".join(str(round(v * 1000)) for v in workpiece.flat_plate_size_m)
        return f"flat_butt_plate_{dims}"

    def bottom_offset(self, workpiece: WorkpieceConfig) -> np.ndarray:
        return np.array([0.0, 0.0, -workpiece.flat_plate_size_m[2] / 2.0])

    def top_offset(self, workpiece: WorkpieceConfig) -> np.ndarray:
        return np.array(
            [0.0, 0.0, workpiece.flat_plate_size_m[2] / 2.0 + workpiece.flat_plate_bead_height_m]
        )

    def horizontal_radius(self, workpiece: WorkpieceConfig) -> float:
        return float(np.linalg.norm(workpiece.flat_plate_size_m[:2]) / 2.0)

    def max_seam_length(self, workpiece: WorkpieceConfig) -> float | None:
        return workpiece.flat_plate_size_m[1]

    def welding_orientation(
        self,
        frame: SeamFrame,
        seam: SeamPath,
        config: AppConfig,
    ) -> np.ndarray:
        del frame
        # 探针竖直向下，腕部相机水平视向垂直于平板长边并朝向底座 (-X)。
        seam_xy = seam.end.position[:2] - seam.start.position[:2]
        if seam_xy[1] < 0.0:
            seam_xy = -seam_xy
        plate_yaw_deg = float(np.degrees(np.arctan2(seam_xy[1], seam_xy[0]))) - 90.0
        tcp_yaw_deg = plate_yaw_deg - 0.27 + config.task.tool_roll_deg
        return matrix_to_quaternion(
            Rotation.from_euler("xyz", [180.0, 0.0, tcp_yaw_deg], degrees=True).as_matrix()
        )

    def approach_retreat_poses(
        self,
        seam: SeamPath,
        start_quaternion: np.ndarray,
        end_quaternion: np.ndarray,
        config: AppConfig,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        del start_quaternion, end_quaternion, config
        u_t = seam.end.position[:2] - seam.start.position[:2]
        u_t = u_t / max(float(np.linalg.norm(u_t)), 1e-9)
        u_n = np.array([-u_t[1], u_t[0]])
        pre_t, pre_n, pre_z = (
            float(rng.uniform(-0.010, 0.006)),
            float(rng.uniform(-0.005, 0.005)),
            float(rng.uniform(0.036, 0.058)),
        )
        ret_t, ret_n, ret_z = (
            float(rng.uniform(0.006, 0.028)),
            float(rng.uniform(-0.007, 0.007)),
            float(rng.uniform(0.036, 0.058)),
        )
        pre = seam.start.position + np.array(
            [pre_t * u_t[0] + pre_n * u_n[0], pre_t * u_t[1] + pre_n * u_n[1], pre_z]
        )
        post = seam.end.position + np.array(
            [ret_t * u_t[0] + ret_n * u_n[0], ret_t * u_t[1] + ret_n * u_n[1], ret_z]
        )
        return pre, post
