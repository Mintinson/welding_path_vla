"""任务 3：T 形双面三角加强筋竖直内角焊缝规格（``t_gusset_corner``）。"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig, TaskConfig, WorkpieceConfig
from welding_path_vla.core.geometry import matrix_to_quaternion, quaternion_to_matrix
from welding_path_vla.simulation.models.mesh_builders import (
    PLATE_RGBA,
    append_bead_mesh,
    append_geom_pair,
    collision,
    element,
    register_texture_material,
)
from welding_path_vla.simulation.models.workpieces.base import (
    WorkpieceSpec,
    global_camera_direction_xy,
)
from welding_path_vla.simulation.robosuite_compat import array_to_string
from welding_path_vla.simulation.tasks import SeamFrame, SeamPath, StraightSeamPath


class TGussetCornerSpec(WorkpieceSpec):
    """T 形双面三角加强筋竖焊工件：自动跟踪面向全局相机的 90° 内角。"""

    kind = "t_gusset_corner"
    allowed_seams = ("vertical_corner",)
    table_shadow_geom = "t_gusset_floor_visual"
    rotation_rate_deg_s = 7.2
    needs_room_backdrop = True
    ramp_pair_s = (0.38, 0.34)

    def build_body(self, asset: ET.Element, body: ET.Element, config: AppConfig) -> None:
        wp = config.workpiece
        floor_x, floor_y, thickness = wp.t_gusset_floor_size_m
        wall_h = wp.t_gusset_wall_height_m
        half_t = thickness / 2.0

        append_geom_pair(
            body,
            {
                "name": "t_gusset_floor",
                "type": "box",
                "pos": array_to_string([(floor_x - thickness) / 2.0, 0.0, 0.0]),
                "size": array_to_string([floor_x / 2.0, floor_y / 2.0, half_t]),
                "rgba": PLATE_RGBA,
            },
        )
        append_geom_pair(
            body,
            {
                "name": "t_gusset_back_wall",
                "type": "box",
                "pos": array_to_string([0.0, 0.0, half_t + wall_h / 2.0]),
                "size": array_to_string([half_t, floor_y / 2.0, wall_h / 2.0]),
                "rgba": PLATE_RGBA,
            },
        )

        # 中央三角加强筋（8 顶点显式 UV 凸包网格，供烘焙角根 AO 与热切亮边）。
        x_root, x_bot, x_top = half_t, floor_x - half_t - 0.002, half_t + 0.006
        z_bot, z_top = half_t, half_t + wall_h - 0.002
        u_top = (x_top - x_root) / max(x_bot - x_root, 1e-6)
        vertex_pts = [
            (x_root, -half_t, z_bot),
            (x_bot, -half_t, z_bot),
            (x_top, -half_t, z_top),
            (x_root, -half_t, z_top),
            (x_root, half_t, z_bot),
            (x_bot, half_t, z_bot),
            (x_top, half_t, z_top),
            (x_root, half_t, z_top),
        ]
        uv_pts = [(0.0, 0.0), (1.0, 0.0), (u_top, 1.0), (0.0, 1.0)] * 2
        tri_faces = [
            (0, 1, 2),
            (0, 2, 3),
            (4, 6, 5),
            (4, 7, 6),
            (0, 4, 1),
            (1, 4, 5),
            (1, 5, 2),
            (2, 5, 6),
            (2, 6, 3),
            (3, 6, 7),
            (3, 7, 0),
            (0, 7, 4),
        ]
        ET.SubElement(
            asset,
            "mesh",
            {
                "name": "t_gusset_fin_mesh",
                "vertex": " ".join(f"{v:.6f}" for pt in vertex_pts for v in pt),
                "texcoord": " ".join(f"{v:.6f}" for uv in uv_pts for v in uv),
                "face": " ".join(str(idx) for tri in tri_faces for idx in tri),
            },
        )
        append_geom_pair(
            body,
            {
                "name": "t_gusset_fin",
                "type": "mesh",
                "mesh": "t_gusset_fin_mesh",
                "rgba": PLATE_RGBA,
            },
        )
        for label, side in (("pos", 1.0), ("neg", -1.0)):
            bx, by = half_t + 0.0012, side * (half_t + 0.0012)
            collision(
                body,
                f"t_gusset_bead_{label}",
                "capsule",
                fromto=array_to_string([bx, by, half_t + 0.003, bx, by, half_t + wall_h - 0.006]),
                size="0.0032",
            )
            # 补充底面与立板/三角筋连接处的水平焊道碰撞体，避免竖焊到底时视觉穿模漏检。
            collision(
                body,
                f"t_gusset_horiz_wall_bead_col_{label}",
                "capsule",
                fromto=array_to_string(
                    [
                        half_t + 0.0011,
                        side * (half_t + 0.002),
                        half_t + 0.0011,
                        half_t + 0.0011,
                        side * (floor_y / 2.0 - 0.004),
                        half_t + 0.0011,
                    ]
                ),
                size="0.0033",
            )
            collision(
                body,
                f"t_gusset_horiz_fin_bead_col_{label}",
                "capsule",
                fromto=array_to_string(
                    [
                        half_t + 0.002,
                        side * (half_t + 0.0011),
                        half_t + 0.0011,
                        floor_x - half_t - 0.005,
                        side * (half_t + 0.0011),
                        half_t + 0.0011,
                    ]
                ),
                size="0.0033",
            )

    def decorate_visuals(self, root: ET.Element, config: AppConfig) -> None:
        asset = element(root, "asset")
        body = element(root, ".//body[@name='workpiece']")
        register_texture_material(
            asset,
            "t_gusset_floor_surface",
            "t_gusset_floor_mat",
            512,
            512,
            specular="0.48",
            shininess="0.32",
        )
        register_texture_material(
            asset,
            "t_gusset_wall_surface",
            "t_gusset_wall_mat",
            256,
            256,
            tex_type="cube",
            specular="0.46",
            shininess="0.30",
        )
        register_texture_material(
            asset,
            "t_gusset_fin_surface",
            "t_gusset_fin_mat",
            512,
            512,
            specular="0.48",
            shininess="0.32",
        )
        register_texture_material(
            asset,
            "weld_bead_bright",
            "t_gusset_weld_bright",
            256,
            256,
            specular="0.78",
            shininess="0.48",
        )
        register_texture_material(
            asset,
            "weld_bead_shadow",
            "t_gusset_weld_shadow",
            256,
            256,
            specular="0.36",
            shininess="0.24",
        )
        for gname, mname in (
            ("t_gusset_floor_visual", "t_gusset_floor_mat"),
            ("t_gusset_back_wall_visual", "t_gusset_wall_mat"),
            ("t_gusset_fin_visual", "t_gusset_fin_mat"),
        ):
            element(body, f"geom[@name='{gname}']").attrib.update(
                rgba="0.60 0.58 0.56 1", material=mname
            )

        floor_x, floor_y, thickness = config.workpiece.t_gusset_floor_size_m
        wall_h = config.workpiece.t_gusset_wall_height_m
        half_t = thickness / 2.0
        for label, side in (("neg", -1.0), ("pos", 1.0)):
            bx, by = half_t + 0.0009, side * (half_t + 0.0009)
            append_bead_mesh(
                asset,
                body,
                f"t_gusset_vert_bead_{label}",
                np.array([bx, by, half_t + 0.003]),
                np.array([bx, by, half_t + wall_h - 0.006]),
                radius=0.0034,
                material="t_gusset_weld_shadow",
                rgba="0.56 0.60 0.64 1",
            )
            append_bead_mesh(
                asset,
                body,
                f"t_gusset_horiz_wall_bead_{label}",
                np.array([half_t + 0.0011, side * (half_t + 0.002), half_t + 0.0011]),
                np.array([half_t + 0.0011, side * (floor_y / 2.0 - 0.004), half_t + 0.0011]),
                radius=0.0036,
                material="t_gusset_weld_bright",
                rgba="0.66 0.70 0.74 1",
            )
            append_bead_mesh(
                asset,
                body,
                f"t_gusset_horiz_fin_bead_{label}",
                np.array([half_t + 0.002, side * (half_t + 0.0011), half_t + 0.0011]),
                np.array([floor_x - half_t - 0.005, side * (half_t + 0.0011), half_t + 0.0011]),
                radius=0.0036,
                material="t_gusset_weld_bright",
                rgba="0.66 0.70 0.74 1",
            )
        p_bot = np.array([floor_x - half_t - 0.002, 0.0, half_t + 0.001])
        p_top = np.array([half_t + 0.006, 0.0, half_t + wall_h - 0.002])
        ET.SubElement(
            body,
            "geom",
            type="capsule",
            fromto=array_to_string([*p_bot, *p_top]),
            size=str(half_t * 0.94),
            rgba="0.72 0.66 0.60 1",
            material="probe_chrome_mat",
            group="1",
            contype="0",
            conaffinity="0",
            mass="0",
        )

    def build_seam(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        config: AppConfig,
        task: TaskConfig,
    ) -> SeamPath:
        to_cam = global_camera_direction_xy(config, position)
        u_pos = (rotation @ np.array([1.0, 1.0, 0.0]))[:2]
        u_neg = (rotation @ np.array([1.0, -1.0, 0.0]))[:2]
        side = 1.0 if float(u_pos @ to_cam) >= float(u_neg @ to_cam) else -1.0

        wp = config.workpiece
        half_t = wp.t_gusset_floor_size_m[2] / 2.0
        u_open_local = np.array([1.0, side, 0.0]) / np.sqrt(2.0)
        offset = 0.0048 + task.tcp_clearance_m
        corner_xy = np.array([half_t, side * half_t, 0.0]) + offset * u_open_local
        z_bot = half_t + wp.t_gusset_corner_margin_m
        z_top = z_bot + task.seam_length_m
        start_local = corner_xy + np.array([0.0, 0.0, z_top])
        end_local = corner_xy + np.array([0.0, 0.0, z_bot])
        if task.direction == "reverse":
            start_local, end_local = end_local, start_local
        normal_world = rotation @ u_open_local
        return StraightSeamPath(
            task.seam_id,
            position + rotation @ start_local,
            position + rotation @ end_local,
            normal_world,
            normal_world,
        )

    def asset_id(self, workpiece: WorkpieceConfig) -> str:
        dims = "x".join(
            str(round(v * 1000))
            for v in (*workpiece.t_gusset_floor_size_m, workpiece.t_gusset_wall_height_m)
        )
        return f"t_gusset_corner_{dims}"

    def bottom_offset(self, workpiece: WorkpieceConfig) -> np.ndarray:
        return np.array([0.0, 0.0, -workpiece.t_gusset_floor_size_m[2] / 2.0])

    def top_offset(self, workpiece: WorkpieceConfig) -> np.ndarray:
        return np.array(
            [0.0, 0.0, workpiece.t_gusset_floor_size_m[2] / 2.0 + workpiece.t_gusset_wall_height_m]
        )

    def horizontal_radius(self, workpiece: WorkpieceConfig) -> float:
        fx, fy, t = workpiece.t_gusset_floor_size_m
        return float(np.hypot(fx - t / 2.0, fy / 2.0))

    def max_seam_length(self, workpiece: WorkpieceConfig) -> float | None:
        return workpiece.t_gusset_wall_height_m - workpiece.t_gusset_corner_margin_m

    def sample_yaw_bounds(
        self,
        position: np.ndarray,
        cam_xy: np.ndarray,
        config: AppConfig,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        side = float(rng.choice([-1.0, 1.0]))
        cam_angle = float(np.arctan2(cam_xy[1] - position[1], cam_xy[0] - position[0]))
        yaw_center = cam_angle - side * (np.pi / 4.0)
        yaw_radius = min(float(np.radians(config.randomization.yaw_deg)), float(np.radians(42.0)))
        return yaw_center, yaw_radius

    def welding_orientation(
        self,
        frame: SeamFrame,
        seam: SeamPath,
        config: AppConfig,
    ) -> np.ndarray:
        del frame
        u_open = seam.start.normal[:2]
        bisect_deg = float(np.degrees(np.arctan2(u_open[1], u_open[0])))
        rz_deg = bisect_deg + config.task.tool_roll_deg
        pitch_deg = 30.6 + config.task.travel_angle_deg
        return matrix_to_quaternion(
            Rotation.from_euler("xyz", [180.0, pitch_deg, rz_deg], degrees=True).as_matrix()
        )

    def approach_retreat_poses(
        self,
        seam: SeamPath,
        start_quaternion: np.ndarray,
        end_quaternion: np.ndarray,
        config: AppConfig,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        del end_quaternion, config
        probe_back = -quaternion_to_matrix(start_quaternion)[:, 2]
        u_open = seam.start.normal[:2]
        u_open = u_open / max(float(np.linalg.norm(u_open)), 1e-9)
        u_side = np.array([-u_open[1], u_open[0]])
        pre = (
            seam.start.position
            + float(rng.uniform(0.025, 0.042)) * probe_back
            + np.array(
                [
                    float(rng.uniform(-0.005, 0.005)) * u_side[0],
                    float(rng.uniform(-0.005, 0.005)) * u_side[1],
                    float(rng.uniform(-0.004, 0.008)),
                ]
            )
        )
        ret_lat = float(rng.uniform(-0.007, 0.007))
        post = (
            seam.end.position
            + float(rng.uniform(0.030, 0.052)) * probe_back
            + np.array(
                [ret_lat * u_side[0], ret_lat * u_side[1], float(rng.uniform(-0.004, 0.010))]
            )
        )
        return pre, post
