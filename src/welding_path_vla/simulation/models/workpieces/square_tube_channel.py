"""任务 4：60×60×147 mm 圆角方管 + 115×118×50 mm 倒扣槽钢底座规格（``square_tube_channel``）。"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig, TaskConfig, WorkpieceConfig
from welding_path_vla.core.domain import Phase
from welding_path_vla.core.geometry import matrix_to_quaternion, quaternion_to_matrix
from welding_path_vla.simulation.models.mesh_builders import (
    PLATE_RGBA,
    append_geom_pair,
    append_swept_contour_mesh,
    collision,
    element,
    register_texture_material,
    rounded_square_contour,
    visual,
)
from welding_path_vla.simulation.models.workpieces.base import (
    WorkpieceSpec,
    global_camera_direction_xy,
    motion_progress,
)
from welding_path_vla.simulation.robosuite_compat import array_to_string
from welding_path_vla.simulation.tasks import SeamFrame, SeamPath, SquareFilletSeamPath


class SquareTubeChannelSpec(WorkpieceSpec):
    """圆角方管 + 倒扣槽钢底座：面向全局相机的双直边 + 90° 外圆角连续角焊缝。"""

    kind = "square_tube_channel"
    allowed_seams = ("square_front_corner",)
    table_shadow_geom = "u_channel_top_visual"
    needs_room_backdrop = True

    def build_body(self, asset: ET.Element, body: ET.Element, config: AppConfig) -> None:
        del asset
        wp = config.workpiece
        base_x, base_y, base_h = wp.square_base_size_m
        top_t = wp.square_base_top_thickness_m
        wall_t = wp.square_base_wall_thickness_m
        tube_x, tube_y, tube_h = wp.square_tube_size_m
        corner_r = wp.square_tube_corner_radius_m
        weld_s = wp.square_weld_size_m

        append_geom_pair(
            body,
            {
                "name": "u_channel_top",
                "type": "box",
                "pos": array_to_string([0.0, 0.0, base_h - top_t / 2.0]),
                "size": array_to_string([base_x / 2.0, base_y / 2.0, top_t / 2.0]),
                "rgba": PLATE_RGBA,
            },
        )
        leg_h = base_h - top_t
        for label, sign in (("pos", 1.0), ("neg", -1.0)):
            collision(
                body,
                f"u_channel_leg_{label}_collision",
                "box",
                pos=array_to_string([0.0, sign * (base_y / 2.0 - wall_t / 2.0), leg_h / 2.0]),
                size=array_to_string([base_x / 2.0, wall_t / 2.0, leg_h / 2.0]),
            )

        hx, hy = tube_x / 2.0, tube_y / 2.0
        z_tube_mid = base_h + tube_h / 2.0
        for cname, sz in (
            ("square_tube_col_x", [hx, max(hy - corner_r, 0.005), tube_h / 2.0]),
            ("square_tube_col_y", [max(hx - corner_r, 0.005), hy, tube_h / 2.0]),
        ):
            collision(
                body,
                cname,
                "box",
                pos=array_to_string([0.0, 0.0, z_tube_mid]),
                size=array_to_string(sz),
            )
        for ix, sx in enumerate((-1.0, 1.0)):
            for iy, sy in enumerate((-1.0, 1.0)):
                collision(
                    body,
                    f"square_tube_col_c{ix}{iy}",
                    "cylinder",
                    pos=array_to_string([sx * (hx - corner_r), sy * (hy - corner_r), z_tube_mid]),
                    size=array_to_string([corner_r, tube_h / 2.0]),
                )

        # 沿完整圆角方管外轮廓（含 4 条直边与 4 个 90° 圆角）构建双层阶梯角焊道碰撞体，
        # 与视觉 5×5 mm 梯形角焊道外轮廓严密贴合，杜绝拐角及斜坡区穿模漏检。
        col_xy, col_n, _ = rounded_square_contour(hx, hy, corner_r, per_corner=4)
        ring_specs = (
            ("upper", weld_s * 0.28, weld_s * 0.42, weld_s * 0.39),
            ("lower", weld_s * 0.62, weld_s * 0.25, weld_s * 0.27),
        )
        for ring_name, d_out, dz, radius in ring_specs:
            ring_pts = col_xy + d_out * col_n
            z_ring = base_h + dz
            for idx in range(len(ring_pts) - 1):
                p0, p1 = ring_pts[idx], ring_pts[idx + 1]
                if float(np.linalg.norm(p1 - p0)) < 1e-5:
                    continue
                collision(
                    body,
                    f"square_weld_col_{ring_name}_{idx:02d}",
                    "capsule",
                    fromto=array_to_string([p0[0], p0[1], z_ring, p1[0], p1[1], z_ring]),
                    size=f"{radius:.5f}",
                )

    def decorate_visuals(self, root: ET.Element, config: AppConfig) -> None:
        asset = element(root, "asset")
        body = element(root, ".//body[@name='workpiece']")
        for tname, w, h, mname, spec, shin in (
            ("square_base_top_surface", 512, 512, "square_base_top_mat", "0.46", "0.28"),
            ("square_channel_side_surface", 512, 256, "square_channel_side_mat", "0.34", "0.24"),
            ("square_tube_outer_surface", 512, 512, "square_tube_outer_mat", "0.28", "0.24"),
            ("square_tube_rim_surface", 512, 64, "square_tube_rim_mat", "0.42", "0.30"),
            ("square_tube_inner_surface", 256, 256, "square_tube_inner_mat", "0.08", "0.12"),
            ("square_weld_collar_surface", 1024, 64, "square_weld_collar_mat", "0.74", "0.46"),
        ):
            register_texture_material(asset, tname, mname, w, h, specular=spec, shininess=shin)
        element(body, "geom[@name='u_channel_top_visual']").attrib.update(
            rgba="0.64 0.61 0.58 1", material="square_base_top_mat"
        )

        wp = config.workpiece
        base_x, base_y, base_h = wp.square_base_size_m
        top_t = wp.square_base_top_thickness_m
        wall_t = wp.square_base_wall_thickness_m
        tube_x, tube_y, tube_h = wp.square_tube_size_m
        wall_tube = wp.square_tube_wall_thickness_m
        corner_r = wp.square_tube_corner_radius_m
        weld_s = wp.square_weld_size_m

        # 1. 倒扣槽钢支腿与内圆角腔体：严格低于顶板底面 (46 mm)，零共面 Z-fighting。
        half_bx, half_by = base_x / 2.0, base_y / 2.0
        y_out, y_in = half_by, half_by - wall_t
        z_web_in = base_h - top_t
        z_leg_top, z_ceil, r_in_ch = z_web_in - 0.0001, z_web_in - 0.00025, 0.0055
        ch_yz: list[tuple[float, float]] = [
            (y_out, z_leg_top),
            (y_out, 0.0),
            (y_in + 0.0012, 0.0),
            (y_in, 0.005),
            (y_in, z_ceil - r_in_ch),
        ]
        for ang in np.linspace(0.0, 0.5 * np.pi, 6):
            ch_yz.append(
                (
                    y_in - r_in_ch + r_in_ch * float(np.cos(ang)),
                    z_ceil - r_in_ch + r_in_ch * float(np.sin(ang)),
                )
            )
        for ang in np.linspace(0.5 * np.pi, np.pi, 6):
            ch_yz.append(
                (
                    -y_in + r_in_ch + r_in_ch * float(np.cos(ang)),
                    z_ceil - r_in_ch + r_in_ch * float(np.sin(ang)),
                )
            )
        ch_yz.extend(
            [
                (-y_in, z_ceil - r_in_ch),
                (-y_in, 0.005),
                (-y_in - 0.0012, 0.0),
                (-y_out, 0.0),
                (-y_out, z_leg_top),
            ]
        )
        ch_arr = np.asarray(ch_yz, dtype=np.float64)
        ch_u = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(ch_arr, axis=0), axis=1))))
        ch_u /= max(float(ch_u[-1]), 1e-9)
        ch_ring0 = np.column_stack([np.full(len(ch_arr), -half_bx), ch_arr[:, 0], ch_arr[:, 1]])
        ch_ring1 = np.column_stack([np.full(len(ch_arr), half_bx), ch_arr[:, 0], ch_arr[:, 1]])
        append_swept_contour_mesh(
            asset,
            body,
            "u_channel_shell_visual",
            [ch_ring0, ch_ring1],
            ch_u,
            material="square_channel_side_mat",
            rgba="0.66 0.63 0.60 1",
            flip_winding=True,
        )
        for sign_x in (-1.0, 1.0):
            for sign_y in (-1.0, 1.0):
                visual(
                    body,
                    "box",
                    [
                        sign_x * (half_bx + 0.00015),
                        sign_y * (half_by - wall_t / 2.0),
                        z_leg_top / 2.0,
                    ],
                    [0.00012, wall_t / 2.0 - 0.00015, z_leg_top / 2.0 - 0.00015],
                    "0.38 0.33 0.30 1",
                    material="satin",
                )

        # 2. 空心圆角方管外壁、内壁与 5 mm 切口顶环。
        hx, hy = tube_x / 2.0, tube_y / 2.0
        out_xy, out_n, out_u = rounded_square_contour(hx, hy, corner_r)
        in_xy, _, in_u = rounded_square_contour(
            hx - wall_tube, hy - wall_tube, max(corner_r - wall_tube, 0.003)
        )
        z0_tube, z1_tube = base_h, base_h + tube_h
        append_swept_contour_mesh(
            asset,
            body,
            "square_tube_outer_visual",
            [
                np.column_stack([out_xy, np.full(len(out_xy), z0_tube)]),
                np.column_stack([out_xy, np.full(len(out_xy), z1_tube)]),
            ],
            out_u,
            material="square_tube_outer_mat",
            rgba="0.64 0.61 0.58 1",
        )
        append_swept_contour_mesh(
            asset,
            body,
            "square_tube_inner_visual",
            [
                np.column_stack([in_xy, np.full(len(in_xy), z0_tube)]),
                np.column_stack([in_xy, np.full(len(in_xy), z1_tube)]),
            ],
            in_u,
            material="square_tube_inner_mat",
            rgba="0.34 0.30 0.28 1",
            flip_winding=True,
        )
        append_swept_contour_mesh(
            asset,
            body,
            "square_tube_rim_visual",
            [
                np.column_stack([in_xy, np.full(len(in_xy), z1_tube + 0.00015)]),
                np.column_stack([out_xy, np.full(len(out_xy), z1_tube + 0.00015)]),
            ],
            out_u,
            material="square_tube_rim_mat",
            rgba="0.62 0.59 0.57 1",
            flip_winding=True,
        )
        visual(
            body,
            "box",
            [0.0, 0.0, z0_tube + 0.0002],
            [hx - wall_tube, hy - wall_tube, 0.0002],
            "0.04 0.035 0.032 1",
        )

        # 3. 连接处 5×5 mm 连续梯形环绕角焊道。
        collar_profile = (
            (weld_s * 1.08, 0.0001),
            (weld_s * 0.92, weld_s * 0.32),
            (weld_s * 0.54, weld_s * 0.76),
            (weld_s * 0.16, weld_s * 1.00),
            (-0.0003, weld_s * 1.02),
        )
        collar_rings = [
            np.column_stack([out_xy + d_out * out_n, np.full(len(out_xy), base_h + dz)])
            for d_out, dz in collar_profile
        ]
        append_swept_contour_mesh(
            asset,
            body,
            "square_weld_collar_visual",
            collar_rings,
            out_u,
            material="square_weld_collar_mat",
            rgba="0.58 0.65 0.70 1",
        )

    def build_seam(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        config: AppConfig,
        task: TaskConfig,
    ) -> SeamPath:
        to_cam = global_camera_direction_xy(config, position)
        corner_pairs = (
            (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
            (np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
            (np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])),
            (np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        )
        best_n1, best_n2 = max(
            corner_pairs,
            key=lambda pair: float((rotation @ (pair[0] + pair[1]))[:2] @ to_cam),
        )
        wp = config.workpiece
        half_tube = min(wp.square_tube_size_m[:2]) / 2.0
        offset_xy = half_tube + 0.0025 + task.tcp_clearance_m
        height_m = wp.square_base_size_m[2] + wp.square_weld_size_m + 0.0012 + task.tcp_clearance_m
        turn_r = wp.square_turn_radius_m
        straight_len = max(0.015, task.seam_length_m - turn_r)
        return SquareFilletSeamPath(
            task.seam_id,
            position,
            rotation,
            best_n1,
            best_n2,
            offset_xy,
            height_m,
            straight_len,
            turn_r,
            task.direction == "reverse",
        )

    def asset_id(self, workpiece: WorkpieceConfig) -> str:
        tube_dims = "x".join(str(round(v * 1000)) for v in workpiece.square_tube_size_m)
        base_dims = "x".join(str(round(v * 1000)) for v in workpiece.square_base_size_m)
        return f"square_tube_{tube_dims}_channel_{base_dims}"

    def bottom_offset(self, workpiece: WorkpieceConfig) -> np.ndarray:
        del workpiece
        return np.zeros(3)

    def top_offset(self, workpiece: WorkpieceConfig) -> np.ndarray:
        return np.array(
            [0.0, 0.0, workpiece.square_base_size_m[2] + workpiece.square_tube_size_m[2]]
        )

    def horizontal_radius(self, workpiece: WorkpieceConfig) -> float:
        return float(np.linalg.norm(workpiece.square_base_size_m[:2]) / 2.0)

    def max_seam_length(self, workpiece: WorkpieceConfig) -> float | None:
        return min(workpiece.square_tube_size_m[:2]) + workpiece.square_weld_size_m

    def sample_yaw_bounds(
        self,
        position: np.ndarray,
        cam_xy: np.ndarray,
        config: AppConfig,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        cam_angle = float(np.arctan2(cam_xy[1] - position[1], cam_xy[0] - position[0]))
        quarter = int(rng.integers(4))
        yaw_center = cam_angle - np.pi / 4.0 + quarter * (np.pi / 2.0)
        yaw_radius = min(float(np.radians(config.randomization.yaw_deg)), float(np.radians(26.0)))
        return yaw_center, yaw_radius

    def welding_orientation(
        self,
        frame: SeamFrame,
        seam: SeamPath,
        config: AppConfig,
    ) -> np.ndarray:
        del seam
        u_out = frame.normal[:2]
        az_out_deg = float(np.degrees(np.arctan2(u_out[1], u_out[0])))
        tilt_deg = 36.0 + config.task.travel_angle_deg
        rz_deg = az_out_deg + config.task.tool_roll_deg
        return matrix_to_quaternion(
            Rotation.from_euler("xyz", [180.0, tilt_deg, rz_deg], degrees=True).as_matrix()
        )

    def approach_retreat_poses(
        self,
        seam: SeamPath,
        start_quaternion: np.ndarray,
        end_quaternion: np.ndarray,
        config: AppConfig,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        del config
        probe_back_start = -quaternion_to_matrix(start_quaternion)[:, 2]
        probe_back_end = -quaternion_to_matrix(end_quaternion)[:, 2]
        pre = (
            seam.start.position
            + float(rng.uniform(0.036, 0.052)) * probe_back_start
            + float(rng.uniform(-0.008, 0.004)) * seam.start.tangent
            + np.array([0.0, 0.0, float(rng.uniform(0.006, 0.016))])
        )
        post = (
            seam.end.position
            + float(rng.uniform(0.030, 0.044)) * probe_back_end
            + float(rng.uniform(0.004, 0.014)) * seam.end.tangent
            + np.array([0.0, 0.0, float(rng.uniform(0.004, 0.012))])
        )
        return pre, post

    def build_track_progress(
        self,
        seam: SeamPath,
        config: AppConfig,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, bool]:
        assert isinstance(seam, SquareFilletSeamPath)
        hz = config.timing.policy_hz
        line_m, arc_m, total_m = seam.straight_length_m, seam.arc_length_m, seam.length_m
        p_arc0, p_arc1 = line_m / total_m, (line_m + arc_m) / total_m
        line_dur = line_m / config.task.speed_mps
        corner_rate_deg = float(rng.uniform(14.0, 16.5))
        arc_dur = max(arc_m / config.task.speed_mps, 90.0 / corner_rate_deg)
        p1 = motion_progress(rng, hz, line_dur, 0.12, 0.12, Phase.TRACK) * p_arc0
        p_arc = p_arc0 + motion_progress(rng, hz, arc_dur, 0.18, 0.18, Phase.TRACK) * (
            p_arc1 - p_arc0
        )
        p2 = p_arc1 + motion_progress(rng, hz, line_dur, 0.12, 0.12, Phase.TRACK) * (1.0 - p_arc1)
        return np.concatenate([p1, p_arc, p2]), True
