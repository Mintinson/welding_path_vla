"""可替换焊接工件的 robosuite ObjectModel。"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from copy import deepcopy
from itertools import pairwise

import numpy as np

from welding_path_vla.core.config import AppConfig, TaskConfig
from welding_path_vla.simulation.robosuite_compat import MujocoObject, array_to_string
from welding_path_vla.simulation.tasks import (
    CircularSeamPath,
    RoundedCornerSeamPath,
    SeamPath,
    SinusoidalSeamPath,
    SquareFilletSeamPath,
    StraightSeamPath,
)

STEEL_RGBA = "0.34 0.27 0.22 1"
PLATE_RGBA = "0.46 0.45 0.42 1"
SEAM_VISUAL_PREFIX = "weld_seam_"
SEAM_PENDING_RGBA = np.array([0.005, 0.005, 0.005, 1.0])
SEAM_WELDED_RGBA = np.array([1.0, 1.0, 1.0, 1.0])
SEAM_VISUAL_RADIUS_M = 0.0025
SEAM_VISUAL_SEGMENT_M = 0.005
WORKPIECE_TEXTURE = "workpiece_metal_texture"
WORKPIECE_MATERIAL = "workpiece_metal_material"


def append_geom_pair(body: ET.Element, attributes: dict[str, str]) -> None:
    """为同一几何添加隐藏碰撞体和可见外观体。

    Args:
        body: 接收 geom 的 MJCF body。
        attributes: 除碰撞掩码和渲染分组外的 MJCF geom 属性。
    """
    collision = ET.SubElement(body, "geom", attrib=attributes | {"group": "0"})
    collision.set("contype", "2")
    collision.set("conaffinity", "1")
    collision.set("rgba", "0 0 0 0")
    visual = deepcopy(collision)
    visual.set("name", f"{attributes['name']}_visual")
    visual.set("group", "1")
    visual.set("contype", "0")
    visual.set("conaffinity", "0")
    visual.set("mass", "1e-8")
    visual.set("rgba", attributes.get("rgba", PLATE_RGBA))
    visual.set("material", WORKPIECE_MATERIAL)
    body.append(visual)


def append_seam_visual(
    body: ET.Element,
    name: str,
    start: np.ndarray,
    end: np.ndarray,
) -> None:
    """添加仅用于成像的黑色焊缝分段，不参与碰撞判断。

    Args:
        body: 接收 geom 的工件 body。
        name: 焊道 geom 名称。
        start: 工件局部坐标起点。
        end: 工件局部坐标终点。
    """
    ET.SubElement(
        body,
        "geom",
        {
            "name": name,
            "type": "capsule",
            "fromto": array_to_string([*start, *end]),
            "size": str(SEAM_VISUAL_RADIUS_M),
            "rgba": array_to_string(SEAM_PENDING_RGBA),
            "group": "1",
            "contype": "0",
            "conaffinity": "0",
            "mass": "1e-8",
        },
    )


class WorkpieceObject(MujocoObject):
    """由 YAML 选择几何，并提供对应的有向焊缝。

    当前类只包含已经用于实验的工件，避免为尚未出现的模型建立额外层级。
    后续新增工件时，只需增加一个几何构造函数和一个 ``seam`` 分支。
    """

    def __init__(self, config: AppConfig) -> None:
        """构建固定在桌面上的工件模型。

        Args:
            config: 项目统一配置。
        """
        super().__init__(obj_type="all", duplicate_collision_geoms=False)
        self.config = config
        self._name = "workpiece"
        self.weld_visual_names: list[str] = []
        # 与 weld_visual_names 严格对齐，记录每段在有向焊缝上的起止进度。
        self.weld_visual_progress_ranges: list[tuple[float, float]] = []
        ET.SubElement(
            self.asset,
            "texture",
            {
                "name": WORKPIECE_TEXTURE,
                "type": "2d",
                "builtin": "checker",
                "width": "128",
                "height": "128",
                "rgb1": "0.92 0.92 0.92",
                "rgb2": "1 1 1",
            },
        )
        ET.SubElement(
            self.asset,
            "material",
            {
                "name": WORKPIECE_MATERIAL,
                "texture": WORKPIECE_TEXTURE,
                "texrepeat": "6 6",
                "texuniform": "true",
                "specular": "0.35",
                "shininess": "0.35",
                "reflectance": "0.08",
            },
        )
        builders = {
            "l_joint": self.build_l_joint,
            "pipe_on_plate": self.build_pipe_on_plate,
            "flat_butt_plate": self.build_flat_butt_plate,
            "t_gusset_corner": self.build_t_gusset_corner,
            "square_tube_channel": self.build_square_tube_channel,
            "curve_plate": self.build_curve_plate,
            "trihedral_corner": self.build_trihedral_corner,
        }
        self._obj = builders[config.workpiece.kind]()
        self._get_object_properties()

    @property
    def naming_prefix(self) -> str:
        """保留历史数据中的 ``workpiece`` 和板件 geom 名称。"""
        return ""

    def exclude_from_prefixing(self, inp: ET.Element | str) -> bool:
        """空前缀已保证名称稳定，无需排除任何元素。"""
        del inp
        return False

    def build_root(self) -> ET.Element:
        """创建位于配置世界坐标的工件根 body。"""
        return ET.Element(
            "body",
            {
                "name": "workpiece",
                "pos": array_to_string(self.config.scene.workpiece_position_m),
            },
        )

    def build_l_joint(self) -> ET.Element:
        """创建与原仿真尺寸一致的 L 形双板工件。"""
        body = self.build_root()
        workpiece = self.config.workpiece
        half_width = workpiece.l_joint_width_m / 2
        half_length = workpiece.l_joint_length_m / 2
        half_thickness = workpiece.l_joint_thickness_m / 2
        append_geom_pair(
            body,
            {
                "name": "plate_horizontal",
                "type": "box",
                "pos": array_to_string([half_width, 0, 0]),
                "size": array_to_string([half_width, half_length, half_thickness]),
                "rgba": "0.55 0.59 0.63 1",
            },
        )
        append_geom_pair(
            body,
            {
                "name": "plate_vertical",
                "type": "box",
                "pos": array_to_string([0, 0, half_width]),
                "size": array_to_string([half_thickness, half_length, half_width]),
                "rgba": "0.60 0.64 0.68 1",
            },
        )
        self.append_weld_visuals(body)
        self.append_seam_sites(body)
        return body

    def build_pipe_on_plate(self) -> ET.Element:
        """用环向箱体近似照片中的空心圆管与方形底板。"""
        body = self.build_root()
        workpiece = self.config.workpiece
        plate = np.asarray(workpiece.pipe_plate_size_m) / 2
        append_geom_pair(
            body,
            {
                "name": "pipe_base_plate",
                "type": "box",
                "size": array_to_string(plate),
                "rgba": PLATE_RGBA,
            },
        )
        radius = workpiece.pipe_outer_radius_m - workpiece.pipe_wall_thickness_m / 2
        tangent_half = radius * np.tan(np.pi / workpiece.pipe_segments)
        z = plate[2] + workpiece.pipe_height_m / 2
        for index in range(workpiece.pipe_segments):
            angle = 2 * np.pi * index / workpiece.pipe_segments
            append_geom_pair(
                body,
                {
                    "name": f"pipe_wall_{index:02d}",
                    "type": "box",
                    "pos": array_to_string([radius * np.cos(angle), radius * np.sin(angle), z]),
                    "size": array_to_string(
                        [
                            workpiece.pipe_wall_thickness_m / 2,
                            tangent_half,
                            workpiece.pipe_height_m / 2,
                        ]
                    ),
                    "quat": array_to_string([np.cos(angle / 2), 0, 0, np.sin(angle / 2)]),
                    "rgba": STEEL_RGBA,
                },
            )
        self.append_weld_visuals(body)
        self.append_seam_sites(body)
        return body

    def build_flat_butt_plate(self) -> ET.Element:
        """创建 130 × 101 mm 对接平板工件（局部 X 为短边 101 mm，局部 Y 为长边焊缝 130 mm）。"""
        body = self.build_root()
        plate = np.asarray(self.config.workpiece.flat_plate_size_m) / 2.0
        append_geom_pair(
            body,
            {
                "name": "flat_butt_plate",
                "type": "box",
                "size": array_to_string(plate),
                "rgba": PLATE_RGBA,
            },
        )
        # 与实拍隆起焊道对齐的隐藏碰撞胶囊，避免仿真探针穿透焊道冠部。
        bead_radius = 0.0035
        bead_center_z = float(
            plate[2] + self.config.workpiece.flat_plate_bead_height_m - bead_radius
        )
        bead_half_len = max(0.01, float(plate[1]) - 0.0065)
        ET.SubElement(
            body,
            "geom",
            {
                "name": "flat_butt_bead",
                "type": "capsule",
                "fromto": array_to_string(
                    [0.0, -bead_half_len, bead_center_z, 0.0, bead_half_len, bead_center_z]
                ),
                "size": str(bead_radius),
                "group": "0",
                "contype": "2",
                "conaffinity": "1",
                "rgba": "0 0 0 0",
            },
        )
        self.append_weld_visuals(body)
        self.append_seam_sites(body)
        return body

    def build_t_gusset_corner(self) -> ET.Element:
        """创建带双面 90° 内角的 T 形三角加强筋竖焊工件。

        局部坐标系约定：底板平铺在 X∈[-t/2, D-t/2]、Y∈[-W/2, +W/2]；
        主立板竖立于 X=0（宽 W × 高 H）；中央三角加强筋竖立于 Y=0，底宽 D-t-2 mm、
        顶宽 6 mm，左右两侧各形成一个对称的 90° 竖直内角腔。
        """
        body = self.build_root()
        workpiece = self.config.workpiece
        floor_x, floor_y, thickness = workpiece.t_gusset_floor_size_m
        wall_h = workpiece.t_gusset_wall_height_m
        half_t = thickness / 2.0

        # 1. 矩形底板与主立板（宽 100 mm × 高 70 mm）。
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

        # 2. 中央三角加强筋立板（8 顶点凸包 mesh，带显式 2D texcoord 供烘焙角根 AO 与切边反光）。
        x_root = half_t
        x_bot = floor_x - half_t - 0.002
        x_top = half_t + 0.006
        z_bot = half_t
        z_top = half_t + wall_h - 0.002
        verts = [
            x_root,
            -half_t,
            z_bot,
            x_bot,
            -half_t,
            z_bot,
            x_top,
            -half_t,
            z_top,
            x_root,
            -half_t,
            z_top,
            x_root,
            half_t,
            z_bot,
            x_bot,
            half_t,
            z_bot,
            x_top,
            half_t,
            z_top,
            x_root,
            half_t,
            z_top,
        ]
        u_top = (x_top - x_root) / max(x_bot - x_root, 1e-6)
        texcoords = [
            0.0,
            0.0,
            1.0,
            0.0,
            u_top,
            1.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            0.0,
            u_top,
            1.0,
            0.0,
            1.0,
        ]
        faces = [
            0,
            1,
            2,
            0,
            2,
            3,
            4,
            6,
            5,
            4,
            7,
            6,
            0,
            4,
            1,
            1,
            4,
            5,
            1,
            5,
            2,
            2,
            5,
            6,
            2,
            6,
            3,
            3,
            6,
            7,
            3,
            7,
            0,
            0,
            7,
            4,
        ]
        ET.SubElement(
            self.asset,
            "mesh",
            {
                "name": "t_gusset_fin_mesh",
                "vertex": " ".join(f"{v:.6f}" for v in verts),
                "texcoord": " ".join(f"{val:.6f}" for val in texcoords),
                "face": " ".join(str(idx) for idx in faces),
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

        # 3. 两侧竖直角焊缝隐藏碰撞胶囊，防止仿真探针穿透实拍焊道。
        for label, side in (("pos", 1.0), ("neg", -1.0)):
            bx = half_t + 0.0015
            by = side * (half_t + 0.0015)
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"t_gusset_bead_{label}",
                    "type": "capsule",
                    "fromto": array_to_string(
                        [bx, by, half_t + 0.003, bx, by, half_t + wall_h - 0.007]
                    ),
                    "size": "0.0028",
                    "group": "0",
                    "contype": "2",
                    "conaffinity": "1",
                    "rgba": "0 0 0 0",
                },
            )
        self.append_weld_visuals(body)
        self.append_seam_sites(body)
        return body

    def build_square_tube_channel(self) -> ET.Element:
        """创建上方 60×60×147 mm 圆角方管与下方 115×118×50 mm 倒扣槽钢底座工件。

        局部坐标系以底面触桌平面为 z=0：
          - 倒扣槽钢底座：X 方向为槽钢通长 (115 mm，两端开口)，Y 方向为槽宽 (118 mm)，
            高 50 mm，顶板厚 4 mm (z∈[46, 50] mm)，两侧腹板厚 6 mm (z∈[0, 46] mm)；
          - 上方空心方管：居中立于顶板上表面 (z∈[50, 197] mm)，外宽 60×60 mm，壁厚 5 mm，
            外圆角半径 7.5 mm；碰撞体精确贴合外圆角与 5×5 mm 梯形角焊道，避免拐角误碰。
        """
        body = self.build_root()
        wp = self.config.workpiece
        base_x, base_y, base_h = wp.square_base_size_m
        top_t = wp.square_base_top_thickness_m
        wall_t = wp.square_base_wall_thickness_m
        tube_x, tube_y, tube_h = wp.square_tube_size_m
        corner_r = wp.square_tube_corner_radius_m
        weld_s = wp.square_weld_size_m

        # 1. 倒扣槽钢顶板（同时提供 u_channel_top_visual 供 SteelTable 计算桌面暗影）。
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
        # 槽钢两侧竖直支腿碰撞体（纯视觉支腿与内圆角在 decorate_square_tube_channel 中构建）。
        leg_h = base_h - top_t
        for label, sign in (("pos", 1.0), ("neg", -1.0)):
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"u_channel_leg_{label}_collision",
                    "type": "box",
                    "pos": array_to_string(
                        [0.0, sign * (base_y / 2.0 - wall_t / 2.0), leg_h / 2.0]
                    ),
                    "size": array_to_string([base_x / 2.0, wall_t / 2.0, leg_h / 2.0]),
                    "group": "0",
                    "contype": "2",
                    "conaffinity": "1",
                    "rgba": "0 0 0 0",
                },
            )

        # 2. 上方圆角方管精确圆角包络碰撞体（双十字箱体 + 四角圆柱，保留真实外圆角净空）。
        hx, hy = tube_x / 2.0, tube_y / 2.0
        z_tube_mid = base_h + tube_h / 2.0
        for cname, sz in (
            ("square_tube_col_x", [hx, max(hy - corner_r, 0.005), tube_h / 2.0]),
            ("square_tube_col_y", [max(hx - corner_r, 0.005), hy, tube_h / 2.0]),
        ):
            ET.SubElement(
                body,
                "geom",
                {
                    "name": cname,
                    "type": "box",
                    "pos": array_to_string([0.0, 0.0, z_tube_mid]),
                    "size": array_to_string(sz),
                    "group": "0",
                    "contype": "2",
                    "conaffinity": "1",
                    "rgba": "0 0 0 0",
                },
            )
        for ix, sx in enumerate((-1.0, 1.0)):
            for iy, sy in enumerate((-1.0, 1.0)):
                ET.SubElement(
                    body,
                    "geom",
                    {
                        "name": f"square_tube_col_c{ix}{iy}",
                        "type": "cylinder",
                        "pos": array_to_string(
                            [sx * (hx - corner_r), sy * (hy - corner_r), z_tube_mid]
                        ),
                        "size": array_to_string([corner_r, tube_h / 2.0]),
                        "group": "0",
                        "contype": "2",
                        "conaffinity": "1",
                        "rgba": "0 0 0 0",
                    },
                )

        # 3. 5×5 mm 梯形焊道底座碰撞胶囊（内收 0.8 mm 防探针贴面擦碰误报，同时阻止穿透焊脚）。
        weld_r = 0.0022
        weld_off_x = hx + weld_s * 0.42
        weld_off_y = hy + weld_s * 0.42
        weld_z = base_h + weld_s * 0.45
        span_x = max(hx - corner_r, 0.005)
        span_y = max(hy - corner_r, 0.005)
        for idx, seg in enumerate(
            (
                [weld_off_x, -span_y, weld_z, weld_off_x, span_y, weld_z],
                [-weld_off_x, -span_y, weld_z, -weld_off_x, span_y, weld_z],
                [-span_x, weld_off_y, weld_z, span_x, weld_off_y, weld_z],
                [-span_x, -weld_off_y, weld_z, span_x, -weld_off_y, weld_z],
            )
        ):
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"square_weld_col_{idx}",
                    "type": "capsule",
                    "fromto": array_to_string(seg),
                    "size": str(weld_r),
                    "group": "0",
                    "contype": "2",
                    "conaffinity": "1",
                    "rgba": "0 0 0 0",
                },
            )

        self.append_weld_visuals(body)
        self.append_seam_sites(body)
        return body

    def build_curve_plate(self) -> ET.Element:
        """创建带有可见正弦或余弦焊缝的水平平板。"""
        body = self.build_root()
        plate = np.asarray(self.config.workpiece.curve_plate_size_m) / 2
        append_geom_pair(
            body,
            {
                "name": "curve_plate",
                "type": "box",
                "size": array_to_string(plate),
                "rgba": "0.48 0.51 0.54 1",
            },
        )
        self.append_weld_visuals(body)
        self.append_seam_sites(body)
        return body

    def build_trihedral_corner(self) -> ET.Element:
        """创建由底板和两块立板组成的三面内角工件。"""
        body = self.build_root()
        workpiece = self.config.workpiece
        floor = np.asarray(workpiece.trihedral_floor_size_m)
        wall_x = np.asarray(workpiece.trihedral_wall_x_size_m)
        wall_y = np.asarray(workpiece.trihedral_wall_y_size_m)
        plates = (
            ("trihedral_floor", floor, [floor[0] / 2, floor[1] / 2, 0]),
            ("trihedral_wall_x", wall_x, [0, wall_x[1] / 2, wall_x[2] / 2]),
            ("trihedral_wall_y", wall_y, [wall_y[0] / 2, 0, wall_y[2] / 2]),
        )
        for name, size, position in plates:
            append_geom_pair(
                body,
                {
                    "name": name,
                    "type": "box",
                    "pos": array_to_string(position),
                    "size": array_to_string(size / 2),
                    "rgba": "0.46 0.49 0.52 1",
                },
            )

        self.append_weld_visuals(body)
        self.append_seam_sites(body)
        return body

    def visual_tasks(self) -> tuple[TaskConfig, ...]:
        """返回当前工件所有已配置任务对应的焊缝参数。

        同一工件的候选焊缝始终同时显示，使视觉策略必须结合任务文本选择目标。
        圆管的另一条焊缝使用任务模块中的标称范围；当前任务仍保留 episode 实际范围。

        Returns:
            用于构造可视焊缝的任务参数。
        """
        active = self.config.task
        if self.config.workpiece.kind == "trihedral_corner":
            tasks = []
            for seam_id in ("horizontal_pair", "vertical_corner"):
                task = deepcopy(active)
                task.seam_id = seam_id
                task.direction = "forward"
                tasks.append(task)
            return tuple(tasks)
        if self.config.workpiece.kind == "pipe_on_plate":
            tasks = []
            for seam_id, sweep in (("pipe_bottom", 90.0), ("pipe_top", 360.0)):
                task = deepcopy(active)
                if seam_id != active.seam_id:
                    task.seam_id = seam_id
                    task.direction = "forward"
                    task.arc_start_deg = -90.0
                    task.arc_sweep_deg = sweep
                tasks.append(task)
            return tuple(tasks)
        return (deepcopy(active),)

    def append_weld_visuals(self, body: ET.Element) -> None:
        """把所有候选焊缝离散为明显的黑色可变色分段。

        Args:
            body: 接收焊缝渲染 geom 的工件 body。
        """
        if self.config.scene.pipe_top_calibrated:
            # 真机采集为无弧示教，避免在图像里泄漏目标和进度。
            return
        for task in self.visual_tasks():
            seam = self.seam(np.zeros(3), np.eye(3), task)
            progress_ranges = (
                (
                    (0.0, seam.straight_length_m / seam.length_m),
                    (1.0 - seam.straight_length_m / seam.length_m, 1.0),
                )
                if isinstance(seam, RoundedCornerSeamPath)
                else ((0.0, 1.0),)
            )
            visual_index = 0
            for progress_start, progress_end in progress_ranges:
                length = (progress_end - progress_start) * seam.length_m
                count = (
                    self.config.workpiece.curve_visual_segments
                    if task.seam_id == "curve_seam"
                    else max(1, int(np.ceil(length / SEAM_VISUAL_SEGMENT_M)))
                )
                points = []
                for index in range(count + 1):
                    progress = progress_start + index / count * (progress_end - progress_start)
                    frame = seam.sample(progress)
                    points.append(frame.position - task.tcp_clearance_m * frame.normal)
                step = (progress_end - progress_start) / count
                for index, (start, end) in enumerate(pairwise(points)):
                    name = f"{SEAM_VISUAL_PREFIX}{task.seam_id}_{visual_index:03d}"
                    append_seam_visual(body, name, start, end)
                    self.weld_visual_names.append(name)
                    self.weld_visual_progress_ranges.append(
                        (progress_start + index * step, progress_start + (index + 1) * step)
                    )
                    visual_index += 1

    def append_seam_sites(self, body: ET.Element) -> None:
        """添加不可见起终点 site，兼容检查工具并辅助调试。"""
        seam = self.seam(np.zeros(3), np.eye(3))
        for name, frame in (("seam_start", seam.start), ("seam_end", seam.end)):
            ET.SubElement(
                body,
                "site",
                {
                    "name": name,
                    "pos": array_to_string(frame.position),
                    "size": "0.003",
                    "group": "5",
                    "rgba": "0 0 0 0",
                },
            )
        ET.SubElement(
            body,
            "site",
            {
                "name": "default_site",
                "pos": "0 0 0",
                "size": "0.002",
                "group": "5",
                "rgba": "0 0 0 0",
            },
        )

    def seam(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        task: TaskConfig | None = None,
    ) -> SeamPath:
        """按工件类型返回世界坐标下的任务焊缝。

        Args:
            position: 工件原点世界坐标。
            rotation: 工件局部坐标到世界坐标的旋转矩阵。
            task: 可选任务参数；默认使用当前 episode 任务。

        Returns:
            与当前工件匹配的焊缝路径对象。
        """
        task = task or self.config.task
        workpiece = self.config.workpiece
        # reverse 中 work angle 的符号只负责补偿有向切向；工件上的物理 TCP
        # 净空和焊接侧必须与正向一致，因此几何位置使用角度绝对值。
        work_angle = np.radians(abs(task.work_angle_deg))
        if workpiece.kind == "l_joint":
            half_thickness = workpiece.l_joint_thickness_m / 2
            normal_local = np.array([np.sin(work_angle), 0, np.cos(work_angle)])
            seam_center = np.array([half_thickness, 0, half_thickness])
            seam_center += task.tcp_clearance_m * normal_local
            half_length = task.seam_length_m / 2
            start_local = seam_center + np.array([0, -half_length, 0])
            end_local = seam_center + np.array([0, half_length, 0])
            if task.direction == "reverse":
                start_local, end_local = end_local, start_local
            return StraightSeamPath(
                task.seam_id,
                position + rotation @ start_local,
                position + rotation @ end_local,
                rotation @ normal_local,
                rotation @ np.array([0.0, 0.0, 1.0]),
            )

        if workpiece.kind == "flat_butt_plate":
            # 焊缝沿局部 Y 轴（130 mm 长边）居中布置，高度位于板顶 + 焊道余高 + 净空。
            z_height = (
                workpiece.flat_plate_size_m[2] / 2.0
                + workpiece.flat_plate_bead_height_m
                + task.tcp_clearance_m
            )
            half_length = task.seam_length_m / 2.0
            start_local = np.array([0.0, -half_length, z_height])
            end_local = np.array([0.0, half_length, z_height])
            if task.direction == "reverse":
                start_local, end_local = end_local, start_local
            normal_local = np.array([0.0, 0.0, 1.0])
            return StraightSeamPath(
                task.seam_id,
                position + rotation @ start_local,
                position + rotation @ end_local,
                rotation @ normal_local,
                rotation @ normal_local,
            )

        if workpiece.kind == "t_gusset_corner":
            # 自动选择开口角平分线更面向全局相机的一侧内角（+Y 或 -Y）。
            cam_world = np.asarray(self.config.scene.table_center_m, dtype=np.float64) + np.asarray(
                self.config.scene.global_camera_position_table_m, dtype=np.float64
            )
            to_cam = cam_world[:2] - position[:2]
            u_pos = (rotation @ np.array([1.0, 1.0, 0.0]))[:2]
            u_neg = (rotation @ np.array([1.0, -1.0, 0.0]))[:2]
            side = 1.0 if float(u_pos @ to_cam) >= float(u_neg @ to_cam) else -1.0

            half_t = workpiece.t_gusset_floor_size_m[2] / 2.0
            u_open_local = np.array([1.0, side, 0.0]) / np.sqrt(2.0)
            # 焊道根部凸起约 4.8 mm + 净空 2.0 mm = 6.8 mm（距两立板内面各 4.8 mm）。
            offset = 0.0048 + task.tcp_clearance_m
            corner_xy = np.array([half_t, side * half_t, 0.0]) + offset * u_open_local
            z_bot = half_t + workpiece.trihedral_corner_margin_m
            z_top = z_bot + task.seam_length_m
            # 真机 v3 约定：forward 为由上往下，reverse 为由下往上。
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

        if workpiece.kind == "square_tube_channel":
            # 自动选出最面向全局相机的前拐角，并按全局视角左→右 (CCW) 排序两侧直线。
            cam_world = np.asarray(self.config.scene.table_center_m, dtype=np.float64) + np.asarray(
                self.config.scene.global_camera_position_table_m, dtype=np.float64
            )
            to_cam = cam_world[:2] - position[:2]
            # 每组 (n1, n2) 均满足 n1 × n2 = +Z（绕方管俯视逆时针 = 全局相机画面从左到右）。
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
            half_tube = min(workpiece.square_tube_size_m[:2]) / 2.0
            weld_s = workpiece.square_weld_size_m
            # 实机标定：TCP 相对方管中心偏移 34.5 mm，高度 58.2 mm（z_world ≈ 328.2 mm）。
            offset_xy = half_tube + 0.0025 + task.tcp_clearance_m
            height_m = workpiece.square_base_size_m[2] + weld_s + 0.0012 + task.tcp_clearance_m
            turn_r = workpiece.square_turn_radius_m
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

        if workpiece.kind == "curve_plate":
            height = workpiece.curve_plate_size_m[2] / 2 + task.tcp_clearance_m
            return SinusoidalSeamPath(
                task.seam_id,
                position,
                rotation,
                task.seam_length_m,
                height,
                task.curve_amplitude_m,
                task.curve_frequency,
                task.curve_kind,
                task.direction == "reverse",
            )

        if workpiece.kind == "trihedral_corner":
            floor = workpiece.trihedral_floor_size_m
            wall_x = workpiece.trihedral_wall_x_size_m
            wall_y = workpiece.trihedral_wall_y_size_m
            origin = np.array([wall_x[0] / 2, wall_y[1] / 2, floor[2] / 2])
            if task.seam_id == "horizontal_pair":
                return RoundedCornerSeamPath(
                    task.seam_id,
                    position + rotation @ origin,
                    rotation,
                    task.seam_length_m,
                    workpiece.trihedral_turn_radius_m,
                    work_angle,
                    task.tcp_clearance_m,
                    task.direction == "reverse",
                )
            directions = {
                "vertical_corner": np.array([0.0, 0.0, 1.0]),
                "floor_x": np.array([1.0, 0.0, 0.0]),
                "floor_y": np.array([0.0, 1.0, 0.0]),
            }
            normals = {
                "vertical_corner": np.array([np.cos(work_angle), np.sin(work_angle), 0.0]),
                "floor_x": np.array([0.0, -np.sin(work_angle), np.cos(work_angle)]),
                "floor_y": np.array([np.sin(work_angle), 0.0, np.cos(work_angle)]),
            }
            work_references = {
                "vertical_corner": np.array([1.0, 0.0, 0.0]),
                "floor_x": np.array([0.0, 0.0, 1.0]),
                "floor_y": np.array([0.0, 0.0, 1.0]),
            }
            direction = directions[task.seam_id]
            normal_local = normals[task.seam_id]
            start_local = (
                origin
                + workpiece.trihedral_corner_margin_m * direction
                + task.tcp_clearance_m * normal_local
            )
            end_local = start_local + task.seam_length_m * direction
            if task.direction == "reverse":
                start_local, end_local = end_local, start_local
            return StraightSeamPath(
                task.seam_id,
                position + rotation @ start_local,
                position + rotation @ end_local,
                rotation @ normal_local,
                rotation @ work_references[task.seam_id],
            )

        plate_half_height = workpiece.pipe_plate_size_m[2] / 2
        height = (
            plate_half_height
            if task.seam_id == "pipe_bottom"
            else plate_half_height + workpiece.pipe_height_m
        )
        sweep = np.radians(abs(task.arc_sweep_deg))
        start = np.radians(task.arc_start_deg)
        if self.config.scene.pipe_top_calibrated:
            # 真机标签 0 (forward) 从 +Z 俯视为顺时针，起点不随方板旋转。
            sweep = -sweep
            start -= np.arctan2(rotation[1, 0], rotation[0, 0])
        if task.direction == "reverse":
            sweep = -sweep
        return CircularSeamPath(
            task.seam_id,
            position,
            rotation,
            workpiece.pipe_outer_radius_m,
            height,
            start,
            sweep,
            work_angle,
            task.tcp_clearance_m,
        )

    @property
    def asset_id(self) -> str:
        """返回写入 episode 元数据的稳定工件标识。"""
        workpiece = self.config.workpiece
        if workpiece.kind == "l_joint":
            dimensions = (
                workpiece.l_joint_length_m,
                workpiece.l_joint_width_m,
                workpiece.l_joint_thickness_m,
            )
            return "l_joint_" + "x".join(str(round(value * 1000)) for value in dimensions)
        if workpiece.kind == "flat_butt_plate":
            dimensions = "x".join(str(round(value * 1000)) for value in workpiece.flat_plate_size_m)
            return f"flat_butt_plate_{dimensions}"
        if workpiece.kind == "t_gusset_corner":
            dims = "x".join(
                str(round(v * 1000))
                for v in (*workpiece.t_gusset_floor_size_m, workpiece.t_gusset_wall_height_m)
            )
            return f"t_gusset_corner_{dims}"
        if workpiece.kind == "square_tube_channel":
            tube_dims = "x".join(str(round(v * 1000)) for v in workpiece.square_tube_size_m)
            base_dims = "x".join(str(round(v * 1000)) for v in workpiece.square_base_size_m)
            return f"square_tube_{tube_dims}_channel_{base_dims}"
        if workpiece.kind == "curve_plate":
            dimensions = "x".join(
                str(round(value * 1000)) for value in workpiece.curve_plate_size_m
            )
            return f"curve_plate_{dimensions}"
        if workpiece.kind == "trihedral_corner":
            dimensions = (
                *workpiece.trihedral_floor_size_m,
                *workpiece.trihedral_wall_x_size_m,
                *workpiece.trihedral_wall_y_size_m,
            )
            encoded = "x".join(str(round(value * 1000)) for value in dimensions)
            return f"trihedral_corner_{encoded}"
        diameter = round(2 * workpiece.pipe_outer_radius_m * 1000)
        height = round(workpiece.pipe_height_m * 1000)
        plate = "x".join(str(round(value * 1000)) for value in workpiece.pipe_plate_size_m)
        return f"pipe_d{diameter}_h{height}_plate_{plate}"

    @property
    def bottom_offset(self) -> np.ndarray:
        """返回根原点到工件最低点的偏移。"""
        if self.config.workpiece.kind == "square_tube_channel":
            # 倒扣槽钢以触桌底面为局部 z=0。
            return np.zeros(3)
        thickness = {
            "l_joint": self.config.workpiece.l_joint_thickness_m,
            "pipe_on_plate": self.config.workpiece.pipe_plate_size_m[2],
            "flat_butt_plate": self.config.workpiece.flat_plate_size_m[2],
            "t_gusset_corner": self.config.workpiece.t_gusset_floor_size_m[2],
            "curve_plate": self.config.workpiece.curve_plate_size_m[2],
            "trihedral_corner": self.config.workpiece.trihedral_floor_size_m[2],
        }[self.config.workpiece.kind]
        return np.array([0.0, 0.0, -thickness / 2])

    @property
    def top_offset(self) -> np.ndarray:
        """返回根原点到工件最高点的偏移。"""
        if self.config.workpiece.kind == "l_joint":
            height = self.config.workpiece.l_joint_width_m
        elif self.config.workpiece.kind == "pipe_on_plate":
            height = (
                self.config.workpiece.pipe_plate_size_m[2] / 2 + self.config.workpiece.pipe_height_m
            )
        elif self.config.workpiece.kind == "flat_butt_plate":
            height = (
                self.config.workpiece.flat_plate_size_m[2] / 2
                + self.config.workpiece.flat_plate_bead_height_m
            )
        elif self.config.workpiece.kind == "t_gusset_corner":
            height = (
                self.config.workpiece.t_gusset_floor_size_m[2] / 2
                + self.config.workpiece.t_gusset_wall_height_m
            )
        elif self.config.workpiece.kind == "square_tube_channel":
            height = (
                self.config.workpiece.square_base_size_m[2]
                + self.config.workpiece.square_tube_size_m[2]
            )
        elif self.config.workpiece.kind == "curve_plate":
            height = self.config.workpiece.curve_plate_size_m[2] / 2
        else:
            height = max(
                self.config.workpiece.trihedral_wall_x_size_m[2],
                self.config.workpiece.trihedral_wall_y_size_m[2],
            )
        return np.array([0.0, 0.0, height])

    @property
    def horizontal_radius(self) -> float:
        """返回工件水平包围圆半径。"""
        if self.config.workpiece.kind == "l_joint":
            size = np.array(
                [
                    self.config.workpiece.l_joint_width_m,
                    self.config.workpiece.l_joint_length_m,
                ]
            )
        elif self.config.workpiece.kind == "pipe_on_plate":
            size = np.asarray(self.config.workpiece.pipe_plate_size_m[:2])
        elif self.config.workpiece.kind == "flat_butt_plate":
            size = np.asarray(self.config.workpiece.flat_plate_size_m[:2])
        elif self.config.workpiece.kind == "t_gusset_corner":
            fx, fy, t = self.config.workpiece.t_gusset_floor_size_m
            return float(np.hypot(fx - t / 2.0, fy / 2.0))
        elif self.config.workpiece.kind == "square_tube_channel":
            size = np.asarray(self.config.workpiece.square_base_size_m[:2])
        elif self.config.workpiece.kind == "curve_plate":
            size = np.asarray(self.config.workpiece.curve_plate_size_m[:2])
        else:
            floor = self.config.workpiece.trihedral_floor_size_m
            size = np.array(
                [
                    max(floor[0], self.config.workpiece.trihedral_wall_y_size_m[0]),
                    max(floor[1], self.config.workpiece.trihedral_wall_x_size_m[1]),
                ]
            )
            return float(np.linalg.norm(size))
        return float(np.linalg.norm(size) / 2)

    @property
    def contact_geom_rgba(self) -> np.ndarray:
        """返回 robosuite 调试碰撞体时使用的半透明颜色。"""
        return np.array([0.8, 0.1, 0.1, 0.3])

    def get_bounding_box_half_size(self) -> np.ndarray:
        """返回用于摆放检查的轴对齐包围盒半尺寸。"""
        return np.array([self.horizontal_radius, self.horizontal_radius, self.top_offset[2]])
