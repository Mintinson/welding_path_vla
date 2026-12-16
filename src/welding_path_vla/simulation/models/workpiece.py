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
        thickness = {
            "l_joint": self.config.workpiece.l_joint_thickness_m,
            "pipe_on_plate": self.config.workpiece.pipe_plate_size_m[2],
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
