"""可替换焊接工件的 robosuite ``MujocoObject`` 薄壳封装。

所有具体工件的几何、材质、焊缝与轨迹策略均收敛至 ``workpiece_specs.py``，
本类仅负责 robosuite 资产挂载与向当前 ``WorkpieceSpec`` 的统一委托。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from welding_path_vla.core.config import AppConfig, TaskConfig
from welding_path_vla.simulation.models.mesh_builders import (
    WORKPIECE_MATERIAL,
    WORKPIECE_TEXTURE,
)
from welding_path_vla.simulation.models.workpieces import get_workpiece_spec
from welding_path_vla.simulation.robosuite_compat import MujocoObject, array_to_string
from welding_path_vla.simulation.tasks import SeamPath


class WorkpieceObject(MujocoObject):
    """由配置选定 ``WorkpieceSpec``，并向环境和轨迹规划提供统一工件接口。"""

    def __init__(self, config: AppConfig) -> None:
        """构建固定在光学平台上的工件 MJCF 模型。"""
        super().__init__(obj_type="all", duplicate_collision_geoms=False)
        self.config = config
        self.spec = get_workpiece_spec(config.workpiece.kind)
        self._name = "workpiece"
        ET.SubElement(
            self.asset,
            "texture",
            {
                "name": WORKPIECE_TEXTURE,
                "type": "2d",
                "builtin": "flat",
                "width": "64",
                "height": "64",
            },
        )
        ET.SubElement(
            self.asset,
            "material",
            {
                "name": WORKPIECE_MATERIAL,
                "texture": WORKPIECE_TEXTURE,
                "specular": "0.30",
                "shininess": "0.30",
                "reflectance": "0.0",
            },
        )
        body = ET.Element(
            "body",
            {
                "name": "workpiece",
                "pos": array_to_string(config.scene.workpiece_position_m),
            },
        )
        self.spec.build_body(self.asset, body, config)
        self.append_seam_sites(body)
        self._obj = body
        self._get_object_properties()

    @property
    def naming_prefix(self) -> str:
        """保持工件与几何体名称无前缀。"""
        return ""

    def exclude_from_prefixing(self, inp: ET.Element | str) -> bool:
        """空前缀已保证名称稳定，无需排除元素。"""
        del inp
        return False

    def append_seam_sites(self, body: ET.Element) -> None:
        """添加不可见焊缝起终点与原点 site，供可视化调试与位置校验。"""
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
        """按当前工件位姿返回世界坐标系下的有向焊缝。"""
        return self.spec.build_seam(position, rotation, self.config, task or self.config.task)

    @property
    def asset_id(self) -> str:
        """返回写入 episode 元数据的稳定尺寸标识。"""
        return self.spec.asset_id(self.config.workpiece)

    @property
    def bottom_offset(self) -> np.ndarray:
        """返回根原点到最低触桌平面的偏移。"""
        return self.spec.bottom_offset(self.config.workpiece)

    @property
    def top_offset(self) -> np.ndarray:
        """返回根原点到工件最高点的偏移。"""
        return self.spec.top_offset(self.config.workpiece)

    @property
    def horizontal_radius(self) -> float:
        """返回工件在桌面 XY 平面的水平包围圆半径。"""
        return self.spec.horizontal_radius(self.config.workpiece)

    @property
    def contact_geom_rgba(self) -> np.ndarray:
        """返回 robosuite 调试碰撞体时使用的半透明颜色。"""
        return np.array([0.8, 0.1, 0.1, 0.3])

    def get_bounding_box_half_size(self) -> np.ndarray:
        """返回轴对齐包围盒半尺寸。"""
        return np.array([self.horizontal_radius, self.horizontal_radius, self.top_offset[2]])
