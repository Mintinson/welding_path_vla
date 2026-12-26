"""v3 实拍工位环境标定：不锈钢光学平台、CAD 底座板、周边设备、柔光顶灯与工件外观派发。"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.simulation.models.mesh_builders import (
    STAINLESS,
    STEEL,
    add_socket_bolt,
    element,
    register_texture_material,
    visual,
)
from welding_path_vla.simulation.models.robot import build_wrist_cable
from welding_path_vla.simulation.models.workpieces import get_workpiece_spec
from welding_path_vla.simulation.robosuite_compat import array_to_string


def add_room_backdrop(table: ET.Element) -> None:
    """为平视腕部相机的立式工件补充远景实验室中性墙面，避免画面背景发黑。"""
    for pos, size, color in (
        ([-1.55, 0.0, 0.95], [0.02, 2.2, 1.3], "0.66 0.68 0.70 1"),
        ([0.0, -1.65, 0.95], [2.2, 0.02, 1.3], "0.62 0.64 0.66 1"),
        ([0.0, 1.65, 0.95], [2.2, 0.02, 1.3], "0.64 0.66 0.68 1"),
    ):
        visual(table, "box", pos, size, color)


def calibrate_station(root: ET.Element, config: AppConfig) -> None:
    """按 v3 实拍工位与 CAD 图纸装配光学平台、底座板、周边陈设、照明及工件原生外观。"""
    table = element(root, ".//body[@name='table_frame']")
    asset = element(root, "asset")
    table_center = np.asarray(config.scene.table_center_m, dtype=np.float64)
    tx, ty, tz = config.scene.table_half_size_m

    # 1. 拉丝不锈钢光学平台（像素由 SteelTable 按观察点实时渲染上传）。
    register_texture_material(
        asset,
        "fixture_grid",
        "fixture_steel",
        1024,
        1536,
        specular="0.06",
        shininess="0.18",
        reflectance="0.0",
    )
    element(table, "geom[@name='table']").attrib.update(
        material="fixture_steel", rgba="0.98 0.97 0.96 1"
    )
    for sign in (-1, 1):
        visual(table, "box", [sign * tx, 0, 0], [0.0005, ty, tz], STEEL, material="satin")
        visual(table, "box", [0, sign * ty, 0], [tx, 0.0005, tz], STEEL, material="satin")

    # 2. 机械臂不锈钢底座板 (174 × 174 × 20 mm, 12 颗 M6 沉孔螺栓)。
    mount = element(root, ".//body[@name='robot_mount']")
    visual(
        mount,
        "box",
        [0.0, 0.0, -0.010],
        [0.087, 0.087, 0.010],
        STAINLESS,
        material="stainless_plate",
    )
    for bx in (-0.075, -0.050, 0.050, 0.075):
        for by in (-0.075, -0.050, 0.050, 0.075):
            if abs(bx) == 0.075 or abs(by) == 0.075:
                add_socket_bolt(mount, [bx, by, -0.0004], head_r=0.0056)

    # 3. 全局相机支架不锈钢底座板 (153 × 125 × 10 mm, 6 颗沉头螺栓)。
    gb_world = np.array([0.664, 0.000, table_center[2] + tz + 0.005])
    gbase = ET.SubElement(
        table, "body", name="global_camera_base", pos=array_to_string(gb_world - table_center)
    )
    visual(
        gbase,
        "box",
        [0.0, 0.0, 0.0],
        [0.0765, 0.0625, 0.005],
        "0.84 0.86 0.88 1",
        material="stainless_plate",
    )
    for bx in (-0.064, -0.014):
        for by in (-0.050, 0.0, 0.050):
            add_socket_bolt(gbase, [bx, by, 0.0046], head_r=0.0068)

    # 4. 三维动态腕部相机 USB 数据线缆。
    build_wrist_cable(root)

    # 5. 工位后方台面与实拍周边陈设（主机箱 RGB 风扇、绿色控制箱与可选示教器）。
    visual(table, "box", [-tx - 0.16, 0.0, 0.015], [0.16, 0.72, 0.02], "0.58 0.60 0.62 1")
    gbox_pos = np.array([-0.24, 0.36, table_center[2] + tz + 0.075]) - table_center
    visual(table, "box", gbox_pos, [0.095, 0.18, 0.055], "0.20 0.36 0.12 1")
    visual(
        table,
        "box",
        gbox_pos + np.array([0.096, 0.0, 0.0]),
        [0.003, 0.036, 0.018],
        "0.44 0.46 0.48 1",
        material="satin",
    )
    visual(
        table,
        "box",
        gbox_pos + np.array([0.0, 0.02, 0.056]),
        [0.075, 0.12, 0.001],
        "0.72 0.73 0.72 1",
    )
    pc_pos = np.array([-0.26, -0.24, table_center[2] + tz + 0.12]) - table_center
    visual(table, "box", pc_pos, [0.11, 0.20, 0.10], "0.05 0.055 0.065 1", material="graphite")
    for dy, outer_col, inner_col in (
        (-0.115, "0.46 0.22 0.62 1", "0.24 0.42 0.78 1"),
        (0.0, "0.18 0.44 0.72 1", "0.22 0.60 0.74 1"),
        (0.115, "0.28 0.56 0.72 1", "0.46 0.26 0.66 1"),
    ):
        visual(
            table,
            "cylinder",
            pc_pos + np.array([0.110, dy, -0.025]),
            [0.044, 0.002],
            outer_col,
            material="rgb_glow",
            zaxis="1 0 0",
        )
        visual(
            table,
            "cylinder",
            pc_pos + np.array([0.111, dy, -0.025]),
            [0.030, 0.002],
            inner_col,
            material="rgb_glow",
            zaxis="1 0 0",
        )
        visual(
            table,
            "cylinder",
            pc_pos + np.array([0.112, dy, -0.025]),
            [0.017, 0.002],
            "0.08 0.09 0.11 1",
            zaxis="1 0 0",
        )
    visual(
        table,
        "box",
        pc_pos + np.array([0.114, 0.0, -0.005]),
        [0.001, 0.195, 0.092],
        "0.03 0.04 0.06 0.48",
    )

    pendant_world = np.array([-0.04, -0.54, table_center[2] + tz])
    pendant_quat = array_to_string(
        Rotation.from_euler("z", 16.0, degrees=True).as_quat(scalar_first=True)
    )
    pendant = ET.SubElement(
        table,
        "body",
        name="teach_pendant",
        pos=array_to_string(pendant_world - table_center),
        quat=pendant_quat,
    )
    visual(
        pendant,
        "box",
        [0, 0, 0.022],
        [0.108, 0.065, 0.022],
        "0.07 0.075 0.085 1",
        material="graphite",
    )
    visual(pendant, "box", [0, -0.010, 0.045], [0.084, 0.040, 0.002], "0.46 0.48 0.50 1")
    visual(pendant, "cylinder", [-0.070, 0.040, 0.048], [0.016, 0.004], "0.72 0.48 0.06 1")
    visual(pendant, "cylinder", [-0.070, 0.040, 0.058], [0.013, 0.007], "0.60 0.08 0.05 1")

    # 6. 双顶灯柔光照明与中性主视角环境光。
    for light, position in zip(
        root.findall(".//light"), ("-0.35 0.55 1.98", "0.65 -0.60 1.98"), strict=True
    ):
        light.attrib.update(
            pos=position,
            dir="0 0 -1",
            cutoff="82",
            exponent="0.25",
            castshadow="false",
            diffuse="0.23 0.23 0.24",
            specular="0.48 0.48 0.48",
        )
    element(root, "./visual/headlight").attrib.update(
        ambient="0.50 0.50 0.51", diffuse="0.24 0.24 0.24", specular="0.24 0.24 0.24"
    )

    # 7. 委托给当前工件规格构建专属原生材质、UV 网格与按需实验室墙面。
    spec = get_workpiece_spec(config.workpiece.kind)
    if spec.needs_room_backdrop:
        add_room_backdrop(table)
    spec.decorate_visuals(root, config)
