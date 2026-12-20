"""TCP_20261021 与实拍圆管工位的 MJCF 标定。长度均为米。"""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.simulation.robosuite_compat import array_to_string

# 控制器的 TCP 和负载重心均相对机械法兰，MJCF 的 link6 原点在腕部关节。
FLANGE = np.array([0, 0, 0.175])
TCP = FLANGE + np.array([0.068265, -0.033558, 0.219026])
TCP_ROTATION = Rotation.from_euler("xyz", [156.277, 37.049, -62.233], degrees=True)
STEEL = "0.52 0.52 0.51 1"
BLACK = "0.045 0.045 0.055 1"
BRASS = "0.58 0.42 0.22 1"


def element(parent: ET.Element, path: str) -> ET.Element:
    """获取标定依赖的 MJCF 节点，资产不匹配时报告具体路径。"""
    node = parent.find(path)
    if node is None:
        raise ValueError(f"Missing MJCF element: {path}")
    return node


def visual(body: ET.Element, kind: str, pos, size, color: str, **attrs) -> None:
    """添加纯外观细节，不改变碰撞、质量和惯量。"""
    ET.SubElement(
        body,
        "geom",
        type=kind,
        pos=array_to_string(pos),
        size=array_to_string(size),
        rgba=color,
        group="1",
        contype="0",
        conaffinity="0",
        mass="0",
        **attrs,
    )


def apply_robot_finishes(root: ET.Element) -> None:
    """区分浅灰烤漆、深色端盖与裸露金属件，仅修改视觉属性。"""
    asset = element(root, "asset")
    ET.SubElement(
        asset, "texture", name="polished", type="cube", builtin="flat", width="128", height="128"
    )
    for name, specular, shininess in (
        ("enamel", "0.54", "0.48"),
        ("graphite", "0.20", "0.18"),
        ("machined", "0.94", "0.37"),
        ("satin", "0.72", "0.17"),
    ):
        finish = ET.SubElement(asset, "material", name=name, specular=specular, shininess=shininess)
        if name == "machined":
            finish.set("texture", "polished")
    ET.SubElement(asset, "material", name="status_led", emission="0.65")
    for part in ("base", "link1", "link2", "link3", "link4", "link5", "link6"):
        geom = element(root, f".//geom[@name='elfin_{part}_visual']")
        geom.attrib.update(material="enamel", rgba="0.76 0.795 0.82 1")
    for name in ("torch_flange", "wrist_camera_standoff", "torch_nozzle"):
        element(root, f".//geom[@name='{name}']").set("material", "machined")
    element(root, ".//geom[@name='wrist_camera_bracket']").set("material", "satin")
    ring = element(root, ".//geom[@name='elfin_joint6_ring']")
    ring.attrib.update(material="machined", rgba="0.84 0.86 0.88 1")
    mount = element(root, ".//body[@name='robot_mount']")
    visual(
        mount, "cylinder", [0, 0, 0.076], [0.0598, 0.007], "0.76 0.78 0.80 1", material="machined"
    )

    # 肩部和腕部的黑色盖板法向不同。沿法向分层做止口，螺钉落在同一圆周。
    for name, axis, height, radius in (
        ("elfin_link1", [0, 1, 0], 0.082, 0.060),
        ("elfin_link5", [0, 0, 1], 0.065, 0.039),
    ):
        body = element(root, f".//body[@name='{name}']")
        normal = np.asarray(axis)
        face = height * normal
        for depth, scale, color in (
            (0, 1.0, "0.16 0.17 0.18 1"),
            (0.002, 0.86, "0.115 0.125 0.135 1"),
            (0.003, 0.61, "0.098 0.105 0.115 1"),
        ):
            visual(
                body,
                "cylinder",
                face + (depth - 0.010) * normal,
                [scale * radius, 0.011],
                color,
                material="graphite",
                zaxis=array_to_string(axis),
            )
        for sign in (-1, 1):
            offset = np.array([0.72, -0.39 * axis[2], -0.39 * axis[1]])
            screw = face + sign * radius * offset
            visual(body, "cylinder", screw, [0.0038, 0.0032], BLACK, zaxis=array_to_string(axis))
            visual(
                body,
                "cylinder",
                screw,
                [0.0023, 0.0034],
                STEEL,
                material="satin",
                zaxis=array_to_string(axis),
            )


def calibrate_robot(root: ET.Element, config: AppConfig) -> None:
    """保留原六轴网格及惯量，对齐运动链、枪颈、喷嘴、相机支架和负载。"""
    # 由关节角与实测 TCP 联合拟合的有效杆长。修正量约 60 微米。
    element(root, ".//body[@name='elfin_link3']").set("pos", "0 0.37994 0")
    element(root, ".//body[@name='elfin_link5']").set("pos", "0 0 0.42006")
    # 相同 30 Hz 下一帧 TCP 目标下调节仿真位置环，避免 robosuite 默认的
    # 5/i 转子惯量引入约两帧跟随滞后。增益仅用于仿真，不是控制器辨识结果。
    for joint in root.findall(".//body/joint"):
        joint.set("armature", "0.15")
    for motor in root.findall("./actuator/position"):
        motor.set("kp", str(float(motor.attrib["kp"]) * 16))
        motor.set("kv", str(float(motor.attrib["kv"]) * 2))
    apply_robot_finishes(root)
    link = element(root, ".//body[@name='elfin_link6']")
    site = element(link, "site[@name='tcp']")
    site.set("pos", array_to_string(TCP))
    site.set("quat", array_to_string(TCP_ROTATION.as_quat(scalar_first=True)))
    payload = element(link, "body[@name='tool_payload']")
    payload.set("pos", array_to_string(FLANGE + np.array([0.155870, -0.050634, 0.306077])))
    element(payload, "inertial").set("mass", "0.197")

    def axial(distance: float) -> np.ndarray:
        """从焊丝尖端沿实测 TCP 的正 Z 轴回退。"""
        return TCP + TCP_ROTATION.apply([0, 0, distance])

    neck = [
        [0, 0, 0.1765],
        [0, 0, 0.205],
        [0, 0, 0.250],
        [0.002, -0.001, 0.286],
        [0.008, -0.004, 0.310],
        [0.017, -0.008, 0.329],
        axial(0.058),
    ]
    for index in range(6):
        tube = element(link, f"geom[@name='torch_tube_{index + 1}']")
        tube.set("fromto", array_to_string([*neck[index], *neck[index + 1]]))
        tube.set("size", "0.0075")
        tube.attrib.update(material="graphite", rgba="0.070 0.073 0.082 1")
    for name, start, end, radius, color in (
        ("torch_collar", 0.058, 0.045, 0.010, BLACK),
        ("torch_nozzle", 0.045, 0.012, 0.0045, BRASS),
        ("torch_tip", 0.012, 0.0, 0.00025, BLACK),
    ):
        part = element(link, f"geom[@name='{name}']")
        part.set("fromto", array_to_string([*axial(start), *axial(end)]))
        part.set("type", "cylinder")
        part.set("size", str(radius))
        part.set("rgba", color)
    axis = array_to_string(TCP_ROTATION.as_matrix()[:, 2])
    # 喷嘴侧面小孔仅作视觉标识，不参与接触求解。
    for angle in np.arange(6) * np.pi / 3:
        radial = TCP_ROTATION.apply([np.cos(angle), np.sin(angle), 0])
        visual(
            link,
            "cylinder",
            axial(0.024) + radial * 0.0044,
            [0.00078, 0.00015],
            BLACK,
            zaxis=array_to_string(radial),
        )
    for offset in (0.030, 0.034, 0.038, 0.042):
        visual(
            link, "cylinder", axial(offset), [0.006, 0.0015], BRASS, material="machined", zaxis=axis
        )
    visual(link, "cylinder", axial(0.009), [0.0015, 0.003], STEEL, material="machined", zaxis=axis)
    visual(
        link, "cylinder", [0, 0, 0.117], [0.044, 0.002], "0.16 0.86 0.65 1", material="status_led"
    )
    for z, half, material, color in (
        (0.110, 0.005, "satin", "0.64 0.66 0.67 1"),
        (0.122, 0.003, "machined", "0.80 0.83 0.84 1"),
        (0.139, 0.014, "satin", "0.66 0.68 0.69 1"),
        (0.154, 0.001, "machined", "0.75 0.77 0.78 1"),
    ):
        visual(link, "cylinder", [0, 0, z], [0.044, half], color, material=material)
    camera = np.asarray(config.camera.wrist_position_link6_m)
    for name, position, size in (
        ("standoff", [0, 0, 0.168], [0.024, 0.006]),
        ("bracket", [camera[0] / 2, camera[1] / 2, 0.174], [0.06, 0.026, 0.002]),
        ("body", camera - [0, 0, 0.034], [0.019, 0.021, 0.031]),
    ):
        part = element(link, f"geom[@name='wrist_camera_{name}']")
        part.attrib.pop("quat", None)
        part.set("pos", array_to_string(position))
        part.set("size", array_to_string(size))


def calibrate_station(root: ET.Element, config: AppConfig) -> None:
    """按全局视频中的工作台、方板和氧化管壁配置材质及补光。"""
    table = element(root, ".//body[@name='table_frame']")
    asset = element(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="fixture_grid",
        type="2d",
        builtin="flat",
        width="1024",
        height="1536",
    )
    # 一张纹理覆盖整个台面，低权重的平面反射保留近处物体的轮廓。
    ET.SubElement(
        asset,
        "material",
        name="fixture_steel",
        texture="fixture_grid",
        reflectance="0.012",
        specular="0.065",
        shininess="0.2",
    )
    element(table, "geom[@name='table']").attrib.update(
        material="fixture_steel", rgba="0.975 0.957 0.947 1"
    )
    # 侧面包边单独着色，防止箱体映射把顶面的定位孔拉伸到立面。
    x, y, z = config.scene.table_half_size_m
    for sign in (-1, 1):
        visual(table, "box", [sign * x, 0, 0], [0.0005, y, z], STEEL, material="satin")
        visual(table, "box", [0, sign * y, 0], [x, 0.0005, z], STEEL, material="satin")
    visual(
        element(root, ".//body[@name='robot_mount']"),
        "box",
        [0, 0, -0.005],
        [0.085, 0.085, 0.005],
        STEEL,
    )
    mount = element(root, ".//body[@name='robot_mount']")
    for x in (-0.07, 0.07):
        for y in (-0.07, 0.07):
            visual(mount, "cylinder", [x, y, 0], [0.006, 0.003], "0.28 0.28 0.27 1")
    # 采集工位背部置物架。
    visual(table, "box", [-0.52, 0, 0.005], [0.12, 0.65, 0.02], "0.48 0.47 0.45 1")
    visual(table, "box", [-0.48, 0.32, 0.08], [0.085, 0.16, 0.055], "0.16 0.29 0.05 1")
    # 两台设备以各自底面中心为原点，在桌面左侧沿 X 方向留出 53 mm 间隙。
    top = config.scene.table_half_size_m[2]
    laptop = ET.SubElement(table, "body", name="laptop", pos=f"-0.17 -0.51 {top}")
    visual(laptop, "box", [0, 0, 0.016], [0.22, 0.085, 0.016], BLACK)
    visual(laptop, "box", [0, 0.079, 0.147], [0.19, 0.006, 0.115], "0.10 0.11 0.12 1")
    for col in range(6):
        for row in range(14):
            visual(
                laptop,
                "box",
                [-0.1495 + row * 0.023, -0.06 + col * 0.021, 0.034],
                [0.01, 0.009, 0.002],
                "0.10 0.11 0.14 1",
            )
    pendant = ET.SubElement(table, "body", name="teach_pendant", pos=f"0.215 -0.47 {top}")
    visual(pendant, "box", [0, 0, 0.024], [0.112, 0.067, 0.024], BLACK)
    visual(pendant, "box", [0, -0.019, 0.050], [0.091, 0.041, 0.002], "0.12 0.20 0.26 1")
    visual(pendant, "cylinder", [-0.07, 0.045, 0.052], [0.019, 0.004], "0.78 0.5 0.04 1")
    visual(pendant, "cylinder", [-0.07, 0.045, 0.065], [0.016, 0.009], "0.62 0.06 0.03 1")
    # 顶灯和环境漫射光共同照明，台面上的面积光半影由 SteelTable 计算。
    for light, position in zip(
        root.findall(".//light"), ("-0.35 0.6 1.98", "0.69 -0.65 1.98"), strict=True
    ):
        light.attrib.update(
            pos=position,
            dir="0 0 -1",
            cutoff="78",
            exponent="0.3",
            castshadow="false",
            diffuse="0.21 0.21 0.21",
            specular="0.53 0.53 0.53",
        )
    element(root, "./visual/headlight").attrib.update(
        ambient="0.53 0.53 0.53", diffuse="0.22 0.22 0.22", specular="0.22 0.22 0.22"
    )
    # 方板与管壁分别着色，使管底热影响区不随管壁颜色随机化。
    ET.SubElement(
        asset, "texture", name="plate_finish", type="2d", builtin="flat", width="256", height="256"
    )
    ET.SubElement(
        asset,
        "material",
        name="plate_steel",
        texture="plate_finish",
        specular="0.43",
        shininess="0.24",
    )
    material = element(root, "./asset/material[@name='workpiece_metal_material']")
    material.attrib.update(specular="0.09", shininess="0.25", reflectance="0")
    body = element(root, ".//body[@name='workpiece']")
    element(body, "geom[@name='pipe_base_plate_visual']").attrib.update(
        rgba=STEEL, material="plate_steel"
    )
    piece = config.workpiece
    bottom = piece.pipe_plate_size_m[2] / 2
    radius = piece.pipe_outer_radius_m
    # 贴近内壁的暗面模拟管腔遮光，环向分段仍保留真实的空心碰撞空间。
    inner = radius - piece.pipe_wall_thickness_m
    half_angle = np.pi / piece.pipe_segments
    for i in range(piece.pipe_segments):
        wall = element(body, f"geom[@name='pipe_wall_{i:02d}_visual']")
        wall.set("rgba", "0.19 0.125 0.105 1")
        angle = i * 2 * half_angle
        radial = np.array([np.cos(angle), np.sin(angle), 0])
        for r, z, w, h, color in (
            (
                inner,
                bottom + piece.pipe_height_m / 2,
                0.0001,
                piece.pipe_height_m / 2,
                "0.064 0.037 0.035 1",
            ),
            (radius + 0.001, bottom + 0.002, 0.003, 0.002, "0.22 0.20 0.19 1"),
            (
                (radius + inner) / 2,
                bottom + piece.pipe_height_m,
                (radius - inner) / 2,
                0.0001,
                "0.39 0.30 0.26 1",
            ),
        ):
            visual(
                body,
                "box",
                r * radial + [0, 0, z],
                [w, (r + w) * np.tan(half_angle), h],
                color,
                quat=wall.get("quat"),
            )
    visual(body, "cylinder", [0, 0, bottom], [inner, 0.0001], BLACK)


def init_metal_textures(model: mujoco.MjModel) -> None:
    """在建立离屏上下文之前生成腕套与方板等静态金属纹理。"""
    # 用连续方位角在立方体纹理六面上生成抛光件的明暗带，叠加动态镜面高光。
    metal = model.texture("polished")
    size = int(metal.width[0])
    v, u = (np.indices((size, size)) + 0.5) * (2 / size) - 1
    one = np.ones_like(u)
    x = np.stack([one, -one, u, u, u, -u])
    y = np.stack([-v, -v, one, -one, -v, -v])
    angle = np.arctan2(y, x)
    bands = 165 + 55 * np.sin(4 * angle) + 32 * np.cos(9 * angle) + 15 * np.sin(19 * angle)
    # 圆柱端面中心没有确定的周向角，向中心平滑收敛为均匀金属色。
    bands[4:] = 192 + (bands[4:] - 192) * np.maximum(abs(u), abs(v)) ** 2
    address = int(model.tex_adr[metal.id])
    model.tex_data[address : address + 3 * bands.size].reshape(-1, 3)[:] = np.clip(
        bands, 0, 255
    ).reshape(-1, 1)

    # 归一化方板坐标中约 0.26 处为管脚，沿周向叠加非均匀氧化和磨削痕迹。
    plate = model.texture("plate_finish")
    size = int(plate.width[0])
    y, x = np.indices((size, size)) / size - 0.5
    radius = np.hypot(x, y)
    rng = np.random.default_rng(21)
    streaks = 13 * np.sin(85 * radius + 6 * np.sin(10 * x + 5 * y))
    stain = np.exp(-(((radius - 0.265) / 0.055) ** 2))
    surface = 230 + streaks + rng.normal(0, 15, x.shape)
    rgb = surface[..., None] - stain[..., None] * np.array([63, 88, 104])
    address = int(model.tex_adr[plate.id])
    model.tex_data[address : address + rgb.size] = np.clip(rgb, 0, 255).astype(np.uint8).ravel()
