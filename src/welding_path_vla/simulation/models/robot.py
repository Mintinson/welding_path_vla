"""Elfin5-Pro 机械臂模型、v3 探针末端标定与三维动态腕部数据线缆。"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from importlib.resources import files

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.geometry import look_at_quaternion
from welding_path_vla.simulation.models.mesh_builders import (
    BLACK,
    BRASS,
    DARK_STEEL,
    STAINLESS,
    STEEL,
    element,
    place_capsule,
    visual,
)
from welding_path_vla.simulation.robosuite_compat import RobotModel, array_to_string

# 实机控制器标定的 TCP 与有效负载重心均相对机械法兰，MJCF 的 link6 原点在腕部关节。
FLANGE = np.array([0.0, 0.0, 0.175])
TCP = FLANGE + np.array([0.001242, 0.000833, 0.113804])
TCP_ROTATION = Rotation.from_euler("xyz", [0.0, 0.0, -158.159], degrees=True)
PAYLOAD_POS = FLANGE + np.array([0.050535, -0.041689, 0.233310])
PAYLOAD_MASS = 0.212
WRIST_CABLE_SEGMENTS = 12


class Elfin5ProRobotModel(RobotModel):
    """封装 Elfin5-Pro 机械臂、探针末端、TCP、腕部相机与六轴位置执行器。"""

    def __init__(self, config: AppConfig, idn: int = 0) -> None:
        """加载 MJCF 机器人资产并写入底座安装位姿与腕部相机外参。"""
        self.config = config
        path = files("welding_path_vla").joinpath("assets", config.robot.model_asset)
        super().__init__(str(path), idn=idn)
        self.set_base_xpos(np.asarray(config.scene.robot_base_position_m))
        self.set_base_ori(np.radians([0.0, 0.0, config.scene.robot_base_yaw_deg]))
        camera = self.worldbody.find(f".//camera[@name='{config.camera.wrist_name}']")
        assert camera is not None
        position = np.asarray(config.camera.wrist_position_link6_m)
        camera.set("pos", array_to_string(position))
        camera.set(
            "quat",
            array_to_string(
                look_at_quaternion(
                    position,
                    np.asarray(config.camera.wrist_target_link6_m),
                    np.asarray(config.camera.wrist_up_link6),
                )
            ),
        )
        camera.set("fovy", str(config.camera.wrist_fovy_deg))

    @property
    def naming_prefix(self) -> str:
        """保持关节、TCP 与相机名称无额外前缀。"""
        return ""

    @property
    def default_base(self) -> str:
        """返回空底座；不锈钢安装板已由工位标定统一装配。"""
        return ""

    @property
    def default_controller_config(self) -> dict[str, str]:
        """返回空配置；环境采用项目自有 120 Hz 阻尼最小二乘 IK 控制链。"""
        return {}

    @property
    def init_qpos(self) -> np.ndarray:
        """返回 YAML 指定的六轴标称初始角（弧度）。"""
        return np.radians(self.config.robot.initial_joint_deg)

    @property
    def base_xpos_offset(self) -> dict[str, np.ndarray]:
        """返回机械臂底座在焊接桌面上的安装位置。"""
        return {"table": np.asarray(self.config.scene.robot_base_position_m)}

    @property
    def top_offset(self) -> np.ndarray:
        """返回模型根部到最大竖直工作范围的近似偏移。"""
        return np.array([0.0, 0.0, 1.0])

    @property
    def horizontal_radius(self) -> float:
        """返回不含工具线缆的最大水平包络半径。"""
        return 0.85

    @property
    def _horizontal_radius(self) -> float:
        """实现 robosuite ``RobotModel`` 要求的水平包络属性。"""
        return self.horizontal_radius

    @property
    def _important_sites(self) -> dict[str, str]:
        """声明末端 TCP site。"""
        return {"eef": "tcp"}


def apply_robot_finishes(root: ET.Element) -> None:
    """配置白色工业烤漆、扩展石墨色电机端盖、金属装饰环与探针分段金属材质。"""
    asset = element(root, "asset")
    for tex_name in ("polished", "probe_stainless", "probe_brass", "probe_needle"):
        ET.SubElement(
            asset,
            "texture",
            name=tex_name,
            type="cube",
            builtin="flat",
            width="128",
            height="128",
        )
    for name, specular, shininess, tex_name in (
        ("enamel", "0.68", "0.58", None),
        ("graphite", "0.16", "0.14", None),
        ("machined", "0.95", "0.44", "polished"),
        ("satin", "0.74", "0.24", None),
        ("stainless_plate", "0.86", "0.35", "polished"),
        ("probe_stainless_mat", "0.92", "0.52", "probe_stainless"),
        ("probe_brass_mat", "0.88", "0.48", "probe_brass"),
        ("probe_chrome_mat", "0.98", "0.65", "polished"),
        ("probe_needle_mat", "0.94", "0.56", "probe_needle"),
    ):
        attrs = {"name": name, "specular": specular, "shininess": shininess}
        if tex_name is not None:
            attrs["texture"] = tex_name
        ET.SubElement(asset, "material", attrs)
    ET.SubElement(asset, "material", name="status_led", emission="0.88")
    ET.SubElement(asset, "material", name="rgb_glow", emission="0.34")

    for part in ("base", "link1", "link2", "link3", "link4", "link5", "link6"):
        element(root, f".//geom[@name='elfin_{part}_visual']").attrib.update(
            material="enamel", rgba="0.855 0.875 0.885 1"
        )
    element(root, ".//geom[@name='elfin_joint6_ring']").attrib.update(
        material="machined", rgba="0.84 0.86 0.88 1"
    )
    mount = element(root, ".//body[@name='robot_mount']")
    visual(
        mount, "cylinder", [0, 0, 0.076], [0.0598, 0.007], "0.76 0.78 0.80 1", material="machined"
    )

    # 肩部 (link1) 与腕部 (link5) 扩展石墨色电机端盖、前缘装饰细环与端面止口螺钉。
    for name, axis, height, sleeve_start, radius in (
        ("elfin_link1", [0, 1, 0], 0.082, 0.036, 0.060),
        ("elfin_link5", [0, 0, 1], 0.065, 0.024, 0.039),
    ):
        body = element(root, f".//body[@name='{name}']")
        normal = np.asarray(axis, dtype=np.float64)
        face = height * normal
        sleeve_half = (height - sleeve_start) / 2.0
        sleeve_center = ((height + sleeve_start) / 2.0) * normal
        # 半径放大 4.5% 避开原生 STL 曲面，杜绝锯齿状 Z-fighting。
        visual(
            body,
            "cylinder",
            sleeve_center,
            [radius * 1.045, sleeve_half],
            "0.11 0.115 0.125 1",
            material="graphite",
            zaxis=array_to_string(axis),
        )
        visual(
            body,
            "cylinder",
            (sleeve_start - 0.0008) * normal,
            [radius * 1.048, 0.0012],
            "0.72 0.74 0.76 1",
            material="machined",
            zaxis=array_to_string(axis),
        )
        for depth, scale, color in (
            (0.0, 1.0, "0.13 0.14 0.15 1"),
            (0.002, 0.86, "0.095 0.105 0.115 1"),
            (0.003, 0.61, "0.075 0.085 0.095 1"),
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


def build_flange_and_stylus(link: ET.Element) -> None:
    """按 CAD 连接件图纸与实拍直探针构建不锈钢法兰、黄铜六角夹头、直纹针杆与锥尖。"""
    tx, ty = float(TCP[0]), float(TCP[1])
    z_flange = float(FLANGE[2])

    element(link, "geom[@name='torch_flange']").attrib.update(
        type="cylinder",
        pos=array_to_string([0.0, 0.0, z_flange + 0.018]),
        size="0.0425 0.010",
        rgba=STAINLESS,
        material="machined",
    )
    for angle in np.arange(4) * (np.pi / 2.0):
        visual(
            link,
            "cylinder",
            [0.025 * np.cos(angle), 0.025 * np.sin(angle), z_flange + 0.0278],
            [0.0032, 0.0004],
            "0.25 0.26 0.28 1",
        )

    # 不锈钢探针主体杆 (Ø16.5 mm) 及前端倒角台阶。
    element(link, "geom[@name='torch_collar']").attrib.update(
        type="cylinder",
        fromto=array_to_string([tx, ty, z_flange + 0.028, tx, ty, z_flange + 0.064]),
        size="0.00825",
        rgba="0.66 0.62 0.56 1",
        material="probe_stainless_mat",
    )
    visual(
        link,
        "cylinder",
        [tx, ty, z_flange + 0.0655],
        [0.0068, 0.0016],
        "0.58 0.55 0.50 1",
        material="probe_stainless_mat",
    )

    # 缩径正六角黄铜夹紧螺母与前端亮铬小台阶。
    element(link, "geom[@name='torch_nozzle']").attrib.update(
        type="cylinder",
        fromto=array_to_string([tx, ty, z_flange + 0.067, tx, ty, z_flange + 0.0755]),
        size="0.0054",
        rgba=BRASS,
        material="probe_brass_mat",
    )
    for deg in (0.0, 60.0, 120.0):
        quat = array_to_string(
            Rotation.from_euler("z", deg, degrees=True).as_quat(scalar_first=True)
        )
        visual(
            link,
            "box",
            [tx, ty, z_flange + 0.0712],
            [0.0054, 0.00312, 0.0042],
            BRASS,
            material="probe_brass_mat",
            quat=quat,
        )
    visual(
        link,
        "cylinder",
        [tx, ty, z_flange + 0.077],
        [0.0030, 0.0016],
        "0.86 0.88 0.90 1",
        material="probe_chrome_mat",
    )

    # 细长 12 槽直纹不锈钢针杆（隐藏原多段弯管残留几何）。
    element(link, "geom[@name='torch_tube_1']").attrib.update(
        type="cylinder",
        fromto=array_to_string([tx, ty, z_flange + 0.0785, tx, ty, z_flange + 0.1005]),
        size="0.00255",
        rgba="0.72 0.74 0.76 1",
        material="probe_needle_mat",
    )
    for idx in range(12):
        ang = idx * np.pi / 6.0
        visual(
            link,
            "cylinder",
            [tx + 0.00248 * np.cos(ang), ty + 0.00248 * np.sin(ang), z_flange + 0.0895],
            [0.00020, 0.0108],
            "0.20 0.21 0.23 1",
            material="satin",
        )
    for idx in range(2, 7):
        tube = element(link, f"geom[@name='torch_tube_{idx}']")
        tube.attrib.update(
            type="sphere",
            pos=array_to_string([0.0, 0.0, z_flange + 0.018]),
            size="0.001",
            rgba="0 0 0 0",
            contype="0",
            conaffinity="0",
        )
        tube.attrib.pop("fromto", None)

    # 两段式圆锥探针尖端（顶点精确落在 TCP）：
    # 末端 3.8 mm 细针尖沿用 torch_tip，上方锥形金属体补充三段同轴碰撞圆柱以对齐视觉外廓。
    z0, z1 = z_flange + 0.1005, float(TCP[2])
    z_tip_start = z1 - 0.0038
    element(link, "geom[@name='torch_tip']").attrib.update(
        type="cylinder",
        fromto=array_to_string([tx, ty, z_tip_start, tx, ty, z1]),
        size="0.00045",
        rgba=DARK_STEEL,
        material="satin",
    )
    cone_span = z_tip_start - z0
    for idx, (f0, f1, rad) in enumerate(
        ((0.0, 0.34, 0.00215), (0.34, 0.68, 0.00150), (0.68, 1.0, 0.00090))
    ):
        ET.SubElement(
            link,
            "geom",
            name=f"torch_tip_cone_{idx}",
            type="cylinder",
            fromto=array_to_string(
                [tx, ty, z0 + f0 * cone_span, tx, ty, z0 + f1 * cone_span]
            ),
            size=f"{rad:.5f}",
            rgba="0 0 0 0",
            group="0",
            contype="1",
            conaffinity="2",
            mass="0",
        )
    steps = 12
    dz = (z1 - z0) / steps
    for step in range(steps):
        frac = (step + 0.5) / steps
        radius = 0.0025 * (1.0 - 0.90 * frac)
        is_silver = step < 5
        visual(
            link,
            "cylinder",
            [tx, ty, z0 + (step + 0.5) * dz],
            [radius, dz * 0.54],
            "0.70 0.72 0.75 1" if is_silver else "0.18 0.19 0.21 1",
            material="probe_chrome_mat" if is_silver else "satin",
        )


def build_wrist_bracket_and_gemini305(link: ET.Element, config: AppConfig) -> None:
    """按 40° 折角支架图纸与奥比中光 Gemini 305 尺寸构建腕部相机总成及出线锚点。"""
    cam_pos = np.asarray(config.camera.wrist_position_link6_m, dtype=np.float64)
    cam_target = np.asarray(config.camera.wrist_target_link6_m, dtype=np.float64)
    look = cam_target - cam_pos
    look /= np.linalg.norm(look)
    up = np.asarray(config.camera.wrist_up_link6, dtype=np.float64)
    right = np.cross(look, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, look)

    radial = np.array([cam_pos[0], cam_pos[1], 0.0])
    radial /= np.linalg.norm(radial)
    tangent = np.array([-radial[1], radial[0], 0.0])
    z_axis = np.array([0.0, 0.0, 1.0])

    # 1. Ø85 × 8 mm 黑色支架环与水平直臂段。
    visual(link, "cylinder", [0.0, 0.0, 0.179], [0.0425, 0.004], BLACK, material="graphite")
    flat_quat = array_to_string(
        Rotation.from_matrix(np.column_stack((radial, tangent, z_axis))).as_quat(scalar_first=True)
    )
    visual(
        link,
        "box",
        0.034 * radial + np.array([0.0, 0.0, 0.179]),
        [0.018, 0.025, 0.004],
        BLACK,
        material="graphite",
        quat=flat_quat,
    )

    # 2. 40° 向下折弯臂与安装螺钉。
    bend_rad = np.radians(40.0)
    arm_dir = np.cos(bend_rad) * radial + np.sin(bend_rad) * z_axis
    inner_normal = np.cross(arm_dir, tangent)
    plate_normal = -inner_normal
    arm_quat = array_to_string(
        Rotation.from_matrix(np.column_stack((arm_dir, tangent, inner_normal))).as_quat(
            scalar_first=True
        )
    )
    bend_origin = 0.055 * radial + np.array([0.0, 0.0, 0.178]) + 0.005 * plate_normal
    arm_len = 0.065
    arm_center = bend_origin + (arm_len / 2.0) * arm_dir
    visual(
        link,
        "box",
        arm_center,
        [arm_len / 2.0, 0.025, 0.004],
        BLACK,
        material="graphite",
        quat=arm_quat,
    )
    for sign in (-1.0, 1.0):
        screw_pos = bend_origin + 0.047 * arm_dir + sign * 0.010 * tangent + 0.0042 * plate_normal
        visual(
            link,
            "cylinder",
            screw_pos,
            [0.0024, 0.0005],
            STAINLESS,
            material="machined",
            zaxis=array_to_string(plate_normal),
        )

    # 3. 奥比中光 Gemini 305 机身、侧面 USB-C 插头与三维线缆出线锚点 site。
    cam_quat = array_to_string(
        Rotation.from_matrix(np.column_stack((right, up, -look))).as_quat(scalar_first=True)
    )
    body_center = cam_pos - 0.0125 * look
    element(link, "geom[@name='wrist_camera_body']").attrib.update(
        type="box",
        pos=array_to_string(body_center),
        size=array_to_string([0.020, 0.020, 0.0105]),
        quat=cam_quat,
        rgba="0.08 0.085 0.095 1",
        material="graphite",
    )
    element(link, "geom[@name='wrist_camera_bracket']").attrib.update(
        type="box",
        pos=array_to_string(arm_center),
        size=array_to_string([arm_len / 2.0, 0.025, 0.004]),
        quat=arm_quat,
        rgba=BLACK,
        material="graphite",
    )
    standoff = element(link, "geom[@name='wrist_camera_standoff']")
    standoff.attrib.update(
        type="cylinder",
        pos="0 0 0.179",
        size="0.0425 0.004",
        rgba="0 0 0 0",
        contype="0",
        conaffinity="0",
    )
    standoff.attrib.pop("quat", None)

    plug_pos = body_center - 0.026 * right - 0.002 * look
    visual(link, "box", plug_pos, [0.008, 0.0055, 0.004], BLACK, material="graphite", quat=cam_quat)
    anchor_pos = plug_pos - 0.007 * right
    anchor_mat = np.column_stack((up, look, -right))
    ET.SubElement(
        link,
        "site",
        name="wrist_cable_anchor",
        pos=array_to_string(anchor_pos),
        quat=array_to_string(Rotation.from_matrix(anchor_mat).as_quat(scalar_first=True)),
        size="0.002",
        group="5",
        rgba="0 0 0 0",
    )


def build_wrist_cable(root: ET.Element) -> None:
    """在 worldbody 下创建非碰撞、零质量的三维 Gemini 305 数据线缆与磁环几何体。"""
    world = element(root, "worldbody")
    for idx in range(WRIST_CABLE_SEGMENTS):
        visual(
            world,
            "capsule",
            [0.0, 0.0, -2.0],
            [0.0028, 0.02],
            "0.075 0.078 0.084 1",
            name=f"wrist_cable_seg_{idx:02d}",
            material="graphite",
        )
    visual(
        world,
        "capsule",
        [0.0, 0.0, -2.0],
        [0.0048, 0.012],
        BLACK,
        name="wrist_cable_boot",
        material="graphite",
    )
    visual(
        world,
        "capsule",
        [0.0, 0.0, -2.0],
        [0.0056, 0.016],
        BLACK,
        name="wrist_cable_ferrite",
        material="graphite",
    )


def update_wrist_cable(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """依据当前机械臂运动学状态就地更新三维 Gemini 305 数据线缆曲线。"""
    anchor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "wrist_cable_anchor")
    first_seg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wrist_cable_seg_00")
    if anchor_id < 0 or first_seg < 0:
        return

    p0 = data.site_xpos[anchor_id].copy()
    exit_dir = data.site_xmat[anchor_id].reshape(3, 3)[:, 2].copy()
    horiz = np.array([exit_dir[0], exit_dir[1], 0.0], dtype=np.float64)
    horiz_norm = float(np.linalg.norm(horiz))
    horiz = horiz / horiz_norm if horiz_norm > 1e-4 else np.array([0.0, 1.0, 0.0])

    elbow_pos = data.body("elfin_link3").xpos.copy()
    p3 = np.array([elbow_pos[0] - 0.03, 0.05 + 0.30 * p0[1], max(elbow_pos[2] + 0.24, 1.04)])
    out_dir = 0.55 * horiz + 0.45 * np.array([0.08, 0.99, 0.0], dtype=np.float64)
    out_dir /= np.linalg.norm(out_dir)
    p1 = p0 + 0.082 * out_dir + np.array([0.0, 0.0, -0.008])
    p2 = np.array(
        [
            0.62 * p0[0] + 0.38 * p3[0] + 0.03,
            max(p0[1] + 0.085, 0.55 * p0[1] + 0.45 * p3[1] + 0.11),
            0.46 * p0[2] + 0.54 * p3[2],
        ]
    )

    s = np.linspace(0.0, 1.0, WRIST_CABLE_SEGMENTS + 1)[:, None]
    omt = 1.0 - s
    points = (omt**3) * p0 + 3.0 * (omt**2) * s * p1 + 3.0 * omt * (s**2) * p2 + (s**3) * p3

    for idx in range(WRIST_CABLE_SEGMENTS):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"wrist_cable_seg_{idx:02d}")
        place_capsule(model, data, gid, points[idx], points[idx + 1])

    boot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wrist_cable_boot")
    if boot_id >= 0:
        place_capsule(model, data, boot_id, points[0], points[0] + 0.65 * (points[1] - points[0]))
    ferrite_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wrist_cable_ferrite")
    if ferrite_id >= 0:
        place_capsule(model, data, ferrite_id, points[2], points[3])


def calibrate_robot(root: ET.Element, config: AppConfig) -> None:
    """对齐实机有效杆长、执行器刚度、新 TCP、负载、折角支架与直探针末端。"""
    element(root, ".//body[@name='elfin_link3']").set("pos", "0 0.37994 0")
    element(root, ".//body[@name='elfin_link5']").set("pos", "0 0 0.42006")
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
    payload.set("pos", array_to_string(PAYLOAD_POS))
    element(payload, "inertial").set("mass", str(PAYLOAD_MASS))

    # 腕部青绿状态 LED 灯环与多层金属装饰环。
    visual(
        link, "cylinder", [0, 0, 0.117], [0.0442, 0.0024], "0.12 0.96 0.64 1", material="status_led"
    )
    for z, half, material, color in (
        (0.110, 0.005, "satin", "0.66 0.68 0.70 1"),
        (0.122, 0.003, "machined", "0.84 0.86 0.88 1"),
        (0.139, 0.014, "satin", "0.70 0.72 0.74 1"),
        (0.154, 0.0014, "machined", "0.82 0.84 0.86 1"),
    ):
        visual(link, "cylinder", [0, 0, z], [0.044, half], color, material=material)

    build_flange_and_stylus(link)
    build_wrist_bracket_and_gemini305(link, config)
