"""v3 探针末端、CAD 不锈钢安装件、动态三维线缆与三任务高保真工件的 MJCF 标定。"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.simulation.models.metal_textures import init_all_metal_textures
from welding_path_vla.simulation.robosuite_compat import array_to_string

# 控制器的 TCP 和负载重心均相对机械法兰，MJCF 的 link6 原点在腕部关节。
FLANGE = np.array([0.0, 0.0, 0.175])
TCP = FLANGE + np.array([0.001242, 0.000833, 0.113804])
TCP_ROTATION = Rotation.from_euler("xyz", [0.0, 0.0, -158.159], degrees=True)
PAYLOAD_POS = FLANGE + np.array([0.050535, -0.041689, 0.233310])
PAYLOAD_MASS = 0.212

STAINLESS = "0.74 0.76 0.78 1"
STEEL = "0.52 0.53 0.54 1"
BLACK = "0.055 0.058 0.065 1"
DARK_STEEL = "0.22 0.23 0.25 1"
BRASS = "0.72 0.56 0.22 1"
WRIST_CABLE_SEGMENTS = 12


def element(parent: ET.Element, path: str) -> ET.Element:
    """获取标定依赖的 MJCF 节点，资产不匹配时报告具体路径。"""
    node = parent.find(path)
    if node is None:
        raise ValueError(f"Missing MJCF element: {path}")
    return node


def visual(body: ET.Element, kind: str, pos, size, color: str, **attrs) -> ET.Element:
    """添加纯外观几何体，不改变碰撞、质量和惯量。"""
    return ET.SubElement(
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


def append_bead_mesh(
    asset: ET.Element,
    body: ET.Element,
    name: str,
    start: np.ndarray,
    end: np.ndarray,
    radius: float,
    material: str,
    rgba: str,
    segments: int = 12,
) -> None:
    """构建带显式 2D 纹理坐标的圆柱形金属焊道网格，彻底消除 capsule 贴图拉伸。

    Args:
        asset: MJCF ``<asset>`` 节点。
        body: 承载焊道视觉几何体的工件节点。
        name: 唯一网格及几何体名称。
        start: 焊道起点（工件局部米坐标）。
        end: 焊道终点（工件局部米坐标）。
        radius: 焊道横截面半径（米）。
        material: 绑定的 2D 焊道材质名称。
        rgba: 表面调制颜色。
        segments: 截面多边形分段数。
    """
    p0 = np.asarray(start, dtype=np.float64)
    p1 = np.asarray(end, dtype=np.float64)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return
    tangent = axis / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(tangent[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    side_a = np.cross(ref, tangent)
    side_a /= np.linalg.norm(side_a)
    side_b = np.cross(tangent, side_a)

    # 沿长度设 3 段（含两端收弧微缩），圆周设 segments+1 个顶点以无缝闭合 u∈[0, 1]。
    stations = (
        (0.0, radius * 0.72, 0.0),
        (0.03, radius, 0.03),
        (0.97, radius, 0.97),
        (1.0, radius * 0.72, 1.0),
    )
    verts: list[float] = []
    texcoords: list[float] = []
    ring_stride = segments + 1
    for frac, rad, v_coord in stations:
        center = p0 + frac * axis
        for j in range(ring_stride):
            u_coord = j / segments
            ang = u_coord * 2.0 * np.pi
            pt = center + rad * (np.cos(ang) * side_a + np.sin(ang) * side_b)
            verts.extend(pt.tolist())
            texcoords.extend((u_coord, v_coord))

    faces: list[int] = []
    for ring_idx in range(len(stations) - 1):
        row0 = ring_idx * ring_stride
        row1 = (ring_idx + 1) * ring_stride
        for j in range(segments):
            a, b = row0 + j, row0 + j + 1
            c, d = row1 + j, row1 + j + 1
            faces.extend((a, b, d, a, d, c))

    mesh_name = f"{name}_mesh"
    ET.SubElement(
        asset,
        "mesh",
        name=mesh_name,
        inertia="shell",
        vertex=" ".join(f"{val:.6f}" for val in verts),
        texcoord=" ".join(f"{val:.6f}" for val in texcoords),
        face=" ".join(str(idx) for idx in faces),
    )
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="mesh",
        mesh=mesh_name,
        rgba=rgba,
        material=material,
        group="1",
        contype="0",
        conaffinity="0",
        mass="0",
    )


def append_pipe_ring_mesh(
    asset: ET.Element,
    body: ET.Element,
    name: str,
    profile_rz: list[tuple[float, float]],
    material: str,
    rgba: str,
    segments: int = 64,
) -> None:
    """构建绕局部 Z 轴旋转的带 UV 环形网格，用于管口切口端面与管脚圆弧角焊道。

    Args:
        asset: MJCF ``<asset>`` 节点。
        body: 工件节点。
        name: 唯一网格与几何体名称。
        profile_rz: 截面轮廓点列表 ``[(半径 r, 高度 z), ...]``（米）。
        material: 绑定的 2D 纹理材质名称。
        rgba: 表面调制颜色。
        segments: 周向分段数。
    """
    ring_stride = segments + 1
    verts: list[float] = []
    texcoords: list[float] = []
    n_prof = len(profile_rz)
    for k, (rad, z_val) in enumerate(profile_rz):
        v_coord = k / max(n_prof - 1, 1)
        for j in range(ring_stride):
            u_coord = j / segments
            ang = u_coord * 2.0 * np.pi
            verts.extend((rad * np.cos(ang), rad * np.sin(ang), z_val))
            texcoords.extend((u_coord, v_coord))

    faces: list[int] = []
    for k in range(n_prof - 1):
        row0 = k * ring_stride
        row1 = (k + 1) * ring_stride
        for j in range(segments):
            a, b = row0 + j, row0 + j + 1
            c, d = row1 + j, row1 + j + 1
            faces.extend((a, b, d, a, d, c))

    mesh_name = f"{name}_mesh"
    ET.SubElement(
        asset,
        "mesh",
        name=mesh_name,
        inertia="shell",
        vertex=" ".join(f"{val:.6f}" for val in verts),
        texcoord=" ".join(f"{val:.6f}" for val in texcoords),
        face=" ".join(str(idx) for idx in faces),
    )
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="mesh",
        mesh=mesh_name,
        rgba=rgba,
        material=material,
        group="1",
        contype="0",
        conaffinity="0",
        mass="0",
    )


def apply_robot_finishes(root: ET.Element) -> None:
    """配置烤漆、扩展石墨色端盖、金属环与探针分段金属材质。"""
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

    # 调整白色烤漆色温与明度，更贴近实机暖白工业涂装。
    for part in ("base", "link1", "link2", "link3", "link4", "link5", "link6"):
        geom = element(root, f".//geom[@name='elfin_{part}_visual']")
        geom.attrib.update(material="enamel", rgba="0.855 0.875 0.885 1")
    ring = element(root, ".//geom[@name='elfin_joint6_ring']")
    ring.attrib.update(material="machined", rgba="0.84 0.86 0.88 1")
    mount = element(root, ".//body[@name='robot_mount']")
    visual(
        mount, "cylinder", [0, 0, 0.076], [0.0598, 0.007], "0.76 0.78 0.80 1", material="machined"
    )

    # 肩部 (link1) 与腕部 (link5) 黑色电机端盖：扩展轴向黑色罩体包覆范围并保留止口与螺钉。
    for name, axis, height, sleeve_start, radius in (
        ("elfin_link1", [0, 1, 0], 0.082, 0.036, 0.060),
        ("elfin_link5", [0, 0, 1], 0.065, 0.024, 0.039),
    ):
        body = element(root, f".//body[@name='{name}']")
        normal = np.asarray(axis, dtype=np.float64)
        face = height * normal
        sleeve_half = (height - sleeve_start) / 2.0
        sleeve_center = ((height + sleeve_start) / 2.0) * normal
        # 扩展黑色圆筒包覆罩与前缘金属装饰细环（略大于壳体 4.5% 以避免与 STL 产生锯齿 Z-fighting）。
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


def add_socket_bolt(
    body: ET.Element, pos: list[float], head_r: float = 0.0055, z_h: float = 0.0012
) -> None:
    """在不锈钢安装板表面添加内六角沉头螺栓细节。"""
    visual(body, "cylinder", pos, [head_r, z_h], "0.24 0.25 0.27 1", material="satin")
    visual(
        body,
        "cylinder",
        [pos[0], pos[1], pos[2] + 0.0002],
        [head_r * 0.68, z_h],
        STAINLESS,
        material="machined",
    )
    visual(
        body,
        "cylinder",
        [pos[0], pos[1], pos[2] + 0.0004],
        [head_r * 0.36, z_h],
        BLACK,
    )


def build_wrist_bracket_and_gemini305(link: ET.Element, config: AppConfig) -> None:
    """按折角支架图纸 (camera_holder.jpg) 与奥比中光 Gemini 305 尺寸构建腕部相机总成。"""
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

    # 1. 夹在 link6 端面与不锈钢法兰之间的 Ø85 × 8 mm 黑色支架环。
    visual(link, "cylinder", [0.0, 0.0, 0.179], [0.0425, 0.004], BLACK, material="graphite")

    # 2. 水平直臂段：宽 50 mm，厚 8 mm，延伸至 r = 52 mm 折弯处。
    flat_mat = np.column_stack((radial, tangent, z_axis))
    flat_quat = array_to_string(Rotation.from_matrix(flat_mat).as_quat(scalar_first=True))
    flat_center = 0.034 * radial + np.array([0.0, 0.0, 0.179])
    visual(
        link,
        "box",
        flat_center,
        [0.018, 0.025, 0.004],
        BLACK,
        material="graphite",
        quat=flat_quat,
    )

    # 3. 40° 向下折弯臂。
    bend_rad = np.radians(40.0)
    arm_dir = np.cos(bend_rad) * radial + np.sin(bend_rad) * z_axis
    inner_normal = np.cross(arm_dir, tangent)
    plate_normal = -inner_normal
    arm_mat = np.column_stack((arm_dir, tangent, inner_normal))
    arm_quat = array_to_string(Rotation.from_matrix(arm_mat).as_quat(scalar_first=True))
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

    # 4. 奥比中光 Gemini 305 机身 (42 × 42 × 23 mm)。
    cam_mat = np.column_stack((right, up, -look))
    cam_quat = array_to_string(Rotation.from_matrix(cam_mat).as_quat(scalar_first=True))
    body_center = cam_pos - 0.0125 * look
    body_geom = element(link, "geom[@name='wrist_camera_body']")
    body_geom.attrib.update(
        type="box",
        pos=array_to_string(body_center),
        size=array_to_string([0.020, 0.020, 0.0105]),
        quat=cam_quat,
        rgba="0.08 0.085 0.095 1",
        material="graphite",
    )
    bracket_geom = element(link, "geom[@name='wrist_camera_bracket']")
    bracket_geom.attrib.update(
        type="box",
        pos=array_to_string(arm_center),
        size=array_to_string([arm_len / 2.0, 0.025, 0.004]),
        quat=arm_quat,
        rgba=BLACK,
        material="graphite",
    )
    standoff_geom = element(link, "geom[@name='wrist_camera_standoff']")
    standoff_geom.attrib.update(
        type="cylinder",
        pos="0 0 0.179",
        size="0.0425 0.004",
        rgba="0 0 0 0",
        contype="0",
        conaffinity="0",
    )
    standoff_geom.attrib.pop("quat", None)

    # 侧面黑色 USB-C 插头与三维线缆出线锚点 site（Z 轴指向 -right 即出线方向）。
    plug_pos = body_center - 0.026 * right - 0.002 * look
    visual(
        link,
        "box",
        plug_pos,
        [0.008, 0.0055, 0.004],
        BLACK,
        material="graphite",
        quat=cam_quat,
    )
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
    """在 worldbody 下创建非碰撞、零质量的三维 Gemini 305 数据线缆与接头几何体。"""
    world = element(root, "worldbody")
    cable_rgba = "0.075 0.078 0.084 1"
    for idx in range(WRIST_CABLE_SEGMENTS):
        visual(
            world,
            "capsule",
            [0.0, 0.0, -2.0],
            [0.0028, 0.02],
            cable_rgba,
            name=f"wrist_cable_seg_{idx:02d}",
            material="graphite",
        )
    # 相机出线护套与线缆中段磁环/接头加粗段。
    visual(
        world,
        "capsule",
        [0.0, 0.0, -2.0],
        [0.0048, 0.012],
        "0.055 0.058 0.065 1",
        name="wrist_cable_boot",
        material="graphite",
    )
    visual(
        world,
        "capsule",
        [0.0, 0.0, -2.0],
        [0.0056, 0.016],
        "0.055 0.058 0.065 1",
        name="wrist_cable_ferrite",
        material="graphite",
    )


def place_capsule(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    geom_id: int,
    start: np.ndarray,
    end: np.ndarray,
) -> None:
    """按世界系起止点就地更新单个纯视觉胶囊的位姿与半长。"""
    vec = end - start
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return
    z_axis = vec / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(ref, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack((x_axis, y_axis, z_axis))
    mid = 0.5 * (start + end)
    model.geom_pos[geom_id] = mid
    model.geom_quat[geom_id] = Rotation.from_matrix(rot).as_quat(scalar_first=True)
    model.geom_size[geom_id, 1] = 0.5 * length
    data.geom_xpos[geom_id] = mid
    data.geom_xmat[geom_id] = rot.ravel()


def update_wrist_cable(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """依据当前机械臂运动学状态更新三维 Gemini 305 数据线缆曲线。

    曲线从腕部 USB-C 出线口沿出线方向水平伸出并略微下垂，绕过腕部磁环接头后
    平滑上扬至肘部上方走线点，具备真实三维遮挡与双目视差且零碰撞影响。
    """
    anchor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "wrist_cable_anchor")
    first_seg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wrist_cable_seg_00")
    if anchor_id < 0 or first_seg < 0:
        return

    p0 = data.site_xpos[anchor_id].copy()
    exit_dir = data.site_xmat[anchor_id].reshape(3, 3)[:, 2].copy()
    # 沿水平外侧出线并留出轻微自然重力垂弧。
    horiz = np.array([exit_dir[0], exit_dir[1], 0.0], dtype=np.float64)
    horiz_norm = float(np.linalg.norm(horiz))
    horiz = horiz / horiz_norm if horiz_norm > 1e-4 else np.array([0.0, 1.0, 0.0])

    elbow_pos = data.body("elfin_link3").xpos.copy()
    # 顶部走线出口位于肘部后上方，中段沿右侧 (+Y) 自然外拱并穿过磁环，贴合实拍 D435i 走线轮廓。
    p3 = np.array([elbow_pos[0] - 0.03, 0.05 + 0.30 * p0[1], max(elbow_pos[2] + 0.24, 1.04)])
    right_world = np.array([0.08, 0.99, 0.0], dtype=np.float64)
    out_dir = 0.55 * horiz + 0.45 * right_world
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


def build_flange_and_stylus(link: ET.Element) -> None:
    """按连接件2.0图纸与实拍直探针构建不锈钢法兰、黄铜六角夹头与直纹针杆。"""
    tx, ty = float(TCP[0]), float(TCP[1])
    z_flange = float(FLANGE[2])

    # 1. 不锈钢法兰连接件 (Ø85 × 20 mm, z = 0.183..0.203 m)。
    flange_geom = element(link, "geom[@name='torch_flange']")
    flange_geom.attrib.update(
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

    # 2. 不锈钢探针主体杆 (Ø16.5 mm, z_flange + 28..64 mm) 及前端倒角台阶：使用纵向高光不锈钢材质。
    collar = element(link, "geom[@name='torch_collar']")
    collar.attrib.update(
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

    # 3. 缩径正六角黄铜夹紧螺母 (z_flange + 67..75.5 mm)：强化金黄色与六角棱面明暗对比。
    nozzle = element(link, "geom[@name='torch_nozzle']")
    nozzle.attrib.update(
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
    # 螺母前端高光银色夹头小台阶 (z_flange + 75.5..78.5 mm)。
    visual(
        link,
        "cylinder",
        [tx, ty, z_flange + 0.077],
        [0.0030, 0.0016],
        "0.86 0.88 0.90 1",
        material="probe_chrome_mat",
    )

    # 4. 细长纵向直纹不锈钢针杆 (z_flange + 78.5..100.5 mm, Ø5.1 mm)：12 槽高频直纹与镜面反光。
    tube1 = element(link, "geom[@name='torch_tube_1']")
    tube1.attrib.update(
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

    # 5. 两段式圆锥探针尖端（顶点严格落在 TCP，保证投影像素不变）。
    tip = element(link, "geom[@name='torch_tip']")
    tip.attrib.update(
        type="cylinder",
        fromto=array_to_string([tx, ty, z_flange + 0.1005, tx, ty, float(TCP[2])]),
        size="0.00025",
        rgba=DARK_STEEL,
        material="satin",
    )
    z0, z1 = z_flange + 0.1005, float(TCP[2])
    steps = 12
    dz = (z1 - z0) / steps
    for step in range(steps):
        frac = (step + 0.5) / steps
        radius = 0.0025 * (1.0 - 0.90 * frac)
        is_silver = step < 5
        shade = "0.70 0.72 0.75 1" if is_silver else "0.18 0.19 0.21 1"
        visual(
            link,
            "cylinder",
            [tx, ty, z0 + (step + 0.5) * dz],
            [radius, dz * 0.54],
            shade,
            material="probe_chrome_mat" if is_silver else "satin",
        )


def calibrate_robot(root: ET.Element, config: AppConfig) -> None:
    """保留六轴网格及惯量，对齐有效杆长、新 TCP、负载、折角支架与探针末端。"""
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

    # 腕部绿色 LED 灯带与多层拉丝/抛光金属环细节。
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


def calibrate_station(root: ET.Element, config: AppConfig) -> None:
    """按 v3 整理后的实拍工位与 CAD 图纸配置不锈钢底座、工作台、三维线缆与三任务工件材质。"""
    table = element(root, ".//body[@name='table_frame']")
    asset = element(root, "asset")
    table_center = np.asarray(config.scene.table_center_m, dtype=np.float64)
    tx, ty, tz = config.scene.table_half_size_m

    # 1. 拉丝不锈钢光学平台纹理（与 SteelTable 动态反射配合）。
    ET.SubElement(
        asset,
        "texture",
        name="fixture_grid",
        type="2d",
        builtin="flat",
        width="1024",
        height="1536",
    )
    ET.SubElement(
        asset,
        "material",
        name="fixture_steel",
        texture="fixture_grid",
        reflectance="0.0",
        specular="0.06",
        shininess="0.18",
    )
    element(table, "geom[@name='table']").attrib.update(
        material="fixture_steel", rgba="0.98 0.97 0.96 1"
    )
    for sign in (-1, 1):
        visual(table, "box", [sign * tx, 0, 0], [0.0005, ty, tz], STEEL, material="satin")
        visual(table, "box", [0, sign * ty, 0], [tx, 0.0005, tz], STEEL, material="satin")

    # 2. 机械臂不锈钢底座板 (174 × 174 × 20 mm, 12 颗外圈 M6 沉孔螺栓)。
    mount = element(root, ".//body[@name='robot_mount']")
    visual(
        mount,
        "box",
        [0.0, 0.0, -0.010],
        [0.087, 0.087, 0.010],
        STAINLESS,
        material="stainless_plate",
    )
    bolt_coords = [
        (x, y)
        for x in (-0.075, -0.050, 0.050, 0.075)
        for y in (-0.075, -0.050, 0.050, 0.075)
        if abs(x) == 0.075 or abs(y) == 0.075
    ]
    for bx, by in bolt_coords:
        add_socket_bolt(mount, [bx, by, -0.0004], head_r=0.0056)

    # 3. 全局支架不锈钢底座板 (153 × 125 × 10 mm, 6 颗沉头螺栓)。
    gb_world = np.array([0.664, 0.000, table_center[2] + tz + 0.005])
    gb_local = gb_world - table_center
    gbase = ET.SubElement(table, "body", name="global_camera_base", pos=array_to_string(gb_local))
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

    # 4. 三维动态腕部相机数据线缆（纯视觉非碰撞几何）。
    build_wrist_cable(root)

    # 5. 工位后方台面与周边陈设（主机箱 RGB 风扇、绿箱与可选示教器）。
    shelf_x = -tx - 0.16
    visual(table, "box", [shelf_x, 0.0, 0.015], [0.16, 0.72, 0.02], "0.58 0.60 0.62 1")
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

    # 6. 双顶灯柔光照明。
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

    # 7. 按工件类型构建高保真原生材质与 UV 焊道几何。
    if config.workpiece.kind == "flat_butt_plate":
        decorate_flat_butt_plate(root, config)
        return
    if config.workpiece.kind == "t_gusset_corner":
        decorate_t_gusset_corner(root, config)
        return
    if config.workpiece.kind == "square_tube_channel":
        decorate_square_tube_channel(root, config)
        return
    decorate_pipe_on_plate(root, config)


def decorate_pipe_on_plate(root: ET.Element, config: AppConfig) -> None:
    """为圆管工件构建多尺度氧化管壁、粗糙暗灰切口端面、渐变内腔与 3D 蓝灰管脚焊道。"""
    asset = element(root, "asset")
    body = element(root, ".//body[@name='workpiece']")

    ET.SubElement(
        asset, "texture", name="plate_finish", type="2d", builtin="flat", width="512", height="512"
    )
    ET.SubElement(
        asset,
        "material",
        name="plate_steel",
        texture="plate_finish",
        specular="0.62",
        shininess="0.36",
        reflectance="0",
    )
    ET.SubElement(
        asset, "texture", name="pipe_rust", type="cube", builtin="flat", width="256", height="256"
    )
    ET.SubElement(
        asset,
        "texture",
        name="pipe_rim_surface",
        type="2d",
        builtin="flat",
        width="512",
        height="64",
    )
    ET.SubElement(
        asset,
        "material",
        name="pipe_rim_mat",
        texture="pipe_rim_surface",
        specular="0.24",
        shininess="0.22",
        reflectance="0",
    )
    ET.SubElement(
        asset,
        "texture",
        name="pipe_inner_surface",
        type="cube",
        builtin="flat",
        width="128",
        height="128",
    )
    ET.SubElement(
        asset,
        "material",
        name="pipe_inner_mat",
        texture="pipe_inner_surface",
        specular="0.06",
        shininess="0.10",
        reflectance="0",
    )
    ET.SubElement(
        asset,
        "texture",
        name="pipe_foot_weld",
        type="2d",
        builtin="flat",
        width="512",
        height="64",
    )
    ET.SubElement(
        asset,
        "material",
        name="pipe_foot_weld_mat",
        texture="pipe_foot_weld",
        specular="0.58",
        shininess="0.36",
        reflectance="0",
    )

    material = element(root, "./asset/material[@name='workpiece_metal_material']")
    material.attrib.update(
        texture="pipe_rust",
        specular="0.22",
        shininess="0.28",
        reflectance="0",
    )

    element(body, "geom[@name='pipe_base_plate_visual']").attrib.update(
        rgba="0.48 0.49 0.50 1", material="plate_steel"
    )
    piece = config.workpiece
    bottom = piece.pipe_plate_size_m[2] / 2.0
    radius = piece.pipe_outer_radius_m
    inner = radius - piece.pipe_wall_thickness_m
    half_angle = np.pi / piece.pipe_segments

    for i in range(piece.pipe_segments):
        wall = element(body, f"geom[@name='pipe_wall_{i:02d}_visual']")
        wall.set("rgba", "0.42 0.35 0.31 1")
        angle = i * 2 * half_angle
        radial = np.array([np.cos(angle), np.sin(angle), 0.0])
        # 随深度自然渐变的氧化管道内壁（替代纯黑贴片）。
        visual(
            body,
            "box",
            inner * radial + [0.0, 0.0, bottom + piece.pipe_height_m / 2.0],
            [0.00012, (inner + 0.00012) * np.tan(half_angle), piece.pipe_height_m / 2.0],
            "0.22 0.18 0.19 1",
            quat=wall.get("quat"),
            material="pipe_inner_mat",
        )
    # 内壁底面阴影遮挡片略高于底板上表面 0.6 mm，彻底避免与底板顶面共面 Z-fighting。
    visual(
        body, "cylinder", [0, 0, bottom + 0.0006], [inner - 0.0002, 0.0001], "0.04 0.032 0.036 1"
    )

    # 管口顶部暗灰褐粗糙切口端面环（外→内轮廓保证法向朝 +Z，俯视清晰可见且无白环）。
    z_top = bottom + piece.pipe_height_m + 0.00018
    append_pipe_ring_mesh(
        asset,
        body,
        "pipe_top_cut_rim",
        [(radius + 0.0001, z_top), (inner - 0.0001, z_top)],
        material="pipe_rim_mat",
        rgba="0.52 0.48 0.47 1",
        segments=piece.pipe_segments,
    )

    # 管脚三维圆弧角焊道（由底板 r+5.2 mm 过渡至管壁 z+4.6 mm，蓝灰金属光泽与周向明暗）。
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
        segments=piece.pipe_segments,
    )


def decorate_flat_butt_plate(root: ET.Element, config: AppConfig) -> None:
    """为 130 × 101 mm 对接钢板构建斑驳氧化板面、斜向反光、左右明暗差与带纹路 3D 焊道。"""
    asset = element(root, "asset")
    body = element(root, ".//body[@name='workpiece']")
    ET.SubElement(
        asset,
        "texture",
        name="butt_plate_surface",
        type="2d",
        builtin="flat",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "material",
        name="butt_plate_steel",
        texture="butt_plate_surface",
        specular="0.68",
        shininess="0.42",
        reflectance="0",
    )
    ET.SubElement(
        asset,
        "texture",
        name="weld_bead_bright",
        type="2d",
        builtin="flat",
        width="256",
        height="256",
    )
    ET.SubElement(
        asset,
        "material",
        name="butt_weld_bead",
        texture="weld_bead_bright",
        specular="0.72",
        shininess="0.44",
        reflectance="0",
    )
    element(body, "geom[@name='flat_butt_plate_visual']").attrib.update(
        rgba="0.56 0.57 0.58 1", material="butt_plate_steel"
    )
    plate_x, plate_y, plate_z = config.workpiece.flat_plate_size_m
    half_x, half_y, half_z = plate_x / 2.0, plate_y / 2.0, plate_z / 2.0
    bead_h = config.workpiece.flat_plate_bead_height_m

    for sign in (-1.0, 1.0):
        # 侧边暗锈贴片严格外移且高度略内收，避免与平板顶面/侧面共面闪烁。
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

    # 带显式 UV 鱼鳞波纹与颗粒质感的蓝灰金属直焊道（熔合线暗沟已直接烘焙于板面与焊道纹理中）。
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


def decorate_t_gusset_corner(root: ET.Element, config: AppConfig) -> None:
    """为 T 形双面三角加强筋工件配置分面角根 AO/HAZ 纹理、明暗区分角焊道与热切亮边。"""
    asset = element(root, "asset")
    body = element(root, ".//body[@name='workpiece']")
    table = element(root, ".//body[@name='table_frame']")
    for pos, size, color in (
        ([-1.55, 0.0, 0.95], [0.02, 2.2, 1.3], "0.66 0.68 0.70 1"),
        ([0.0, -1.65, 0.95], [2.2, 0.02, 1.3], "0.62 0.64 0.66 1"),
        ([0.0, 1.65, 0.95], [2.2, 0.02, 1.3], "0.64 0.66 0.68 1"),
    ):
        visual(table, "box", pos, size, color)

    # 底板 2D、主立板 6 面 cube、加强筋显式 UV 2D 分别烘焙精确角根 AO 与热影响区。
    ET.SubElement(
        asset,
        "texture",
        name="t_gusset_floor_surface",
        type="2d",
        builtin="flat",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "material",
        name="t_gusset_floor_mat",
        texture="t_gusset_floor_surface",
        specular="0.48",
        shininess="0.32",
        reflectance="0",
    )
    ET.SubElement(
        asset,
        "texture",
        name="t_gusset_wall_surface",
        type="cube",
        builtin="flat",
        width="256",
        height="256",
    )
    ET.SubElement(
        asset,
        "material",
        name="t_gusset_wall_mat",
        texture="t_gusset_wall_surface",
        specular="0.46",
        shininess="0.30",
        reflectance="0",
    )
    ET.SubElement(
        asset,
        "texture",
        name="t_gusset_fin_surface",
        type="2d",
        builtin="flat",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "material",
        name="t_gusset_fin_mat",
        texture="t_gusset_fin_surface",
        specular="0.48",
        shininess="0.32",
        reflectance="0",
    )
    ET.SubElement(
        asset,
        "texture",
        name="weld_bead_bright",
        type="2d",
        builtin="flat",
        width="256",
        height="256",
    )
    ET.SubElement(
        asset,
        "material",
        name="t_gusset_weld_bright",
        texture="weld_bead_bright",
        specular="0.78",
        shininess="0.48",
        reflectance="0",
    )
    ET.SubElement(
        asset,
        "texture",
        name="weld_bead_shadow",
        type="2d",
        builtin="flat",
        width="256",
        height="256",
    )
    ET.SubElement(
        asset,
        "material",
        name="t_gusset_weld_shadow",
        texture="weld_bead_shadow",
        specular="0.36",
        shininess="0.24",
        reflectance="0",
    )

    element(body, "geom[@name='t_gusset_floor_visual']").attrib.update(
        rgba="0.60 0.58 0.56 1", material="t_gusset_floor_mat"
    )
    element(body, "geom[@name='t_gusset_back_wall_visual']").attrib.update(
        rgba="0.60 0.58 0.56 1", material="t_gusset_wall_mat"
    )
    element(body, "geom[@name='t_gusset_fin_visual']").attrib.update(
        rgba="0.60 0.58 0.56 1", material="t_gusset_fin_mat"
    )

    floor_x, floor_y, thickness = config.workpiece.t_gusset_floor_size_m
    wall_h = config.workpiece.t_gusset_wall_height_m
    half_t = thickness / 2.0

    # 左右双侧内角腔：水平角焊道呈颗粒亮蓝灰反光，竖直内角焊道在阴影根部自然偏暗。
    for label, side in (("neg", -1.0), ("pos", 1.0)):
        bx = half_t + 0.0009
        by = side * (half_t + 0.0009)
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
        y_end = side * (floor_y / 2.0 - 0.004)
        append_bead_mesh(
            asset,
            body,
            f"t_gusset_horiz_wall_bead_{label}",
            np.array([half_t + 0.0011, side * (half_t + 0.002), half_t + 0.0011]),
            np.array([half_t + 0.0011, y_end, half_t + 0.0011]),
            radius=0.0036,
            material="t_gusset_weld_bright",
            rgba="0.66 0.70 0.74 1",
        )
        x_end = floor_x - half_t - 0.005
        append_bead_mesh(
            asset,
            body,
            f"t_gusset_horiz_fin_bead_{label}",
            np.array([half_t + 0.002, side * (half_t + 0.0011), half_t + 0.0011]),
            np.array([x_end, side * (half_t + 0.0011), half_t + 0.0011]),
            radius=0.0036,
            material="t_gusset_weld_bright",
            rgba="0.66 0.70 0.74 1",
        )

    # 加强筋斜切棱边：高亮抛光热切割金属斜边反光。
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


def rounded_square_contour(
    half_x: float, half_y: float, radius: float, per_corner: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按逆时针顺序生成圆角矩形闭合轮廓点、单位外法向与归一化弧长坐标 u。"""
    rad = min(radius, half_x - 1e-4, half_y - 1e-4)
    cx, cy = half_x - rad, half_y - rad
    pts: list[tuple[float, float]] = []
    norms: list[tuple[float, float]] = []
    corners = (
        (cx, cy, 0.0, 0.5 * np.pi),
        (-cx, cy, 0.5 * np.pi, np.pi),
        (-cx, -cy, np.pi, 1.5 * np.pi),
        (cx, -cy, 1.5 * np.pi, 2.0 * np.pi),
    )
    for ox, oy, a0, a1 in corners:
        for ang in np.linspace(a0, a1, per_corner):
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            pts.append((ox + rad * ca, oy + rad * sa))
            norms.append((ca, sa))
    # 闭合首尾点以保证纹理坐标 u ∈ [0, 1] 无接缝拉伸。
    pts.append(pts[0])
    norms.append(norms[0])
    xy = np.asarray(pts, dtype=np.float64)
    nxy = np.asarray(norms, dtype=np.float64)
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    return xy, nxy, cum / max(float(cum[-1]), 1e-9)


def append_swept_contour_mesh(
    asset: ET.Element,
    body: ET.Element,
    name: str,
    rings_xyz: list[np.ndarray],
    u_coords: np.ndarray,
    material: str,
    rgba: str,
    flip_winding: bool = False,
) -> None:
    """将若干等点数 3D 截面环按显式 UV 缝合为带纹理的纯视觉 MuJoCo 网格。"""
    n_rings = len(rings_xyz)
    stride = len(u_coords)
    verts: list[float] = []
    texcoords: list[float] = []
    for r_idx, ring in enumerate(rings_xyz):
        v_coord = r_idx / max(n_rings - 1, 1)
        for j in range(stride):
            verts.extend(ring[j].tolist())
            texcoords.extend((float(u_coords[j]), v_coord))

    faces: list[int] = []
    for r_idx in range(n_rings - 1):
        row0 = r_idx * stride
        row1 = (r_idx + 1) * stride
        for j in range(stride - 1):
            a, b = row0 + j, row0 + j + 1
            c, d = row1 + j, row1 + j + 1
            if flip_winding:
                faces.extend((a, d, b, a, c, d))
            else:
                faces.extend((a, b, d, a, d, c))

    mesh_name = f"{name}_mesh"
    ET.SubElement(
        asset,
        "mesh",
        name=mesh_name,
        inertia="shell",
        vertex=" ".join(f"{val:.6f}" for val in verts),
        texcoord=" ".join(f"{val:.6f}" for val in texcoords),
        face=" ".join(str(idx) for idx in faces),
    )
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="mesh",
        mesh=mesh_name,
        rgba=rgba,
        material=material,
        group="1",
        contype="0",
        conaffinity="0",
        mass="0",
    )


def decorate_square_tube_channel(root: ET.Element, config: AppConfig) -> None:
    """为 60×60×147 mm 圆角方管 + 115×118×50 mm 倒扣槽钢底座构建高保真 UV 网格与梯形焊道。"""
    asset = element(root, "asset")
    body = element(root, ".//body[@name='workpiece']")
    table = element(root, ".//body[@name='table_frame']")
    # 腕部相机外倾约 36° 平视，补充远景实验室墙面避免视野背景发黑。
    for pos, size, color in (
        ([-1.55, 0.0, 0.95], [0.02, 2.2, 1.3], "0.66 0.68 0.70 1"),
        ([0.0, -1.65, 0.95], [2.2, 0.02, 1.3], "0.62 0.64 0.66 1"),
        ([0.0, 1.65, 0.95], [2.2, 0.02, 1.3], "0.64 0.66 0.68 1"),
    ):
        visual(table, "box", pos, size, color)

    # 注册 6 张独立 2D 纹理，彻底消除拉伸并还原实拍黑烟热影响区、切口与梯形焊道。
    tex_specs = (
        ("square_base_top_surface", 512, 512, "square_base_top_mat", "0.46", "0.28"),
        ("square_channel_side_surface", 512, 256, "square_channel_side_mat", "0.34", "0.24"),
        ("square_tube_outer_surface", 512, 512, "square_tube_outer_mat", "0.28", "0.24"),
        ("square_tube_rim_surface", 512, 64, "square_tube_rim_mat", "0.42", "0.30"),
        ("square_tube_inner_surface", 256, 256, "square_tube_inner_mat", "0.08", "0.12"),
        ("square_weld_collar_surface", 1024, 64, "square_weld_collar_mat", "0.74", "0.46"),
    )
    for tname, w, h, mname, spec, shin in tex_specs:
        ET.SubElement(
            asset, "texture", name=tname, type="2d", builtin="flat", width=str(w), height=str(h)
        )
        ET.SubElement(
            asset,
            "material",
            name=mname,
            texture=tname,
            specular=spec,
            shininess=shin,
            reflectance="0",
        )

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

    # 1. 倒扣槽钢两侧支腿与内圆角腔体：严格终止于顶板底面 (z_web_in = 46 mm) 以下，
    #    与 u_channel_top_visual (z∈[46, 50] mm) 零共面重叠，彻底消除顶面与端面 Z-fighting。
    half_bx, half_by = base_x / 2.0, base_y / 2.0
    y_out = half_by
    y_in = half_by - wall_t
    z_web_in = base_h - top_t
    z_leg_top = z_web_in - 0.0001
    z_ceil = z_web_in - 0.00025
    r_in_ch = 0.0055
    # 沿槽钢 Y-Z 截面构建左右支腿外壁 + 底部 + 内腔（含 r=5.5 mm 内顶圆角）开放轮廓，不覆写顶板。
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
    ch_seg = np.linalg.norm(np.diff(ch_arr, axis=0), axis=1)
    ch_u = np.concatenate(([0.0], np.cumsum(ch_seg)))
    ch_u /= max(float(ch_u[-1]), 1e-9)
    ch_ring0 = np.column_stack([np.full(len(ch_arr), -half_bx), ch_arr[:, 0], ch_arr[:, 1]])
    ch_ring1 = np.column_stack([np.full(len(ch_arr), half_bx), ch_arr[:, 0], ch_arr[:, 1]])
    # 轮廓从右外顶向下绕内腔到左外顶（相对 -X→+X 为逆向），翻转绕序使外侧与内腔法向均朝可见侧。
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
    # 仅封闭槽钢前后开口处的 6 mm 支腿切口端面（严格位于 z < z_leg_top 且外移 0.15 mm，零重叠）。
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

    # 2. 上方 60×60×147 mm 空心圆角方管（外壁、内壁、5 mm 粗糙切口顶面均带显式 2D UV）。
    hx, hy = tube_x / 2.0, tube_y / 2.0
    out_xy, out_n, out_u = rounded_square_contour(hx, hy, corner_r, per_corner=10)
    in_xy, _, in_u = rounded_square_contour(
        hx - wall_tube, hy - wall_tube, max(corner_r - wall_tube, 0.003), per_corner=10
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
    # 顶面 5 mm 切口环须翻转三角绕序使法向朝 +Z，确保俯视与斜视均不被背面剔除。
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
    # 方管内部底面阴影遮挡片，避免管腔底部过亮。
    visual(
        body,
        "box",
        [0.0, 0.0, z0_tube + 0.0002],
        [hx - wall_tube, hy - wall_tube, 0.0002],
        "0.04 0.035 0.032 1",
    )

    # 3. 连接处 5 mm 高 × 5 mm 宽的连续梯形环绕角焊道（覆盖四条直边与四个圆角）。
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


def init_metal_textures(model: mujoco.MjModel) -> None:
    """在离屏渲染上下文创建前初始化全部程序化金属、氧化与焊道纹理。"""
    init_all_metal_textures(model)
