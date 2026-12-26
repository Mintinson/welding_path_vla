"""可复用的 MJCF 几何体、材质与显式 UV 网格构建原语。

本模块只封装通用的 MuJoCo XML 构建与运行时胶囊定位工具，不包含任何特定工件
或工位业务的硬编码参数，供机器人、工位与各工件规格类共享复用。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from copy import deepcopy

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from welding_path_vla.simulation.robosuite_compat import array_to_string

# 工位与工件共享的基准金属/石墨色字符串常量。
STAINLESS = "0.74 0.76 0.78 1"
STEEL = "0.52 0.53 0.54 1"
BLACK = "0.055 0.058 0.065 1"
DARK_STEEL = "0.22 0.23 0.25 1"
BRASS = "0.72 0.56 0.22 1"
STEEL_RGBA = "0.34 0.27 0.22 1"
PLATE_RGBA = "0.46 0.45 0.42 1"
WORKPIECE_TEXTURE = "workpiece_metal_texture"
WORKPIECE_MATERIAL = "workpiece_metal_material"


def element(parent: ET.Element, path: str) -> ET.Element:
    """按 XPath 获取必选 MJCF 节点，缺失时直接报告具体路径。"""
    node = parent.find(path)
    if node is None:
        raise ValueError(f"Missing MJCF element: {path}")
    return node


def visual(body: ET.Element, kind: str, pos, size, color: str, **attrs) -> ET.Element:
    """添加纯外观几何体（group=1、零质量、不参与碰撞）。"""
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


def collision(body: ET.Element, name: str, kind: str, **attrs) -> ET.Element:
    """添加隐藏工件碰撞几何体（group=0、contype=2、conaffinity=1）。"""
    return ET.SubElement(
        body,
        "geom",
        {
            "name": name,
            "type": kind,
            "group": "0",
            "contype": "2",
            "conaffinity": "1",
            "rgba": "0 0 0 0",
            **attrs,
        },
    )


def append_geom_pair(body: ET.Element, attributes: dict[str, str]) -> None:
    """为同一几何同时添加隐藏碰撞体和可见外观体（后缀 ``_visual``）。"""
    col = ET.SubElement(body, "geom", attrib=attributes | {"group": "0"})
    col.set("contype", "2")
    col.set("conaffinity", "1")
    col.set("rgba", "0 0 0 0")
    vis = deepcopy(col)
    vis.set("name", f"{attributes['name']}_visual")
    vis.set("group", "1")
    vis.set("contype", "0")
    vis.set("conaffinity", "0")
    vis.set("mass", "1e-8")
    vis.set("rgba", attributes.get("rgba", PLATE_RGBA))
    vis.set("material", WORKPIECE_MATERIAL)
    body.append(vis)


def register_texture_material(
    asset: ET.Element,
    tex_name: str,
    mat_name: str,
    width: int,
    height: int,
    *,
    tex_type: str = "2d",
    specular: str = "0.45",
    shininess: str = "0.30",
    reflectance: str = "0",
) -> None:
    """成对注册程序化空白纹理与绑定的 MuJoCo 材质。"""
    ET.SubElement(
        asset,
        "texture",
        name=tex_name,
        type=tex_type,
        builtin="flat",
        width=str(width),
        height=str(height),
    )
    ET.SubElement(
        asset,
        "material",
        name=mat_name,
        texture=tex_name,
        specular=specular,
        shininess=shininess,
        reflectance=reflectance,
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
    """将若干等点数 3D 截面环按显式 2D UV 缝合为带纹理的纯视觉薄壳网格。

    Args:
        asset: MJCF ``<asset>`` 节点。
        body: 承载视觉几何体的目标节点。
        name: 唯一几何体名称（网格名自动加 ``_mesh`` 后缀）。
        rings_xyz: 沿扫描方向排列的截面顶点环列表，每环形状 ``(M, 3)``。
        u_coords: 每环各顶点对应的归一化 U 纹理坐标，长度 ``M``。
        material: 绑定的 2D 纹理材质名称。
        rgba: 表面调制颜色。
        flip_winding: 为 True 时反转三角形绕序以翻转外法向。
    """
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
            faces.extend((a, d, b, a, c, d) if flip_winding else (a, b, d, a, d, c))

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
    """构建带显式 2D 纹理坐标的圆柱形金属直焊道网格，避免胶囊贴图拉伸。"""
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

    u_coords = np.linspace(0.0, 1.0, segments + 1)
    angles = u_coords * (2.0 * np.pi)
    unit_ring = np.cos(angles)[:, None] * side_a + np.sin(angles)[:, None] * side_b
    # 两端设收弧微缩段，中段等径，直接复用统一薄壳扫描网格原语。
    stations = ((0.0, radius * 0.72), (0.03, radius), (0.97, radius), (1.0, radius * 0.72))
    rings = [p0 + frac * axis + rad * unit_ring for frac, rad in stations]
    append_swept_contour_mesh(asset, body, name, rings, u_coords, material=material, rgba=rgba)


def append_pipe_ring_mesh(
    asset: ET.Element,
    body: ET.Element,
    name: str,
    profile_rz: list[tuple[float, float]],
    material: str,
    rgba: str,
    segments: int = 64,
) -> None:
    """构建绕局部 Z 轴旋转的带 UV 环形薄壳网格（用于管口端面与管脚角焊道）。"""
    u_coords = np.linspace(0.0, 1.0, segments + 1)
    angles = u_coords * (2.0 * np.pi)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    rings = [
        np.column_stack((rad * cos_a, rad * sin_a, np.full(len(u_coords), z_val)))
        for rad, z_val in profile_rz
    ]
    append_swept_contour_mesh(asset, body, name, rings, u_coords, material=material, rgba=rgba)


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
    pts.append(pts[0])
    norms.append(norms[0])
    xy = np.asarray(pts, dtype=np.float64)
    nxy = np.asarray(norms, dtype=np.float64)
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg)))
    return xy, nxy, cum / max(float(cum[-1]), 1e-9)
