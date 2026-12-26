"""v3 工业焊接工件与末端探针的程序化金属、氧化、焊道、角根阴影与热影响区纹理。

所有纹理在离屏渲染上下文创建前一次性烘焙到 MuJoCo 原生纹理缓冲中，
因此工件移动、旋转或相机运动时纹理完全附着于刚体表面，不产生逐帧额外开销。
"""

from __future__ import annotations

import cv2
import mujoco
import numpy as np


def has_texture(model: mujoco.MjModel, name: str) -> bool:
    """判断 MuJoCo 模型中是否注册了指定名称的纹理。"""
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, name) >= 0


def write_texture(model: mujoco.MjModel, name: str, data: np.ndarray) -> None:
    """将 uint8 RGB 图像或 6 面立方体贴图写入 MuJoCo 纹理缓冲区。"""
    tex = model.texture(name)
    address = int(model.tex_adr[tex.id])
    arr = np.clip(data, 0, 255).astype(np.uint8)
    model.tex_data[address : address + arr.size] = arr.ravel()


def bell(x: np.ndarray) -> np.ndarray:
    """平滑高斯衰减函数，用于局部反光带、角根环境遮蔽与热影响区过渡。"""
    return np.exp(-(x * x))


def multiscale_noise(
    rng: np.random.Generator,
    height: int,
    width: int,
    scales: tuple[tuple[int, int, float], ...],
    fine_weight: float = 0.0,
) -> np.ndarray:
    """叠加多尺度双三次插值低频云纹与像素级细颗粒噪声。"""
    field = np.zeros((height, width), dtype=np.float32)
    for gh, gw, weight in scales:
        patch = rng.standard_normal((gh, gw), dtype=np.float32)
        field += weight * cv2.resize(patch, (width, height), interpolation=cv2.INTER_CUBIC)
    if fine_weight != 0.0:
        field += fine_weight * rng.standard_normal((height, width), dtype=np.float32)
    return field


def init_polished_and_probe_textures(model: mujoco.MjModel) -> None:
    """生成抛光金属反射图以及探针不锈钢主体、黄铜螺母、直纹针杆的柱面金属纹理。"""
    # 1. 通用抛光金属立方体反射图（用于不锈钢法兰、底座与机械臂金属环）。
    if has_texture(model, "polished"):
        size = int(model.texture("polished").width[0])
        v, u = (np.indices((size, size), dtype=np.float32) + 0.5) * (2.0 / size) - 1.0
        one = np.ones_like(u)
        x = np.stack([one, -one, u, u, u, -u])
        y = np.stack([-v, -v, one, -one, -v, -v])
        angle = np.arctan2(y, x)
        bands = (
            180.0
            + 48.0 * np.sin(4.0 * angle)
            + 26.0 * np.cos(9.0 * angle)
            + 12.0 * np.sin(19.0 * angle)
        )
        bands[4:] = 202.0 + (bands[4:] - 202.0) * np.maximum(np.abs(u), np.abs(v)) ** 2
        rgb = np.repeat(np.clip(bands, 0, 255)[..., None], 3, axis=-1)
        write_texture(model, "polished", rgb)

    rng = np.random.default_rng(20261228)

    # 2. 探针不锈钢主体（带纵向各向异性明暗条带与微暖金属质感，减弱塑料感）。
    if has_texture(model, "probe_stainless"):
        size = int(model.texture("probe_stainless").width[0])
        v, u = (np.indices((size, size), dtype=np.float32) + 0.5) * (2.0 / size) - 1.0
        one = np.ones_like(u)
        x = np.stack([one, -one, u, u, u, -u])
        y = np.stack([-v, -v, one, -one, -v, -v])
        angle = np.arctan2(y, x)
        # 纵向各向异性高光瓣 + 微弱细车削环纹。
        lobe = (
            174.0
            + 52.0 * bell(np.sin(angle - 0.55) / 0.42)
            + 34.0 * bell(np.sin(angle + 1.15) / 0.50)
            + 16.0 * np.sin(7.0 * angle)
            + 7.0 * np.cos(15.0 * angle)
        )
        brush = rng.standard_normal((6, size, size), dtype=np.float32) * 4.0
        lobe = lobe + brush
        rgb = np.stack([lobe * 1.04, lobe * 1.01, lobe * 0.96], axis=-1)
        write_texture(model, "probe_stainless", np.clip(rgb, 45, 252))

    # 3. 六角黄铜夹紧螺母（增强金黄饱和度与棱面间明暗反差）。
    if has_texture(model, "probe_brass"):
        size = int(model.texture("probe_brass").width[0])
        v, u = (np.indices((size, size), dtype=np.float32) + 0.5) * (2.0 / size) - 1.0
        one = np.ones_like(u)
        x = np.stack([one, -one, u, u, u, -u])
        y = np.stack([-v, -v, one, -one, -v, -v])
        angle = np.arctan2(y, x)
        sheen = (
            188.0
            + 42.0 * np.cos(3.0 * angle + 0.4)
            + 28.0 * bell(np.sin(angle - 0.4) / 0.36)
            - 22.0 * bell(np.sin(angle + 0.7) / 0.34)
        )
        grain = rng.standard_normal((6, size, size), dtype=np.float32) * 4.5
        val = sheen + grain
        rgb = np.stack([val * 1.08, val * 0.95, val * 0.72], axis=-1)
        write_texture(model, "probe_brass", np.clip(rgb, 55, 255))

    # 4. 细长直纹不锈钢针杆（强化高频纵向明暗条纹与镜面反光）。
    if has_texture(model, "probe_needle"):
        size = int(model.texture("probe_needle").width[0])
        v, u = (np.indices((size, size), dtype=np.float32) + 0.5) * (2.0 / size) - 1.0
        one = np.ones_like(u)
        x = np.stack([one, -one, u, u, u, -u])
        y = np.stack([-v, -v, one, -one, -v, -v])
        angle = np.arctan2(y, x)
        flutes = 178.0 + 48.0 * np.cos(12.0 * angle) + 22.0 * np.sin(3.0 * angle)
        rgb = np.stack([flutes * 0.99, flutes * 1.00, flutes * 1.03], axis=-1)
        write_texture(model, "probe_needle", np.clip(rgb, 40, 255))


def init_weld_bead_textures(model: mujoco.MjModel) -> None:
    """生成带鱼鳞纹波、金属细颗粒与熔合线暗边的 2D 焊道纹理（亮/暗两档）。"""
    rng = np.random.default_rng(20261229)
    for name, base_rgb, highlight_gain, scale in (
        ("weld_bead_bright", (166.0, 186.0, 200.0), 50.0, 1.00),
        ("weld_bead_shadow", (144.0, 160.0, 174.0), 34.0, 0.88),
    ):
        if not has_texture(model, name):
            continue
        tex = model.texture(name)
        height, width = int(tex.height[0]), int(tex.width[0])
        # u（列）沿焊道周向 [0, 1]，v（行）沿焊道长度方向 [0, 1]。
        vv, uu = np.indices((height, width), dtype=np.float32)
        u = (uu + 0.5) / width
        v = (vv + 0.5) / height

        # 周期鱼鳞焊波 + 强化多尺度金属熔滴颗粒，避免圆柱表面过于光滑。
        ripple = 14.0 * np.sin(2.0 * np.pi * (32.0 * v + 0.25 * np.cos(np.pi * (u - 0.5))))
        grain = multiscale_noise(rng, height, width, ((20, 12, 14.0), (64, 32, 16.0)), 12.0)
        # 焊道冠部中央窄亮金属高光脊线，边缘熔合线自然变暗。
        crown = highlight_gain * bell((u - 0.5) / 0.17)
        toe_dark = 46.0 * (bell(u / 0.11) + bell((1.0 - u) / 0.11))
        delta = (ripple + grain + crown - toe_dark) * scale
        rgb = np.stack(
            [
                base_rgb[0] * scale + delta * 0.92,
                base_rgb[1] * scale + delta * 1.00,
                base_rgb[2] * scale + delta * 1.06,
            ],
            axis=-1,
        )
        write_texture(model, name, np.clip(rgb, 24, 250))


def init_pipe_textures(model: mujoco.MjModel) -> None:
    """生成圆管工位全套原生材质：拉丝方板、氧化管壁、暗灰粗糙切口环、渐变管腔与蓝灰管脚焊道。"""
    rng = np.random.default_rng(20261225)

    # 1. 方形拉丝钢底板（512×512）：细粒度拉丝划痕、局部斜向高光带与管脚热影响氧化圈。
    if has_texture(model, "plate_finish"):
        size = int(model.texture("plate_finish").width[0])
        yy, xx = np.indices((size, size), dtype=np.float32) / size - 0.5
        x_mm = xx * 120.0
        y_mm = -yy * 120.0
        radius = np.hypot(x_mm, y_mm)

        fine = rng.standard_normal((size, size), dtype=np.float32)
        brush_x = cv2.GaussianBlur(fine, (31, 1), 6.5)
        brush_y = cv2.GaussianBlur(
            rng.standard_normal((size, size), dtype=np.float32), (1, 21), 0, sigmaY=4.0
        )
        blotch = multiscale_noise(rng, size, size, ((14, 14, 20.0), (42, 42, 10.0)), 6.0)
        # 还原实拍方板偏斜的局部条状金属高光与细腻磨痕（提高基底亮度以匹配 <=0.50 调制色）。
        strip = 62.0 * bell((x_mm + 0.45 * y_mm - 32.0) / 10.0)
        surface = 210.0 + 19.0 * brush_x + 10.0 * brush_y + blotch + strip
        heat_ring = bell((radius - 35.5) / 8.5)
        rgb = np.stack([surface * 0.98, surface * 1.00, surface * 1.03], axis=-1)
        rgb -= heat_ring[..., None] * np.array([42.0, 56.0, 68.0], dtype=np.float32)
        edge = np.maximum(np.abs(x_mm), np.abs(y_mm))
        rgb -= np.clip((edge - 55.0) / 5.0, 0.0, 1.0)[..., None] * 42.0
        write_texture(model, "plate_finish", np.clip(rgb, 20, 250))

    # 2. 氧化锈蚀圆管外壁（cube 贴图消除竖向 1D 拉伸，增加多尺度氧化、细磨痕与非均匀反光）。
    if has_texture(model, "pipe_rust"):
        size = int(model.texture("pipe_rust").width[0])
        faces = []
        for f_idx in range(6):
            coarse = multiscale_noise(
                rng, size, size, ((10, 10, 26.0), (28, 28, 17.0), (76, 76, 11.0)), 8.5
            )
            # 沿圆周方向的细微机械磨痕与轧制暗纹。
            fine_h = cv2.GaussianBlur(
                rng.standard_normal((size, size), dtype=np.float32), (1, 15), 0, sigmaY=3.0
            )
            yy, xx = np.indices((size, size), dtype=np.float32) / size
            sheen = 14.0 * bell((yy - 0.35 - 0.1 * (f_idx % 2)) / 0.28)
            ripple = 5.0 * np.cos(2.0 * np.pi * (4.0 * yy + 2.0 * xx))
            val = 152.0 + coarse + 7.5 * fine_h + sheen + ripple
            face = np.stack(
                [
                    val * 1.12 + 12.0 * np.maximum(coarse / 30.0, 0.0),
                    val * 0.90 - 4.0 * np.maximum(coarse / 30.0, 0.0),
                    val * 0.84 - 8.0 * np.maximum(coarse / 30.0, 0.0),
                ],
                axis=-1,
            )
            faces.append(np.clip(face, 30, 232))
        write_texture(model, "pipe_rust", np.stack(faces, axis=0))

    # 3. 管口暗灰褐粗糙切口端面（2D 环形 UV：u=周向，v=径向内→外，彻底弱化白环）。
    if has_texture(model, "pipe_rim_surface"):
        tex = model.texture("pipe_rim_surface")
        height, width = int(tex.height[0]), int(tex.width[0])
        vv, uu = np.indices((height, width), dtype=np.float32)
        u_rad = (uu + 0.5) / width * 2.0 * np.pi
        v = (vv + 0.5) / height
        rough = multiscale_noise(rng, height, width, ((8, 32, 16.0), (24, 96, 13.0)), 11.0)
        circum_var = 16.0 * np.sin(3.5 * u_rad + 0.6) + 10.0 * np.cos(7.0 * u_rad)
        edge_chamfer = 14.0 * bell((v - 0.5) / 0.35) - 18.0 * (
            bell(v / 0.12) + bell((1.0 - v) / 0.12)
        )
        val = 128.0 + rough + circum_var + edge_chamfer
        rgb = np.stack([val * 1.07, val * 0.94, val * 0.91], axis=-1)
        write_texture(model, "pipe_rim_surface", np.clip(rgb, 36, 205))

    # 4. 管道内壁随深度变化的暗部层次（顶部略亮暗棕褐，深处渐黑）。
    if has_texture(model, "pipe_inner_surface"):
        size = int(model.texture("pipe_inner_surface").width[0])
        faces = []
        _, xx = np.indices((size, size), dtype=np.float32) / size
        # cube 侧面上 col=0 对应顶部 (+Z)，col=size-1 对应底部 (-Z)。
        depth_grad = 1.0 - xx
        for _ in range(6):
            grain = multiscale_noise(rng, size, size, ((16, 16, 6.0),), 4.0)
            base = 22.0 + 36.0 * (depth_grad**1.4) + grain
            face = np.stack([base * 1.05, base * 0.84, base * 0.92], axis=-1)
            faces.append(np.clip(face, 10, 95))
        write_texture(model, "pipe_inner_surface", np.stack(faces, axis=0))

    # 5. 管脚蓝灰色金属角焊道（u=周向 0..2π，v=截面底板→管壁）。
    if has_texture(model, "pipe_foot_weld"):
        tex = model.texture("pipe_foot_weld")
        height, width = int(tex.height[0]), int(tex.width[0])
        vv, uu = np.indices((height, width), dtype=np.float32)
        u_rad = (uu + 0.5) / width * 2.0 * np.pi
        v = (vv + 0.5) / height
        rough = multiscale_noise(rng, height, width, ((8, 36, 12.0), (24, 128, 12.0)), 9.5)
        circum_shade = 26.0 * np.cos(4.0 * u_rad + 0.4) + 12.0 * np.sin(9.0 * u_rad)
        crown = 34.0 * bell((v - 0.52) / 0.20)
        toe = 36.0 * (bell(v / 0.14) + bell((1.0 - v) / 0.14))
        val = 148.0 + rough + circum_shade + crown - toe
        rgb = np.stack([val * 0.91, val * 0.98, val * 1.06], axis=-1)
        write_texture(model, "pipe_foot_weld", np.clip(rgb, 28, 240))


def init_butt_plate_texture(model: mujoco.MjModel) -> None:
    """生成 512 × 512 对接平板纹理：氧化钢斑、斜向顶灯反光带、左右明暗差与热影响区。"""
    if not has_texture(model, "butt_plate_surface"):
        return
    tex = model.texture("butt_plate_surface")
    size = int(tex.width[0])
    # MuJoCo 箱体顶面 u 沿局部 +X（101 mm 短边），v 沿局部 -Y（130 mm 长边）。
    yy, xx = np.indices((size, size), dtype=np.float32) / size - 0.5
    x_mm = xx * 101.0
    y_mm = -yy * 130.0
    rng = np.random.default_rng(20261226)

    # 1. 热轧低碳钢基底：细微轧制纹理 + 焊缝两侧钢板因微翘产生的明暗反差。
    fine = rng.standard_normal((size, size), dtype=np.float32)
    grain = cv2.GaussianBlur(fine, (1, 17), 0, sigmaY=2.8)
    steel_var = multiscale_noise(rng, size, size, ((16, 16, 15.0), (48, 48, 9.0)), 6.0)
    side_contrast = 20.0 * np.tanh(x_mm * 0.15)
    # 模拟车间顶部灯管在钢板局部形成的斜向条形镜面反光带。
    spec_strip = 56.0 * bell((x_mm - 22.0 + 0.26 * y_mm) / 9.5)
    base = 178.0 + steel_var + 6.0 * grain + side_contrast + spec_strip
    rgb = np.stack((base * 0.97, base * 0.99, base * 1.02), axis=-1)

    # 2. 多尺度细密氧化铁锈（低饱和暗红褐点斑，贴近真实工业钢板）。
    c1 = cv2.resize(
        rng.standard_normal((14, 16), dtype=np.float32), (size, size), interpolation=cv2.INTER_CUBIC
    )
    c2 = cv2.resize(
        rng.standard_normal((44, 50), dtype=np.float32), (size, size), interpolation=cv2.INTER_CUBIC
    )
    c3 = cv2.resize(
        rng.standard_normal((128, 144), dtype=np.float32),
        (size, size),
        interpolation=cv2.INTER_CUBIC,
    )
    edge_bias = 0.24 * np.clip((np.abs(x_mm) - 34.0) / 16.5, 0.0, 1.0)
    side_bias = 0.18 * bell((x_mm - 18.0) / 16.0)
    rust_field = 0.36 * c1 + 0.34 * c2 + 0.32 * c3 + 0.24 * fine + edge_bias + side_bias
    rust_mask = np.clip((rust_field - 0.16) * 1.08, 0.0, 0.72)
    # 强反光带覆盖处铁锈仍轻微透出高光，避免高光被生硬截断。
    rust_color = np.stack(
        (
            122.0 + 16.0 * c2 + 10.0 * fine + 0.32 * spec_strip,
            88.0 + 12.0 * c2 + 7.0 * fine + 0.30 * spec_strip,
            76.0 + 10.0 * c2 + 6.0 * fine + 0.28 * spec_strip,
        ),
        axis=-1,
    )
    rgb = rgb * (1.0 - rust_mask[..., None]) + rust_color * rust_mask[..., None]

    # 3. 焊道两侧热影响区 (HAZ)：紧邻熔合线深烟灰蓝，外延柔和暖褐氧化晕带。
    along_mask = np.clip((63.0 - np.abs(y_mm)) / 4.0, 0.0, 1.0)
    abs_x = np.abs(x_mm)
    haz_inner = bell((abs_x - 4.3) / 2.3) * along_mask
    haz_outer = bell((abs_x - 8.8) / 4.5) * along_mask
    rgb -= haz_inner[..., None] * np.array([76.0, 80.0, 84.0], dtype=np.float32)
    rgb -= haz_outer[..., None] * np.array([28.0, 44.0, 56.0], dtype=np.float32)

    # 4. 切割边缘暗倒角。
    edge_x = np.clip((abs_x - 48.0) / 2.5, 0.0, 1.0)
    edge_y = np.clip((np.abs(y_mm) - 62.5) / 2.5, 0.0, 1.0)
    rgb -= np.maximum(edge_x, edge_y)[..., None] * 44.0

    write_texture(model, "butt_plate_surface", np.clip(rgb, 16, 250))


def oxidized_steel_patch(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    """生成基础褐色氧化钢板底纹（用于 T 形竖焊工件各表面共享风格）。"""
    fine = rng.standard_normal((height, width), dtype=np.float32)
    c1 = cv2.resize(
        rng.standard_normal((14, 14), dtype=np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    c2 = cv2.resize(
        rng.standard_normal((44, 44), dtype=np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    c3 = cv2.resize(
        rng.standard_normal((128, 128), dtype=np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    base = 178.0 + 18.0 * c1 + 11.0 * c2 + 8.5 * fine
    rgb = np.stack((base * 1.02, base * 0.98, base * 0.93), axis=-1)
    rust_field = 0.40 * c1 + 0.36 * c2 + 0.30 * c3 + 0.24 * fine
    rust_mask = np.clip((rust_field - 0.08) * 0.98, 0.0, 0.72)
    rust_color = np.stack(
        (
            128.0 + 18.0 * c2 + 9.0 * fine,
            92.0 + 14.0 * c2 + 7.0 * fine,
            74.0 + 10.0 * c2 + 5.0 * fine,
        ),
        axis=-1,
    )
    return rgb * (1.0 - rust_mask[..., None]) + rust_color * rust_mask[..., None]


def init_t_gusset_textures(model: mujoco.MjModel) -> None:
    """为 T 形双面三角加强筋工件分别烘焙底板、主立板与加强筋的精确角根 AO、HAZ 与切边反光纹理。"""
    rng = np.random.default_rng(20261227)

    # 1. 底板 2D 纹理（顶面 UV 直接对应局部 x∈[-2.5, 61.5] mm, y∈[-50, 50] mm）。
    if has_texture(model, "t_gusset_floor_surface"):
        size = int(model.texture("t_gusset_floor_surface").width[0])
        yy, xx = np.indices((size, size), dtype=np.float32) / size
        # 底板中心在 x=(64-5)/2=29.5 mm，半长 32 mm -> x∈[-2.5, 61.5]；y∈[-50, 50]。
        x_mm = xx * 64.0 - 2.5
        y_mm = (0.5 - yy) * 100.0
        rgb = oxidized_steel_patch(rng, size, size)
        # 距主立板内面 (x=2.5) 与加强筋内面 (|y|=2.5) 的毫米距离，用于烘焙角根 AO 与 HAZ。
        dx = np.maximum(x_mm - 2.5, 0.0)
        dy = np.maximum(np.abs(y_mm) - 2.5, 0.0)
        dist = np.minimum(dx, dy)
        corner_r = np.hypot(dx, dy)
        haz = bell((dist - 7.5) / 5.2)
        ao = bell(corner_r / 15.0)
        sheen = 22.0 * bell((np.abs(y_mm) - 24.0) / 11.0) * bell((x_mm - 32.0) / 20.0)
        rgb -= haz[..., None] * np.array([34.0, 40.0, 44.0], dtype=np.float32)
        rgb -= ao[..., None] * np.array([38.0, 38.0, 38.0], dtype=np.float32)
        rgb += sheen[..., None]
        write_texture(model, "t_gusset_floor_surface", np.clip(rgb, 16, 245))

    # 2. 主立板 6 面立方体纹理：Face 0 (+X 面) col=顶→底 (z=70→0 mm)，row=+Y→-Y (y=+50→-50 mm)。
    if has_texture(model, "t_gusset_wall_surface"):
        size = int(model.texture("t_gusset_wall_surface").width[0])
        faces = []
        rr, cc = np.indices((size, size), dtype=np.float32) / size
        for f_idx in range(6):
            face = oxidized_steel_patch(rng, size, size)
            if f_idx == 0:
                z_mm = (1.0 - cc) * 70.0
                y_mm = (0.5 - rr) * 100.0
                dy = np.maximum(np.abs(y_mm) - 2.5, 0.0)
                dz = np.maximum(z_mm, 0.0)
                dist = np.minimum(dy, dz)
                corner_r = np.hypot(dy, dz)
                # 竖直焊缝与底部水平焊缝交汇处的角根环境遮蔽与暖褐烟熏热影响区。
                haz = bell((dist - 6.8) / 5.2)
                vert_haz = bell((dy - 5.5) / 4.2)
                ao = bell(corner_r / 17.0) + 0.62 * bell(dy / 9.5)
                sheen = 18.0 * bell((np.abs(y_mm) - 22.0) / 11.0)
                face -= haz[..., None] * np.array([34.0, 42.0, 48.0], dtype=np.float32)
                face -= vert_haz[..., None] * np.array([18.0, 30.0, 38.0], dtype=np.float32)
                face -= ao[..., None] * np.array([36.0, 36.0, 36.0], dtype=np.float32)
                face += sheen[..., None]
            faces.append(np.clip(face, 16, 245))
        write_texture(model, "t_gusset_wall_surface", np.stack(faces, axis=0))

    # 3. 中央三角加强筋 2D 纹理（通过显式 mesh texcoord 映射到 x∈[2.5, 59.5], z∈[2.5, 70.5] mm）。
    if has_texture(model, "t_gusset_fin_surface"):
        size = int(model.texture("t_gusset_fin_surface").width[0])
        vv, uu = np.indices((size, size), dtype=np.float32) / size
        # u: 0→1 对应 x=2.5→59.5 mm（主立板→底板前沿）；v: 0→1 对应 z=2.5→70.5 mm。
        dx = uu * 57.0
        dz = vv * 68.0
        rgb = oxidized_steel_patch(rng, size, size)
        dist = np.minimum(dx, dz)
        corner_r = np.hypot(dx, dz)
        haz = bell((dist - 6.8) / 5.0)
        ao = bell(corner_r / 16.0) + 0.50 * bell(dx / 9.0)
        # 加强筋斜切边沿直线 dx + 0.75 * dz = 57.0 mm，叠加真实热切割亮边反光。
        hyp_dist = np.abs(dx + 0.75 * dz - 57.0) / 1.25
        cut_edge = bell(hyp_dist / 2.2)
        rgb -= haz[..., None] * np.array([36.0, 42.0, 46.0], dtype=np.float32)
        rgb -= ao[..., None] * np.array([34.0, 34.0, 34.0], dtype=np.float32)
        rgb += cut_edge[..., None] * np.array([58.0, 52.0, 44.0], dtype=np.float32)
        write_texture(model, "t_gusset_fin_surface", np.clip(rgb, 16, 248))


def init_square_tube_textures(model: mujoco.MjModel) -> None:
    """生成方管+倒扣槽钢底座全套原生纹理：顶板氧化/HAZ、槽钢侧壁锈蚀、方管蓝褐回火带、切口与梯形焊道。"""
    rng = np.random.default_rng(20261231)

    # 1. 倒扣槽钢顶板（512×512，u→x∈[-57.5, 57.5] mm，v→-y∈[-59, 59] mm）。
    if has_texture(model, "square_base_top_surface"):
        size = int(model.texture("square_base_top_surface").width[0])
        yy, xx = np.indices((size, size), dtype=np.float32) / size - 0.5
        x_mm = xx * 115.0
        y_mm = -yy * 118.0
        rgb = oxidized_steel_patch(rng, size, size) * 0.94
        qx = np.maximum(np.abs(x_mm) - 22.5, 0.0)
        qy = np.maximum(np.abs(y_mm) - 22.5, 0.0)
        dist_wall = np.hypot(qx, qy) - 7.5
        haz = bell((dist_wall - 6.5) / 5.5)
        ao = bell(np.maximum(dist_wall, 0.0) / 6.5)
        edge_sheen = 28.0 * bell((np.abs(y_mm) - 44.0) / 11.0) * bell((x_mm - 12.0) / 36.0)
        rgb -= haz[..., None] * np.array([18.0, 24.0, 30.0], dtype=np.float32)
        rgb -= ao[..., None] * np.array([28.0, 28.0, 30.0], dtype=np.float32)
        rgb += edge_sheen[..., None] * np.array([1.06, 0.96, 0.84], dtype=np.float32)
        edge_cut = np.maximum(
            np.clip((np.abs(x_mm) - 54.5) / 3.0, 0.0, 1.0),
            np.clip((np.abs(y_mm) - 56.0) / 3.0, 0.0, 1.0),
        )
        rgb -= edge_cut[..., None] * 24.0
        write_texture(model, "square_base_top_surface", np.clip(rgb, 24, 242))

    # 2. 倒扣槽钢两侧支腿外壁与内圆角腔体（u=右外→内腔→左外，两端外立面较亮、中段内腔受遮蔽变暗）。
    if has_texture(model, "square_channel_side_surface"):
        tex = model.texture("square_channel_side_surface")
        height, width = int(tex.height[0]), int(tex.width[0])
        vv, uu = np.indices((height, width), dtype=np.float32)
        u = (uu + 0.5) / width
        v = (vv + 0.5) / height
        rgb = oxidized_steel_patch(rng, height, width) * 0.90
        # 轮廓中间区间 u∈[0.18, 0.82] 对应槽钢内腔壁与内顶，自然受环境遮蔽变暗。
        inner_mask = bell((u - 0.50) / 0.28)
        rgb *= (1.0 - 0.34 * inner_mask)[..., None]
        scuff = (
            42.0
            * bell((v - 0.84) / 0.12)
            * bell((u - 0.08) / 0.06)
            * np.clip(0.5 + 0.5 * np.sin(80.0 * (u + v)), 0.0, 1.0)
        )
        rgb += scuff[..., None]
        write_texture(model, "square_channel_side_surface", np.clip(rgb, 22, 238))

    # 3. 方管外壁（512×512）：texcoord v=0（行 0）对应方管底端焊脚 z=0，v=1 对应顶端 z=147 mm。
    if has_texture(model, "square_tube_outer_surface"):
        size = int(model.texture("square_tube_outer_surface").width[0])
        vv, uu = np.indices((size, size), dtype=np.float32) / size
        z_mm = vv * 147.0
        rgb = oxidized_steel_patch(rng, size, size) * 0.90
        fine = rng.standard_normal((size, size), dtype=np.float32)
        vert_streak = cv2.GaussianBlur(fine, (1, 25), 0, sigmaY=4.5)
        rgb += (9.0 * vert_streak)[..., None]
        # 焊脚上方真实回火热影响带：0–6 mm 深蓝黑烟熏 + 6–15 mm 钢蓝氧化带 + 15–26 mm 暖铜褐过渡带。
        soot = bell((z_mm - 3.5) / 4.8)
        temper_blue = bell((z_mm - 10.0) / 4.4)
        temper_brown = bell((z_mm - 18.5) / 5.5)
        rgb *= (1.0 - 0.55 * soot)[..., None]
        rgb = rgb * (1.0 - 0.62 * temper_blue[..., None]) + temper_blue[..., None] * np.array(
            [24.0, 74.0, 134.0], dtype=np.float32
        )
        rgb += temper_brown[..., None] * np.array([34.0, 8.0, -18.0], dtype=np.float32)
        corner_hl = 16.0 * np.maximum(np.cos(8.0 * np.pi * uu - np.pi), 0.0) ** 3
        rgb += corner_hl[..., None]
        write_texture(model, "square_tube_outer_surface", np.clip(rgb, 16, 240))

    # 4. 方管顶部 5 mm 粗糙锯切端面（暗氧化底 + 局部银灰锯切金属反光斑）。
    if has_texture(model, "square_tube_rim_surface"):
        tex = model.texture("square_tube_rim_surface")
        height, width = int(tex.height[0]), int(tex.width[0])
        vv, uu = np.indices((height, width), dtype=np.float32)
        u_rad = (uu + 0.5) / width * 2.0 * np.pi
        v = (vv + 0.5) / height
        rough = multiscale_noise(rng, height, width, ((8, 32, 18.0), (24, 96, 16.0)), 14.0)
        saw_glint = 52.0 * np.clip(np.sin(2.0 * u_rad + 0.5) * np.cos(5.0 * u_rad - 0.3), 0.0, 1.0)
        bevel = 18.0 * bell((v - 0.52) / 0.32) - 18.0 * (bell(v / 0.14) + bell((1.0 - v) / 0.14))
        val = 142.0 + rough + saw_glint + bevel
        rgb = np.stack([val * 1.04, val * 0.97, val * 0.95], axis=-1)
        write_texture(model, "square_tube_rim_surface", np.clip(rgb, 36, 240))

    # 5. 方管空心内壁（底部极暗，顶部开口处 z_mm≈147 mm 略显暗褐氧化层次）。
    if has_texture(model, "square_tube_inner_surface"):
        size = int(model.texture("square_tube_inner_surface").width[0])
        vv, _ = np.indices((size, size), dtype=np.float32) / size
        grain = multiscale_noise(rng, size, size, ((16, 16, 6.0),), 4.0)
        val = 14.0 + 40.0 * (vv**1.8) + grain
        rgb = np.stack([val * 1.08, val * 0.88, val * 0.82], axis=-1)
        write_texture(model, "square_tube_inner_surface", np.clip(rgb, 8, 96))

    # 6. 5×5 mm 梯形角焊道（1024×64，u=周长，v=底板熔合线→梯形斜面→方管熔合线）。
    if has_texture(model, "square_weld_collar_surface"):
        tex = model.texture("square_weld_collar_surface")
        height, width = int(tex.height[0]), int(tex.width[0])
        vv, uu = np.indices((height, width), dtype=np.float32)
        u = (uu + 0.5) / width
        v = (vv + 0.5) / height
        ripple = 16.0 * np.sin(2.0 * np.pi * (140.0 * u + 0.22 * np.cos(np.pi * (v - 0.5))))
        grain = multiscale_noise(rng, height, width, ((10, 72, 16.0), (24, 220, 15.0)), 12.0)
        crown = 46.0 * bell((v - 0.52) / 0.21)
        toe = 54.0 * (bell(v / 0.11) + bell((1.0 - v) / 0.11))
        delta = ripple + grain + crown - toe
        rgb = np.stack(
            [154.0 + delta * 0.88, 178.0 + delta * 1.00, 194.0 + delta * 1.08],
            axis=-1,
        )
        write_texture(model, "square_weld_collar_surface", np.clip(rgb, 20, 248))


def init_all_metal_textures(model: mujoco.MjModel) -> None:
    """按当前场景已注册的纹理名称统一初始化所有金属、焊道与工件表面纹理。"""
    init_polished_and_probe_textures(model)
    init_weld_bead_textures(model)
    init_butt_plate_texture(model)
    init_t_gusset_textures(model)
    init_square_tube_textures(model)
    init_pipe_textures(model)
