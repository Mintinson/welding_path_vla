"""管口工位的拉丝不锈钢光学工作台。高光与投影按观察点在桌面坐标中实时求解。"""

import cv2
import mujoco
import numpy as np

from welding_path_vla.simulation.models.workpieces import WORKPIECE_SPECS


class SteelTable:
    """共享固定拉丝磨痕与 25 mm 孔阵，在每个视角渲染前更新桌面高光与半影。"""

    # 由 v3 双相机联合平差标定的世界系 25 mm 孔阵相位，单位为米。
    HOLE_PHASE_WORLD_M = (-0.00023, -0.00143)

    def __init__(self, model: mujoco.MjModel) -> None:
        """按台面尺寸与世界原点生成拉丝孔阵纹理，光照单独在低分辨率网格上计算。"""
        table = model.geom("table")
        self.half = table.size.astype(np.float32)
        table_body_pos = model.body("table_frame").pos.astype(np.float32)
        texture = model.texture("fixture_grid")
        self.texture_id = texture.id
        width, height = int(texture.width[0]), int(texture.height[0])
        start = int(model.tex_adr[texture.id])
        self.pixels = model.tex_data[start : start + 3 * width * height].reshape(height, width, 3)
        # MuJoCo 箱体顶面的 UV 分别沿局部 +X 和 -Y 方向。
        x = ((np.arange(width, dtype=np.float32) + 0.5) / width - 0.5) * 2.0 * self.half[0]
        y = (0.5 - (np.arange(height, dtype=np.float32) + 0.5) / height) * 2.0 * self.half[1]
        self.surface = self.brushed_steel(
            x + table_body_pos[0],
            (y + table_body_pos[1])[:, None],
            self.HOLE_PHASE_WORLD_M,
        )
        self.x = x.reshape(-1, 4).mean(axis=1)
        self.y = y.reshape(-1, 4).mean(axis=1)[:, None]
        self.scale = len(self.x) / (2.0 * self.half[0])
        plate_name = next(
            (
                spec.table_shadow_geom
                for spec in WORKPIECE_SPECS.values()
                if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, spec.table_shadow_geom) >= 0
            ),
            "pipe_base_plate_visual",
        )
        self.plate_geom_name = plate_name
        self.plate = model.geom(plate_name).size[:2]
        self.light_scale = 1.0
        # 实拍不锈钢台面在车间中性冷白光下呈微冷银灰色调。
        self.tint = np.array([0.975, 0.990, 1.005], dtype=np.float32)
        self.has_pendant = True
        self.last_view = np.empty(0)

    def set_lighting_variation(self, scale: float, tint: np.ndarray, has_pendant: bool = True):
        """按当前回合的轻微光照与环境扰动同步调整台面反光强弱与色温。"""
        self.light_scale = float(scale)
        base_tint = np.array([0.975, 0.990, 1.005], dtype=np.float32)
        self.tint = base_tint * np.asarray(tint, dtype=np.float32).reshape(3)
        self.has_pendant = bool(has_pendant)
        self.last_view = np.empty(0)

    @staticmethod
    def brushed_steel(
        x_world: np.ndarray,
        y_world: np.ndarray,
        hole_phase: tuple[float, float],
    ) -> np.ndarray:
        """叠加沿 Y 轴的拉丝纹、局部氧化与 25 mm 间距 M6 螺纹孔暗壁和亮倒角。"""
        rng = np.random.default_rng(20261225)
        shape = (len(y_world), len(x_world))
        grain = rng.standard_normal(shape, dtype=np.float32)
        brushed = cv2.GaussianBlur(grain, (1, 29), 0, sigmaY=5.0)
        oxide = cv2.resize(
            rng.standard_normal((60, 40), dtype=np.float32),
            shape[::-1],
            interpolation=cv2.INTER_CUBIC,
        )
        finish = 198.0 + 7.5 * grain + 13.0 * brushed + 3.5 * oxide
        dx = (x_world - hole_phase[0] + 0.0125) % 0.025 - 0.0125
        dy = (y_world - hole_phase[1] + 0.0125) % 0.025 - 0.0125
        radius = np.hypot(dx, dy)
        # 孔沿金属倒角亮边，略偏亮以还原实拍不锈钢孔口高光。
        finish += np.exp(-(((radius - 0.0031) / 0.00055) ** 2)) * (28.0 + 16000.0 * dx)
        pixel_step = float(abs(x_world[1] - x_world[0]))
        coverage = np.clip((0.00295 - radius) / pixel_step, 0.0, 1.0)
        finish += coverage * (22.0 + 5.0 * grain + 4800.0 * dx - finish)
        return np.clip(finish, 5, 255).astype(np.uint8)

    def lighting(self, camera: np.ndarray, origin: np.ndarray) -> np.ndarray:
        """按观察点实时求解不锈钢工作台的左右双灯带反光、中央暗谷与远端衰减。"""
        factor = 1.7 / max(float(camera[2]), 0.03)
        x = self.x + (self.x - camera[0]) * factor + origin[0]
        y = self.y + (self.y - camera[1]) * factor + origin[1]

        def strip(distance: np.ndarray, width: np.ndarray) -> np.ndarray:
            """锐利与宽瓣叠加的拉丝不锈钢顶灯高光带。"""
            return 74.0 * np.exp(-((distance / width) ** 2)) + 40.0 * np.exp(
                -((distance / (4.2 * width)) ** 2)
            )

        # 全局相机位于高处 (camera[2] ≈ 0.83 m)，腕部相机位于近处 (camera[2] ≈ 0.08–0.32 m)。
        is_global = float(np.clip((camera[2] - 0.35) / 0.35, 0.0, 1.0))
        tilt = float(np.clip((camera[2] - 0.18) / 0.62, 0.0, 1.0))

        # 镜像反射灯带（强化左右两段不均匀反射，保留台面中段暗区）。
        along = 1.08 * np.exp(-(((y + 0.92) / 0.42) ** 2)) + 1.05 * np.exp(
            -(((y - 0.58) / 0.44) ** 2)
        )
        main = x + 0.44 - 0.08 * tilt + 0.016 * y
        light = (0.18 + 0.82 * along) * strip(main, 0.078 + 0.020 * np.abs(y))
        far = np.maximum(y, 0.0)
        light += strip(x - 0.62 - 0.025 * far**2, 0.110 + 0.020 * far**2) / (1.0 + 0.03 * y**2)
        light += (
            0.55
            * np.exp(-(((y - 0.5) / 1.5) ** 2))
            * strip(x - 2.22 - 0.072 * far**2, 0.150 + 0.052 * far)
        )

        # 全局视角下增强前景左右两段条形灯光反射、压低中央暗槽与台面远端亮度。
        table_x = self.x[None, :]
        table_y = self.y
        band_x = np.exp(-(((table_x - 0.24 + 0.025 * table_y) / 0.085) ** 2))
        two_lobes = np.exp(-(((table_y + 0.30) / 0.18) ** 2)) + 1.05 * np.exp(
            -(((table_y - 0.26) / 0.20) ** 2)
        )
        center_dip = (
            16.0 * np.exp(-((table_y / 0.18) ** 2)) * np.exp(-(((table_x - 0.10) / 0.24) ** 2))
        )
        far_dip = 26.0 * np.exp(-(((table_x + 0.26) / 0.16) ** 2))
        global_sculpt = is_global * (36.0 * band_x * two_lobes - center_dip - far_dip)

        # 腕部视角略微抬升漫反射基底，补偿近距离机臂遮挡与低角度反射衰减。
        wrist_boost = (1.0 - is_global) * 16.0
        diffuse = 132.0 + 6.0 * tilt + 16.0 * self.x + wrist_boost
        return np.clip((diffuse + light + global_sculpt) * self.light_scale, 35.0, 310.0)

    def update(self, data: mujoco.MjData, eye: np.ndarray) -> bool:
        """更新桌面材质，返回是否需要向渲染上下文上传纹理。

        Args:
            data: 已完成运动学更新的场景状态。
            eye: 相机光心的世界坐标，单位为米。
        """
        view = np.concatenate(
            (
                eye,
                data.qpos,
                data.body("workpiece").xpos,
                data.body("workpiece").xquat,
                data.geom("table").xpos,
                np.array([self.light_scale, float(self.has_pendant), *self.tint]),
            )
        )
        if np.array_equal(view, self.last_view):
            return False
        self.last_view = view
        origin = data.geom("table").xpos.copy()
        origin[2] += self.half[2]
        illumination = self.lighting((eye - origin).astype(np.float32), origin.astype(np.float32))
        shadow = np.zeros_like(illumination)

        def pixel(point: np.ndarray) -> tuple[int, int]:
            """将世界坐标投影为低分辨率纹理中的列、行。"""
            px, py = point[:2] - origin[:2]
            return round((px + self.half[0]) * self.scale), round((self.half[1] - py) * self.scale)

        def penumbra(radius: float) -> np.ndarray:
            """在较粗网格上计算大面积顶光半影，半径以米为单位。"""
            small = cv2.resize(shadow, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            soft = cv2.GaussianBlur(small, (0, 0), radius * self.scale / 4.0)
            return cv2.resize(soft, shadow.shape[::-1])

        # 大面积顶光在台面留下的机械臂柔和半影。
        shoulder, elbow, wrist, flange = [
            pixel(data.body(f"elfin_link{i}").xpos) for i in (1, 3, 5, 6)
        ]
        cv2.line(shadow, shoulder, elbow, 36, round(0.15 * self.scale))
        cv2.line(shadow, elbow, wrist, 38, round(0.13 * self.scale))
        cv2.line(shadow, flange, pixel(data.site("tcp").xpos), 16, round(0.055 * self.scale))
        cv2.circle(shadow, wrist, round(0.08 * self.scale), 46, -1)
        illumination *= 1.0 - penumbra(0.048) / 148.0

        # 镜像视点下连杆遮挡顶光形成的柔和倒影。
        shadow.fill(0)
        camera_height = max(float(eye[2] - origin[2]), 0.03)
        previous = shoulder
        for joint in (1, 3, 5):
            position = data.body(f"elfin_link{joint}").xpos
            height = float(position[2] - origin[2])
            projected = position + (eye - position) * height / (camera_height + height)
            point = pixel(projected)
            cv2.line(shadow, previous, point, 1, round(0.105 * self.scale))
            previous = point
        illumination *= 1.0 - 0.36 * penumbra(0.055)

        # 贴近台面的工件底板、机械臂底座、全局支架底座与可选示教器的接触暗影。
        shadow.fill(0)
        plate_geom = data.geom(self.plate_geom_name)
        pa, pb = float(self.plate[0]), float(self.plate[1])
        plate_corners = (
            np.array([[pa, pb], [pa, -pb], [-pa, -pb], [-pa, pb]])
            @ plate_geom.xmat.reshape(3, 3)[:2, :2].T
        )
        plate_poly = np.array(
            [pixel(plate_geom.xpos[:2] + p) for p in plate_corners],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(shadow, plate_poly, 1)
        footprints = [
            ("robot_mount", 0.087, 0.087),
            ("global_camera_base", 0.0765, 0.0625),
        ]
        if self.has_pendant:
            footprints.append(("teach_pendant", 0.112, 0.067))
        for name, a, b in footprints:
            body = data.body(name)
            corners = (
                np.array([[a, b], [a, -b], [-a, -b], [-a, b]]) @ body.xmat.reshape(3, 3)[:2, :2].T
            )
            poly = np.array([pixel(body.xpos[:2] + p) for p in corners], dtype=np.int32)
            cv2.fillConvexPoly(shadow, poly, 1)
        illumination *= 1.0 - 0.50 * cv2.GaussianBlur(shadow, (0, 0), 0.015 * self.scale)

        intensity = cv2.resize(illumination, self.surface.shape[::-1])
        gray = cv2.multiply(self.surface, intensity, scale=1.0 / 212.0, dtype=cv2.CV_8U)
        rgb = np.clip(gray[..., None].astype(np.float32) * self.tint[None, None, :], 0, 255).astype(
            np.uint8
        )
        self.pixels[:] = rgb
        return True
