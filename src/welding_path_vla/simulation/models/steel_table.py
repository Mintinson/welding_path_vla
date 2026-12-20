"""管口工位的拉丝金属工作台。高光按观察点在桌面坐标中求解。"""

import cv2
import mujoco
import numpy as np


class SteelTable:
    """共享固定磨痕和孔阵，在每个视角渲染前更新桌面材质。"""

    def __init__(self, model: mujoco.MjModel) -> None:
        """按台面实际尺寸生成纹理，光照单独在低分辨率网格上计算。"""
        table = model.geom("table")
        self.half = table.size.astype(np.float32)
        texture = model.texture("fixture_grid")
        self.texture_id = texture.id
        width, height = int(texture.width[0]), int(texture.height[0])
        start = int(model.tex_adr[texture.id])
        self.pixels = model.tex_data[start : start + 3 * width * height].reshape(height, width, 3)
        # MuJoCo 箱体顶面的 UV 分别沿局部 +X 和 -Y 方向。
        x = ((np.arange(width, dtype=np.float32) + 0.5) / width - 0.5) * 2 * self.half[0]
        y = (0.5 - (np.arange(height, dtype=np.float32) + 0.5) / height) * 2 * self.half[1]
        self.surface = self.brushed_steel(x, y[:, None])
        self.x = x.reshape(-1, 4).mean(axis=1)
        self.y = y.reshape(-1, 4).mean(axis=1)[:, None]
        self.scale = len(self.x) / (2 * self.half[0])
        self.plate = model.geom("pipe_base_plate_visual").size[:2]
        self.last_view = np.empty(0)

    @staticmethod
    def brushed_steel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """叠加沿 Y 轴的磨削纹、局部氧化和定位孔的暗壁与亮倒角。"""
        rng = np.random.default_rng(20261021)
        shape = (len(y), len(x))
        grain = rng.standard_normal(shape, dtype=np.float32)
        brushed = cv2.GaussianBlur(grain, (1, 29), 0, sigmaY=5)
        oxide = cv2.resize(
            rng.standard_normal((60, 40), dtype=np.float32),
            shape[::-1],
            interpolation=cv2.INTER_CUBIC,
        )
        finish = 212 + 7 * grain + 12 * brushed + 2.5 * oxide
        # 25 mm 孔距。孔阵相位由实拍孔中心反投影到桌面拟合。
        dx = (x - 0.003 + 0.0125) % 0.025 - 0.0125
        dy = (y + 0.002 + 0.0125) % 0.025 - 0.0125
        radius = np.hypot(dx, dy)
        finish += np.exp(-(((radius - 0.0029) / 0.00052) ** 2)) * (28 + 16500 * dx)
        # 孔沿做亚像素覆盖率混合，避免腕相机近距离看到锯齿。
        coverage = np.clip((0.00285 - radius) / (x[1] - x[0]), 0, 1)
        finish += coverage * (28 + 5 * grain + 4800 * dx - finish)
        return np.clip(finish, 5, 255).astype(np.uint8)

    def lighting(self, camera: np.ndarray, origin: np.ndarray) -> np.ndarray:
        """用镜像相机至桌面点的射线求顶灯交点，近似粗糙表面的反射光瓣。"""
        # 距离为米。假设灯距台面 1.7 m，按两路实拍反投影的亮区拟合灯排。
        factor = 1.7 / max(camera[2], 0.03)
        x = self.x + (self.x - camera[0]) * factor + origin[0]
        y = self.y + (self.y - camera[1]) * factor + origin[1]

        # 第一排有两块发光区。中间连续灯带的高光在掠射角下变宽，
        # 由腕部亮区沿 Y 的截面估计光瓣宽度和峰值位置。
        def strip(distance: np.ndarray, width: np.ndarray) -> np.ndarray:
            """窄镜面亮带叠加磨削面产生的宽光晕。"""
            return 74 * np.exp(-((distance / width) ** 2)) + 48 * np.exp(
                -((distance / (4.3 * width)) ** 2)
            )

        along = np.exp(-(((y + 1.0) / 0.39) ** 2)) + np.exp(-(((y - 0.60) / 0.45) ** 2))
        # 不同入射角下出现小幅偏移，用两台相机测得的第一排光心插值。
        tilt = np.clip((camera[2] - 0.18) / 0.60, 0, 1)
        main = x + 0.46 - 0.11 * tilt + 0.018 * y
        light = (0.21 + 0.79 * along) * strip(main, 0.058 + 0.018 * abs(y))
        far = np.maximum(y, 0)
        light += strip(x - 0.57 - 0.029 * far**2, 0.088 + 0.019 * far**2) / (1 + 0.03 * y**2)
        light += (
            0.71
            * np.exp(-(((y - 0.5) / 1.5) ** 2))
            * strip(x - 2.22 - 0.072 * far**2, 0.125 + 0.047 * far)
        )
        # 远处桌面反射的环境光略弱。小角度观察时散射背景随视角变化。
        diffuse = 137 + 5 * tilt + 18 * self.x
        return diffuse + light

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
            x, y = point[:2] - origin[:2]
            return round((x + self.half[0]) * self.scale), round((self.half[1] - y) * self.scale)

        def penumbra(radius: float) -> np.ndarray:
            """在较粗网格上计算大面积顶光半影，半径以米为单位。"""
            small = cv2.resize(shadow, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
            soft = cv2.GaussianBlur(small, (0, 0), radius * self.scale / 4)
            return cv2.resize(soft, shadow.shape[::-1])

        # 大面积顶光造成的半影。各段随关节运动，保留靠近台面的接触暗部。
        shoulder, elbow, wrist, flange = [
            pixel(data.body(f"elfin_link{i}").xpos) for i in (1, 3, 5, 6)
        ]
        cv2.line(shadow, shoulder, elbow, 36, round(0.15 * self.scale))
        cv2.line(shadow, elbow, wrist, 38, round(0.13 * self.scale))
        cv2.line(shadow, flange, pixel(data.site("tcp").xpos), 19, round(0.065 * self.scale))
        cv2.circle(shadow, wrist, round(0.08 * self.scale), 48, -1)
        cv2.rectangle(
            shadow,
            pixel(data.body("laptop").xpos + np.array([-0.22, 0, 0])),
            pixel(data.body("laptop").xpos + np.array([0.22, 0.13, 0])),
            57,
            -1,
        )
        illumination *= 1 - penumbra(0.046) / 152
        # 镜像视点下，立柱和两段连杆会遮挡部分顶光。近处的连杆倒影较清晰。
        shadow.fill(0)
        camera_height = max(eye[2] - origin[2], 0.03)
        previous = shoulder
        for joint in (1, 3, 5):
            position = data.body(f"elfin_link{joint}").xpos
            height = position[2] - origin[2]
            projected = position + (eye - position) * height / (camera_height + height)
            point = pixel(projected)
            cv2.line(shadow, previous, point, 1, round(0.106 * self.scale))
            previous = point
        illumination *= 1 - 0.39 * penumbra(0.055)
        shadow.fill(0)
        # 靠近台面的方板、底座和电子设备遮挡周围入射光。
        for name, a, b in (
            ("workpiece", *self.plate),
            ("robot_mount", 0.085, 0.085),
            ("teach_pendant", 0.112, 0.067),
            ("laptop", 0.22, 0.085),
        ):
            body = data.body(name)
            corners = (
                np.array([[a, b], [a, -b], [-a, -b], [-a, b]]) @ body.xmat.reshape(3, 3)[:2, :2].T
            )
            poly = np.array([pixel(body.xpos[:2] + p) for p in corners], dtype=np.int32)
            cv2.fillConvexPoly(shadow, poly, 1)
        illumination *= 1 - 0.52 * cv2.GaussianBlur(shadow, (0, 0), 0.014 * self.scale)
        intensity = cv2.resize(illumination, self.surface.shape[::-1])
        gray = cv2.multiply(self.surface, intensity, scale=1 / 212, dtype=cv2.CV_8U)
        cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB, dst=self.pixels)
        return True
