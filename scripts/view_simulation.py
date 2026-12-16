#!/usr/bin/env python3
"""打开 MuJoCo 交互窗口检查 robosuite 焊接场景。"""

import os
import time

import mujoco.viewer
import numpy as np
from common import cli

from welding_path_vla.core.config import AppConfig
from welding_path_vla.simulation import WeldingEnv
from welding_path_vla.simulation.models.steel_table import SteelTable


@cli
def main(config: AppConfig) -> None:
    """显示由配置和固定随机种子确定的场景。"""
    if os.environ.get("DISPLAY"):
        import glfw

        # Wayland 不支持 MuJoCo viewer 使用的窗口位置接口，并可能触发
        # libdecor / OpenGL 0x502 提示；桌面环境已有 XWayland，显式使用 X11。
        glfw.init_hint(glfw.PLATFORM, glfw.PLATFORM_X11)

    simulation = WeldingEnv(config, seed=0, camera_observations=False)
    simulation.randomize_workpiece(np.random.default_rng(0))
    table = SteelTable(simulation.mj_model) if config.scene.pipe_top_calibrated else None
    scene = mujoco.MjvScene(simulation.mj_model, maxgeom=1)
    with mujoco.viewer.launch_passive(simulation.mj_model, simulation.mj_data) as viewer:
        viewer.opt.geomgroup[0] = 0
        viewer.opt.sitegroup[5] = 0
        while viewer.is_running():
            if table is not None:
                # 兼容自由观察和固定相机。只在光心或场景变化时上传纹理。
                with viewer.lock():
                    mujoco.mjv_updateCamera(
                        simulation.mj_model, simulation.mj_data, viewer.cam, scene
                    )
                    eye = (scene.camera[0].pos + scene.camera[1].pos) / 2
                    changed = table.update(simulation.mj_data, eye)
                if changed:
                    viewer.update_texture(table.texture_id)
            viewer.sync()
            time.sleep(0.02)
    simulation.close()


if __name__ == "__main__":
    main()
