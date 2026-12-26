"""校验 600 Hz 双相机独立延迟、真实相机光学成像后处理与三任务原生 MuJoCo 视觉升级。"""

from copy import deepcopy

import mujoco
import numpy as np
import pytest

from welding_path_vla.core.config import AppConfig
from welding_path_vla.simulation import WeldingEnv
from welding_path_vla.simulation.camera_effects import CameraDelayModel, CameraEffects
from welding_path_vla.simulation.models import FLANGE, TCP, WRIST_CABLE_SEGMENTS


def test_camera_delay_600hz_exact_backtracking() -> None:
    """600 Hz 延迟回溯应精确复现历史帧图像，同时保持主仿真状态与实时 TCP 零滞后。"""
    base = AppConfig.load("configs/pipe_top.yaml")
    base.camera.effects_enabled = False

    # 1. 零延迟对照环境，逐帧记录精确同步的 global 与 wrist 图像。
    sync_cfg = deepcopy(base)
    sync_cfg.camera.global_delay_ms_range = [0.0, 0.0]
    sync_cfg.camera.wrist_delay_ms_range = [0.0, 0.0]

    # 2. 固定延迟环境：global 滞后 50 ms（1 个 20 Hz 步），wrist 滞后 20 ms（12 个 600 Hz 步）。
    delay_cfg = deepcopy(base)
    delay_cfg.camera.global_delay_ms_range = [50.0, 50.0]
    delay_cfg.camera.wrist_delay_ms_range = [20.0, 20.0]

    env_sync = WeldingEnv(sync_cfg, seed=7, camera_observations=True, ignore_done=True)
    env_delay = WeldingEnv(delay_cfg, seed=7, camera_observations=True, ignore_done=True)
    try:
        obs_sync_prev = env_sync.observe()
        env_delay.observe()
        start_pose = env_sync.tcp_pose()

        for step_idx in range(1, 4):
            target = np.r_[
                start_pose.position + np.array([0.008 * step_idx, 0.006 * step_idx, 0.0]),
                start_pose.quaternion_wxyz,
            ]
            obs_sync, _, _, _ = env_sync.step(target)
            obs_delay, _, _, _ = env_delay.step(target)

            # 物理状态与 live TCP 必须与零延迟环境完全一致（误差 < 1e-9 m）。
            np.testing.assert_allclose(
                obs_delay["tcp_position"], env_delay.tcp_pose().position, atol=1e-9
            )
            np.testing.assert_allclose(
                env_delay.tcp_pose().position, env_sync.tcp_pose().position, atol=1e-9
            )
            assert env_delay.last_camera_delays_ms["global"] == pytest.approx(50.0, abs=1e-6)
            assert env_delay.last_camera_delays_ms["wrist"] == pytest.approx(20.0, abs=1e-6)

            # 50 ms 滞后的 global 帧应与上一策略步的零延迟 global 帧像素级一致。
            diff_prev = float(
                np.abs(
                    obs_delay["global_image"].astype(float)
                    - obs_sync_prev["global_image"].astype(float)
                ).mean()
            )
            diff_curr = float(
                np.abs(
                    obs_delay["global_image"].astype(float) - obs_sync["global_image"].astype(float)
                ).mean()
            )
            assert diff_prev < 0.05
            assert diff_curr > 0.25

            # 20 ms 滞后的 wrist 帧位于上一帧与当前帧之间（亚策略步 600 Hz 分辨率）。
            w_diff_prev = float(
                np.abs(
                    obs_delay["wrist_image"].astype(float)
                    - obs_sync_prev["wrist_image"].astype(float)
                ).mean()
            )
            w_diff_curr = float(
                np.abs(
                    obs_delay["wrist_image"].astype(float) - obs_sync["wrist_image"].astype(float)
                ).mean()
            )
            assert w_diff_prev > 0.25
            assert w_diff_curr > 0.25
            obs_sync_prev = obs_sync
    finally:
        env_sync.close()
        env_delay.close()


@pytest.mark.parametrize(
    "cfg_path",
    [
        "configs/pipe_top.yaml",
        "configs/path_plate.yaml",
        "configs/trihedral_vertical_v3.yaml",
        "configs/square_v3.yaml",
    ],
)
def test_v3_configs_delay_distributions_and_native_assets(cfg_path: str) -> None:
    """三套 v3 配置应启用实测延迟范围、光学成像，且 3D 线缆零碰撞、TCP 与原生纹理完整。"""
    cfg = AppConfig.load(cfg_path)
    assert cfg.camera.effects_enabled is True
    assert cfg.camera.global_delay_ms_range == [30.0, 62.0]
    assert cfg.camera.wrist_delay_ms_range == [10.0, 30.0]

    # 校验 40 回合延迟分布落在实测范围且均值对齐 D435i (~46 ms) 与 Gemini 305 (~20 ms)。
    delay_model = CameraDelayModel(cfg)
    g_vals, w_vals = [], []
    for ep in range(40):
        delay_model.reset(np.random.default_rng(500 + ep))
        for k in range(80):
            g_vals.append(delay_model.sample_delay("global", k * 0.05)[1])
            w_vals.append(delay_model.sample_delay("wrist", k * 0.05)[1])
    assert min(g_vals) >= 30.0 and max(g_vals) <= 62.0
    assert 43.0 <= float(np.mean(g_vals)) <= 49.0
    assert min(w_vals) >= 10.0 and max(w_vals) <= 30.0
    assert 17.0 <= float(np.mean(w_vals)) <= 23.0

    # 校验原生 3D 线缆非碰撞、随动更新、TCP 精确不变以及程序化纹理非空。
    env = WeldingEnv(cfg, seed=11, camera_observations=False, ignore_done=True)
    try:
        np.testing.assert_allclose(env.mj_model.site("tcp").pos, TCP, atol=1e-6)
        assert float(TCP[2] - FLANGE[2]) == pytest.approx(0.113804, abs=1e-6)

        cable_names = [f"wrist_cable_seg_{i:02d}" for i in range(WRIST_CABLE_SEGMENTS)] + [
            "wrist_cable_boot",
            "wrist_cable_ferrite",
        ]
        for cname in cable_names:
            gid = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_GEOM, cname)
            assert gid >= 0
            assert int(env.mj_model.geom_contype[gid]) == 0
            assert int(env.mj_model.geom_conaffinity[gid]) == 0
            assert int(env.mj_model.geom_group[gid]) == 1

        seg0_before = env.mj_data.geom("wrist_cable_seg_00").xpos.copy()
        q_shifted = env.state().joint_position + np.radians([10.0, -5.0, 5.0, 0.0, 0.0, 0.0])
        env.set_joint_position(q_shifted)
        seg0_after = env.mj_data.geom("wrist_cable_seg_00").xpos.copy()
        anchor_after = env.mj_data.site("wrist_cable_anchor").xpos.copy()
        assert float(np.linalg.norm(seg0_after - seg0_before)) > 0.02
        assert float(np.linalg.norm(seg0_after - anchor_after)) < 0.03

        # 探针与工件原生程序化纹理均须写入非均匀像素数据。
        required_textures = ["polished", "probe_stainless", "probe_brass", "probe_needle"]
        if cfg.workpiece.kind == "pipe_on_plate":
            required_textures += ["plate_finish", "pipe_rust", "pipe_rim_surface", "pipe_foot_weld"]
        elif cfg.workpiece.kind == "flat_butt_plate":
            required_textures += ["butt_plate_surface", "weld_bead_bright"]
        elif cfg.workpiece.kind == "t_gusset_corner":
            required_textures += [
                "t_gusset_floor_surface",
                "t_gusset_wall_surface",
                "t_gusset_fin_surface",
                "weld_bead_bright",
                "weld_bead_shadow",
            ]
        elif cfg.workpiece.kind == "square_tube_channel":
            required_textures += [
                "square_base_top_surface",
                "square_channel_side_surface",
                "square_tube_outer_surface",
                "square_tube_rim_surface",
                "square_tube_inner_surface",
                "square_weld_collar_surface",
            ]
        for tname in required_textures:
            tid = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_TEXTURE, tname)
            assert tid >= 0
            adr = int(env.mj_model.tex_adr[tid])
            width = int(env.mj_model.tex_width[tid])
            height = int(env.mj_model.tex_height[tid])
            nbytes = 3 * width * height
            assert float(np.std(env.mj_model.tex_data[adr : adr + nbytes])) > 3.0
    finally:
        env.close()


def test_camera_effects_led_bloom_and_reproducibility() -> None:
    """相机成像后处理应严格可复现、保留图像尺寸，且仅对青绿 LED 环触发泛光。"""
    cfg = AppConfig.load("configs/pipe_top.yaml")
    eff_a = CameraEffects(cfg)
    eff_b = CameraEffects(cfg)
    eff_a.randomize(np.random.default_rng(99))
    eff_b.randomize(np.random.default_rng(99))

    # 构造含青绿状态 LED（左）与暗橄榄绿控制箱（右）的测试图像。
    canvas = np.full((480, 640, 3), 120, dtype=np.uint8)
    canvas[200:206, 150:170] = [45, 240, 165]  # 腕部青绿 LED
    canvas[200:220, 450:490] = [52, 92, 32]  # 后方暗橄榄绿控制箱

    out_a = eff_a.apply(canvas, "global")
    out_b = eff_b.apply(canvas, "global")
    assert out_a.shape == (480, 640, 3) and out_a.dtype == np.uint8
    np.testing.assert_array_equal(out_a, out_b)

    # LED 周围 4 px 处绿色通道应出现明显泛光，而暗绿控制箱外围无泛光。
    led_halo_g = float(out_a[196, 160, 1]) - float(out_a[196, 160, 0])
    box_halo_g = float(out_a[196, 470, 1]) - float(out_a[196, 470, 0])
    assert led_halo_g > 15.0
    assert abs(box_halo_g) < 6.0
