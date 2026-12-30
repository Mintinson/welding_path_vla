"""验证 ReadCmdPos 解析、互相关/FOPDT 伺服滞后辨识与八字入口脚本。"""

from __future__ import annotations

import json
import sys
from importlib import import_module
from pathlib import Path
from threading import Lock
from time import perf_counter, sleep

import numpy as np
import pytest

from welding_path_vla.core.config import SceneConfig
from welding_path_vla.robot.cps_reader import CPSStateReader
from welding_path_vla.robot.cps_servo import CPSServo, RolloutServo
from welding_path_vla.robot.latency_id import (
    estimate_time_lag,
    fit_first_order_dynamics,
    simulate_first_order,
)


def load_latency_script():
    """加载 scripts/identify_servo_latency.py 模块。"""
    scripts_dir = str(Path("scripts").resolve())
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    return import_module("identify_servo_latency")


class FakeLatencyCPS:
    """模拟带控制器纯滞后与一阶机械响应的华沿 CPS 接口。

    Attributes:
        start_pose: Base 系初始 TCP 位姿（mm, deg）。
        tcp: 控制器当前激活的工具坐标系参数（mm, deg）。
        ctrl_delay_s: 控制器缓冲纯滞后时间（秒），对应 ``p_interp -> p_cmd``。
        mech_tau_s: 伺服与机械一阶惯性时间常数（秒），对应 ``p_cmd -> p_act``。
        cmd_offset_mm: 注入到 ``ReadCmdPos`` X 轴的静态坐标偏差（mm），用于核验告警。
    """

    def __init__(
        self,
        start_pose: list[float] | None = None,
        *,
        ctrl_delay_s: float = 0.05,
        mech_tau_s: float = 0.04,
        rot_mech_tau_s: float | None = None,
        cmd_offset_mm: float = 0.0,
    ) -> None:
        self.start_pose = np.asarray(
            start_pose or [-50.0, 400.0, 220.0, 180.0, 0.0, 0.0], dtype=np.float64
        )
        self.tcp = [1.242, 0.833, 113.804, 0.0, 0.0, -158.159]
        self.ctrl_delay_s = float(ctrl_delay_s)
        self.mech_tau_s = float(mech_tau_s)
        self.rot_mech_tau_s = float(mech_tau_s if rot_mech_tau_s is None else rot_mech_tau_s)
        self.cmd_offset_mm = float(cmd_offset_mm)
        self.lock = Lock()
        self.push_history: list[tuple[float, np.ndarray]] = []
        self.start_servo_calls: list[tuple[float, float]] = []
        self.stop_calls = 0
        self.last_filter_t = perf_counter()
        self.act_pose = self.start_pose.copy()

    def HRIF_Connect(self, box: int, host: str, port: int) -> int:
        return 0

    def HRIF_DisConnect(self, box: int) -> int:
        return 0

    def HRIF_ReadVersion(self, box: int, robot: int, result: list[str]) -> int:
        result.extend(
            ["HR6.5.20", "CPS_6.5.20", "CTRL_6.5.20", "BOX_V6", "B1", "B2", "ALG_V6", "FW_V6"]
        )
        return 0

    def HRIF_StartServo(self, box: int, robot: int, servo_time: float, lookahead: float) -> int:
        with self.lock:
            self.start_servo_calls.append((servo_time, lookahead))
            self.last_filter_t = perf_counter()
        return 0

    def HRIF_GrpStop(self, box: int, robot: int) -> int:
        with self.lock:
            self.stop_calls += 1
        return 0

    def HRIF_PushServoP(
        self,
        box: int,
        robot: int,
        pose: list[float],
        tcp: np.ndarray,
        ucs: list[float],
    ) -> int:
        now = perf_counter()
        with self.lock:
            self.advance_act(now)
            self.push_history.append((now, np.asarray(pose, dtype=np.float64).copy()))
        return 0

    def sample_cmd_pose(self, query_time: float) -> np.ndarray:
        """按控制器纯滞后查询 ``t - ctrl_delay_s`` 时刻的命令位姿。"""
        if not self.push_history:
            return self.start_pose.copy()
        target_t = query_time - self.ctrl_delay_s
        if target_t <= self.push_history[0][0]:
            return self.start_pose.copy()
        for idx in range(len(self.push_history) - 1, -1, -1):
            t_cur, pose_cur = self.push_history[idx]
            if t_cur <= target_t:
                if idx + 1 < len(self.push_history):
                    t_nxt, pose_nxt = self.push_history[idx + 1]
                    if t_nxt > t_cur:
                        alpha = (target_t - t_cur) / (t_nxt - t_cur)
                        return pose_cur + alpha * (pose_nxt - pose_cur)
                return pose_cur.copy()
        return self.start_pose.copy()

    def advance_act(self, now: float) -> None:
        """以 2 ms 子步对位置与姿态分别做精确一阶惯性积分，支持平动与姿态不同滞后。"""
        if now <= self.last_filter_t:
            return
        t_cur = self.last_filter_t
        while t_cur < now:
            step = min(0.002, now - t_cur)
            t_cur += step
            cmd = self.sample_cmd_pose(t_cur)
            if self.mech_tau_s <= 1e-6:
                self.act_pose[:3] = cmd[:3]
            else:
                decay_pos = float(np.exp(-step / self.mech_tau_s))
                self.act_pose[:3] = decay_pos * self.act_pose[:3] + (1.0 - decay_pos) * cmd[:3]
            if self.rot_mech_tau_s <= 1e-6:
                self.act_pose[3:] = cmd[3:]
            else:
                decay_rot = float(np.exp(-step / self.rot_mech_tau_s))
                self.act_pose[3:] = decay_rot * self.act_pose[3:] + (1.0 - decay_rot) * cmd[3:]
        self.last_filter_t = now

    def joints_from_pose(self, pose: np.ndarray) -> np.ndarray:
        """构造与空间位移单调相关的模拟关节角（度），用于校验关节空间滞后。"""
        delta = pose[:3] - self.start_pose[:3]
        return np.array(
            [90.0 + 0.1 * delta[0], 0.1 * delta[1], 90.0 + 0.1 * delta[2], 0.0, 90.0, 25.0],
            dtype=np.float64,
        )

    def HRIF_ReadCmdJointPos(self, box: int, robot: int, result: list[str]) -> int:
        now = perf_counter()
        with self.lock:
            cmd = self.sample_cmd_pose(now)
        joints = self.joints_from_pose(cmd)
        shifted = cmd.copy()
        shifted[0] += self.cmd_offset_mm
        result.extend(f"{value:.6f}" for value in np.r_[joints, shifted])
        return 0

    def HRIF_ReadActPos(self, box: int, robot: int, result: list[str]) -> int:
        now = perf_counter()
        with self.lock:
            self.advance_act(now)
            act = self.act_pose.copy()
        joints = self.joints_from_pose(act)
        result.extend(f"{value:.6f}" for value in np.r_[joints, act, self.tcp, np.zeros(6)])
        return 0


def test_cps_reader_read_command_parses_12_floats_to_world():
    """read_command 应通过 HRIF_ReadCmdJointPos 解析全部 12 维命令位姿并转换到世界系。"""

    class SingleResponseCPS:
        def __init__(self, payload: list[str]) -> None:
            self.payload = payload
            self.called_joint_cmd = False

        def HRIF_ReadCmdJointPos(self, box: int, robot: int, result: list[str]) -> int:
            self.called_joint_cmd = True
            result.extend(self.payload)
            return 0

        def HRIF_ReadCmdTcpPos(self, *args, **kwargs):
            raise AssertionError("不得调用存在删段缺陷的官方 HRIF_ReadCmdTcpPos")

    scene = SceneConfig(robot_base_position_m=[0.1, -0.2, 0.05], robot_base_yaw_deg=0.0)
    payload = [
        "90",
        "0",
        "90",
        "0",
        "90",
        "25",
        "-50",
        "400",
        "220",
        "180",
        "0",
        "0",
    ]
    client = SingleResponseCPS(payload)
    reader = CPSStateReader(client, scene)

    state = reader.read_command()
    assert client.called_joint_cmd
    assert state.values.shape == (13,)
    np.testing.assert_allclose(state.values[:6], np.deg2rad([90, 0, 90, 0, 90, 25]), atol=1e-5)
    np.testing.assert_allclose(state.values[6:9], [0.05, 0.2, 0.27], atol=1e-5)

    bad_reader = CPSStateReader(SingleResponseCPS(["1.0"] * 6), scene)
    with pytest.raises(ValueError, match="12"):
        bad_reader.read_command()
    # 未实现 HRIF_ReadVersion 的轻量测试桩应返回 None。
    assert reader.read_version() is None

    version_reader = CPSStateReader(FakeLatencyCPS(), scene)
    version = version_reader.read_version()
    assert version is not None
    assert version["whole"] == "HR6.5.20"
    assert version["algorithm"] == "ALG_V6"


def test_cps_servo_start_waits_less_than_short_lookahead():
    """短前瞻启动时等待应严格低于 20 ms 周期上限，并正确透传 servo_param。"""
    client = FakeLatencyCPS()
    reader = CPSStateReader(client, SceneConfig())
    servo = CPSServo(reader, lookahead_s=0.02, servo_param=8000.0)
    t0 = perf_counter()
    servo.start()
    elapsed = perf_counter() - t0
    assert client.start_servo_calls == [(8000.0, 0.02)]
    assert elapsed < 0.020


def test_estimate_time_lag_recovers_subms_shift():
    """互相关滞后估计应在三维八字轨迹上恢复亚毫秒级纯平移滞后。"""
    t = np.arange(0.0, 6.0, 0.01)
    true_lag_s = 0.0734
    ref = np.column_stack((0.08 * np.sin(t), 0.09 * np.sin(2.0 * t), 0.04 * np.cos(3.0 * t)))
    t_shifted = t - true_lag_s
    resp = np.column_stack(
        (0.08 * np.sin(t_shifted), 0.09 * np.sin(2.0 * t_shifted), 0.04 * np.cos(3.0 * t_shifted))
    )

    est = estimate_time_lag(t, ref, t, resp, scale=1000.0)
    assert abs(est.lag_ms - true_lag_s * 1000.0) < 1.0
    assert est.aligned_rmse < 0.05
    assert est.r2_aligned > 0.999


def test_fit_first_order_dynamics_recovers_fopdt():
    """FOPDT 辨识应准确恢复给定纯死区步数与一阶极点系数。"""
    dt_s = 0.01
    t = np.arange(0.0, 6.0, dt_s)
    y_cmd = np.column_stack(
        (0.06 * np.sin(1.4 * t), 0.08 * np.sin(2.8 * t), 0.03 * (np.cos(2.1 * t) - 1.0))
    )
    true_dead = 5
    true_a = 0.80
    x_act = simulate_first_order(y_cmd, y_cmd[0], true_a, true_dead)

    fit = fit_first_order_dynamics(t, y_cmd, t, x_act, dt_s=dt_s, max_dead_steps=12)
    assert fit.dead_steps == true_dead
    assert abs(fit.pole_a - true_a) < 0.02
    assert fit.rollout_rmse_mm < 0.05


def test_identify_script_readonly_checks_alignment_and_fence(tmp_path):
    """默认 --execute=false 应只做静态坐标系核验和围栏检查，不启动 ServoP。"""
    module = load_latency_script()
    cfg = module.ServoLatencyIdConfig(
        record_config=Path("configs/real_record.yaml"),
        execute=False,
        scale=0.4,
        output_dir=tmp_path,
    )

    client_ok = FakeLatencyCPS()
    result = module.run_identification(cfg, client=client_ok)
    assert result["execute"] is False
    assert result["controller_version"]["whole"] == "HR6.5.20"
    assert result["servo_param"] == pytest.approx(0.01)
    assert result["fence_check_ok"] is True
    assert result["static_check"]["coordinate_frame_ok"] is True
    assert result["static_check"]["warning"] is None
    assert client_ok.start_servo_calls == []
    assert client_ok.push_history == []

    # 静止时 ReadCmdPos 与 ReadActPos 存在 > 5 mm 偏移应输出明确告警。
    client_skew = FakeLatencyCPS(cmd_offset_mm=18.0)
    skew_result = module.run_identification(cfg, client=client_skew)
    assert skew_result["static_check"]["coordinate_frame_ok"] is False
    assert "ReadCmdPos" in skew_result["static_check"]["warning"]

    # 初始位置靠近围栏边界导致八字越界时，应在启动前直接抛错。
    client_oob = FakeLatencyCPS(start_pose=[295.0, 595.0, 220.0, 180.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="超出 Base 软围栏"):
        module.run_identification(cfg, client=client_oob)
    assert client_oob.start_servo_calls == []


def test_rollout_servo_maintains_100hz_phase_lock():
    """RolloutServo 应锁相维持接近 100 Hz 发送频率，不出现 ~98.4 Hz 的累积慢漂。"""
    client = FakeLatencyCPS()
    reader = CPSStateReader(client, SceneConfig())
    servo = CPSServo(reader)
    send_times: list[float] = []
    original_send = servo.send_pose

    def record_send(pose):
        send_times.append(perf_counter())
        original_send(pose)

    servo.send_pose = record_send  # type: ignore[method-assign]
    rollout = RolloutServo(servo, action_hz=20.0)
    try:
        rollout.start()
        sleep(0.55)
    finally:
        rollout.close()

    intervals_ms = np.diff(send_times) * 1000.0
    assert len(intervals_ms) >= 45
    assert 9.8 <= float(intervals_ms.mean()) <= 10.15


def test_identify_script_execute_recovers_ctrl_and_mech_lags(tmp_path):
    """--execute=true 应完整落盘轨迹、JSON 报告与六联图，并独立区分位置与姿态滞后。"""
    module = load_latency_script()
    client = FakeLatencyCPS(ctrl_delay_s=0.05, mech_tau_s=0.04, rot_mech_tau_s=0.09)
    cfg = module.ServoLatencyIdConfig(
        record_config=Path("configs/real_record.yaml"),
        action_hz=20.0,
        sample_hz=50.0,
        duration_s=2.0,
        tail_hold_s=0.35,
        scale=0.3,
        rot_z_deg=25.0,
        rot_xy_deg=8.0,
        lookahead_s=0.03,
        servo_param=8000.0,
        execute=True,
        output_dir=tmp_path,
        save_plot=True,
    )

    report = module.run_identification(cfg, client=client)

    assert len(client.start_servo_calls) == 1
    assert client.start_servo_calls[0] == (pytest.approx(8000.0), pytest.approx(0.03))
    assert report["controller_version"]["whole"] == "HR6.5.20"
    assert report["servo_param"] == pytest.approx(8000.0)
    assert client.stop_calls >= 1

    out_dir = Path(report["output_dir"])
    assert (out_dir / "trace.npz").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "latency_report.png").exists()

    saved_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved_summary["lookahead_s"] == pytest.approx(0.03)
    assert report["servo_backlog_before_submit"]["p50"] == 0.0

    with np.load(out_dir / "trace.npz") as trace_data:
        expected_keys = {
            "t_submit",
            "p_submit",
            "quat_submit",
            "t_interp",
            "p_interp",
            "quat_interp",
            "t_cmd",
            "p_cmd",
            "quat_cmd",
            "q_cmd",
            "t_act",
            "p_act",
            "quat_act",
            "q_act",
            "rtt_act_ms",
            "rtt_cmd_ms",
        }
        assert expected_keys.issubset(set(trace_data.files))

    lags = report["cross_correlation_lags"]
    assert 32.0 <= lags["controller_interp_to_cmd"]["lag_ms"] <= 68.0
    assert 22.0 <= lags["mechanical_cmd_to_act"]["lag_ms"] <= 58.0
    assert 68.0 <= lags["hardware_interp_to_act"]["lag_ms"] <= 115.0
    assert 22.0 <= lags["joint_cmd_to_act_deg"]["lag_ms"] <= 58.0
    assert report["first_order_fopdt"]["hardware_interp_to_act"]["rollout_rmse_mm"] < 1.5

    ori = report["orientation_analysis"]
    assert ori["excited"] is True
    rlags = ori["cross_correlation_lags_deg"]
    assert "tilt_xy_interp_to_act" in rlags
    assert "yaw_z_interp_to_act" in rlags
    assert 65.0 <= rlags["mechanical_cmd_to_act"]["lag_ms"] <= 115.0
    assert report["recommended_parameters"]["rot_minus_pos_hw_lag_ms"] > 25.0

    # 关闭姿态激励后应回退为纯平动分析（excited=False）。
    pure_cfg = module.ServoLatencyIdConfig(
        record_config=Path("configs/real_record.yaml"),
        action_hz=20.0,
        sample_hz=50.0,
        duration_s=1.2,
        tail_hold_s=0.2,
        scale=0.3,
        rot_z_deg=0.0,
        rot_xy_deg=0.0,
        execute=True,
        output_dir=tmp_path,
        save_plot=False,
    )
    pure_report = module.run_identification(pure_cfg, client=FakeLatencyCPS())
    assert pure_report["orientation_analysis"]["excited"] is False
