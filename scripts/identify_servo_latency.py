#!/usr/bin/env python3
"""运行安全立体八字，结合 ReadCmdPos 与 ReadActPos 对华沿 Elfin5-Pro 做伺服滞后系统辨识。

同时采集四路世界系 TCP 时间序列：
  1. ``p_submit``：上位机按 ``action_hz``（默认 20 Hz）提交给 ``RolloutServo`` 的离散目标；
  2. ``p_interp``：``RolloutServo`` 按 100 Hz 实际发往 ``HRIF_PushServoP`` 的插值位姿；
  3. ``p_cmd``：控制器内部 ``ReadCmdPos`` 返回的命令位姿与命令关节角；
  4. ``p_act``：控制器 ``ReadActPos`` 返回的实测位姿与实测关节角。

默认 ``--execute=false``（仅只读校验 ``ReadCmdPos`` 与 ``ReadActPos`` 坐标系一致性、
查询耗时及八字围栏安全性，不移动机械臂）；确认无误后再传 ``--execute=true`` 上机采集。
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

import numpy as np
from common import cli, output_json
from cps_client import CPSClient
from draccus.parsers.decoding import decode
from lerobot.robots.config import RobotConfig
from lerobot_robot_welding import ElfinWeldingConfig
from scipy.spatial.transform import Rotation

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.config_files import compose_config
from welding_path_vla.core.domain import Pose
from welding_path_vla.core.geometry import (
    matrix_to_quaternion,
    quaternion_to_matrix,
    rotation_to_6d_rows,
)
from welding_path_vla.robot.cps_reader import CPSStateReader
from welding_path_vla.robot.cps_servo import (
    SERVO_HZ,
    SERVO_LOOKAHEAD_S,
    CPSServo,
    RolloutServo,
    is_within_base_fence,
    pose_to_base_mm_euler,
)
from welding_path_vla.robot.latency_id import (
    analyze_trace,
    geodesic_angle_deg,
    save_latency_plot,
)


@dataclass
class ServoLatencyIdConfig:
    """八字伺服滞后辨识入口参数。

    Attributes:
        record_config: 真机录制配置，提供控制器地址、默认动作频率与基座外参。
        host: 可选控制器 IP，显式传入时覆盖 ``record_config`` 中的地址。
        port: 可选控制器端口，留空沿用 ``record_config``。
        action_hz: 上位机提交八字目标的频率（Hz），留空沿用 ``record_config`` 的 ``robot.fps``。
        sample_hz: 主线程交替采样 ``ReadCmdPos`` 与 ``ReadActPos`` 的目标频率（Hz）。
        duration_s: 八字总运动时长（秒）。
        scale: 八字幅值缩放系数；``1.0`` 对应 170/180/100 mm，默认 ``0.5``（85/90/50 mm）更安全。
        rot_z_deg: 叠加绕世界 Z 轴（Rz 偏航）的平滑正弦摆幅（度），设为 ``0`` 关闭偏航激励。
        rot_xy_deg: 叠加绕世界 X/Y 轴（Rx/Ry 倾角）的平滑正弦摆幅（度），设为 ``0`` 关闭倾角激励。
        lookahead_s: 传给 ``HRIF_StartServo`` 的前瞻平滑时间（秒），默认沿用 ``0.05``。
        servo_param: 传给 ``HRIF_StartServo`` 的第 3 参数；留空使用更新周期 ``0.01`` s，
            HR6.5.19+ 固件可传刚度增益系数（官方推荐 ``8000``）。
        tail_hold_s: 八字结束后额外保持采样时长（秒），用于观察停稳回落过程。
        execute: 是否启动 ``ServoP`` 实际运动；``False`` 仅做只读静态核验与围栏预检。
        output_dir: 原始轨迹 ``trace.npz``、报告 ``summary.json`` 与诊断图保存根目录。
        save_plot: 辨识完成后是否保存诊断图 ``latency_report.png``。
    """

    record_config: Path = Path("configs/real_record.yaml")
    host: str | None = None
    port: int | None = None
    action_hz: float | None = None
    sample_hz: float = 50.0
    duration_s: float = 20.0
    scale: float = 0.5
    rot_z_deg: float = 25.0
    rot_xy_deg: float = 8.0
    lookahead_s: float = SERVO_LOOKAHEAD_S
    servo_param: float | None = None
    tail_hold_s: float = 0.8
    execute: bool = False
    output_dir: Path = Path("outputs/sysid/servo_latency")
    save_plot: bool = True


def smooth_progress(steps: int, ramp: float = 0.1) -> np.ndarray:
    """生成两端带余弦缓启缓停的归一化进度曲线（首尾速度为 0，值域 [0, 1]）。"""
    fraction = np.linspace(0.0, 1.0, steps + 1)
    half = np.minimum(fraction, 1.0 - fraction)
    edge = np.minimum(half, ramp)
    distance = (edge - ramp / np.pi * np.sin(np.pi * edge / ramp)) / 2.0
    distance += np.maximum(half - ramp, 0.0)
    return np.where(fraction <= 0.5, distance, 1.0 - ramp - distance) / (1.0 - ramp)


def figure_eight_offsets(steps: int, scale: float) -> np.ndarray:
    """按弧长采样平滑起停的立体八字相对位移（米），保持与联调脚本一致。"""
    phase = np.linspace(0.0, 2.0 * np.pi, 4097)
    curve = scale * np.column_stack(
        (0.085 * np.sin(phase), 0.090 * np.sin(2.0 * phase), 0.050 * (np.cos(3.0 * phase) - 1.0))
    )
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    progress = smooth_progress(steps)
    return np.column_stack([np.interp(progress * lengths[-1], lengths, axis) for axis in curve.T])


def figure_eight_rotations(
    steps: int,
    start_quat_wxyz: np.ndarray,
    rot_xy_deg: float,
    rot_z_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """在初始姿态上叠加平滑起停的三轴正弦姿态激励，返回 ``(rot6d, quats_wxyz)``。

    三轴采用不同谐波（Rx: 1×、Rz: 2×、Ry: 3×），两端角位移与角速度均为 0，
    既充分激励腕关节 J4/J5/J6，又保证无起停冲击且闭合回到初始姿态。
    """
    phase = 2.0 * np.pi * smooth_progress(steps)
    euler_deg = np.column_stack(
        (
            rot_xy_deg * np.sin(phase),
            rot_xy_deg * np.sin(3.0 * phase),
            rot_z_deg * np.sin(2.0 * phase),
        )
    )
    start_rot = quaternion_to_matrix(start_quat_wxyz)
    delta_mats = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    target_mats = delta_mats @ start_rot
    rot6d = np.vstack([rotation_to_6d_rows(mat) for mat in target_mats])
    quats = np.vstack([matrix_to_quaternion(mat) for mat in target_mats])
    return rot6d, quats


def check_static_alignment(reader: CPSStateReader, samples: int = 5) -> dict[str, Any]:
    """静止状态下连续对比 ReadCmdPos 与 ReadActPos，核验坐标系、协议返回与查询耗时。"""
    pos_diffs_mm: list[float] = []
    rot_diffs_deg: list[float] = []
    joint_diffs_deg: list[float] = []
    act_rtts_ms: list[float] = []
    cmd_rtts_ms: list[float] = []
    for _ in range(samples):
        act = reader.read()
        cmd = reader.read_command()
        pos_diffs_mm.append(float(np.linalg.norm(cmd.values[6:9] - act.values[6:9]) * 1000.0))
        rot_diffs_deg.append(
            float(
                geodesic_angle_deg(
                    np.asarray(cmd.values[9:13], dtype=np.float64)[None, :],
                    np.asarray(act.values[9:13], dtype=np.float64)[None, :],
                )[0]
            )
        )
        joint_diffs_deg.append(float(np.max(np.abs(np.degrees(cmd.values[:6] - act.values[:6])))))
        act_rtts_ms.append((act.receive_time - act.request_time) * 1000.0)
        cmd_rtts_ms.append((cmd.receive_time - cmd.request_time) * 1000.0)
        sleep(0.02)

    max_pos_diff = float(max(pos_diffs_mm))
    max_rot_diff = float(max(rot_diffs_deg))
    max_joint_diff = float(max(joint_diffs_deg))
    warning = None
    if max_pos_diff > 5.0 or max_rot_diff > 2.0:
        warning = (
            f"静止状态下 ReadCmdPos 与 ReadActPos 相差 {max_pos_diff:.2f} mm / "
            f"{max_rot_diff:.2f} deg (可能处于不同 TCP/UCS 坐标系), "
            "请先核对固件定义再解读空间滞后; 关节角滞后不受影响。"
        )
    return {
        "static_pos_diff_max_mm": round(max_pos_diff, 3),
        "static_rot_diff_max_deg": round(max_rot_diff, 4),
        "static_joint_diff_max_deg": round(max_joint_diff, 4),
        "read_act_rtt_p50_ms": round(float(np.median(act_rtts_ms)), 2),
        "read_cmd_rtt_p50_ms": round(float(np.median(cmd_rtts_ms)), 2),
        "coordinate_frame_ok": max_pos_diff <= 5.0 and max_rot_diff <= 2.0,
        "warning": warning,
    }


def validate_plan_fence(
    reader: CPSStateReader,
    plan_9d: np.ndarray,
    plan_quats: np.ndarray,
) -> None:
    """在启动 ServoP 前逐点检查八字全部路点是否处于 Base 软围栏内。"""
    for idx, (point, quat) in enumerate(zip(plan_9d, plan_quats, strict=True)):
        base_pose = pose_to_base_mm_euler(Pose(point[:3], quat), reader)
        if not is_within_base_fence(base_pose[:3]):
            raise ValueError(
                f"八字第 {idx} 步目标 {base_pose[:3].round(1).tolist()} mm 超出 Base 软围栏, "
                "请将机械臂移到工作区中央或调小 --scale 后重试。"
            )


def run_identification(config: ServoLatencyIdConfig, client: Any | None = None) -> dict[str, Any]:
    """连接华沿控制器，执行静态检查或八字轨迹伺服滞后辨识。"""
    settings = compose_config(config.record_config)
    recorded = decode(RobotConfig, settings["robot"])
    if not isinstance(recorded, ElfinWeldingConfig):
        raise ValueError(f"record_config.robot 必须为 elfin_welding, 实际为 {type(recorded)}")

    app = AppConfig.load(recorded.scene_config)
    host = config.host or recorded.host
    port = config.port or recorded.port
    action_hz = float(config.action_hz or recorded.fps)
    steps = max(2, round(config.duration_s * action_hz))

    reader = CPSStateReader(
        CPSClient() if client is None else client,
        app.scene,
        recorded.box_id,
        recorded.rbt_id,
        lock_calibration=False,
        expected_tcp_mm_deg=recorded.expected_tcp_mm_deg,
        tcp_position_tolerance_mm=recorded.tcp_position_tolerance_mm,
        tcp_angle_tolerance_deg=recorded.tcp_angle_tolerance_deg,
    )
    reader.connect(host, port)
    try:
        controller_version = reader.read_version()
        initial = reader.read()
        static_check = check_static_alignment(reader)

        start_pos = np.asarray(initial.values[6:9], dtype=np.float64)
        start_quat = np.asarray(initial.values[9:13], dtype=np.float64)
        offsets = figure_eight_offsets(steps, config.scale)
        plan_rot6d, plan_quats = figure_eight_rotations(
            steps, start_quat, config.rot_xy_deg, config.rot_z_deg
        )
        plan_9d = np.column_stack((start_pos + offsets, plan_rot6d))
        validate_plan_fence(reader, plan_9d, plan_quats)
        peak_speed_mm_s = float(
            np.max(np.linalg.norm(np.diff(offsets, axis=0), axis=1)) * action_hz * 1000.0
        )
        peak_ang_speed_deg_s = float(
            np.max(geodesic_angle_deg(plan_quats[:-1], plan_quats[1:])) * action_hz
        )

        effective_servo_param = 1.0 / SERVO_HZ if config.servo_param is None else config.servo_param
        meta: dict[str, Any] = {
            "host": host,
            "port": port,
            "execute": config.execute,
            "controller_version": controller_version,
            "action_hz": action_hz,
            "sample_hz": config.sample_hz,
            "duration_s": config.duration_s,
            "scale": config.scale,
            "rot_z_deg": config.rot_z_deg,
            "rot_xy_deg": config.rot_xy_deg,
            "lookahead_s": config.lookahead_s,
            "servo_param": effective_servo_param,
            "planned_steps": steps,
            "planned_peak_speed_mm_s": round(peak_speed_mm_s, 2),
            "planned_peak_ang_speed_deg_s": round(peak_ang_speed_deg_s, 2),
            "fence_check_ok": True,
            "static_check": static_check,
        }
        if not config.execute:
            return meta

        # 包装 CPSServo.send_pose，精确捕获每一条 100 Hz HRIF_PushServoP 的下发时间与世界系位姿。
        servo = CPSServo(
            reader,
            lookahead_s=config.lookahead_s,
            servo_param=config.servo_param,
        )
        interp_t: list[float] = []
        interp_p: list[np.ndarray] = []
        interp_quat: list[np.ndarray] = []
        original_send_pose = servo.send_pose

        def tracked_send_pose(target: Pose) -> None:
            now = perf_counter()
            original_send_pose(target)
            interp_t.append(now)
            interp_p.append(np.asarray(target.position, dtype=np.float64).copy())
            interp_quat.append(np.asarray(target.quaternion_wxyz, dtype=np.float64).copy())

        servo.send_pose = tracked_send_pose  # type: ignore[method-assign]
        rollout_servo = RolloutServo(servo, action_hz)

        submit_t: list[float] = []
        submit_p: list[np.ndarray] = []
        submit_quat: list[np.ndarray] = []
        act_t: list[float] = []
        act_p: list[np.ndarray] = []
        act_quat: list[np.ndarray] = []
        act_q: list[np.ndarray] = []
        act_rtt: list[float] = []
        cmd_t: list[float] = []
        cmd_p: list[np.ndarray] = []
        cmd_quat: list[np.ndarray] = []
        cmd_q: list[np.ndarray] = []
        cmd_rtt: list[float] = []
        backlogs: list[int] = []

        def sample_both(flip_order: bool) -> None:
            # 交替读取顺序（act→cmd / cmd→act），消除两次顺序 TCP 查询之间的系统性时间偏置。
            if flip_order:
                cmd = reader.read_command()
                act = reader.read()
            else:
                act = reader.read()
                cmd = reader.read_command()
            act_t.append(0.5 * (act.request_time + act.receive_time))
            act_p.append(np.asarray(act.values[6:9], dtype=np.float64))
            act_quat.append(np.asarray(act.values[9:13], dtype=np.float64))
            act_q.append(np.asarray(act.values[:6], dtype=np.float64))
            act_rtt.append((act.receive_time - act.request_time) * 1000.0)
            cmd_t.append(0.5 * (cmd.request_time + cmd.receive_time))
            cmd_p.append(np.asarray(cmd.values[6:9], dtype=np.float64))
            cmd_quat.append(np.asarray(cmd.values[9:13], dtype=np.float64))
            cmd_q.append(np.asarray(cmd.values[:6], dtype=np.float64))
            cmd_rtt.append((cmd.receive_time - cmd.request_time) * 1000.0)

        try:
            rollout_servo.start()
            action_period = 1.0 / action_hz
            sample_period = 1.0 / max(config.sample_hz, action_hz)
            t_origin = perf_counter()
            next_submit = t_origin
            next_sample = t_origin
            step_idx = 0
            sample_idx = 0
            end_hold_deadline: float | None = None

            while True:
                now = perf_counter()
                if step_idx < steps and now >= next_submit:
                    target = plan_9d[step_idx + 1]
                    # 在提交新目标前记录队列余量：0 表示上一拍已被按时消费，无积压。
                    backlogs.append(rollout_servo.pending_count())
                    submit_t.append(now)
                    submit_p.append(target[:3].copy())
                    submit_quat.append(plan_quats[step_idx + 1].copy())
                    rollout_servo.submit(target)
                    step_idx += 1
                    next_submit += action_period
                    if step_idx == steps:
                        end_hold_deadline = next_submit + config.tail_hold_s

                if now >= next_sample:
                    sample_both(flip_order=(sample_idx % 2 == 1))
                    sample_idx += 1
                    next_sample = max(next_sample + sample_period, perf_counter())

                if end_hold_deadline is not None and perf_counter() >= end_hold_deadline:
                    # 追加尾段持位终点，使 p_submit 时间跨度覆盖停稳回落阶段。
                    submit_t.append(perf_counter())
                    submit_p.append(plan_9d[-1, :3].copy())
                    submit_quat.append(plan_quats[-1].copy())
                    break
                next_wake = next_sample if step_idx >= steps else min(next_submit, next_sample)
                sleep(max(0.001, next_wake - perf_counter()))
            rollout_servo.wait()
        finally:
            rollout_servo.close()

        t_base = min(submit_t[0], interp_t[0], act_t[0], cmd_t[0])
        trace = {
            "t_submit": np.asarray(submit_t, dtype=np.float64) - t_base,
            "p_submit": np.asarray(submit_p, dtype=np.float64),
            "quat_submit": np.asarray(submit_quat, dtype=np.float64),
            "t_interp": np.asarray(interp_t, dtype=np.float64) - t_base,
            "p_interp": np.asarray(interp_p, dtype=np.float64),
            "quat_interp": np.asarray(interp_quat, dtype=np.float64),
            "t_cmd": np.asarray(cmd_t, dtype=np.float64) - t_base,
            "p_cmd": np.asarray(cmd_p, dtype=np.float64),
            "quat_cmd": np.asarray(cmd_quat, dtype=np.float64),
            "q_cmd": np.asarray(cmd_q, dtype=np.float64),
            "t_act": np.asarray(act_t, dtype=np.float64) - t_base,
            "p_act": np.asarray(act_p, dtype=np.float64),
            "quat_act": np.asarray(act_quat, dtype=np.float64),
            "q_act": np.asarray(act_q, dtype=np.float64),
            "rtt_act_ms": np.asarray(act_rtt, dtype=np.float64),
            "rtt_cmd_ms": np.asarray(cmd_rtt, dtype=np.float64),
        }
        analysis, artifacts = analyze_trace(trace)
        run_dir = config.output_dir / datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            run_dir / "trace.npz",
            t_submit=trace["t_submit"],
            p_submit=trace["p_submit"],
            quat_submit=trace["quat_submit"],
            t_interp=trace["t_interp"],
            p_interp=trace["p_interp"],
            quat_interp=trace["quat_interp"],
            t_cmd=trace["t_cmd"],
            p_cmd=trace["p_cmd"],
            quat_cmd=trace["quat_cmd"],
            q_cmd=trace["q_cmd"],
            t_act=trace["t_act"],
            p_act=trace["p_act"],
            quat_act=trace["quat_act"],
            q_act=trace["q_act"],
            rtt_act_ms=trace["rtt_act_ms"],
            rtt_cmd_ms=trace["rtt_cmd_ms"],
        )

        plot_path = (
            str(save_latency_plot(artifacts, analysis, run_dir / "latency_report.png"))
            if config.save_plot
            else None
        )
        report = {
            **meta,
            "output_dir": str(run_dir),
            "trace_path": str(run_dir / "trace.npz"),
            "plot_path": plot_path,
            "samples_recorded": {
                "submit": len(submit_t),
                "interp": len(interp_t),
                "cmd": len(cmd_t),
                "act": len(act_t),
            },
            "servo_backlog_before_submit": {
                "p50": float(np.percentile(backlogs, 50)),
                "p95": float(np.percentile(backlogs, 95)),
                "max": int(max(backlogs)),
            },
            **analysis,
        }
        (run_dir / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return report
    finally:
        reader.close()


@cli
def main(config: ServoLatencyIdConfig) -> None:
    """运行八字伺服滞后辨识并输出 JSON 结果。"""
    output_json(run_identification(config))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
