"""通过华沿 CPS SDK 读取实测关节和当前工具的世界系位姿。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from inspect import getattr_static
from time import perf_counter
from typing import Any

import numpy as np

from welding_path_vla.core.config import SceneConfig
from welding_path_vla.core.geometry import (
    matrix_to_quaternion,
    quaternion_to_matrix,
    rpy_degrees_to_quaternion,
    yaw_degrees_to_matrix,
)


@dataclass(frozen=True)
class CapturedState:
    """一次只读查询的状态及主机时序。

    Attributes:
        values: 13D 状态，依次为弧度关节角、米制 TCP 位置、wxyz 四元数。
        request_time: SDK 查询开始时的主机单调时钟秒数。
        receive_time: SDK 查询完成时的主机单调时钟秒数，并非控制器采样时间。
    """

    values: np.ndarray
    request_time: float
    receive_time: float


class CPSStateReader:
    """仅开放连接、读取和断开能力，不包含任何机器人运动调用。"""

    def __init__(
        self,
        client: Any,
        scene: SceneConfig,
        box_id: int = 0,
        rbt_id: int = 0,
        *,
        lock_calibration: bool = True,
        expected_tcp_mm_deg: Sequence[float] | None = None,
        tcp_position_tolerance_mm: float = 2.0,
        tcp_angle_tolerance_deg: float = 2.0,
    ):
        self.client = client
        self.box_id, self.rbt_id = box_id, rbt_id
        self.base_rotation = yaw_degrees_to_matrix(scene.robot_base_yaw_deg)
        self.base_position = np.asarray(scene.robot_base_position_m)
        self.lock_calibration = lock_calibration
        self.expected_tcp_mm_deg = (
            np.asarray(expected_tcp_mm_deg, dtype=np.float64)
            if expected_tcp_mm_deg is not None
            else None
        )
        if self.expected_tcp_mm_deg is not None and self.expected_tcp_mm_deg.shape != (6,):
            raise ValueError("expected_tcp_mm_deg must contain 6 values [x,y,z,rx,ry,rz]")
        self.tcp_position_tolerance_mm = float(tcp_position_tolerance_mm)
        self.tcp_angle_tolerance_deg = float(tcp_angle_tolerance_deg)
        self.tcp: np.ndarray | None = None
        self.ucs: np.ndarray | None = None
        self.connected = False

    def verify_expected_tcp(self, actual_tcp: np.ndarray) -> None:
        """核对控制器当前激活的 TCP 是否与配置预期一致，避免错用旧末端标定。"""
        if self.expected_tcp_mm_deg is None:
            return
        pos_err_mm = float(np.linalg.norm(actual_tcp[:3] - self.expected_tcp_mm_deg[:3]))
        rot_actual = quaternion_to_matrix(rpy_degrees_to_quaternion(*actual_tcp[3:]))
        rot_expected = quaternion_to_matrix(
            rpy_degrees_to_quaternion(*self.expected_tcp_mm_deg[3:])
        )
        rel = rot_expected.T @ rot_actual
        rot_err_deg = float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))))
        if (
            pos_err_mm > self.tcp_position_tolerance_mm
            or rot_err_deg > self.tcp_angle_tolerance_deg
        ):
            raise RuntimeError(
                "控制器当前激活的 TCP 与配置预期不符, 请先在示教器切换正确工具坐标系 "
                f"(actual={actual_tcp.round(3).tolist()}, "
                f"expected={self.expected_tcp_mm_deg.round(3).tolist()}, "
                f"pos_err={pos_err_mm:.2f}mm, rot_err={rot_err_deg:.2f}deg)"
            )

    def check(self, code: int, operation: str) -> None:
        """保留 SDK 原始错误码与控制器文字说明，失败时停止采集。"""
        if code:
            description = ""
            if getattr_static(self.client, "HRIF_GetErrorCodeStr", None) is not None:
                details: list[str] = []
                try:
                    ret = self.client.HRIF_GetErrorCodeStr(self.box_id, code, details)
                    if ret == 0 and details:
                        description = str(details[0])
                except Exception:
                    description = ""
            suffix = f" ({description})" if description else ""
            raise RuntimeError(f"{operation} failed: CPS error {code}{suffix}")

    def connect(self, host: str, port: int) -> None:
        """连接到已经由外部控制的机械臂，不改变控制模式或标定。"""
        self.tcp, self.ucs = None, None
        # SDK 连接失败也可能已经建立套接字或启动心跳，外层仍须调用 close 清理。
        self.connected = True
        self.check(self.client.HRIF_Connect(self.box_id, host, port), "HRIF_Connect")

    def read(self) -> CapturedState:
        """一次查询读取实测关节、Base 系 TCP 位姿及当前标定。

        四段返回值依次为关节角、Base 系 TCP 实测位姿、工具偏移和用户坐标系
        偏移。TCP 位姿已经包含有效工具标定，后两段仅记录和检查，不重复叠加。
        """
        started = perf_counter()
        result: list[str] = []
        self.check(self.client.HRIF_ReadActPos(self.box_id, self.rbt_id, result), "HRIF_ReadActPos")
        raw = np.asarray(result[:24], dtype=np.float64)
        if raw.shape != (24,) or not np.isfinite(raw).all():
            raise ValueError("HRIF_ReadActPos 必须返回 24 个有限数值")
        joints, base_pose, tcp, ucs = raw.reshape(4, 6)
        self.verify_expected_tcp(tcp)
        if not self.lock_calibration or self.tcp is None or self.ucs is None:
            self.tcp, self.ucs = tcp.copy(), ucs.copy()
        elif not (
            np.allclose(tcp, self.tcp, rtol=0, atol=1e-6)
            and np.allclose(ucs, self.ucs, rtol=0, atol=1e-6)
        ):
            raise RuntimeError(
                "采集会话内 TCP/UCS 已改变, 请结束采集后重新启动 "
                f"(tcp: {self.tcp.round(3).tolist()} -> {tcp.round(3).tolist()}, "
                f"ucs: {self.ucs.round(3).tolist()} -> {ucs.round(3).tolist()})"
            )
        rotation = self.base_rotation @ quaternion_to_matrix(
            rpy_degrees_to_quaternion(*base_pose[3:])
        )
        position = self.base_rotation @ (base_pose[:3] / 1000) + self.base_position
        values = np.concatenate((np.deg2rad(joints), position, matrix_to_quaternion(rotation)))
        return CapturedState(values.astype(np.float32), started, perf_counter())

    def read_command(self) -> CapturedState:
        """读取控制器内部命令关节角与 Base 系命令 TCP，并转换到世界系。

        说明：官方 Python SDK 中 ``HRIF_ReadCmdTcpPos`` 会误删后 6 维空间坐标，
        因此这里直接调用发送 ``ReadCmdPos,rbtID,;`` 的 ``HRIF_ReadCmdJointPos``，
        一次查询同时获取全部 12 维命令状态（前 6 维关节度、后 6 维 Base 系 mm/度）。
        """
        started = perf_counter()
        result: list[str] = []
        self.check(
            self.client.HRIF_ReadCmdJointPos(self.box_id, self.rbt_id, result),
            "HRIF_ReadCmdPos",
        )
        raw = np.asarray(result[:12], dtype=np.float64)
        if raw.shape != (12,) or not np.isfinite(raw).all():
            raise ValueError(f"ReadCmdPos 必须返回 12 个有限数值, 实际收到 {len(result)} 个")
        joints, base_pose = raw[:6], raw[6:12]
        rotation = self.base_rotation @ quaternion_to_matrix(
            rpy_degrees_to_quaternion(*base_pose[3:])
        )
        position = self.base_rotation @ (base_pose[:3] / 1000) + self.base_position
        values = np.concatenate((np.deg2rad(joints), position, matrix_to_quaternion(rotation)))
        return CapturedState(values.astype(np.float32), started, perf_counter())

    def read_version(self) -> dict[str, str] | None:
        """读取华沿控制器与固件版本号（只读）；底层客户端不支持时返回 ``None``。"""
        if getattr_static(self.client, "HRIF_ReadVersion", None) is None:
            return None
        result: list[str] = []
        self.check(
            self.client.HRIF_ReadVersion(self.box_id, self.rbt_id, result),
            "HRIF_ReadVersion",
        )
        keys = (
            "whole",
            "cps",
            "controller",
            "control_box",
            "board_1",
            "board_2",
            "algorithm",
            "firmware",
        )
        return {key: str(value) for key, value in zip(keys, result, strict=False)}

    def close(self) -> None:
        """仅关闭通信，不向外部控制中的机械臂发送停止命令。"""
        if self.connected:
            self.connected = False
            self.check(self.client.HRIF_DisConnect(self.box_id), "HRIF_DisConnect")
