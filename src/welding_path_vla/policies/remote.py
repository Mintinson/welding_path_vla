"""基于 HTTP/1.1 长连接与 JPEG 二进制帧的远端策略推理服务端和客户端。

服务端运行在独立 GPU 主机上，复用 :class:`LeRobotRuntime` 执行预处理、RTC
SE(3) 前缀重锚定、模型推理与后处理；客户端运行在机器人控制机上，零本地显存
占用，实现与本地运行时一致的同步与 RTC 调用接口。
"""

from __future__ import annotations

import http.client
import json
import logging
import socket
import struct
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread
from time import perf_counter
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np

from welding_path_vla.policies.base import Observation

logger = logging.getLogger(__name__)

# 二进制消息头长度字段采用 4 字节大端无符号整数编码。
HEADER_LENGTH_STRUCT = struct.Struct(">I")
# 默认 JPEG 编码质量，在 224 长边下两路相机合计约 20-35 KB。
DEFAULT_JPEG_QUALITY = 92


def pack_binary_message(header: dict[str, Any], blobs: list[bytes]) -> bytes:
    """将 JSON 元数据与多个原始二进制块打包为单段零拷贝传输帧。

    Args:
        header: 可 JSON 序列化的控制元数据字典。
        blobs: 依次拼接在消息头之后的原始字节块列表（如 JPEG 图像或张量缓冲）。

    Returns:
        结构为 ``[4B header_len][UTF-8 JSON][blob_0][blob_1]...`` 的字节串。
    """
    payload_header = {**header, "blob_lengths": [len(blob) for blob in blobs]}
    header_bytes = json.dumps(payload_header, separators=(",", ":")).encode("utf-8")
    return b"".join([HEADER_LENGTH_STRUCT.pack(len(header_bytes)), header_bytes, *blobs])


def unpack_binary_message(payload: bytes) -> tuple[dict[str, Any], list[bytes]]:
    """解包由 :func:`pack_binary_message` 生成的二进制消息帧。

    Args:
        payload: 完整的二进制消息体。

    Returns:
        ``(header, blobs)`` 元组，其中 ``blobs`` 顺序与发送端完全一致。
    """
    header_len = HEADER_LENGTH_STRUCT.unpack_from(payload, 0)[0]
    offset = HEADER_LENGTH_STRUCT.size
    header = json.loads(payload[offset : offset + header_len].decode("utf-8"))
    offset += header_len
    blobs: list[bytes] = []
    for blob_len in header.get("blob_lengths", ()):
        blobs.append(payload[offset : offset + blob_len])
        offset += blob_len
    return header, blobs


def encode_rgb_jpeg(
    image: np.ndarray,
    max_side: int | None = None,
    quality: int = DEFAULT_JPEG_QUALITY,
) -> bytes:
    """按长边等比缩小 RGB 图像并编码为 JPEG 字节串。

    保持原始长宽比缩小可避免破坏策略的 ``resize_with_pad`` 几何比例，同时把单帧
    双目传输体积从约 1.84 MB 压低至 20-35 KB。

    Args:
        image: 形状为 ``(H, W, 3)`` 的 RGB ``uint8`` 图像。
        max_side: 可选目标长边像素；仅在原图长边更大时缩小。
        quality: JPEG 压缩质量（1-100）。

    Returns:
        编码后的 JPEG 字节串。
    """
    rgb = np.ascontiguousarray(image, dtype=np.uint8)
    height, width = rgb.shape[:2]
    if max_side is not None and max(height, width) > max_side:
        scale = max_side / float(max(height, width))
        resized_w = max(1, round(width * scale))
        resized_h = max(1, round(height * scale))
        rgb = cv2.resize(rgb, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return encoded.tobytes()


def decode_rgb_jpeg(raw: bytes) -> np.ndarray:
    """将 JPEG 字节串解码为 RGB ``uint8`` 图像数组。"""
    buffer = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("JPEG 解码失败")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def detect_image_max_side(policy_config: Any) -> int | None:
    """从策略配置推断建议的客户端缩放长边尺寸，兼容常见图像分辨率字段。"""
    resize_shape = getattr(policy_config, "resize_imgs_with_padding", None) or getattr(
        policy_config, "image_resolution", None
    )
    if resize_shape is not None and len(resize_shape) == 2:
        return int(max(resize_shape))
    return None


def tensor_to_bytes(tensor: Any, dtype: np.dtype) -> tuple[list[int], bytes]:
    """将张量或数组转换为连续字节串及其形状列表。"""
    array = (
        tensor.detach().cpu().numpy()
        if hasattr(tensor, "detach")
        else np.asarray(tensor)
    )
    contiguous = np.ascontiguousarray(array, dtype=dtype)
    return list(contiguous.shape), contiguous.tobytes()


def bytes_to_array(raw: bytes, shape: list[int], dtype: np.dtype) -> np.ndarray:
    """按给定形状与数据类型从字节串恢复可写 NumPy 数组。"""
    return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()


class KeepAliveHTTPServer(ThreadingHTTPServer):
    """开启端口复用与 ``TCP_NODELAY`` 的多线程 HTTP/1.1 推理服务器。"""

    allow_reuse_address = True
    daemon_threads = True

    def process_request(self, request: Any, client_address: Any) -> None:
        """禁用 Nagle 算法，避免小包确认等待叠加高 RTT 网络延迟。"""
        request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        super().process_request(request, client_address)


class PolicyInferenceServer:
    """将任意项目运行时（PyTorch 或 JAX）封装为支持同步与可选 RTC 的 HTTP/1.1 服务。"""

    def __init__(
        self,
        runtime: Any,
        host: str = "0.0.0.0",
        port: int = 8765,
    ) -> None:
        self.runtime = runtime
        self.host = host
        self.port = port
        # GPU 前向串行锁，防止并发请求打乱 processor 锚点或显存状态。
        self.inference_lock = Lock()
        self.active_rtc_key: tuple[str, int, float, str] | None = None
        self.http_server = self.build_http_server()
        self.server_thread: Thread | None = None

    @property
    def bound_port(self) -> int:
        """返回实际监听端口（支持 ``port=0`` 动态分配供测试使用）。"""
        return int(self.http_server.server_address[1])

    def health_payload(self) -> dict[str, Any]:
        """返回服务端模型规格、能力与建议传输尺寸（不耦合具体推理框架）。"""
        return {"status": "ok", **self.runtime.runtime_info()}

    def ensure_server_rtc(self, rtc_header: dict[str, Any]) -> None:
        """按客户端请求参数同步服务端 RTC 处理器配置。"""
        configure_rtc = getattr(self.runtime, "configure_rtc", None)
        mode = str(rtc_header.get("mode", "guided"))
        info = self.runtime.runtime_info()
        supported = (
            info.get("rtc_training_max_delay", 0)
            if mode == "trained"
            else info.get("rtc_supported")
        )
        if not callable(configure_rtc) or not supported:
            policy_type = info.get("policy_type", "unknown")
            raise ValueError(f"远端策略 {policy_type} 不支持 RTC 推理")

        from welding_path_vla.policies.rtc import make_rtc_config

        horizon = int(rtc_header["execution_horizon"])
        weight = float(rtc_header["max_guidance_weight"])
        schedule = str(rtc_header["prefix_attention_schedule"]).upper()
        rtc_key = (mode, horizon, weight, schedule)
        if self.active_rtc_key == rtc_key:
            return
        configure_rtc(make_rtc_config(mode, horizon, weight, schedule))
        self.active_rtc_key = rtc_key

    def handle_predict(self, payload: bytes) -> bytes:
        """解包远端观测请求并执行同步或 RTC 动作块推理（同步路径零 PyTorch 依赖）。"""
        request_started = perf_counter()
        header, blobs = unpack_binary_message(payload)
        camera_names: list[str] = header["camera_names"]
        images = {
            name: decode_rgb_jpeg(blobs[index])
            for index, name in enumerate(camera_names)
        }
        blob_cursor = len(camera_names)
        observation = Observation(
            timestamp=float(header["timestamp"]),
            images=images,
            state=np.asarray(header["state"], dtype=np.float64),
            instruction=str(header["instruction"]),
            direction=header.get("direction"),
            welding_speed_mps=header.get("welding_speed_mps"),
            work_angle_deg=header.get("work_angle_deg"),
            travel_angle_deg=header.get("travel_angle_deg"),
            tool_roll_deg=header.get("tool_roll_deg"),
        )
        history_entries = header.get("state_history") or ()
        rtc_header = header.get("rtc")
        prev_abs = None
        prev_orig = None
        if rtc_header is not None:
            import torch

            if rtc_header.get("prev_abs_shape") is not None:
                prev_abs = torch.from_numpy(
                    bytes_to_array(blobs[blob_cursor], rtc_header["prev_abs_shape"], np.float64)
                )
                blob_cursor += 1
            if rtc_header.get("prev_orig_shape") is not None:
                prev_orig = torch.from_numpy(
                    bytes_to_array(blobs[blob_cursor], rtc_header["prev_orig_shape"], np.float32)
                )
        server_decode_ms = (perf_counter() - request_started) * 1000.0

        lock_started = perf_counter()
        with self.inference_lock:
            infer_started = perf_counter()
            server_lock_wait_ms = (infer_started - lock_started) * 1000.0
            if history_entries:
                replay = getattr(self.runtime, "replay_state_history", None)
                if callable(replay):
                    replay(
                        [
                            (float(item[0]), np.asarray(item[1], dtype=np.float32))
                            for item in history_entries
                        ]
                    )
            if rtc_header is not None:
                self.ensure_server_rtc(rtc_header)
                original, absolute = self.runtime.predict_rtc_chunk(
                    observation,
                    prev_abs=prev_abs,
                    prev_orig=prev_orig,
                    inference_delay=int(rtc_header["inference_delay"]),
                    execution_horizon=int(rtc_header["execution_horizon"]),
                    pad_to_horizon=bool(rtc_header.get("pad_to_horizon", False)),
                )
                infer_finished = perf_counter()
                orig_shape, orig_bytes = tensor_to_bytes(original, np.float32)
                abs_shape, abs_bytes = tensor_to_bytes(absolute, np.float64)
                response_blobs = [orig_bytes, abs_bytes]
            else:
                absolute = self.runtime.predict_absolute_chunk(observation)
                infer_finished = perf_counter()
                orig_shape = None
                abs_shape, abs_bytes = tensor_to_bytes(absolute, np.float64)
                response_blobs = [abs_bytes]
        server_infer_ms = (infer_finished - infer_started) * 1000.0
        server_pack_ms = (perf_counter() - infer_finished) * 1000.0
        server_total_ms = (perf_counter() - request_started) * 1000.0
        response_header = {
            "original_shape": orig_shape,
            "absolute_shape": abs_shape,
            "server_decode_ms": round(server_decode_ms, 3),
            "server_lock_wait_ms": round(server_lock_wait_ms, 3),
            "server_infer_ms": round(server_infer_ms, 3),
            "server_pack_ms": round(server_pack_ms, 3),
            "server_total_ms": round(server_total_ms, 3),
        }
        return pack_binary_message(response_header, response_blobs)

    def build_http_server(self) -> KeepAliveHTTPServer:
        """构造绑定当前推理实例的 HTTP/1.1 请求处理器。"""
        owner = self

        class RequestHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("PolicyServer HTTP: " + format, *args)

            def write_response(self, status: int, content_type: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(body)

            def read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length) if length > 0 else b""

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps(owner.health_payload()).encode("utf-8")
                    self.write_response(200, "application/json", body)
                    return
                self.write_response(404, "text/plain", b"not found")

            def do_POST(self) -> None:
                try:
                    if self.path == "/reset":
                        _ = self.read_body()
                        with owner.inference_lock:
                            owner.runtime.reset()
                        self.write_response(200, "application/json", b'{"status":"ok"}')
                        return
                    if self.path == "/predict":
                        body = self.read_body()
                        response = owner.handle_predict(body)
                        self.write_response(200, "application/octet-stream", response)
                        return
                    self.write_response(404, "text/plain", b"not found")
                except Exception as error:
                    logger.exception("远端推理请求处理失败: %s", error)
                    payload = json.dumps({"error": str(error)}).encode("utf-8")
                    self.write_response(500, "application/json", payload)

        return KeepAliveHTTPServer((self.host, self.port), RequestHandler)

    def start_in_thread(self) -> None:
        """在后台守护线程中启动监听服务，供测试或嵌入式场景使用。"""
        self.server_thread = Thread(
            target=self.http_server.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name="PolicyInferenceServer",
        )
        self.server_thread.start()

    def serve_forever(self) -> None:
        """阻塞运行直到收到中断信号。"""
        logger.info("远端策略推理服务启动于 http://%s:%d", self.host, self.bound_port)
        try:
            self.http_server.serve_forever(poll_interval=0.2)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """优雅关闭 HTTP 服务器并释放监听端口。"""
        self.http_server.shutdown()
        self.http_server.server_close()
        if self.server_thread is not None and self.server_thread.is_alive():
            self.server_thread.join(timeout=2.0)
            self.server_thread = None


@dataclass(slots=True)
class RemoteLeRobotRuntime:
    """运行在机器人控制端的零显存远端代理运行时，完整兼容同步与 RTC 引擎。

    Attributes:
        base_url: 远端推理服务地址（如 ``http://127.0.0.1:8765``）。
        timeout_s: 单次 HTTP 推理请求超时时间（秒）。
        jpeg_quality: 相机图像 JPEG 压缩质量（1-100）。
        image_size: 显式指定的长边缩放像素；``None`` 时自动采用服务端返回的模型尺寸。
        action_steps: 可选客户端动作复用步数覆盖；``None`` 时沿用服务端配置。
    """

    base_url: str
    timeout_s: float = 5.0
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    image_size: int | None = None
    action_steps: int | None = None
    device: str = "remote"
    # 连接后由 GET /health 自动填充的服务端模型元数据。
    policy_type: str = field(default="unknown", init=False)
    chunk_size: int = field(default=30, init=False)
    n_action_steps: int = field(default=8, init=False)
    rtc_supported: bool = field(default=False, init=False)
    rtc_training_max_delay: int = field(default=0, init=False)
    effective_image_size: int | None = field(default=None, init=False)
    camera_names: list[str] = field(default_factory=lambda: ["global", "wrist"], init=False)
    state_dim: int = field(default=13, init=False)
    state_history_offsets_s: list[float] | None = field(default=None, init=False)
    rtc_config: Any | None = field(default=None, init=False)
    # 同步模式本地复用队列、短时状态历史缓存与性能统计。
    action_queue: deque[np.ndarray] = field(default_factory=deque, init=False)
    pending_state_history: list[tuple[float, list[float]]] = field(default_factory=list, init=False)
    prediction_count: int = field(default=0, init=False)
    queue_clear_count: int = field(default=0, init=False)
    model_load_s: float = field(default=0.0, init=False)
    last_server_ms: float = field(default=0.0, init=False)
    last_rtt_ms: float = field(default=0.0, init=False)
    last_payload_bytes: int = field(default=0, init=False)
    # 最近一次远端推理的细粒度分阶段耗时（毫秒）与收发载荷字节数。
    last_timing: dict[str, float] = field(default_factory=dict, init=False)
    # 持久 HTTP/1.1 连接与线程锁。
    parsed_host: str = field(default="", init=False)
    parsed_port: int = field(default=80, init=False)
    connection: http.client.HTTPConnection | None = field(default=None, init=False)
    io_lock: Lock = field(default_factory=Lock, init=False)

    def __post_init__(self) -> None:
        parsed = urlparse(self.base_url if "://" in self.base_url else f"http://{self.base_url}")
        if not parsed.hostname:
            raise ValueError(f"无效的远端推理地址: {self.base_url}")
        self.parsed_host = parsed.hostname
        self.parsed_port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.fetch_health()

    def ensure_connection(self) -> http.client.HTTPConnection:
        """复用持久 HTTP/1.1 连接并在新建时开启 ``TCP_NODELAY``。"""
        if self.connection is None:
            conn = http.client.HTTPConnection(
                self.parsed_host,
                self.parsed_port,
                timeout=self.timeout_s,
            )
            conn.connect()
            if conn.sock is not None:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.connection = conn
        return self.connection

    def drop_connection(self) -> None:
        """关闭并丢弃当前失效的 TCP 连接。"""
        if self.connection is not None:
            try:
                self.connection.close()
            finally:
                self.connection = None

    def send_http(self, method: str, path: str, body: bytes | None = None) -> bytes:
        """通过持久连接发送 HTTP 请求；遇到陈旧长连接断开时自动重连一次。"""
        headers = {"Connection": "keep-alive"}
        if body is not None:
            headers["Content-Type"] = "application/octet-stream"
            headers["Content-Length"] = str(len(body))
        with self.io_lock:
            for attempt in range(2):
                try:
                    conn = self.ensure_connection()
                    conn.request(method, path, body=body, headers=headers)
                    resp = conn.getresponse()
                    data = resp.read()
                    if resp.status != 200:
                        detail = data.decode("utf-8", errors="replace")
                        raise RuntimeError(f"远端推理返回 HTTP {resp.status}: {detail}")
                    return data
                except (http.client.HTTPException, OSError):
                    self.drop_connection()
                    if attempt == 1:
                        raise
        raise RuntimeError("远端推理请求重试耗尽")

    def fetch_health(self) -> dict[str, Any]:
        """查询服务端健康状态并同步动作块长度、RTC 支持与推荐图像尺寸。"""
        info = json.loads(self.send_http("GET", "/health").decode("utf-8"))
        self.policy_type = str(info.get("policy_type", "unknown"))
        self.chunk_size = int(info.get("chunk_size", 30))
        self.n_action_steps = int(self.action_steps or info.get("n_action_steps", 8))
        self.rtc_supported = bool(info.get("rtc_supported", False))
        self.rtc_training_max_delay = int(info.get("rtc_training_max_delay", 0))
        self.effective_image_size = (
            self.image_size if self.image_size is not None else info.get("image_max_side")
        )
        self.camera_names = list(info.get("camera_names", ["global", "wrist"]))
        self.state_dim = int(info.get("state_dim", 13))
        offsets = info.get("state_history_offsets_s")
        self.state_history_offsets_s = list(offsets) if offsets else None
        return info

    def runtime_info(self) -> dict[str, Any]:
        """返回与本地运行时结构一致的远端策略能力元数据。"""
        return {
            "policy_type": self.policy_type,
            "device": self.device,
            "inference_dtype": None,
            "chunk_size": self.chunk_size,
            "n_action_steps": self.n_action_steps,
            "rtc_supported": self.rtc_supported,
            "rtc_training_max_delay": self.rtc_training_max_delay,
            "image_max_side": self.effective_image_size,
            "camera_names": list(self.camera_names),
            "state_dim": self.state_dim,
            "state_history_offsets_s": (
                list(self.state_history_offsets_s)
                if self.state_history_offsets_s is not None
                else None
            ),
        }

    def configure_rtc(self, rtc_config: Any | None) -> None:
        """记录客户端 RTC 参数，并根据服务端 checkpoint 校验模式。"""
        if rtc_config is not None and rtc_config.enabled:
            if getattr(rtc_config, "mode", "guided") == "trained":
                from welding_path_vla.policies.rtc import validate_trained_rtc

                validate_trained_rtc(
                    rtc_config.execution_horizon, self.chunk_size, self.rtc_training_max_delay
                )
            elif not self.rtc_supported:
                raise ValueError(f"远端策略 {self.policy_type} 不支持 RTC 推理")
        self.rtc_config = rtc_config

    def record_state(self, observation: Observation) -> None:
        """当远端策略启用短时状态历史时，缓存动作复用期间的中间状态随下次请求发送。"""
        if not self.state_history_offsets_s:
            return
        self.pending_state_history.append(
            (float(observation.timestamp), np.asarray(observation.state, dtype=np.float32).tolist())
        )
        # 只保留最近一段窗口，防止长时间未请求时无界增长。
        if len(self.pending_state_history) > 64:
            self.pending_state_history = self.pending_state_history[-64:]

    def clear_state_history(self) -> bool:
        """T3 预热样本在首次请求前仅缓存在本地，清除后不再发给服务端。"""
        had_history = bool(self.pending_state_history)
        self.pending_state_history.clear()
        return had_history

    def discard_pending_actions(self) -> None:
        """限幅后清空旧锚点的余下动作，下拍依据最新实测位姿重新请求。"""
        self.action_queue.clear()
        self.queue_clear_count += 1

    def seed_inference(self, seed: int) -> None:
        """兼容仿真部署接口；远端随机种子由服务端维护。"""
        del seed

    def reset(self) -> None:
        """清空本地队列与状态历史缓存，并通知远端服务端重置策略状态。"""
        self.action_queue.clear()
        self.clear_state_history()
        self.prediction_count = 0
        self.queue_clear_count = 0
        self.send_http("POST", "/reset", b"")

    def close(self) -> None:
        """关闭到远端推理服务的持久 TCP 连接。"""
        with self.io_lock:
            self.drop_connection()

    def build_predict_payload(
        self,
        observation: Observation,
        rtc_header: dict[str, Any] | None = None,
        extra_blobs: list[bytes] | None = None,
    ) -> bytes:
        """将当前观测与可选 RTC 前缀打包为精简二进制请求体。"""
        camera_names = list(observation.images.keys())
        blobs = [
            encode_rgb_jpeg(
                observation.images[name],
                max_side=self.effective_image_size,
                quality=self.jpeg_quality,
            )
            for name in camera_names
        ]
        if extra_blobs:
            blobs.extend(extra_blobs)
        history_to_send = self.pending_state_history if self.pending_state_history else None
        header = {
            "timestamp": float(observation.timestamp),
            "camera_names": camera_names,
            "state": np.asarray(observation.state, dtype=np.float64).tolist(),
            "instruction": observation.instruction,
            "direction": observation.direction,
            "welding_speed_mps": observation.welding_speed_mps,
            "work_angle_deg": observation.work_angle_deg,
            "travel_angle_deg": observation.travel_angle_deg,
            "tool_roll_deg": observation.tool_roll_deg,
            "state_history": history_to_send,
            "rtc": rtc_header,
        }
        self.pending_state_history = []
        return pack_binary_message(header, blobs)

    def record_remote_timing(
        self,
        *,
        client_encode_ms: float,
        http_rtt_ms: float,
        client_decode_ms: float,
        request_bytes: int,
        response_bytes: int,
        header: dict[str, Any],
    ) -> None:
        """汇总单次远端推理的客户端编码、网络传输、服务端处理与解包耗时。"""
        server_infer_ms = float(header.get("server_infer_ms", 0.0))
        server_decode_ms = float(header.get("server_decode_ms", 0.0))
        server_lock_wait_ms = float(header.get("server_lock_wait_ms", 0.0))
        server_pack_ms = float(header.get("server_pack_ms", 0.0))
        server_total_ms = float(
            header.get(
                "server_total_ms",
                server_decode_ms + server_lock_wait_ms + server_infer_ms + server_pack_ms,
            )
        )
        network_ms = max(0.0, http_rtt_ms - server_total_ms)
        total_e2e_ms = client_encode_ms + http_rtt_ms + client_decode_ms
        self.last_server_ms = server_infer_ms
        self.last_rtt_ms = http_rtt_ms
        self.last_payload_bytes = request_bytes
        self.last_timing = {
            "client_encode_ms": client_encode_ms,
            "network_ms": network_ms,
            "http_rtt_ms": http_rtt_ms,
            "server_decode_ms": server_decode_ms,
            "server_lock_wait_ms": server_lock_wait_ms,
            "server_infer_ms": server_infer_ms,
            "server_pack_ms": server_pack_ms,
            "server_total_ms": server_total_ms,
            "client_decode_ms": client_decode_ms,
            "total_e2e_ms": total_e2e_ms,
            "request_bytes": float(request_bytes),
            "response_bytes": float(response_bytes),
        }

    def predict_absolute_chunk(self, observation: Observation) -> np.ndarray:
        """同步请求远端推理，返回前 ``n_action_steps`` 个世界系 9D 目标。"""
        self.prediction_count += 1
        encode_started = perf_counter()
        payload = self.build_predict_payload(observation)
        client_encode_ms = (perf_counter() - encode_started) * 1000.0
        http_started = perf_counter()
        raw_response = self.send_http("POST", "/predict", payload)
        http_rtt_ms = (perf_counter() - http_started) * 1000.0
        decode_started = perf_counter()
        header, blobs = unpack_binary_message(raw_response)
        absolute = bytes_to_array(blobs[0], header["absolute_shape"], np.float64)
        client_decode_ms = (perf_counter() - decode_started) * 1000.0
        self.record_remote_timing(
            client_encode_ms=client_encode_ms,
            http_rtt_ms=http_rtt_ms,
            client_decode_ms=client_decode_ms,
            request_bytes=len(payload),
            response_bytes=len(raw_response),
            header=header,
        )
        return absolute[: self.n_action_steps]

    def select_action(self, observation: Observation) -> np.ndarray:
        """同步模式下逐点弹出世界系目标，队列耗尽时触发一次远端预测。"""
        self.record_state(observation)
        if not self.action_queue:
            self.action_queue.extend(self.predict_absolute_chunk(observation))
        return self.action_queue.popleft()

    def predict_rtc_chunk(
        self,
        observation: Observation,
        prev_abs: Any | None = None,
        prev_orig: Any | None = None,
        inference_delay: int = 0,
        execution_horizon: int = 12,
        pad_to_horizon: bool = False,
    ) -> tuple[Any, Any]:
        """向远端服务发起带 SE(3) 前缀引导的 RTC 动作块预测。"""
        import torch

        self.prediction_count += 1
        max_guidance_weight = float(getattr(self.rtc_config, "max_guidance_weight", 10.0))
        schedule = getattr(self.rtc_config, "prefix_attention_schedule", "EXP")
        schedule_name = schedule.name if hasattr(schedule, "name") else str(schedule)

        extra_blobs: list[bytes] = []
        prev_abs_shape = None
        prev_orig_shape = None
        if prev_abs is not None and prev_abs.numel() > 0:
            # 仅上传前缀窗口内所需步数，减少网络负载。
            prev_abs_shape, prev_abs_bytes = tensor_to_bytes(
                prev_abs[:execution_horizon], np.float64
            )
            extra_blobs.append(prev_abs_bytes)
        elif prev_orig is not None and prev_orig.numel() > 0:
            prev_orig_shape, prev_orig_bytes = tensor_to_bytes(
                prev_orig[:execution_horizon], np.float32
            )
            extra_blobs.append(prev_orig_bytes)

        rtc_header = {
            "mode": getattr(self.rtc_config, "mode", "guided"),
            "inference_delay": int(inference_delay),
            "execution_horizon": int(execution_horizon),
            "max_guidance_weight": max_guidance_weight,
            "prefix_attention_schedule": schedule_name,
            "pad_to_horizon": bool(pad_to_horizon),
            "prev_abs_shape": prev_abs_shape,
            "prev_orig_shape": prev_orig_shape,
        }
        encode_started = perf_counter()
        payload = self.build_predict_payload(
            observation, rtc_header=rtc_header, extra_blobs=extra_blobs
        )
        client_encode_ms = (perf_counter() - encode_started) * 1000.0
        http_started = perf_counter()
        raw_response = self.send_http("POST", "/predict", payload)
        http_rtt_ms = (perf_counter() - http_started) * 1000.0
        decode_started = perf_counter()
        header, blobs = unpack_binary_message(raw_response)
        original = torch.from_numpy(bytes_to_array(blobs[0], header["original_shape"], np.float32))
        absolute = torch.from_numpy(bytes_to_array(blobs[1], header["absolute_shape"], np.float64))
        client_decode_ms = (perf_counter() - decode_started) * 1000.0
        self.record_remote_timing(
            client_encode_ms=client_encode_ms,
            http_rtt_ms=http_rtt_ms,
            client_decode_ms=client_decode_ms,
            request_bytes=len(payload),
            response_bytes=len(raw_response),
            header=header,
        )
        return original, absolute


__all__ = [
    "PolicyInferenceServer",
    "RemoteLeRobotRuntime",
    "decode_rgb_jpeg",
    "encode_rgb_jpeg",
    "pack_binary_message",
    "unpack_binary_message",
]
