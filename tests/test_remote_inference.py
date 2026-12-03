"""远端推理服务端、零显存客户端代理与 RTC 闭环集成测试。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.rtc import ActionQueue, LatencyTracker
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot_robot_welding.rollout import WeldingRTCInferenceEngine

from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.remote import (
    PolicyInferenceServer,
    RemoteLeRobotRuntime,
    decode_rgb_jpeg,
    encode_rgb_jpeg,
    pack_binary_message,
    unpack_binary_message,
)


class DummyServerRuntime:
    """模拟服务端 LeRobotRuntime，记录收到的观测条件与 RTC 前缀参数。"""

    def __init__(self) -> None:
        self.device = "cpu"
        self.inference_dtype = "bfloat16"
        self.reset_calls = 0
        self.rtc_configs: list[RTCConfig | None] = []
        self.records: list[dict] = []
        self.policy = SimpleNamespace(
            config=SimpleNamespace(
                type="vla_adapter",
                chunk_size=12,
                n_action_steps=6,
                action_head="flow_matching",
                resize_imgs_with_padding=[224, 224],
                rtc_config=None,
            ),
            rtc_processor=None,
            init_rtc_processor=self.init_rtc_processor,
        )

    def init_rtc_processor(self) -> None:
        self.policy.rtc_processor = object() if self.policy.config.rtc_config is not None else None

    def configure_rtc(self, rtc_config: RTCConfig | None) -> None:
        self.policy.config.rtc_config = rtc_config
        self.init_rtc_processor()
        self.rtc_configs.append(rtc_config)

    def reset(self) -> None:
        self.reset_calls += 1

    def predict_absolute_chunk(self, observation: Observation) -> np.ndarray:
        self.records.append(
            {
                "mode": "sync",
                "direction": observation.direction,
                "instruction": observation.instruction,
                "image_shapes": {k: v.shape for k, v in observation.images.items()},
                "state": observation.state.copy(),
            }
        )
        base = np.arange(6 * 9, dtype=np.float64).reshape(6, 9) * 0.01
        if observation.direction == "reverse":
            base = -base
        return base

    def predict_rtc_chunk(
        self,
        observation: Observation,
        prev_abs: torch.Tensor | None = None,
        prev_orig: torch.Tensor | None = None,
        inference_delay: int = 0,
        execution_horizon: int = 12,
        pad_to_horizon: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.records.append(
            {
                "mode": "rtc",
                "direction": observation.direction,
                "instruction": observation.instruction,
                "image_shapes": {k: v.shape for k, v in observation.images.items()},
                "inference_delay": inference_delay,
                "execution_horizon": execution_horizon,
                "pad_to_horizon": pad_to_horizon,
                "prev_abs_shape": None if prev_abs is None else tuple(prev_abs.shape),
                "prev_orig_shape": None if prev_orig is None else tuple(prev_orig.shape),
            }
        )
        original = torch.linspace(0.0, 1.0, 12 * 9, dtype=torch.float32).reshape(12, 9)
        absolute = torch.linspace(0.0, 2.0, 12 * 9, dtype=torch.float64).reshape(12, 9)
        if prev_abs is not None:
            absolute = absolute + 10.0
        return original, absolute


def make_sample_observation(direction: str = "forward") -> Observation:
    """构造带双目 640x480 图像与 13D 状态的测试观测。"""
    global_img = np.full((480, 640, 3), 120, dtype=np.uint8)
    wrist_img = np.full((480, 640, 3), 180, dtype=np.uint8)
    state = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.35, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0])
    return Observation(
        timestamp=1.25,
        images={"global": global_img, "wrist": wrist_img},
        state=state,
        instruction="Weld along the circular seam around the top rim of the pipe.",
        direction=direction,
        welding_speed_mps=0.02,
        work_angle_deg=45.0,
        travel_angle_deg=10.0,
        tool_roll_deg=-20.0,
    )


def test_binary_frame_and_aspect_preserving_jpeg_round_trip() -> None:
    """二进制帧编解码应无损还原多段载荷，且等比缩放保持 4:3 长宽比。"""
    payload = pack_binary_message({"a": 1, "name": "pipe"}, [b"hello", b"\x00\x01\x02"])
    header, blobs = unpack_binary_message(payload)
    assert header["a"] == 1 and header["name"] == "pipe"
    assert blobs == [b"hello", b"\x00\x01\x02"]

    src = np.zeros((480, 640, 3), dtype=np.uint8)
    src[:, :, 0] = 200
    encoded = encode_rgb_jpeg(src, max_side=224, quality=92)
    decoded = decode_rgb_jpeg(encoded)
    assert decoded.shape == (168, 224, 3)
    assert decoded[:, :, 0].mean() > 190


def test_remote_runtime_sync_and_rtc_round_trip() -> None:
    """客户端代理应完整透传方向条件、缩放 JPEG 图像、RTC 前缀与 reset。"""
    dummy_runtime = DummyServerRuntime()
    server = PolicyInferenceServer(dummy_runtime, host="127.0.0.1", port=0)
    server.start_in_thread()
    client = RemoteLeRobotRuntime(f"http://127.0.0.1:{server.bound_port}", timeout_s=3.0)
    try:
        assert client.policy_type == "vla_adapter"
        assert client.chunk_size == 12
        assert client.n_action_steps == 6
        assert client.rtc_supported is True
        assert client.effective_image_size == 224

        # 同步模式验证 forward/reverse 方向透传与等比缩小
        fwd_chunk = client.predict_absolute_chunk(make_sample_observation("forward"))
        rev_chunk = client.predict_absolute_chunk(make_sample_observation("reverse"))
        assert fwd_chunk.shape == (6, 9)
        assert np.allclose(fwd_chunk, -rev_chunk)
        assert dummy_runtime.records[0]["image_shapes"] == {
            "global": (168, 224, 3),
            "wrist": (168, 224, 3),
        }
        assert client.last_rtt_ms > 0.0 and client.last_payload_bytes < 40_000

        # RTC 模式验证首次无前缀与二次带 SE(3) 前缀
        rtc_config = RTCConfig(
            enabled=True,
            prefix_attention_schedule=RTCAttentionSchedule.EXP,
            max_guidance_weight=8.5,
            execution_horizon=10,
        )
        client.configure_rtc(rtc_config)
        orig0, abs0 = client.predict_rtc_chunk(
            make_sample_observation("forward"),
            prev_abs=None,
            inference_delay=0,
            execution_horizon=10,
        )
        assert orig0.shape == (12, 9) and abs0.shape == (12, 9)
        assert dummy_runtime.records[-1]["prev_abs_shape"] is None

        prev_abs = torch.ones((15, 9), dtype=torch.float64)
        _, abs1 = client.predict_rtc_chunk(
            make_sample_observation("reverse"),
            prev_abs=prev_abs,
            inference_delay=4,
            execution_horizon=10,
        )
        assert dummy_runtime.records[-1]["direction"] == "reverse"
        assert dummy_runtime.records[-1]["inference_delay"] == 4
        # 客户端应自动截断到 execution_horizon=10 再上传，节省带宽
        assert dummy_runtime.records[-1]["prev_abs_shape"] == (10, 9)
        assert torch.allclose(abs1, abs0 + 10.0)

        client.reset()
        assert dummy_runtime.reset_calls == 1
    finally:
        client.close()
        server.shutdown()


def test_welding_rtc_engine_works_transparently_with_remote_runtime() -> None:
    """WeldingRTCInferenceEngine 接入 RemoteLeRobotRuntime 后应与本地一致完成融合。"""
    from lerobot.utils.feature_utils import hw_to_dataset_features

    from welding_path_vla.core.config import TaskConfig
    from welding_path_vla.dataset.actions import ABSOLUTE_ACTION_NAMES
    from welding_path_vla.dataset.export_lerobot import OBSERVATION_STATE_NAMES

    dummy_runtime = DummyServerRuntime()
    server = PolicyInferenceServer(dummy_runtime, host="127.0.0.1", port=0)
    server.start_in_thread()
    client = RemoteLeRobotRuntime(f"http://127.0.0.1:{server.bound_port}", timeout_s=3.0)
    try:
        rtc_config = RTCConfig(
            enabled=True,
            prefix_attention_schedule=RTCAttentionSchedule.EXP,
            max_guidance_weight=10.0,
            execution_horizon=8,
        )
        client.configure_rtc(rtc_config)
        robot = SimpleNamespace(
            cameras={"global": object(), "wrist": object()},
            task=TaskConfig(direction="reverse"),
        )
        obs_features = {
            **{f"{name}.pos": float for name in OBSERVATION_STATE_NAMES},
            "global": (480, 640, 3),
            "wrist": (480, 640, 3),
        }
        hw_features = hw_to_dataset_features(obs_features, "observation")
        action_keys = [f"{name}.pos" for name in ABSOLUTE_ACTION_NAMES]
        engine = WeldingRTCInferenceEngine(
            runtime=client,
            task="Weld along the pipe.",
            robot=robot,
            hw_features=hw_features,
            keys=action_keys,
            rtc_config=rtc_config,
            fps=30.0,
            queue_threshold=10,
        )
        raw_obs = {
            **{f"{name}.pos": 0.0 for name in OBSERVATION_STATE_NAMES},
            "tcp_qw.pos": 1.0,
            "global": np.zeros((480, 640, 3), dtype=np.uint8),
            "wrist": np.zeros((480, 640, 3), dtype=np.uint8),
        }
        queue = ActionQueue(rtc_config)
        tracker = LatencyTracker()
        elapsed0 = engine.infer_once(raw_obs, queue, tracker, 1.0 / 30.0)
        tracker.add(elapsed0)
        assert queue.qsize() == 12
        _ = queue.get()
        elapsed1 = engine.infer_once(raw_obs, queue, tracker, 1.0 / 30.0)
        assert elapsed1 > 0.0
        assert engine.inference_count == 2
        assert dummy_runtime.records[-1]["direction"] == "reverse"
        assert dummy_runtime.records[-1]["prev_abs_shape"] == (8, 9)
    finally:
        client.close()
        server.shutdown()
