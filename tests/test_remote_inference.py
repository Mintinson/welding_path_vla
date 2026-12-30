"""远端推理服务端、零显存客户端代理与多策略家族泛化集成测试。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.rtc import ActionQueue, LatencyTracker
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot_robot_welding.rollout import WeldingRTCInferenceEngine

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.factory import get_policy_pipeline
from welding_path_vla.policies.remote import (
    PolicyInferenceServer,
    RemoteLeRobotRuntime,
    decode_rgb_jpeg,
    detect_image_max_side,
    encode_rgb_jpeg,
    pack_binary_message,
    unpack_binary_message,
)
from welding_path_vla.policies.rtc import TrainedRTCConfig
from welding_path_vla.policies.sla.runtime import SLARuntime
from welding_path_vla.policies.spec import POLICY_SPECS


class DummyServerRuntime:
    """模拟支持 RTC 的 PyTorch 运行时，记录收到的观测条件与 RTC 前缀参数。"""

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

    def runtime_info(self) -> dict:
        return {
            "policy_type": "vla_adapter",
            "device": self.device,
            "inference_dtype": self.inference_dtype,
            "chunk_size": 12,
            "n_action_steps": 6,
            "rtc_supported": True,
            "image_max_side": 224,
            "camera_names": ["global", "wrist"],
            "state_dim": 13,
            "state_history_offsets_s": None,
        }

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


class DummyJAXSLARuntime:
    """模拟无 ``.policy`` 属性、不支持 RTC 的原生 JAX SLA 运行时。"""

    def __init__(self) -> None:
        self.reset_calls = 0
        self.seen_directions: list[str | None] = []
        self.seen_shapes: list[dict[str, tuple[int, ...]]] = []

    def runtime_info(self) -> dict:
        return {
            "policy_type": "sla",
            "device": "cuda:0",
            "inference_dtype": None,
            "chunk_size": 30,
            "n_action_steps": 8,
            "rtc_supported": False,
            "image_max_side": 224,
            "camera_names": ["global", "wrist"],
            "state_dim": 13,
            "state_history_offsets_s": None,
        }

    def reset(self) -> None:
        self.reset_calls += 1

    def predict_absolute_chunk(self, observation: Observation) -> np.ndarray:
        self.seen_directions.append(observation.direction)
        self.seen_shapes.append({k: v.shape for k, v in observation.images.items()})
        sign = -1.0 if observation.direction == "reverse" else 1.0
        return np.full((8, 9), sign * 0.25, dtype=np.float64)


class DummyStateHistoryRuntime:
    """模拟启用短时状态历史的 ``traj_vla_qwen`` 运行时。"""

    def __init__(self) -> None:
        self.replayed_batches: list[list[tuple[float, np.ndarray]]] = []

    def runtime_info(self) -> dict:
        return {
            "policy_type": "traj_vla_qwen",
            "device": "cpu",
            "inference_dtype": None,
            "chunk_size": 10,
            "n_action_steps": 3,
            "rtc_supported": False,
            "image_max_side": 224,
            "camera_names": ["global", "wrist"],
            "state_dim": 13,
            "state_history_offsets_s": [-8 / 30, -4 / 30, 0.0],
        }

    def reset(self) -> None:
        self.replayed_batches.clear()

    def replay_state_history(self, samples: list[tuple[float, np.ndarray]]) -> None:
        self.replayed_batches.append(samples)

    def predict_absolute_chunk(self, observation: Observation) -> np.ndarray:
        del observation
        return np.zeros((3, 9), dtype=np.float64)


def make_sample_observation(direction: str = "forward", timestamp: float = 1.25) -> Observation:
    """构造带双目 640x480 图像与 13D 状态的测试观测。"""
    global_img = np.full((480, 640, 3), 120, dtype=np.uint8)
    wrist_img = np.full((480, 640, 3), 180, dtype=np.uint8)
    state = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.35, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0])
    return Observation(
        timestamp=timestamp,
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


def test_detect_image_max_side_supports_pi0_and_xvla_configs() -> None:
    """图像长边推断应同时兼容 resize_imgs_with_padding 与 pi0/pi05 的 image_resolution。"""
    assert detect_image_max_side(SimpleNamespace(resize_imgs_with_padding=[256, 256])) == 256
    assert detect_image_max_side(SimpleNamespace(image_resolution=(224, 224))) == 224
    assert detect_image_max_side(SimpleNamespace()) is None


@pytest.mark.parametrize("trained", [False, True])
def test_remote_runtime_sync_and_rtc_round_trip(trained, monkeypatch) -> None:
    """客户端代理应完整透传方向条件、缩放 JPEG 图像、RTC 前缀与 reset。"""
    dummy_runtime = DummyServerRuntime()
    if trained:
        runtime_info = dummy_runtime.runtime_info()
        runtime_info.update(rtc_supported=False, rtc_training_max_delay=2)
        monkeypatch.setattr(dummy_runtime, "runtime_info", lambda: runtime_info)
    server = PolicyInferenceServer(dummy_runtime, host="127.0.0.1", port=0)
    server.start_in_thread()
    client = RemoteLeRobotRuntime(f"http://127.0.0.1:{server.bound_port}", timeout_s=3.0)
    try:
        assert client.policy_type == "vla_adapter"
        assert client.chunk_size == 12
        assert client.n_action_steps == 6
        assert client.rtc_supported is not trained
        assert client.effective_image_size == 224

        fwd_chunk = client.predict_absolute_chunk(make_sample_observation("forward"))
        rev_chunk = client.predict_absolute_chunk(make_sample_observation("reverse"))
        assert fwd_chunk.shape == (6, 9)
        assert np.allclose(fwd_chunk, -rev_chunk)
        assert dummy_runtime.records[0]["image_shapes"] == {
            "global": (168, 224, 3),
            "wrist": (168, 224, 3),
        }
        assert client.last_rtt_ms > 0.0 and client.last_payload_bytes < 40_000

        config_class = TrainedRTCConfig if trained else RTCConfig
        rtc_config = config_class(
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
            inference_delay=2,
            execution_horizon=10,
        )
        assert dummy_runtime.records[-1]["direction"] == "reverse"
        assert dummy_runtime.records[-1]["inference_delay"] == 2
        assert isinstance(dummy_runtime.rtc_configs[-1], TrainedRTCConfig) == trained
        assert dummy_runtime.records[-1]["prev_abs_shape"] == (10, 9)
        assert torch.allclose(abs1, abs0 + 10.0)

        client.reset()
        assert dummy_runtime.reset_calls == 1
    finally:
        client.close()
        server.shutdown()


def test_remote_server_serves_jax_style_sla_runtime_without_policy_attr(monkeypatch) -> None:
    """无 ``.policy`` 属性的 JAX SLA 运行时应能直接通过远端服务完成同步推理并拒绝 RTC。"""
    import importlib.util
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    spec = importlib.util.spec_from_file_location(
        "serve_policy_mod", Path("scripts/serve_policy.py")
    )
    assert spec is not None and spec.loader is not None
    serve_policy_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(serve_policy_mod)

    sla_dummy = DummyJAXSLARuntime()
    serve_policy_mod.warmup_runtime(sla_dummy, AppConfig(), use_rtc=False, execution_horizon=12)
    assert sla_dummy.reset_calls == 1

    server = PolicyInferenceServer(sla_dummy, host="127.0.0.1", port=0)
    server.start_in_thread()
    client = RemoteLeRobotRuntime(f"http://127.0.0.1:{server.bound_port}", timeout_s=3.0)
    try:
        info = client.runtime_info()
        assert info["policy_type"] == "sla"
        assert info["chunk_size"] == 30
        assert info["rtc_supported"] is False
        assert info["image_max_side"] == 224

        fwd = client.select_action(make_sample_observation("forward"))
        assert fwd.shape == (9,) and np.allclose(fwd, 0.25)
        client.reset()
        rev = client.select_action(make_sample_observation("reverse"))
        assert np.allclose(rev, -0.25)
        assert sla_dummy.seen_shapes[-1] == {"global": (168, 224, 3), "wrist": (168, 224, 3)}

        with pytest.raises(ValueError, match="不支持 RTC"):
            client.configure_rtc(RTCConfig(enabled=True))
        for mode in ("guided", "trained"):
            with pytest.raises(ValueError, match="远端策略 sla 不支持 RTC 推理"):
                server.ensure_server_rtc({"mode": mode})
    finally:
        client.close()
        server.shutdown()


def test_remote_sla_trained_rtc_reanchors_world_prefix(monkeypatch):
    """用真实 SLA runtime 和小张量替身验证远端前缀往返。"""
    runtime = SLARuntime(
        model=SimpleNamespace(action_dim=32),
        assets={
            "policy": {"action_horizon": 5, "parameters": {"rtc_training_max_delay": 2}},
            "stats": {"action": {"q01": [-1.0] * 9, "q99": [1.0] * 9}},
        },
        tokenizer=None,
        device="cpu",
        action_steps=2,
        inference_steps=2,
        rng=None,
    )
    observation = make_sample_observation()
    world_prefix = torch.tensor(
        [[0.36, 0, 0.4, 1, 0, 0, 0, 1, 0], [0.37, 0, 0.4, 1, 0, 0, 0, 1, 0]],
        dtype=torch.float64,
    )

    def sample(batch, *, action_prefix, action_prefix_mask):
        assert action_prefix.shape == (1, 5, 32)
        np.testing.assert_array_equal(action_prefix_mask, [[True, True, False, False, False]])
        np.testing.assert_allclose(action_prefix[0, :2, 0], [0.01, 0.02], atol=1e-6)
        result = action_prefix[..., :9].copy()
        result[0, 2:] = result[0, 1]
        return result

    monkeypatch.setattr(runtime, "predict_normalized", sample)
    server = PolicyInferenceServer(runtime, host="127.0.0.1", port=0)
    server.start_in_thread()
    client = RemoteLeRobotRuntime(f"http://127.0.0.1:{server.bound_port}", timeout_s=3.0)
    try:
        client.configure_rtc(TrainedRTCConfig(execution_horizon=3))
        original, absolute = client.predict_rtc_chunk(
            observation, prev_abs=world_prefix, inference_delay=2, execution_horizon=3
        )
        assert original.shape == absolute.shape == (5, 9)
        torch.testing.assert_close(absolute[:2], world_prefix, atol=1e-6, rtol=0)
    finally:
        client.close()
        server.shutdown()


def test_remote_sla_guided_it_rtc_reanchors_prefix_and_builds_weights(monkeypatch):
    """验证真实 SLARuntime 在远端 IT-RTC（guided）下完成重锚定、权重构造与动作掩码。"""
    runtime = SLARuntime(
        model=SimpleNamespace(action_dim=32),
        assets={
            "policy": {"action_horizon": 5, "parameters": {"rtc_training_max_delay": 0}},
            "stats": {"action": {"q01": [-1.0] * 9, "q99": [1.0] * 9}},
        },
        tokenizer=None,
        device="cpu",
        action_steps=2,
        inference_steps=2,
        rng=None,
    )
    observation = make_sample_observation()
    world_prefix = torch.tensor(
        [
            [0.36, 0, 0.4, 1, 0, 0, 0, 1, 0],
            [0.37, 0, 0.4, 1, 0, 0, 0, 1, 0],
            [0.38, 0, 0.4, 1, 0, 0, 0, 1, 0],
        ],
        dtype=torch.float64,
    )
    seen = {}

    def sample(batch, *, guided_prefix=None, guided_weights=None, max_guidance_weight=None):
        seen["guided_prefix"] = guided_prefix
        seen["guided_weights"] = guided_weights
        seen["max_guidance_weight"] = max_guidance_weight
        if guided_prefix is None:
            identity = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32)
            return np.broadcast_to(identity, (1, 5, 9)).copy()
        result = guided_prefix[..., :9].copy()
        result[0, 3:] = result[0, 2]
        return result

    monkeypatch.setattr(runtime, "predict_normalized", sample)
    server = PolicyInferenceServer(runtime, host="127.0.0.1", port=0)
    server.start_in_thread()
    client = RemoteLeRobotRuntime(f"http://127.0.0.1:{server.bound_port}", timeout_s=3.0)
    try:
        assert client.rtc_supported is True
        client.configure_rtc(
            RTCConfig(
                enabled=True,
                execution_horizon=3,
                max_guidance_weight=7.5,
                prefix_attention_schedule=RTCAttentionSchedule.EXP,
            )
        )
        # 首块无前缀时退化为无引导前向
        orig0, abs0 = client.predict_rtc_chunk(observation, inference_delay=0, execution_horizon=3)
        assert orig0.shape == abs0.shape == (5, 9)
        assert seen["guided_prefix"] is None

        # 带上一块世界系前缀时构造对齐前缀与掩码权重（padding 维 9..31 权重为 0）
        orig1, abs1 = client.predict_rtc_chunk(
            observation, prev_abs=world_prefix, inference_delay=2, execution_horizon=3
        )
        assert orig1.shape == abs1.shape == (5, 9)
        assert seen["guided_prefix"].shape == (1, 5, 32)
        assert seen["guided_weights"].shape == (1, 5, 32)
        assert seen["max_guidance_weight"] == pytest.approx(7.5)
        np.testing.assert_allclose(seen["guided_prefix"][0, :3, 0], [0.01, 0.02, 0.03], atol=1e-6)
        assert np.all(seen["guided_weights"][0, :2, :9] == 1.0)
        assert np.all(seen["guided_weights"][0, 3:, :] == 0.0)
        assert np.all(seen["guided_weights"][0, :, 9:] == 0.0)
        torch.testing.assert_close(abs1[:3], world_prefix, atol=1e-6, rtol=0)
    finally:
        client.close()
        server.shutdown()


def test_remote_runtime_forwards_state_history_for_traj_vla() -> None:
    """启用短时状态历史的策略在远端同步复用期间应把中间状态补录回服务端。"""
    hist_runtime = DummyStateHistoryRuntime()
    server = PolicyInferenceServer(hist_runtime, host="127.0.0.1", port=0)
    server.start_in_thread()
    client = RemoteLeRobotRuntime(f"http://127.0.0.1:{server.bound_port}", timeout_s=3.0)
    try:
        assert client.state_history_offsets_s == [-8 / 30, -4 / 30, 0.0]
        # T3 扰动前缓存的接近帧不应进入接管后的首次远端请求。
        client.record_state(make_sample_observation("forward", timestamp=-0.1))
        assert client.clear_state_history() and not client.pending_state_history
        # 前 3 步消费第 1 块，第 4 步触发第 2 次远端预测时应携带前 3 步的中间状态。
        for step in range(4):
            client.select_action(make_sample_observation("forward", timestamp=step / 30.0))
        assert len(hist_runtime.replayed_batches) == 2
        assert len(hist_runtime.replayed_batches[0]) == 1
        assert len(hist_runtime.replayed_batches[1]) == 3
    finally:
        client.close()
        server.shutdown()


def test_all_policy_pipelines_expose_load_runtime_and_sla_runtime_info() -> None:
    """全部策略家族工厂均应提供统一 ``load_runtime``，且 ``SLARuntime.runtime_info`` 字段完整。"""
    for family in (*POLICY_SPECS, "sla"):
        pipeline = get_policy_pipeline(family)
        assert callable(getattr(pipeline, "load_runtime", None))

    sla_stub = SLARuntime(
        model=None,
        assets={"policy": {"action_horizon": 30, "action_steps": 8}},
        tokenizer=None,
        device="cuda:0",
        action_steps=8,
        inference_steps=10,
        rng=None,
    )
    info = sla_stub.runtime_info()
    assert info["policy_type"] == "sla"
    assert info["chunk_size"] == 30
    assert info["n_action_steps"] == 8
    assert info["image_max_side"] == 224
    assert info["rtc_supported"] is True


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
