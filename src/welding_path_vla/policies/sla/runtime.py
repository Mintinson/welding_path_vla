"""SLA 的 JAX 推理和共享 TCP 锚点动作队列。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from welding_path_vla.core.geometry import (
    absolute_ee_actions_from_relative,
    relative_ee_actions_from_absolute,
)
from welding_path_vla.core.rtc import (
    rtc_prefix_weights,
    validate_trained_rtc,
    validate_trained_rtc_prefix,
)
from welding_path_vla.dataset.task_parameters import (
    DIRECTION_CODES,
    TASK_DIRECTION,
    TASK_PARAMETERS,
)
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.sla.data import make_tokenizer, normalize, prepare_batch, unnormalize


@dataclass
class SLARuntime:
    """保存模型、训练统计、随机种子和已解码的世界系动作队列。"""

    model: Any
    assets: dict[str, Any]
    tokenizer: Any
    device: Any
    action_steps: int
    inference_steps: int
    rng: Any
    action_queue: deque = field(default_factory=deque)
    sample_actions: Any = field(default=None, init=False)
    guided_sample_actions: Any = field(default=None, init=False)
    trained_rtc: bool = field(default=False, init=False)
    guided_rtc_config: Any | None = field(default=None, init=False)
    # 整次部署加载耗时（秒），与 LeRobotRuntime 保持一致。
    model_load_s: float = field(default=0.0, init=False)

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        device: str = "cuda",
        action_steps: int | None = None,
        inference_steps: int | None = None,
    ) -> SLARuntime:
        """加载完整 SLA checkpoint，并应用部署专用覆盖。

        Args:
            path: 本地 checkpoint 路径。
            device: cuda/gpu 或 cpu 设备选择。
            action_steps: 每个预测块实际执行的步数。
            inference_steps: Flow Matching 去噪步数。

        Returns:
            持有模型和训练预处理资产的运行时。
        """
        from welding_path_vla.policies.sla.training import configure_jax

        load_started = perf_counter()
        configure_jax()
        import jax

        from welding_path_vla.policies.sla.checkpoint import load_model

        backend = "gpu" if device.startswith(("cuda", "gpu")) else "cpu"
        selected = jax.devices(backend)[int(device.split(":")[-1]) if ":" in device else 0]
        with jax.default_device(selected):
            model, assets = load_model(path)
        config = assets["policy"]
        steps = config["action_steps"] if action_steps is None else action_steps
        count = (
            config.get("parameters", {}).get("num_inference_steps", 10)
            if inference_steps is None
            else inference_steps
        )
        if not 1 <= steps <= config["action_horizon"] or count < 1:
            raise ValueError("Invalid action_steps or num_inference_steps")
        tokenizer = make_tokenizer(assets["tokenizer_path"])
        model.eval()
        runtime = cls(model, assets, tokenizer, selected, steps, count, jax.random.key(0))
        runtime.model_load_s = perf_counter() - load_started
        return runtime

    def runtime_info(self) -> dict[str, Any]:
        """返回与远端服务和统一部署入口对齐的后端无关模型能力元数据。"""
        policy = self.assets["policy"]
        return {
            "policy_type": "sla",
            "device": str(self.device),
            "inference_dtype": None,
            "chunk_size": int(policy["action_horizon"]),
            "n_action_steps": int(self.action_steps),
            "rtc_supported": True,
            "rtc_training_max_delay": self.rtc_training_max_delay,
            "image_max_side": 224,
            "camera_names": ["global", "wrist"],
            "state_dim": 13,
            "state_history_offsets_s": None,
        }

    @property
    def rtc_training_max_delay(self) -> int:
        """从已训练的 checkpoint 读取延迟覆盖范围。"""
        return self.assets["policy"].get("parameters", {}).get("rtc_training_max_delay", 0)

    def configure_rtc(self, rtc_config: Any | None) -> None:
        """配置 SLA 的 IT-RTC（引导）或 TT-RTC（硬前缀）推理模式。"""
        enabled = rtc_config is not None and rtc_config.enabled
        self.trained_rtc = False
        self.guided_rtc_config = None
        if not enabled:
            return
        mode = getattr(rtc_config, "mode", "guided")
        if mode == "trained":
            validate_trained_rtc(
                rtc_config.execution_horizon,
                self.assets["policy"]["action_horizon"],
                self.rtc_training_max_delay,
            )
            self.trained_rtc = True
        elif mode == "guided":
            self.guided_rtc_config = rtc_config
        else:
            raise ValueError(f"Unsupported SLA RTC mode: {mode}")

    def predict_normalized(
        self,
        batch: dict[str, Any],
        *,
        action_prefix: np.ndarray | None = None,
        action_prefix_mask: np.ndarray | None = None,
        guided_prefix: np.ndarray | None = None,
        guided_weights: np.ndarray | None = None,
        max_guidance_weight: float | None = None,
    ) -> np.ndarray:
        """预测 [B, H, 9] 真实动作维度，供部署和离线评估共同使用。"""
        import jax

        from welding_path_vla.policies.sla.core.shared.nnx_utils import module_jit

        use_guided = guided_prefix is not None and guided_weights is not None
        if use_guided:
            if self.guided_sample_actions is None:
                self.guided_sample_actions = module_jit(
                    self.model.sample_actions, static_argnames=("num_steps",)
                )
            sampler = self.guided_sample_actions
        else:
            if self.sample_actions is None:
                self.sample_actions = module_jit(
                    self.model.sample_actions, static_argnames=("num_steps",)
                )
            sampler = self.sample_actions

        observation, _, _ = prepare_batch(
            batch,
            self.assets["stats"],
            tuple(self.assets["policy"].get("welding_prompt_fields", ())),
            self.tokenizer,
        )
        self.rng, key = jax.random.split(self.rng)
        with jax.default_device(self.device):
            observation = jax.device_put(observation, self.device)
            extra: dict[str, Any] = {}
            if action_prefix is not None:
                extra = {
                    "action_prefix": jax.device_put(action_prefix, self.device),
                    "action_prefix_mask": jax.device_put(action_prefix_mask, self.device),
                }
            elif use_guided:
                extra = {
                    "guided_prefix": jax.device_put(guided_prefix, self.device),
                    "guided_weights": jax.device_put(guided_weights, self.device),
                    "max_guidance_weight": jax.device_put(
                        np.float32(10.0 if max_guidance_weight is None else max_guidance_weight),
                        self.device,
                    ),
                }
            actions = sampler(key, observation, num_steps=self.inference_steps, **extra)
        return np.asarray(actions)[..., :9]

    def observation_sample(self, observation: Observation) -> dict[str, Any]:
        """从部署观测构造 batch=1，保留结构化语言参数。"""
        batch = {
            "observation.state": np.asarray(observation.state)[None],
            "task": [observation.instruction],
        }
        for name, image in observation.images.items():
            batch[f"observation.images.{name}"] = np.asarray(image)[None]
        if observation.direction is not None:
            batch[TASK_DIRECTION] = np.asarray([DIRECTION_CODES[observation.direction]])
        parameters = (
            observation.welding_speed_mps,
            observation.work_angle_deg,
            observation.travel_angle_deg,
            observation.tool_roll_deg,
        )
        if all(value is not None for value in parameters):
            batch[TASK_PARAMETERS] = np.asarray([parameters], dtype=np.float32)
        return batch

    def predict_absolute_chunk(self, observation: Observation) -> np.ndarray:
        """先反归一化整块，再用本次 TCP 锚点一次恢复世界系目标。"""
        normalized = self.predict_normalized(self.observation_sample(observation))[0]
        return self.decode_absolute_chunk(observation, normalized)[: self.action_steps]

    def decode_absolute_chunk(self, observation: Observation, normalized: np.ndarray) -> np.ndarray:
        """使用当前观测的 TCP 解码完整的归一化动作块。"""
        relative = unnormalize(normalized, self.assets["stats"]["action"])
        state = np.asarray(observation.state)
        absolute = absolute_ee_actions_from_relative(relative, state[6:9], state[9:13])
        return absolute.astype(np.float64)

    def reanchor_prefix(
        self,
        observation: Observation,
        prev_abs: Any | None,
        prev_orig: Any | None,
        steps: int,
    ) -> np.ndarray:
        """将上一块世界系绝对动作重锚定到当前 TCP 并归一化，无绝对动作时复用原空间前缀。"""
        source = prev_abs if prev_abs is not None else prev_orig
        previous = np.asarray(source[:steps], dtype=np.float32)
        if prev_abs is not None:
            state = np.asarray(observation.state, dtype=np.float32)
            previous = relative_ee_actions_from_absolute(previous, state[6:9], state[9:13])
            previous = normalize(previous, self.assets["stats"]["action"])
        return previous

    def predict_rtc_chunk(
        self,
        observation: Observation,
        prev_abs: Any | None = None,
        prev_orig: Any | None = None,
        inference_delay: int = 0,
        execution_horizon: int = 12,
        pad_to_horizon: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """对齐旧块世界系目标，按 TT-RTC 或 IT-RTC 预测完整动作块。"""
        if not self.trained_rtc and self.guided_rtc_config is None:
            raise ValueError("SLA RTC is not configured; call configure_rtc first")
        prefix_source = prev_abs if prev_abs is not None else prev_orig
        available = 0 if prefix_source is None else min(len(prefix_source), execution_horizon)
        horizon = self.assets["policy"]["action_horizon"]
        kwargs: dict[str, Any] = {}
        if self.trained_rtc:
            validate_trained_rtc_prefix(inference_delay, self.rtc_training_max_delay, available)
            if inference_delay:
                previous = self.reanchor_prefix(observation, prev_abs, prev_orig, inference_delay)
                # 前缀统一补到完整 H×D，JIT 图与延迟步数解耦。
                prefix = np.zeros((1, horizon, self.model.action_dim), dtype=np.float32)
                prefix[0, :inference_delay, : previous.shape[-1]] = previous
                kwargs = {
                    "action_prefix": prefix,
                    "action_prefix_mask": (np.arange(horizon) < inference_delay)[None],
                }
        elif available > 0:
            previous = self.reanchor_prefix(observation, prev_abs, prev_orig, available)
            prev_dim = min(previous.shape[-1], self.model.action_dim)
            guided_prefix = np.zeros((1, horizon, self.model.action_dim), dtype=np.float32)
            guided_prefix[0, :available, :prev_dim] = previous[:, :prev_dim]
            weights_1d = rtc_prefix_weights(
                inference_delay,
                available,
                horizon,
                self.guided_rtc_config.prefix_attention_schedule.name,
            )
            guided_weights = np.zeros((1, horizon, self.model.action_dim), dtype=np.float32)
            guided_weights[0, :, :prev_dim] = weights_1d[:, None]
            kwargs = {
                "guided_prefix": guided_prefix,
                "guided_weights": guided_weights,
                "max_guidance_weight": float(self.guided_rtc_config.max_guidance_weight),
            }
        normalized = self.predict_normalized(self.observation_sample(observation), **kwargs)[0]
        return normalized, self.decode_absolute_chunk(observation, normalized)

    def select_action(self, observation: Observation) -> np.ndarray:
        """返回下一条世界系目标，队列耗尽后使用最新观测预测。"""
        if not self.action_queue:
            self.action_queue.extend(self.predict_absolute_chunk(observation))
        return self.action_queue.popleft()

    def discard_pending_actions(self) -> None:
        """丢弃旧 TCP 锚点下尚未执行的动作。"""
        self.action_queue.clear()

    def seed_inference(self, seed: int) -> None:
        """从本场仿真的种子重新开始 JAX 动作采样。"""
        import jax

        with jax.default_device(self.device):
            self.rng = jax.random.key(np.uint32(seed))

    def reset(self) -> None:
        """清空跨步动作队列。"""
        self.discard_pending_actions()
