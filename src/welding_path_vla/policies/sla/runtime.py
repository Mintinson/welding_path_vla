"""SLA 的 JAX 推理和共享 TCP 锚点动作队列。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from welding_path_vla.core.geometry import absolute_ee_actions_from_relative
from welding_path_vla.dataset.task_parameters import (
    DIRECTION_CODES,
    TASK_DIRECTION,
    TASK_PARAMETERS,
)
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.sla.data import make_tokenizer, prepare_batch, unnormalize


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
            "rtc_supported": False,
            "image_max_side": 224,
            "camera_names": ["global", "wrist"],
            "state_dim": 13,
            "state_history_offsets_s": None,
        }

    def predict_normalized(self, batch: dict[str, Any]) -> np.ndarray:
        """预测 [B, H, 9] 真实动作维度，供部署和离线评估共同使用。"""
        import jax

        from welding_path_vla.policies.sla.core.shared.nnx_utils import module_jit

        if self.sample_actions is None:
            self.sample_actions = module_jit(
                self.model.sample_actions, static_argnames=("num_steps",)
            )

        observation, _, _ = prepare_batch(
            batch,
            self.assets["stats"],
            tuple(self.assets["policy"].get("welding_prompt_fields", ())),
            self.tokenizer,
        )
        self.rng, key = jax.random.split(self.rng)
        with jax.default_device(self.device):
            observation = jax.device_put(observation, self.device)
            actions = self.sample_actions(key, observation, num_steps=self.inference_steps)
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
        relative = unnormalize(normalized, self.assets["stats"]["action"])
        state = np.asarray(observation.state)
        absolute = absolute_ee_actions_from_relative(relative, state[6:9], state[9:13])
        return absolute[: self.action_steps].astype(np.float64)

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
