"""可选的闭环阶段计时；不改变仿真、动作复用或评价规则。"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any


@dataclass
class RolloutPerformance:
    """记录 wall-clock 秒数；loop/action/simulation 为包含关系，不能相加。

    Attributes:
        enabled: 是否采样计时，默认关闭。
        phases: 阶段累计秒数；policy 包含输入处理、模型、动作解码和 GPU 同步拷回。
        started: episode 开始时的单调时钟，不包含加载模型的时间。
    """

    enabled: bool
    phases: dict[str, float] = field(default_factory=dict)
    started: float = field(default_factory=perf_counter)

    def start(self) -> float:
        """关闭 profiling 时不读取时钟。"""
        return perf_counter() if self.enabled else 0.0

    def record(self, name: str, started: float) -> None:
        """累计一个阶段的 elapsed 秒数。"""
        if self.enabled:
            self.phases[name] = self.phases.get(name, 0.0) + perf_counter() - started

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        """在正常和异常返回时均记录阶段时间。"""
        started = self.start()
        try:
            yield
        finally:
            self.record(name, started)

    def summary(self, runtime: Any, steps: int, renderer: str | None = None) -> dict[str, Any]:
        """汇总耗时、动作块调用次数与 checkpoint 的实际部署参数。"""
        config = getattr(getattr(runtime, "policy", None), "config", None)
        predictions = getattr(runtime, "prediction_count", None)
        return {
            "wall_s": perf_counter() - self.started,
            "phases_s": dict(self.phases),
            "steps": steps,
            "steps_per_rollout_s": steps / max(self.phases.get("loop", 0.0), 1e-9),
            "predictions": predictions,
            "queue_clears": getattr(runtime, "queue_clear_count", None),
            "steps_per_prediction": steps / predictions if predictions else None,
            "policy_device": getattr(runtime, "device", None),
            "model_load_s": getattr(runtime, "model_load_s", None),
            "n_action_steps": getattr(config, "n_action_steps", None),
            "num_steps": getattr(config, "num_steps", None),
            "frozen_vision_dtype": getattr(config, "frozen_vision_dtype", None),
            "renderer": renderer,
        }
