"""阶段计时不能改变 rollout 控制流，关闭时不采样时钟。"""

from types import SimpleNamespace

import pytest

from welding_path_vla.policies import rollout_performance
from welding_path_vla.policies.rollout_performance import RolloutPerformance


def test_profile_records_exceptions_and_actual_chunk_reuse(monkeypatch) -> None:
    """失败动作也计入耗时；动作复用率由实际调用数计算。"""
    clock = iter([1.0, 3.0, 5.0])
    monkeypatch.setattr(rollout_performance, "perf_counter", lambda: next(clock))
    profile = RolloutPerformance(True, started=0)
    with pytest.raises(ValueError), profile.measure("policy"):
        raise ValueError("failed action")
    profile.phases["loop"] = 4.0
    runtime = SimpleNamespace(
        prediction_count=4,
        queue_clear_count=2,
        device="cuda",
        policy=SimpleNamespace(config=SimpleNamespace(n_action_steps=8, num_steps=10)),
    )
    result = profile.summary(runtime, 16, "NVIDIA")
    assert result["phases_s"]["policy"] == 2.0
    assert result["wall_s"] == 5.0
    assert result["steps_per_prediction"] == 4.0
    assert result["queue_clears"] == 2
    assert result["renderer"] == "NVIDIA"


def test_disabled_profile_leaves_code_and_clock_untouched(monkeypatch) -> None:
    """关闭 profiling 时只执行原来的代码，不读取额外时钟。"""
    monkeypatch.setattr(
        rollout_performance, "perf_counter", lambda: pytest.fail("unexpected timer")
    )
    profile = RolloutPerformance(False, started=0)
    with profile.measure("policy"):
        value = 3
    assert value == 3 and profile.phases == {}
