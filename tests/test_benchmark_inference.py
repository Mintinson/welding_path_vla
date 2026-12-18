"""验证本地/远端推理延迟分解、RTC 调参指标与基准脚本输出。"""

from __future__ import annotations

import json
import sys
from importlib import import_module
from pathlib import Path
from time import sleep
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lerobot.policies.rtc.modeling_rtc import RTCProcessor

from welding_path_vla.core.config import TaskConfig
from welding_path_vla.policies.benchmark import (
    compute_tuning_metrics,
    format_benchmark_report,
    make_synthetic_observations,
    recommend_rtc_params,
    run_benchmark,
    summarize_series,
)
from welding_path_vla.policies.remote import PolicyInferenceServer, RemoteLeRobotRuntime
from welding_path_vla.policies.rtc import guided_flow_velocity


class FakeGuidedRuntime:
    """支持同步、IT-RTC（带 Debug Tracker）与 TT-RTC 的轻量本地/远端运行时替身。"""

    def __init__(self, *, sleep_s: float = 0.002, max_delay: int = 4) -> None:
        self.device = "cpu"
        self.sleep_s = sleep_s
        self.max_delay = max_delay
        self.rtc_config = None
        self.policy = SimpleNamespace(
            config=SimpleNamespace(
                type="vla_adapter",
                chunk_size=12,
                n_action_steps=6,
                rtc_training_max_delay=max_delay,
                rtc_config=None,
            ),
            rtc_processor=None,
        )

    def runtime_info(self) -> dict:
        return {
            "policy_type": "vla_adapter",
            "device": self.device,
            "inference_dtype": None,
            "chunk_size": 12,
            "n_action_steps": 6,
            "rtc_supported": True,
            "rtc_training_max_delay": self.max_delay,
            "image_max_side": 64,
            "camera_names": ["global", "wrist"],
            "state_dim": 13,
            "state_history_offsets_s": None,
        }

    def reset(self) -> None:
        pass

    def configure_rtc(self, rtc_config) -> None:
        self.rtc_config = rtc_config
        self.policy.config.rtc_config = rtc_config
        if rtc_config is not None and getattr(rtc_config, "mode", "guided") == "guided":
            self.policy.rtc_processor = RTCProcessor(rtc_config)
        else:
            self.policy.rtc_processor = None

    def make_linear_chunk(self, start_x: float) -> np.ndarray:
        chunk = np.tile(np.array([start_x, 0.0, 0.4, 1, 0, 0, 0, 1, 0], dtype=np.float64), (12, 1))
        chunk[:, 0] += np.arange(12, dtype=np.float64) * 0.002
        return chunk

    def predict_absolute_chunk(self, observation) -> np.ndarray:
        sleep(self.sleep_s)
        return self.make_linear_chunk(float(observation.state[6]))[:6]

    def predict_rtc_chunk(
        self,
        observation,
        prev_abs=None,
        prev_orig=None,
        inference_delay: int = 0,
        execution_horizon: int = 8,
        pad_to_horizon: bool = False,
    ):
        del prev_orig, pad_to_horizon
        sleep(self.sleep_s)
        base = torch.from_numpy(self.make_linear_chunk(float(observation.state[6]))).float()
        processor = self.policy.rtc_processor
        if processor is not None and prev_abs is not None and len(prev_abs) > 0:
            # 触发真实 guided_flow_velocity + Tracker 以便验证调试诊断指标采集。
            x_t = base.unsqueeze(0).clone()
            guided_v = guided_flow_velocity(
                x_t,
                0.5,
                lambda current: 0.1 * current,
                processor.rtc_config,
                prev_abs.float(),
                inference_delay,
                execution_horizon,
                rtc_processor=processor,
            )
            base = (x_t - 0.5 * guided_v)[0]
            # 保持合法单位 6D 旋转行，避免测试合成动作破坏测地线角度计算。
            base[:, 3:9] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        return base.float(), base.double()


def test_compute_tuning_metrics_and_rtc_recommendations() -> None:
    """验证边界跳变、前缀误差、平滑度、真值误差与推荐超参推导逻辑。"""
    chunk0 = np.tile(np.array([0.0, 0.0, 0.0, 1, 0, 0, 0, 1, 0], dtype=np.float64), (10, 1))
    chunk0[:, 0] = np.arange(10) * 0.002  # 每步 2 mm
    chunk1 = chunk0.copy()
    chunk1[:, 0] = (np.arange(10) + 4) * 0.002  # 完美延续，stride=4
    chunk1[0, 0] += 0.001  # 第 0 步前缀偏差 1 mm
    chunk1[2:, 0] += 0.003  # 交接处(delay=2) 后整体偏移 3 mm -> 交接跳变 5 mm，块内仍 2 mm

    gt = np.tile(np.array([0.0, 0.0, 0.0, 1, 0, 0, 0, 1, 0], dtype=np.float64), (12, 1))
    gt[:, 0] = np.arange(12) * 0.002

    metrics = compute_tuning_metrics(
        [chunk0, chunk1],
        simulated_delay=2,
        stride=4,
        gt_actions=gt,
        debug_stats={},
    )
    assert metrics.within_chunk_pos_step_mean_mm == pytest.approx(2.0, abs=1e-4)
    assert metrics.seam_pos_jump_mean_mm == pytest.approx(5.0, abs=1e-4)
    assert metrics.seam_jump_ratio == pytest.approx(2.5, abs=1e-4)
    assert metrics.prefix_pos_err_mean_mm == pytest.approx(0.5, abs=1e-4)
    assert metrics.gt_pos_mae_mm is not None and metrics.gt_pos_mae_mm >= 0.0
    assert metrics.pos_jerk_mean_mm is not None

    # 推荐参数: 150 ms 在 30 Hz 下为 5 步，chunk_size=30 -> guided 与 trained 均应可行。
    fast = summarize_series([140.0, 150.0, 160.0])
    rec_guided = recommend_rtc_params(
        fast, fps=30.0, chunk_size=30, rtc_mode="guided", rtc_training_max_delay=6
    )
    assert rec_guided.feasible is True
    assert rec_guided.delay_p95_steps == 5
    assert rec_guided.recommended_execution_horizon is not None
    assert rec_guided.recommended_execution_horizon > rec_guided.delay_p95_steps

    rec_trained_bad = recommend_rtc_params(
        summarize_series([280.0, 300.0, 310.0]),
        fps=30.0,
        chunk_size=30,
        rtc_mode="trained",
        rtc_training_max_delay=6,
    )
    assert rec_trained_bad.feasible is False
    assert rec_trained_bad.delay_p95_steps >= 9


def test_local_guided_benchmark_collects_debug_tracker_and_formats_report() -> None:
    """本地 IT-RTC 基准应采集延迟、轨迹跳变及引导梯度诊断，并输出易读报告。"""
    runtime = FakeGuidedRuntime(sleep_s=0.001)
    observations = make_synthetic_observations(
        runtime.runtime_info(), TaskConfig(), count=8, fps=30
    )
    result = run_benchmark(
        runtime,
        observations,
        rtc_mode="guided",
        execution_horizon=8,
        max_guidance_weight=5.0,
        prefix_attention_schedule="EXP",
        fps=30.0,
        warmup_iters=2,
        num_iters=4,
        simulated_delay=2,
        stride=4,
    )
    assert result.deployment == "local"
    assert result.e2e_ms.count == 4 and result.e2e_ms.p50 > 0.0
    assert result.tuning is not None and result.tuning.debug_steps > 0
    assert result.tuning.correction_to_velocity_ratio is not None
    report = format_benchmark_report(result)
    assert "VLA 推理延迟与 RTC 调参基准报告" in report
    assert "引导梯度诊断" in report
    assert "推荐超参" in report


def test_remote_benchmark_breaks_down_stages_and_cli_sweep_runs(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    """远端基准应拆分编码、网络、服务端解码、推理与打包耗时，并支持 CLI 多组参数扫描。"""
    server_runtime = FakeGuidedRuntime(sleep_s=0.003)
    server = PolicyInferenceServer(server_runtime, host="127.0.0.1", port=0)
    server.start_in_thread()
    client = RemoteLeRobotRuntime(f"http://127.0.0.1:{server.bound_port}", timeout_s=3.0)
    try:
        observations = make_synthetic_observations(
            client.runtime_info(), TaskConfig(), count=6, fps=30.0
        )
        remote_result = run_benchmark(
            client,
            observations,
            rtc_mode="guided",
            execution_horizon=8,
            max_guidance_weight=10.0,
            prefix_attention_schedule="EXP",
            fps=30.0,
            warmup_iters=1,
            num_iters=3,
            simulated_delay=2,
            stride=4,
        )
        assert remote_result.deployment == "remote"
        assert remote_result.health_ping_ms is not None
        assert remote_result.request_kb_mean is not None and remote_result.request_kb_mean > 0.0
        assert "server_infer_ms" in remote_result.remote_stages_ms
        assert "network_ms" in remote_result.remote_stages_ms
        assert "client_encode_ms" in remote_result.remote_stages_ms
        stage_sum = sum(stat.mean for stat in remote_result.remote_stages_ms.values())
        assert stage_sum == pytest.approx(remote_result.e2e_ms.mean, rel=0.15, abs=1.0)
        text = format_benchmark_report(remote_result)
        assert "1. Client Encode (Resize+JPG)" in text
        assert "2. Network Transfer (Up+Down)" in text
        assert "5. Server Inference (Model)" in text

        # 端到端验证 scripts/benchmark_inference.py CLI 扫描与 JSON 导出
        monkeypatch.syspath_prepend("scripts")
        cli_mod = import_module("benchmark_inference")
        json_path = tmp_path / "bench.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "benchmark_inference.py",
                "--app_config=configs/real_deploy_vla_adapter_pipe_top.yaml",
                f"--remote_url=http://127.0.0.1:{server.bound_port}",
                "--rtc_mode=guided",
                "--execution_horizon=8",
                "--sweep_weights=2.0,10.0",
                "--sweep_schedules=EXP,LINEAR",
                "--warmup_iters=1",
                "--num_iters=2",
                "--simulated_delay=2",
                f"--json_out={json_path}",
            ],
        )
        cli_mod.main()
        captured = capsys.readouterr().out
        assert "[4] max_guidance_weight / prefix_attention_schedule 扫描对比" in captured
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        assert len(saved["sweep"]) == 4
    finally:
        client.close()
        server.shutdown()


def test_jax_runtime_benchmark_reads_jax_vram_and_skips_torch_cuda(monkeypatch) -> None:
    """JAX 运行时测速应读取设备 memory_stats 峰值显存，且不触发 PyTorch CUDA 初始化。"""

    class FakeJaxDevice:
        def __str__(self) -> str:
            return "cuda:0"

        def memory_stats(self) -> dict[str, int]:
            return {"peak_bytes_in_use": 512 * 1024 * 1024}

    class FakeJaxRuntime(FakeGuidedRuntime):
        def __init__(self) -> None:
            super().__init__(sleep_s=0.001)
            self.device = FakeJaxDevice()
            self.seeded: list[int] = []

        def seed_inference(self, seed: int) -> None:
            self.seeded.append(seed)

        def runtime_info(self) -> dict:
            info = super().runtime_info()
            info["policy_type"] = "sla"
            info["device"] = str(self.device)
            return info

    def forbid_torch_cuda(*args, **kwargs):
        raise AssertionError("JAX benchmark 不应触发 torch.cuda 调用")

    monkeypatch.setattr(torch.cuda, "is_available", forbid_torch_cuda)
    monkeypatch.setattr(torch.cuda, "synchronize", forbid_torch_cuda)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", forbid_torch_cuda)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", forbid_torch_cuda)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", forbid_torch_cuda)

    runtime = FakeJaxRuntime()
    observations = make_synthetic_observations(
        runtime.runtime_info(), TaskConfig(), count=6, fps=30.0
    )
    result = run_benchmark(
        runtime,
        observations,
        rtc_mode="off",
        fps=30.0,
        warmup_iters=1,
        num_iters=3,
        seed=7,
    )
    assert runtime.seeded == [7]
    assert result.peak_vram_mb == pytest.approx(512.0, abs=1e-4)
    assert "峰值显存     : 512.0 MB" in format_benchmark_report(result)


def test_sla_bfloat16_random_weights_and_raw_pretrained_benchmark(
    monkeypatch, tmp_path: Path
) -> None:
    """验证 SLA 的 bfloat16 精度加载、免 checkpoint 随机权重裸测及裸 params 目录测速。"""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    nnx = pytest.importorskip("flax.nnx")
    ocp = pytest.importorskip("orbax.checkpoint")

    from welding_path_vla.core.config import AppConfig
    from welding_path_vla.policies.sla import checkpoint as sla_checkpoint
    from welding_path_vla.policies.sla.core.models import pi0_config
    from welding_path_vla.policies.sla.pipeline import SLAPipeline
    from welding_path_vla.policies.sla.runtime import SLARuntime

    def tiny_model_config(policy, *, dtype=None):
        """使用 dummy 变体验证真实 Pi0 模型图与 bfloat16 推理，不占用大显存。"""
        return pi0_config.Pi0Config(
            dtype=dtype or "bfloat16",
            pi05=True,
            paligemma_variant="dummy",
            action_expert_variant="dummy",
            action_dim=32,
            action_horizon=policy["action_horizon"],
            max_token_len=200,
        )

    monkeypatch.setattr(sla_checkpoint, "model_config", tiny_model_config)
    device = "cuda:0" if any(d.platform == "gpu" for d in jax.devices()) else "cpu"

    policy = {
        "family": "sla",
        "action_horizon": 12,
        "action_steps": 4,
        "welding_prompt_fields": ["direction"],
        "parameters": {"finetune_mode": "full", "num_inference_steps": 2},
    }
    runtime = SLARuntime.from_untrained(
        policy,
        device=device,
        inference_dtype="bfloat16",
        inference_steps=2,
        seed=0,
    )
    assert runtime.runtime_info()["inference_dtype"] == "bfloat16"
    _, state = nnx.split(runtime.model)
    floating_dtypes = {
        leaf.dtype
        for leaf in jax.tree.leaves(state.to_pure_dict())
        if jnp.issubdtype(leaf.dtype, jnp.floating)
    }
    assert floating_dtypes == {jnp.dtype(jnp.bfloat16)}

    # 验证同步与 IT-RTC (guided) 两条推理路径都能在 bfloat16 下跑通。
    observations = make_synthetic_observations(
        runtime.runtime_info(), TaskConfig(), count=4, fps=30.0
    )
    off_res = run_benchmark(
        runtime, observations, rtc_mode="off", warmup_iters=1, num_iters=2, fps=30.0
    )
    guided_res = run_benchmark(
        runtime,
        observations,
        rtc_mode="guided",
        execution_horizon=6,
        warmup_iters=1,
        num_iters=2,
        fps=30.0,
    )
    assert off_res.e2e_ms.count == 2 and guided_res.e2e_ms.count == 2
    if device.startswith("cuda"):
        assert off_res.peak_vram_mb is not None and off_res.peak_vram_mb > 0.0

    # 模拟上游 SLA_base 裸权重目录（含 params/ 与多余的 align_projector，无 assets/sla.json）。
    raw_dir = tmp_path / "SLA_base"
    pure = state.to_pure_dict()
    pure["align_projector"] = {"w": np.ones((2, 2), dtype=np.float32)}
    ocp.PyTreeCheckpointer().save(raw_dir / "params", {"params": jax.device_get(pure)})
    assert sla_checkpoint.is_raw_pretrained_dir(raw_dir)

    app = AppConfig.load(Path("configs/sla.yaml"))
    app.policy.action_horizon = 12
    app.policy.action_steps = 4
    app.policy.parameters["finetune_mode"] = "full"
    raw_runtime = SLAPipeline().load_runtime(
        app,
        str(raw_dir),
        device=device,
        inference_steps=2,
        inference_dtype="bfloat16",
    )
    chunk = raw_runtime.predict_absolute_chunk(observations[0])
    assert chunk.shape == (4, 9) and np.all(np.isfinite(chunk))


def test_benchmark_cli_accepts_draccus_rtc_mode_off(monkeypatch) -> None:
    """验证 draccus 将 ``--rtc_mode=off`` 解析为 ``False`` 时仍正确落为 ``off``。"""
    import draccus

    from welding_path_vla.policies.rtc import resolve_rtc_plan

    monkeypatch.syspath_prepend("scripts")
    cli_mod = import_module("benchmark_inference")
    parsed = draccus.parse(cli_mod.BenchmarkInferenceConfig, args=["--rtc_mode=off"])
    plan = resolve_rtc_plan(None, mode=parsed.rtc_mode)
    assert plan.mode == "off" and not plan.enabled


def test_real_replay_stops_before_wrap_and_keeps_raw_timings() -> None:
    """一条轨迹只测完整的步幅，不能把末帧接回首帧后继续算真值误差。"""
    runtime = FakeGuidedRuntime(sleep_s=0)
    observations = make_synthetic_observations(runtime.runtime_info(), TaskConfig(), 13, 30)
    result = run_benchmark(
        runtime, observations, num_iters=10, warmup_iters=2, gt_actions=np.zeros((13, 3)), seed=None
    )
    assert result.num_iters == result.e2e_ms.count == len(result.samples_ms) == 2
    assert len(result.warmup_ms) == 2
    assert result.e2e_ms.p95 == pytest.approx(np.percentile(result.samples_ms, 95))
    assert result.tuning.chunks == 2


def test_benchmark_rejects_nonfinite_actions(monkeypatch) -> None:
    """模型产生 NaN 时不能报告一次有效推理。"""
    runtime = FakeGuidedRuntime(sleep_s=0)
    observations = make_synthetic_observations(runtime.runtime_info(), TaskConfig(), 8, 30)
    monkeypatch.setattr(runtime, "predict_absolute_chunk", lambda obs: np.full((6, 9), np.nan))
    with pytest.raises(ValueError, match="Non-finite"):
        run_benchmark(runtime, observations, num_iters=1, warmup_iters=0, seed=None)


def test_benchmark_rejects_unavailable_precision(monkeypatch) -> None:
    """原生部署精度参数不应让 float16 静默回落到默认参数类型。"""
    monkeypatch.syspath_prepend("scripts")
    cli = import_module("benchmark_inference")
    config = cli.BenchmarkInferenceConfig(inference_dtype="float16")
    app = cli.AppConfig.load(Path("configs/real_deploy_pipe_top.yaml"))
    with pytest.raises(ValueError, match="float32 or bfloat16"):
        cli.load_benchmark_runtime(config, app)


def test_guided_warmup_matches_explicit_delay(monkeypatch) -> None:
    """预热与正式采样应使用相同的显式延迟，首块均无历史。"""
    runtime = FakeGuidedRuntime(sleep_s=0)
    observations = make_synthetic_observations(runtime.runtime_info(), TaskConfig(), 8, 30)
    delays = []
    original = runtime.predict_rtc_chunk

    def record_delay(obs, **kwargs):
        delays.append(kwargs["inference_delay"])
        return original(obs, **kwargs)

    monkeypatch.setattr(runtime, "predict_rtc_chunk", record_delay)
    run_benchmark(
        runtime,
        observations,
        rtc_mode="guided",
        warmup_iters=3,
        num_iters=2,
        execution_horizon=6,
        simulated_delay=3,
        seed=None,
    )
    assert delays == [0, 3, 3, 0, 3]
