"""可选本地真机回放，不连接控制器，不下载 checkpoint。"""

import os
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
from draccus import parse

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.rtc import make_rtc_config
from welding_path_vla.rl import (
    EpisodeFrame,
    FlexRLTAgent,
    FlexRLTRealConfig,
    RealReferenceSeam,
    RealWeldingChunkEnv,
    TerminalKeyMonitor,
)
from welding_path_vla.rl.real_replay import score_episode
from welding_path_vla.rl.real_run import load_frozen_runtime
from welding_path_vla.rl.session import propose_and_refine

ROOT = Path(os.getenv("FLEXRLT_REPLAY_ROOT", "outputs/flexrlt/smolvla_pipe_top_real"))
EPISODES = sorted(
    int(path.stem.split("_")[-1]) for path in (ROOT / "hil_episodes").glob("episode_*.npz")
)
pytestmark = pytest.mark.skipif(
    os.getenv("FLEXRLT_LOCAL_REPLAY") != "1", reason="Requires local HIL data"
)


def recorded_frames(episode):
    """只提取历史示范中两个端点都为高电平的动作。"""
    with np.load(ROOT / "hil_episodes" / f"episode_{episode:04d}.npz") as archive:
        data = dict(archive)
    return data, np.flatnonzero(data["do_flags"] & data["next_do_flags"])


@pytest.mark.parametrize("episode", EPISODES)
def test_recorded_completion_reward(episode):
    """同一示范分别折算完整跟踪与 25% 提前结束的回报。"""
    cfg = FlexRLTRealConfig()
    app = AppConfig.load(cfg.app_config)
    data, indices = recorded_frames(episode)
    assert np.all(np.diff(indices) == 1)
    env = RealWeldingChunkEnv(
        SimpleNamespace(servo=object()),
        app,
        cfg,
        None,
        TerminalKeyMonitor(),
        app.task.instruction,
        30,
    )
    env.reference = RealReferenceSeam.load(ROOT / "reference_seam.npz")
    env.reason = "operator_end"
    returns = []
    for n in (len(indices) // 4, len(indices)):
        env.frames = [
            EpisodeFrame(
                Observation.from_state(data["timestamps"][i], {}, data["states"][i], app.task),
                data["actions"][i],
                0.0,
                False,
                False,
                phase="tracking",
            )
            for i in indices[:n]
        ]
        j = indices[n - 1]
        score_episode(
            env,
            Observation.from_state(
                data["next_timestamps"][j], {}, data["next_states"][j], app.task
            ),
        )
        assert env.scores["completed"] == (n == len(indices))
        returns.append(env.scores["reward"])
    assert returns[1] > returns[0]


def test_smolvla_guided_zero_identity(tmp_path, monkeypatch):
    """真实双相机帧、相同 Flow 随机序列与 RTC 前缀下，三阶段目标逐点一致。"""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    cfg = parse(
        FlexRLTRealConfig,
        config_path="configs/flexrlt_smolvla_real_pipe_top.yaml",
        args=["--device=cuda" if torch.cuda.is_available() else "--device=cpu"],
    )
    assert EPISODES, f"No HIL episodes under {ROOT}"
    app = AppConfig.load(cfg.app_config)
    runtime = load_frozen_runtime(cfg, app, 30.0)
    episode = EPISODES[0]
    data, indices = recorded_frames(episode)
    index = indices[0]
    images = {}
    for name in ("global", "wrist"):
        with av.open(
            str(ROOT / "hil_episodes" / f"episode_{episode:04d}_videos" / f"{name}.mp4")
        ) as reader:
            images[name] = next(
                f for j, f in enumerate(reader.decode(video=0)) if j == index
            ).to_ndarray(format="rgb24")
    obs = Observation.from_state(data["timestamps"][index], images, data["states"][index], app.task)
    packet = runtime.extract_rl_inputs(obs)
    assert packet.z_rl.shape == (960,) and packet.ref_chunk.shape == (30, 9)
    assert len(runtime.extract_rl_inputs_batch([obs, obs])) == 2
    agent = FlexRLTAgent(packet.z_rl.size, packet.proprio.size + 2, 9, cfg)
    agent.export_actor(tmp_path / "actor.pt")
    agent = FlexRLTAgent.load_actor(tmp_path / "actor.pt", runtime.device)
    runtime.configure_rtc(make_rtc_config("guided", 16, 10.0, "EXP"))
    prev = runtime.decode_normalized_chunk(
        packet.ref_chunk, packet.anchor_position, packet.anchor_quaternion_wxyz
    )
    rtc = dict(
        prev_abs=torch.tensor(prev),
        prev_orig=torch.tensor(packet.ref_chunk),
        inference_delay=3,
        execution_horizon=16,
    )
    results = []
    for phase, head in (("approach", None), ("alignment", agent), ("tracking", agent)):
        runtime.seed_inference(42)
        decision, _, target = propose_and_refine(runtime, cfg, obs, phase, 0, head, False, rtc=rtc)
        assert np.isfinite(decision.packet.z_rl).all() and torch.isfinite(target).all()
        results.append(target)
        assert torch.equal(target, results[0])
