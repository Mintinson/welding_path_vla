"""基于冻结 VLA-Adapter 的 FlexRLT 强化学习精修模块。"""

from welding_path_vla.rl.buffer import ChunkReplayBuffer, EpisodeFrame, ingest_episode_transitions
from welding_path_vla.rl.config import FlexRLTConfig, FlexRLTRealConfig, FlexRLTRewardConfig
from welding_path_vla.rl.networks import FlexRLTActor, FlexRLTAgent, RLStateEncoder, TwinQCritic
from welding_path_vla.rl.policy import FlexRLTPolicyAdapter
from welding_path_vla.rl.real_env import RealPhase, RealWeldingChunkEnv, TerminalKeyMonitor
from welding_path_vla.rl.reference_seam import RealReferenceSeam
from welding_path_vla.rl.reward import StepRewardInput, WeldingRewardFunction


def __getattr__(name: str):
    """仅在仿真调用方访问时导入 MuJoCo 环境。"""
    if name in {"EpisodeSummary", "WeldingChunkRLEnv"}:
        from welding_path_vla.rl import sim_env

        return getattr(sim_env, name)
    raise AttributeError(f"{__name__} has no attribute {name}")


__all__ = [
    "ChunkReplayBuffer",
    "EpisodeFrame",
    "EpisodeSummary",
    "FlexRLTActor",
    "FlexRLTAgent",
    "FlexRLTConfig",
    "FlexRLTPolicyAdapter",
    "FlexRLTRealConfig",
    "FlexRLTRewardConfig",
    "RLStateEncoder",
    "RealPhase",
    "RealReferenceSeam",
    "RealWeldingChunkEnv",
    "StepRewardInput",
    "TerminalKeyMonitor",
    "TwinQCritic",
    "WeldingChunkRLEnv",
    "WeldingRewardFunction",
    "ingest_episode_transitions",
]
