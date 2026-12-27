"""带 SE(3) 重锚定的 FlexRLT Chunk Replay Buffer 与跨步子采样入库器。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch

from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.runtime import RLReferencePacket


@dataclass(frozen=True, slots=True)
class EpisodeFrame:
    """单帧（30 Hz）执行记录，供回合末跨步子采样与 SE(3) 重锚定使用。

    Attributes:
        observation: 执行动作前的统一焊接观测。
        executed_abs_action: 实际安全执行后的世界系 9D TCP 目标 ``[x, y, z, rot6d]``。
        reward: 本步标量几何奖励。
        terminated: 本步是否发生真实终止（成功完成或安全/碰撞失败）。
        truncated: 本步是否因达到最大步数而截断（仍需 bootstrap）。
        in_rl_phase: 本帧是否属于 RL 精修阶段（``critical_phase_only=True`` 时过滤接近段）。
        is_intervention: 本帧动作是否来自真机 HIL 示教。
    """

    observation: Observation
    executed_abs_action: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    in_rl_phase: bool = True
    is_intervention: bool = False
    phase: str = ""
    decision_id: int = -1
    slot: int = -1
    partial: bool = False
    submitted: float = 0.0
    completed: float = 0.0


class ChunkReplayBuffer:
    """只存储压缩表征与归一化动作块的低内存环形 Replay Buffer。

    ``z_rl`` 以 ``float16`` 存储以大幅压低主机内存（10 万条仅约 520 MB），采样时自动还原为 FP32。
    """

    def __init__(
        self,
        capacity: int,
        z_dim: int,
        proprio_dim: int,
        flat_action_dim: int,
    ) -> None:
        self.capacity = int(capacity)
        self.z_dim = int(z_dim)
        self.proprio_dim = int(proprio_dim)
        self.flat_action_dim = int(flat_action_dim)

        self.z_rl = np.zeros((self.capacity, self.z_dim), dtype=np.float16)
        self.proprio = np.zeros((self.capacity, self.proprio_dim), dtype=np.float32)
        self.ref_chunk = np.zeros((self.capacity, self.flat_action_dim), dtype=np.float32)
        self.action_chunk = np.zeros((self.capacity, self.flat_action_dim), dtype=np.float32)
        self.reward = np.zeros((self.capacity,), dtype=np.float32)
        self.next_z_rl = np.zeros((self.capacity, self.z_dim), dtype=np.float16)
        self.next_proprio = np.zeros((self.capacity, self.proprio_dim), dtype=np.float32)
        self.next_ref_chunk = np.zeros((self.capacity, self.flat_action_dim), dtype=np.float32)
        self.terminated = np.zeros((self.capacity,), dtype=np.bool_)
        self.effective_steps = np.zeros((self.capacity,), dtype=np.float32)
        self.is_intervention = np.zeros((self.capacity,), dtype=np.bool_)

        self.geometry = np.zeros((capacity, 8), np.float32)
        self.next_geometry = np.zeros_like(self.geometry)
        self.anchor = np.ones(capacity, bool)
        # 真机动作固定为 xyz + rot6d。其余环境不依赖点掩码。
        self.point_mask = np.ones((capacity, max(1, flat_action_dim // 9)), bool)
        self.cursor = 0
        self.size = 0
        # 训练回合快照编号，独立保存缓冲区时可留空。
        self.snapshot_id: int | None = None

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        *,
        z_rl: np.ndarray,
        proprio: np.ndarray,
        ref_chunk: np.ndarray,
        action_chunk: np.ndarray,
        reward: float,
        next_z_rl: np.ndarray,
        next_proprio: np.ndarray,
        next_ref_chunk: np.ndarray,
        terminated: bool,
        effective_steps: int,
        is_intervention: bool = False,
        geometry=0.0,
        next_geometry=0.0,
        anchor: bool = True,
        point_mask=True,
    ) -> None:
        """向环形缓冲区追加一条 chunk-level transition。"""
        idx = self.cursor
        self.z_rl[idx] = np.asarray(z_rl, dtype=np.float16).reshape(self.z_dim)
        self.proprio[idx] = np.asarray(proprio, dtype=np.float32).reshape(self.proprio_dim)
        self.ref_chunk[idx] = np.asarray(ref_chunk, dtype=np.float32).reshape(self.flat_action_dim)
        self.action_chunk[idx] = np.asarray(action_chunk, dtype=np.float32).reshape(
            self.flat_action_dim
        )
        self.reward[idx] = float(reward)
        self.next_z_rl[idx] = np.asarray(next_z_rl, dtype=np.float16).reshape(self.z_dim)
        self.next_proprio[idx] = np.asarray(next_proprio, dtype=np.float32).reshape(
            self.proprio_dim
        )
        self.next_ref_chunk[idx] = np.asarray(next_ref_chunk, dtype=np.float32).reshape(
            self.flat_action_dim
        )
        self.terminated[idx] = bool(terminated)
        self.effective_steps[idx] = float(effective_steps)
        self.is_intervention[idx] = bool(is_intervention)
        self.geometry[idx], self.next_geometry[idx] = geometry, next_geometry
        self.anchor[idx], self.point_mask[idx] = anchor, point_mask

        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def save(self, path: str | Path, *, snapshot_id: int | None = None) -> None:
        """原子替换 NPZ 快照，只写入有效槽位并保留环形写指针。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            name: value[: self.size]
            for name, value in vars(self).items()
            if isinstance(value, np.ndarray)
        }
        shape = (self.capacity, self.z_dim, self.proprio_dim, self.flat_action_dim)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                np.savez_compressed(
                    handle,
                    shape=shape,
                    cursor=self.cursor,
                    size=self.size,
                    snapshot_id=-1 if snapshot_id is None else snapshot_id,
                    **arrays,
                )
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> ChunkReplayBuffer:
        """还原槽位、精度和下次写入的位置，支持未满与已绕回的快照。"""
        with np.load(path) as archive:
            buffer = cls(*archive["shape"])
            buffer.cursor, buffer.size = int(archive["cursor"]), int(archive["size"])
            snapshot = int(archive.get("snapshot_id", -1))
            buffer.snapshot_id = snapshot if snapshot >= 0 else None
            for name, value in vars(buffer).items():
                if isinstance(value, np.ndarray) and name in archive:
                    value[: buffer.size] = archive[name]
        return buffer

    def sample(
        self, batch_size: int, rng: np.random.Generator, *, demos: bool | None = None
    ) -> dict[str, torch.Tensor]:
        """按来源分池采样，避免人工动作参与自主 TD。"""
        if not self.size:
            raise ValueError("ChunkReplayBuffer 为空, 无法采样")
        if demos is None:
            indices = rng.integers(0, self.size, size=batch_size)
        else:
            pool = np.flatnonzero(self.is_intervention[: self.size] == demos)
            indices = rng.choice(pool, size=batch_size)
        return {
            key: torch.from_numpy(
                value[indices].astype(np.float32) if value.dtype == np.float16 else value[indices]
            )
            for key, value in vars(self).items()
            if isinstance(value, np.ndarray)
        }


def pad_absolute_chunk(actions: list[np.ndarray], chunk_len: int) -> np.ndarray:
    """将不足 ``chunk_len`` 步的末尾动作通过复制末帧补齐为定长 ``(chunk_len, 9)``。"""
    array = np.asarray(actions, dtype=np.float64)
    if len(array) >= chunk_len:
        return array[:chunk_len]
    pad = np.repeat(array[-1:], chunk_len - len(array), axis=0)
    return np.concatenate((array, pad), axis=0)


def ingest_episode_transitions(
    buffer: ChunkReplayBuffer,
    runtime: Any,
    frames: list[EpisodeFrame],
    final_observation: Observation,
    *,
    chunk_len: int,
    stride: int,
    gamma: float,
    feature_batch_size: int = 32,
    feature_mode: str = "query_mean",
    critical_phase_only: bool = False,
    cached_packets: dict[int, RLReferencePacket] | None = None,
) -> int:
    """对整条 episode 执行跨步子采样、批量特征提取与 SE(3) 重锚定后写入 Buffer。

    对每个合法子采样起点 ``k = 0, stride, 2*stride, ...``，取 ``[k, min(k+C, T))``
    的实际执行世界系绝对动作，重新相对化到第 ``k`` 帧 TCP 锚点并归一化，使重叠动作块
    与在线执行处于严格一致的 ``MEAN_STD`` 相对动作空间。

    Args:
        buffer: 目标 :class:`ChunkReplayBuffer`。
        runtime: 提供 ``extract_rl_inputs_batch`` 与 ``encode_absolute_chunk`` 的运行时。
        frames: 整条 episode 逐步记录（长度 ``T``）。
        final_observation: 第 ``T`` 步结束后的终态观测。
        chunk_len: RL 动作块长度 ``C``。
        stride: 子采样步长（如 ``2``）。
        gamma: 单步折扣因子。
        feature_batch_size: 批量抽取冻结基座特征的 batch 大小。
        feature_mode: 基座特征池化方式。
        critical_phase_only: 为 ``True`` 时仅入库处于 RL 关键阶段的起点帧。
        cached_packets: 在线 rollout 期间已提取的帧特征缓存，避免重复前向。

    Returns:
        本次成功写入 Buffer 的 chunk transitions 数量。
    """
    total_steps = len(frames)
    if total_steps == 0:
        return 0

    start_indices = [
        index
        for index in range(0, total_steps, max(1, stride))
        if (not critical_phase_only) or frames[index].in_rl_phase
    ]
    if not start_indices:
        return 0

    all_observations = [frame.observation for frame in frames] + [final_observation]
    next_indices = {min(index + chunk_len, total_steps) for index in start_indices}
    needed_indices = sorted(set(start_indices) | next_indices)

    packet_map: dict[int, RLReferencePacket] = dict(cached_packets or {})
    missing_indices = [index for index in needed_indices if index not in packet_map]
    if missing_indices and getattr(runtime, "uses_memory", False):
        # 保留真实决策时已经缓存的特征，缺失点从回合起点按时间顺序重建。
        packet_map.update(
            runtime.replay_rl_inputs(all_observations, set(missing_indices), feature_mode)
        )
    elif missing_indices:
        extracted = runtime.extract_rl_inputs_batch(
            [all_observations[index] for index in missing_indices],
            batch_size=feature_batch_size,
            feature_mode=feature_mode,
        )
        for index, packet in zip(missing_indices, extracted, strict=True):
            packet_map[index] = packet

    added = 0
    for start in start_indices:
        end = min(start + chunk_len, total_steps)
        curr_packet = packet_map[start]
        next_packet = packet_map[end]

        abs_slice = pad_absolute_chunk(
            [frames[step].executed_abs_action for step in range(start, end)],
            chunk_len,
        )
        exec_rel_chunk = runtime.encode_absolute_chunk(
            abs_slice,
            curr_packet.anchor_position,
            curr_packet.anchor_quaternion_wxyz,
        )

        # 折扣累计有效区间内的单步奖励：sum_{j=0}^{L-1} gamma^j * r_{start+j}。
        chunk_reward = 0.0
        discount = 1.0
        chunk_terminated = False
        chunk_intervention = False
        for step in range(start, end):
            frame = frames[step]
            chunk_reward += discount * frame.reward
            discount *= gamma
            if frame.terminated:
                chunk_terminated = True
            if frame.is_intervention:
                chunk_intervention = True

        buffer.add(
            z_rl=curr_packet.z_rl,
            proprio=curr_packet.proprio,
            ref_chunk=curr_packet.ref_chunk[:chunk_len],
            action_chunk=exec_rel_chunk,
            reward=chunk_reward,
            next_z_rl=next_packet.z_rl,
            next_proprio=next_packet.proprio,
            next_ref_chunk=next_packet.ref_chunk[:chunk_len],
            terminated=chunk_terminated,
            effective_steps=end - start,
            is_intervention=chunk_intervention,
        )
        added += 1
    return added


__all__ = ["ChunkReplayBuffer", "EpisodeFrame", "ingest_episode_transitions", "pad_absolute_chunk"]
