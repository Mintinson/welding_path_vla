"""同步 FlexRLT 部署适配器，复用冻结策略对动作块的编解码。"""

from collections import deque
from typing import Any

import numpy as np

from welding_path_vla.policies.base import Observation
from welding_path_vla.rl.networks import FlexRLTAgent


class FlexRLTPolicyAdapter:
    """将冻结 VLA 运行时与训练好的 FlexRLT Actor 封装为标准 ``Policy`` 接口。

    便于直接复用于现有 ``rollout_episode()`` 评估脚本与后续真机部署。
    """

    def __init__(
        self,
        runtime: Any,
        agent: FlexRLTAgent,
        feature_mode: str = "query_mean",
    ) -> None:
        self.runtime = runtime
        self.agent = agent
        self.feature_mode = feature_mode
        self.action_queue: deque[np.ndarray] = deque()

    def reset(self) -> None:
        """清空基座状态与本地精修动作队列。"""
        self.runtime.reset()
        self.action_queue.clear()

    def discard_pending_actions(self) -> None:
        """发生单步位移限幅时清空剩余动作块，下拍基于实测 TCP 重规划。"""
        self.action_queue.clear()

    def predict_absolute_chunk(self, observation: Observation) -> np.ndarray:
        """从当前实测锚点生成确定性的世界系精修动作块。"""
        packet = self.runtime.extract_rl_inputs(observation, feature_mode=self.feature_mode)
        refined = self.agent.select_action(
            packet.z_rl,
            packet.proprio,
            packet.ref_chunk,
            explore=False,
        )
        return self.runtime.decode_normalized_chunk(
            refined,
            packet.anchor_position,
            packet.anchor_quaternion_wxyz,
        )

    def select_action(self, observation: Observation) -> np.ndarray:
        """逐点返回经 FlexRLT 确定性精修后的世界系绝对 9D 目标。"""
        if not self.action_queue:
            self.action_queue.extend(self.predict_absolute_chunk(observation))
        return self.action_queue.popleft()
