"""FlexRLT 的 90D Chunk TD3+BC 网络与在线更新智能体。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from welding_path_vla.rl.config import FlexRLTConfig


def build_layer_norm_mlp(
    input_dim: int,
    hidden_dims: tuple[int, ...],
    output_dim: int,
) -> nn.Sequential:
    """构造带 LayerNorm 与 ReLU 的稳定前馈网络，适配高 UTD Off-Policy 更新。

    Args:
        input_dim: 输入特征维度。
        hidden_dims: 隐藏层宽度序列。
        output_dim: 输出维度。

    Returns:
        顺序拼接的 ``nn.Sequential`` 模块。
    """
    layers: list[nn.Module] = []
    current_dim = input_dim
    for width in hidden_dims:
        layers.extend((nn.Linear(current_dim, width), nn.LayerNorm(width), nn.ReLU()))
        current_dim = width
    layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)


class RLStateEncoder(nn.Module):
    """将冻结 VLA 表征与本体状态对齐到统一量纲的轻量输入投影器。"""

    def __init__(self, z_dim: int, proprio_dim: int, z_proj_dim: int) -> None:
        super().__init__()
        self.z_norm = nn.LayerNorm(z_dim)
        self.z_proj = nn.Sequential(
            nn.Linear(z_dim, z_proj_dim),
            nn.LayerNorm(z_proj_dim),
            nn.ReLU(),
        )
        self.proprio_norm = nn.LayerNorm(proprio_dim)
        self.output_dim = z_proj_dim + proprio_dim

    def forward(self, z_rl: Tensor, proprio: Tensor) -> Tensor:
        """编码并拼接压缩后的 VLA 特征与本体状态。"""
        return torch.cat((self.z_proj(self.z_norm(z_rl)), self.proprio_norm(proprio)), dim=-1)


class FlexRLTActor(nn.Module):
    """以冻结 VLA 表征与参考动作块为条件的 TD3 精修 Actor。

    输出与参考动作块同尺度的归一化相对动作块（``MEAN_STD`` 空间，不做 ``[-1, 1]`` 截断），
    并在训练期支持 Reference Action Dropout 防止退化为恒等映射。
    """

    def __init__(
        self,
        z_dim: int,
        proprio_dim: int,
        action_chunk_dim: int,
        z_proj_dim: int = 256,
        hidden_dims: tuple[int, ...] = (256, 256),
        action_clip_std: float = 8.0,
        residual_scale: float | None = None,
    ) -> None:
        super().__init__()
        self.state_encoder = RLStateEncoder(z_dim, proprio_dim, z_proj_dim)
        self.action_chunk_dim = action_chunk_dim
        self.action_clip_std = float(action_clip_std)
        self.mlp = build_layer_norm_mlp(
            self.state_encoder.output_dim + action_chunk_dim,
            hidden_dims,
            action_chunk_dim,
        )

        self.residual_scale = residual_scale
        if residual_scale is not None:
            # 只清零最后一层，初始策略恒等且专家误差能传回输出层。
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        z_rl: Tensor,
        proprio: Tensor,
        ref_chunk: Tensor,
        ref_dropout: float = 0.0,
        noise: Tensor | float = 0.0,
    ) -> Tensor:
        """预测精修后的展平归一化相对动作块 ``(B, C * 9)``。

        Args:
            z_rl: 冻结 VLA 表征 ``(B, z_dim)``。
            proprio: 本体状态与方向条件 ``(B, proprio_dim)``。
            ref_chunk: VLA 归一化参考动作块 ``(B, C * 9)`` 或 ``(B, C, 9)``。
            noise: tanh 后的探索或目标平滑噪声，单位为归一化动作标准差。
            ref_dropout: 随机将参考块置零的概率；推理与目标计算时应为 ``0.0``。

        Returns:
            形状 ``(B, C * 9)`` 的精修归一化动作块。
        """
        flat_ref = ref_chunk.reshape(ref_chunk.shape[0], self.action_chunk_dim)
        if ref_dropout > 0.0:
            keep = (torch.rand(flat_ref.shape[0], 1, device=flat_ref.device) >= ref_dropout).to(
                flat_ref.dtype
            )
            conditioned_ref = flat_ref * keep
        else:
            conditioned_ref = flat_ref
        state = self.state_encoder(z_rl, proprio)
        output = self.mlp(torch.cat((state, conditioned_ref), dim=-1))
        scale = self.residual_scale
        if scale is not None:
            return flat_ref + (scale * output.tanh() + noise).clamp(-scale, scale)
        return (output.clamp(-self.action_clip_std, self.action_clip_std) + noise).clamp(
            -self.action_clip_std, self.action_clip_std
        )


class TwinQCritic(nn.Module):
    """独立的双 Q 网络，输出 ``(q1, q2)`` 抑制高 UTD 下的价值过估计。"""

    def __init__(
        self,
        z_dim: int,
        proprio_dim: int,
        action_chunk_dim: int,
        z_proj_dim: int = 256,
        hidden_dims: tuple[int, ...] = (256, 256),
    ) -> None:
        super().__init__()
        self.encoder1 = RLStateEncoder(z_dim, proprio_dim, z_proj_dim)
        self.encoder2 = RLStateEncoder(z_dim, proprio_dim, z_proj_dim)
        self.action_chunk_dim = action_chunk_dim
        self.q1 = build_layer_norm_mlp(self.encoder1.output_dim + action_chunk_dim, hidden_dims, 1)
        self.q2 = build_layer_norm_mlp(self.encoder2.output_dim + action_chunk_dim, hidden_dims, 1)

    def forward(self, z_rl: Tensor, proprio: Tensor, action_chunk: Tensor) -> tuple[Tensor, Tensor]:
        """分别评估给定动作块在双 Q 头下的价值估计 ``(B, 1)``。"""
        flat_action = action_chunk.reshape(action_chunk.shape[0], self.action_chunk_dim)
        q1_val = self.q1(torch.cat((self.encoder1(z_rl, proprio), flat_action), dim=-1))
        q2_val = self.q2(torch.cat((self.encoder2(z_rl, proprio), flat_action), dim=-1))
        return q1_val, q2_val


class FlexRLTAgent:
    """FP32 轻量级 Chunk TD3+BC 智能体，与冻结 VLA 完全解耦。

    所有网络与 EMA 目标网络均固定运行在 FP32 下，避免低精度吞掉 ``tau=0.005`` 软更新。
    """

    def __init__(
        self,
        z_dim: int,
        proprio_dim: int,
        action_dim: int,
        config: FlexRLTConfig,
        *,
        inference_only: bool = False,
    ) -> None:
        self.z_dim = int(z_dim)
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.chunk_len = int(config.chunk_len)
        self.flat_action_dim = self.chunk_len * self.action_dim
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        self.residual = getattr(config, "actor_mode", None) == "residual_9d"
        self.actor = FlexRLTActor(
            residual_scale=config.max_delta_std if self.residual else None,
            z_dim=self.z_dim,
            proprio_dim=self.proprio_dim,
            action_chunk_dim=self.flat_action_dim,
            z_proj_dim=config.z_proj_dim,
            hidden_dims=config.hidden_dims,
            action_clip_std=config.action_clip_std,
        ).to(self.device, dtype=torch.float32)
        if inference_only:
            self.actor.eval().requires_grad_(False)
            return
        self.actor_target = deepcopy(self.actor).eval()
        self.actor_target.requires_grad_(False)

        # 只有真机双 Q 读取当前完全相同的基座提案与 8 维特权几何。
        self.critic = TwinQCritic(
            z_dim=self.z_dim,
            proprio_dim=self.proprio_dim + (8 + self.flat_action_dim if self.residual else 0),
            action_chunk_dim=self.flat_action_dim,
            z_proj_dim=config.z_proj_dim,
            hidden_dims=config.hidden_dims,
        ).to(self.device, dtype=torch.float32)
        self.critic_target = deepcopy(self.critic).eval()
        self.critic_target.requires_grad_(False)

        self.actor_optimizer = torch.optim.AdamW(
            self.actor.parameters(),
            lr=config.actor_lr,
            weight_decay=config.weight_decay,
        )
        self.critic_optimizer = torch.optim.AdamW(
            self.critic.parameters(),
            lr=config.critic_lr,
            weight_decay=config.weight_decay,
        )
        self.total_updates = 0

    @torch.no_grad()
    def select_action(
        self,
        z_rl: np.ndarray,
        proprio: np.ndarray,
        ref_chunk: np.ndarray,
        explore: bool = True,
    ) -> np.ndarray:
        """为单帧观测预测精修后的归一化相对动作块 ``(C, 9)``。

        执行期将动作相对基座参考块的偏离严格裁剪在 ``[-max_delta_std, +max_delta_std]``
        标准差范围内，确保在线探索始终围绕可靠先验做安全微调。
        """
        self.actor.eval()
        z_tensor = torch.as_tensor(z_rl, dtype=torch.float32, device=self.device).reshape(1, -1)
        proprio_tensor = torch.as_tensor(proprio, dtype=torch.float32, device=self.device).reshape(
            1, -1
        )
        ref_slice = np.asarray(ref_chunk[: self.chunk_len], dtype=np.float32)
        ref_tensor = torch.as_tensor(ref_slice, dtype=torch.float32, device=self.device).reshape(
            1, self.flat_action_dim
        )
        if self.residual:
            noise = torch.randn_like(ref_tensor) * self.config.explore_sigma if explore else 0.0
            return (
                self.actor(z_tensor, proprio_tensor, ref_tensor, noise=noise)
                .reshape(self.chunk_len, self.action_dim)
                .cpu()
                .numpy()
            )
        pred = self.actor(z_tensor, proprio_tensor, ref_tensor, ref_dropout=0.0)
        if explore and self.config.explore_sigma > 0.0:
            pred = pred + torch.randn_like(pred) * self.config.explore_sigma
        delta = (pred - ref_tensor).clamp(-self.config.max_delta_std, self.config.max_delta_std)
        safe_action = (ref_tensor + delta).clamp(
            -self.config.action_clip_std, self.config.action_clip_std
        )
        return (
            safe_action[0].reshape(self.chunk_len, self.action_dim).cpu().numpy().astype(np.float32)
        )

    def expert_loss(self, demos: dict[str, Tensor]) -> Tensor:
        """只监督真实、可表达的人工动作点；恢复和跟踪分别取均值。"""
        z, state, base, actions, mask = (
            demos[key].to(self.device, dtype=torch.float32)
            for key in ("z_rl", "proprio", "ref_chunk", "action_chunk", "point_mask")
        )
        error = (
            (self.actor(z, state, base) - actions)
            .square()
            .reshape(len(z), self.chunk_len, -1)
            .mean(-1)
        )
        losses = []
        for phase in state[:, -2:].T:
            valid = mask * phase[:, None]
            if valid.any():
                losses.append((valid * error).sum() / valid.sum())
        return torch.stack(losses).mean()

    def bc_step(self, demos: dict[str, Tensor]) -> dict[str, float]:
        """从示范训练残差，纯 BC 不创建任何 TD 目标。"""
        loss = self.expert_loss(demos)
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            self.actor.parameters(), self.config.grad_clip_norm, error_if_nonfinite=True
        )
        self.actor_optimizer.step()
        return {"bc_loss": loss.item()}

    def update_step(
        self,
        batch: dict[str, Tensor],
        update_actor: bool = True,
        demos: dict[str, Tensor] | None = None,
    ) -> dict[str, float]:
        """执行一次 TD3+BC 梯度更新，返回关键标量诊断指标。

        Args:
            batch: 从 :class:`ChunkReplayBuffer` 采样并搬运到训练设备的批次字典。
            demos: 独立采样的人工动作，只参与 Actor 监督。
            update_actor: 是否在本步更新 Actor（Critic 预热或延迟步传 ``False``）。

        Returns:
            包含 Critic 损失、Q 值统计与可选 Actor/BC 损失的字典。
        """
        self.critic.train()
        self.actor.train()

        z_rl = batch["z_rl"].to(self.device, dtype=torch.float32)
        proprio = batch["proprio"].to(self.device, dtype=torch.float32)
        ref_chunk = batch["ref_chunk"].to(self.device, dtype=torch.float32)
        actions = batch["action_chunk"].to(self.device, dtype=torch.float32)
        rewards = batch["reward"].to(self.device, dtype=torch.float32).reshape(-1, 1)
        next_z = batch["next_z_rl"].to(self.device, dtype=torch.float32)
        next_proprio = batch["next_proprio"].to(self.device, dtype=torch.float32)
        next_ref = batch["next_ref_chunk"].to(self.device, dtype=torch.float32)
        terminated = batch["terminated"].to(self.device, dtype=torch.float32).reshape(-1, 1)
        effective_steps = (
            batch["effective_steps"].to(self.device, dtype=torch.float32).reshape(-1, 1)
        )
        is_intervention = batch["is_intervention"].to(self.device, dtype=torch.bool).reshape(-1, 1)

        critic_state, successor = proprio, next_proprio
        weight = torch.ones_like(rewards)
        if self.residual:
            if is_intervention.any() or not self.config.td_enabled:
                raise ValueError("TD requires autonomous decisions only")
            critic_state = torch.cat((proprio, ref_chunk, batch["geometry"].to(self.device)), -1)
            successor = torch.cat(
                (next_proprio, next_ref, batch["next_geometry"].to(self.device)), -1
            )
            weight = batch["point_mask"].to(self.device).float().mean(-1, keepdim=True)

        def weighted(values):
            return (values * weight).sum() / weight.sum().clamp_min(1e-6)

        with torch.no_grad():
            noise = (torch.randn_like(next_ref) * self.config.target_policy_noise).clamp(
                -self.config.target_noise_clip, self.config.target_noise_clip
            )
            next_action = self.actor_target(next_z, next_proprio, next_ref, noise=noise)
            next_q1, next_q2 = self.critic_target(next_z, successor, next_action)
            next_q = torch.minimum(next_q1, next_q2)
            discount = torch.pow(
                torch.full_like(effective_steps, self.config.gamma), effective_steps
            )
            td_target = rewards + (1.0 - terminated) * discount * next_q

        q1, q2 = self.critic(z_rl, critic_state, actions)
        critic_loss = weighted((q1 - td_target).square() + (q2 - td_target).square())
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.config.grad_clip_norm, error_if_nonfinite=True
        )
        self.critic_optimizer.step()

        self.total_updates += 1
        metrics: dict[str, float] = {
            "critic_loss": float(critic_loss.detach().item()),
            "q_mean": float(0.5 * (q1.mean() + q2.mean()).detach().item()),
            "td_target_mean": float(td_target.mean().detach().item()),
        }

        # 2. 延迟更新 Actor（含 Reference Dropout 与 Q 尺度归一化 BC 锚定）
        should_update_actor = update_actor and (
            self.total_updates % max(1, self.config.critic_actor_ratio) == 0
        )
        if should_update_actor:
            for parameter in self.critic.parameters():
                parameter.requires_grad_(False)
            try:
                pi_action = self.actor(
                    z_rl,
                    proprio,
                    ref_chunk,
                    ref_dropout=self.config.ref_dropout,
                )
                q1_pi, _ = self.critic(z_rl, critic_state, pi_action)
                # 人工干预样本以人工动作作锚点，自主探索样本以 VLA 参考动作作锚点。
                bc_target = torch.where(is_intervention, actions, ref_chunk)
                bc_loss = F.mse_loss(pi_action, bc_target)
                if self.residual:
                    mask = (
                        batch["point_mask"].to(self.device)
                        & batch["anchor"].to(self.device)[:, None]
                    )
                    errors = (
                        (pi_action - ref_chunk)
                        .square()
                        .reshape(len(z_rl), self.chunk_len, -1)
                        .mean(-1)
                    )
                    bc_loss = (errors * mask).sum() / mask.sum().clamp_min(1)
                    if demos is not None:
                        bc_loss = bc_loss + self.expert_loss(demos)
                q_scale = weighted(q1_pi.detach().abs()).clamp_min(1e-6)
                actor_loss = -(weighted(q1_pi) / q_scale) + self.config.bc_weight * bc_loss

                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.config.grad_clip_norm, error_if_nonfinite=True
                )
                self.actor_optimizer.step()
            finally:
                for parameter in self.critic.parameters():
                    parameter.requires_grad_(True)

            self.soft_update(self.actor, self.actor_target, self.config.tau)
            metrics["actor_loss"] = float(actor_loss.detach().item())
            metrics["bc_loss"] = float(bc_loss.detach().item())
            metrics["q_pi_mean"] = float(q1_pi.mean().detach().item())
            metrics["action_ref_l1"] = float((pi_action - ref_chunk).abs().mean().detach().item())

        self.soft_update(self.critic, self.critic_target, self.config.tau)
        return metrics

    @staticmethod
    def soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
        """对 FP32 目标网络执行 Polyak 指数滑动平均更新。"""
        with torch.no_grad():
            for src_param, tgt_param in zip(source.parameters(), target.parameters(), strict=True):
                tgt_param.data.mul_(1.0 - tau).add_(src_param.data, alpha=tau)

    def inference_config(self) -> dict:
        """用于导出与续训核对的公开推理参数白名单。"""
        fields = [
            "app_config",
            "base_checkpoint",
            "base_digest",
            "feature_mode",
            "actor_mode",
            "rl_phases",
            "hidden_dims",
            "z_proj_dim",
            "chunk_len",
            "max_delta_std",
            "inference_dtype",
            "inference_steps",
            "flow_noise_scale",
            "rtc_mode",
            "rtc_execution_horizon",
            "rtc_max_guidance_weight",
            "rtc_prefix_attention_schedule",
            "rtc_queue_threshold",
            "seed",
            "max_step_mm",
            "max_step_deg",
            "max_follow_mm",
            "max_steps_per_episode",
            "do_box_id",
            "do_bit",
            "record_config",
        ]
        return {key: getattr(self.config, key) for key in fields}

    def export_actor(self, path: Path) -> None:
        """只导出推理所需参数。工位、执行授权和训练标签不能随模型传递。"""
        config = self.inference_config()
        temporary = path.with_suffix(".tmp")
        torch.save(
            dict(
                format="flexrlt-actor-v1",
                config=config,
                actor=self.actor.state_dict(),
                dims=(self.z_dim, self.proprio_dim, self.action_dim),
            ),
            temporary,
        )
        temporary.replace(path)

    @classmethod
    def load_actor(cls, path: str | Path, device: str):
        """从只含公开输入的推理包加载，不构造 Critic 与优化器。"""
        from welding_path_vla.rl.config import FlexRLTRealConfig

        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("format") != "flexrlt-actor-v1":
            raise ValueError("Expected a flexrlt-actor-v1 export")
        agent = cls(
            *data["dims"], FlexRLTRealConfig(**data["config"], device=device), inference_only=True
        )
        agent.actor.load_state_dict(data["actor"])
        return agent

    def save(self, path: str | Path, extra_metadata: dict[str, Any] | None = None) -> Path:
        """保存轻量 FlexRLT 权重与网络超参（不含冻结基座）。"""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "z_dim": self.z_dim,
            "proprio_dim": self.proprio_dim,
            "action_dim": self.action_dim,
            "chunk_len": self.chunk_len,
            "total_updates": self.total_updates,
            "config": self.config.as_dict(),
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "metadata": extra_metadata or {},
        }
        torch.save(payload, output)
        return output

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | None = None,
    ) -> tuple[FlexRLTAgent, dict[str, Any]]:
        """加载已保存的 FlexRLT 权重并恢复推理/续训状态。"""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        raw_cfg = dict(payload["config"])
        reward_raw = raw_cfg.pop("reward", None) or {}
        if device is not None:
            raw_cfg["device"] = device
        from welding_path_vla.rl.config import FlexRLTRealConfig, FlexRLTRewardConfig

        config_type = FlexRLTRealConfig if "record_config" in raw_cfg else FlexRLTConfig
        if config_type is FlexRLTRealConfig and "actor_mode" not in raw_cfg:
            raise ValueError("Legacy direct actor cannot resume residual training")
        config = config_type(**raw_cfg, reward=FlexRLTRewardConfig(**reward_raw))
        agent = cls(
            z_dim=int(payload["z_dim"]),
            proprio_dim=int(payload["proprio_dim"]),
            action_dim=int(payload["action_dim"]),
            config=config,
        )
        agent.actor.load_state_dict(payload["actor"])
        agent.actor_target.load_state_dict(payload["actor_target"])
        agent.critic.load_state_dict(payload["critic"])
        agent.critic_target.load_state_dict(payload["critic_target"])
        agent.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        agent.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        agent.total_updates = int(payload.get("total_updates", 0))
        return agent, dict(payload.get("metadata", {}))


__all__ = ["FlexRLTActor", "FlexRLTAgent", "RLStateEncoder", "TwinQCritic", "build_layer_norm_mlp"]
