"""Prismatic-Qwen Trajectory-VLA 的 LeRobot Policy。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from welding_path_vla.policies.state_history import MOTION_FEATURES, MOTION_INTERVAL_DIM
from welding_path_vla.policies.traj_vla_qwen.configuration_traj_vla_qwen import (
    TrajVLAQwenConfig,
)
from welding_path_vla.policies.traj_vla_qwen.geometry_grounding import (
    GeometryGroundingHeads,
    geometry_grounding_losses,
)
from welding_path_vla.policies.traj_vla_qwen.memory_data import TARGETS, VALID, WINDOW
from welding_path_vla.policies.traj_vla_qwen.pair import (
    ActionAEConfig,
    ActionBridge,
    ActionTeacher,
    pair_alignment_loss,
)
from welding_path_vla.policies.traj_vla_qwen.prismatic import DenseGeometryContext, camera_view
from welding_path_vla.policies.traj_vla_qwen.processor_traj_vla_qwen import (
    QwenPromptProcessorStep,
)
from welding_path_vla.policies.traj_vla_qwen.qwen_with_expert import (
    PrismaticQwenWithExpert,
)
from welding_path_vla.policies.traj_vla_qwen.temporal_memory import (
    PolicyOutput,
    SpatialCondition,
    auxiliary_losses,
)
from welding_path_vla.policies.trajectory_vla.flow_matching import (
    FlowMatchingOutput,
    TokenSequence,
    TrajectoryFlowModel,
    VelocityPrediction,
    make_attention_masks,
)
from welding_path_vla.policies.trajectory_vla.modeling_trajectory_vla import (
    TrajectoryVLAPolicy,
)


class QwenTrajectoryFlowModel(TrajectoryFlowModel):
    """复用公共 Flow Matching，只替换双流多模态主干。"""

    def __init__(self, config: TrajVLAQwenConfig) -> None:
        self.zero_pair_residual = False
        backbone = PrismaticQwenWithExpert(config)
        super().__init__(config, vlm_with_expert=backbone)
        self.spatial = None
        if config.use_ms_vla:
            self.spatial = SpatialCondition(
                config,
                backbone.language_hidden_size,
                backbone.vision_encoder.dino_hidden_size,
                backbone.expert_hidden_size,
            )
        if config.use_state_history:
            # 非零初始化、无标量门控，使动作损失从第一步即可到达运动编码器。
            width = self.state_proj.out_features
            self.state_history_encoder = nn.Sequential(
                nn.Linear(
                    (len(config.state_history_offsets_s) - 1) * MOTION_INTERVAL_DIM,
                    config.state_history_hidden_dim,
                ),
                nn.SiLU(),
                nn.Linear(config.state_history_hidden_dim, width),
                nn.LayerNorm(width),
            )
            self.state_history_encoder.requires_grad_(config.train_state_proj)
        self.geometry_grounding_heads = (
            GeometryGroundingHeads(backbone.expert_hidden_size)
            if config.use_geometry_grounding
            else None
        )
        if config.use_pair_bridge:
            if not config.pair_teacher_metadata:
                if not config.pair_load_teacher_weights or not config.pair_teacher_checkpoint:
                    raise ValueError("PAIR requires Stage 1 teacher metadata")
                config.pair_teacher_metadata = json.loads(
                    (Path(config.pair_teacher_checkpoint) / "config.json").read_text()
                )
            teacher_config = ActionAEConfig(**config.pair_teacher_metadata["model"])
            if teacher_config.horizon != config.chunk_size or (
                teacher_config.action_dim != config.output_features["action"].shape[0]
            ):
                raise ValueError("PAIR teacher horizon/action dimension does not match policy")
            self.pair_teacher = ActionTeacher(teacher_config)
            if config.pair_load_teacher_weights:
                if not config.pair_teacher_checkpoint:
                    raise ValueError("fresh PAIR training requires pair_teacher_checkpoint")
                self.pair_teacher.load_encoder(config.pair_teacher_checkpoint)
            self.pair_bridge = ActionBridge(
                self.state_proj.out_features,
                backbone.expert_hidden_size,
                config.chunk_size,
                config.pair_bridge_dim,
                config.pair_bridge_heads,
                teacher_config.hidden_dim,
            )
        if config.training_stage == "grounding_warmup":
            self.requires_grad_(False)
            resampler = backbone.decoder.geometry_resampler
            if resampler is None or self.geometry_grounding_heads is None:
                raise ValueError("grounding warm-up requires Resampler and grounding heads")
            resampler.requires_grad_(True)
            self.geometry_grounding_heads.requires_grad_(True)

    def scale_context_embedding(self, embedding: Tensor) -> Tensor:
        """按配置取消语义图像和文本的额外缩放，不改变原始 DINO 几何特征。"""
        if not self.config.scale_context_embeddings:
            return embedding
        return super().scale_context_embedding(embedding)

    def embed_context_state(self, state: Tensor) -> Tensor:
        """把内部打包张量拆为当前状态和运动特征，产生两个独立状态 token。"""
        if not self.config.use_state_history:
            return super().embed_context_state(state)
        current = self.state_proj(state[:, : self.config.max_state_dim])
        motion = self.state_history_encoder(state[:, self.config.max_state_dim :])
        # motion 位于 current 后面，可读取当前状态；两者均进入现有条件注意力。
        return torch.stack((current, motion), dim=1)

    def embed_context_image(
        self, image: Tensor, camera_index: int = 0
    ) -> tuple[Tensor, Tensor | None]:
        """启用几何支路时同时取得压缩前 DINOv2 patch。"""
        if not self.config.use_geometry_branch:
            return super().embed_context_image(image)
        with camera_view(wrist=camera_index == 1):
            return self.vlm_with_expert.embed_image_with_geometry(image)

    def encode_context(
        self,
        images: list[Tensor],
        image_masks: list[Tensor],
        language_tokens: Tensor,
        language_mask: Tensor,
        state: Tensor,
        *,
        previous: Tensor | None = None,
        valid: Tensor | None = None,
        memory_only: bool = False,
        reuse_memory: bool = False,
    ) -> TokenSequence:
        """局部图像位于列表末尾，只生成专家 memory，保持全图 Context 长度不变。"""
        local = self.config.use_wrist_roi
        context = super().encode_context(
            images[:-1] if local else images,
            image_masks[:-1] if local else image_masks,
            language_tokens,
            language_mask,
            state,
        )
        if local and not memory_only:
            with camera_view(wrist=True):
                tokens = self.vlm_with_expert.vision_encoder.forward_dino(images[-1])
            context.expert_context.wrist_roi_tokens = tokens
            context.expert_context.wrist_roi_mask = image_masks[-1][:, None].expand(
                -1, tokens.shape[1]
            )
        if self.spatial is not None:
            if valid is None and not reuse_memory:
                valid = torch.ones((len(state), 1), device=state.device, dtype=torch.bool)
            (
                context.action_condition,
                context.expert_context.route_condition,
                context.auxiliary_outputs,
            ) = self.spatial(context, previous, valid, memory_only)
        if self.config.use_pair_bridge:
            context.action_condition, context.auxiliary_outputs = self.pair_bridge(
                context.embeddings, context.padding_mask, align=self.pair_teacher is not None
            )
            if self.zero_pair_residual and not self.training:
                context.action_condition = torch.zeros_like(context.action_condition)
        return context

    def attach_expert_context(
        self,
        context: TokenSequence,
        image_features: list[Any | None],
        image_masks: list[Tensor],
        language_slice: slice,
        state_slice: slice,
    ) -> TokenSequence:
        """把双相机 DINO patch 和 Qwen 片段 mask 附加给 Action Expert。"""
        if not self.config.use_geometry_branch:
            return context
        dense_features = [feature for feature in image_features if isinstance(feature, Tensor)]
        if len(dense_features) != len(image_features):
            raise ValueError("the geometry branch requires dense features for every camera")
        patch_tokens = torch.stack(dense_features, dim=1)
        patch_mask = torch.stack(
            [mask[:, None].expand(-1, patch_tokens.shape[2]) for mask in image_masks],
            dim=1,
        )
        language_mask = torch.zeros_like(context.padding_mask)
        state_mask = torch.zeros_like(context.padding_mask)
        language_mask[:, language_slice] = context.padding_mask[:, language_slice]
        state_mask[:, state_slice] = context.padding_mask[:, state_slice]
        context.expert_context = DenseGeometryContext(
            patch_tokens,
            patch_mask,
            language_mask,
            state_mask,
            condition_start=language_slice.start,
        )
        return context

    def attach_action_context(
        self,
        context: TokenSequence,
        actions: Tensor,
        action_padding_mask: Tensor | None,
    ) -> TokenSequence:
        """把 clean normalized action chunk 附加给训练期 motion posterior。"""
        if not self.config.use_motion_latent:
            return context
        if not isinstance(context.expert_context, DenseGeometryContext):
            raise ValueError("motion latent requires dense geometry context")
        context.expert_context.clean_actions = actions
        context.expert_context.action_padding_mask = (
            action_padding_mask
            if action_padding_mask is not None
            else torch.zeros(actions.shape[:2], dtype=torch.bool, device=actions.device)
        )
        return context

    def encode_action_tokens(self, noisy_actions: Tensor, time: Tensor) -> TokenSequence:
        """启用 motion latent 时在动作块前加入 learned motion slot。"""
        tokens = super().encode_action_tokens(noisy_actions, time)
        if not self.config.use_motion_latent:
            return tokens
        motion = self.vlm_with_expert.decoder.motion_latent
        if motion is None:
            raise ValueError("motion latent module was not constructed")
        slot = motion.initial_slot(noisy_actions.shape[0], noisy_actions.device).to(
            tokens.embeddings.dtype
        )
        mask = torch.ones(slot.shape[:2], dtype=torch.bool, device=slot.device)
        return TokenSequence(
            torch.cat((slot, tokens.embeddings), dim=1),
            torch.cat((mask, tokens.padding_mask), dim=1),
            torch.cat((mask, tokens.attention_ar), dim=1),
        )

    def add_grounding_predictions(self, auxiliary: dict[str, Tensor]) -> dict[str, Tensor]:
        """启用监督头时把三个 readout prediction 加入研究输出。"""
        if self.geometry_grounding_heads is None or not auxiliary:
            return auxiliary
        return {**auxiliary, **self.geometry_grounding_heads(auxiliary)}

    def predict_velocity_output(
        self,
        context: TokenSequence,
        action_tokens: TokenSequence,
    ) -> VelocityPrediction:
        """复用 Flow Matching 前向，并在训练期附加 grounding predictions。"""
        prediction = super().predict_velocity_output(context, action_tokens)
        if self.config.use_view_router and not self.training:
            context.auxiliary_outputs["view_weights"] = prediction.auxiliary_outputs["view_weights"]
        return VelocityPrediction(
            prediction.velocity,
            self.add_grounding_predictions(
                {**prediction.auxiliary_outputs, **context.auxiliary_outputs}
            ),
        )

    def grounding_intermediates(self, context: TokenSequence) -> dict[str, Tensor]:
        """执行 Stage 1 的第 0 个 Qwen layer、Resampler 和三个监督头。"""
        if not isinstance(context.expert_context, DenseGeometryContext):
            raise ValueError("geometry grounding requires dense DINO context")
        attention = make_attention_masks(context.padding_mask, context.attention_ar)
        positions = torch.cumsum(context.padding_mask, dim=1) - 1
        auxiliary = self.vlm_with_expert.forward_geometry(
            attention,
            positions,
            context.embeddings,
            context.expert_context,
        )
        return self.add_grounding_predictions(auxiliary)


class TrajVLAQwenPolicy(TrajectoryVLAPolicy):
    """可训练、保存、评估和仿真部署的 Prismatic-Qwen 策略。"""

    config_class: Any = TrajVLAQwenConfig
    name: Any = "traj_vla_qwen"
    flow_model_class: Any = QwenTrajectoryFlowModel
    prompt_processor_class: Any = QwenPromptProcessorStep

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: Any,
        *,
        config: Any | None = None,
        **kwargs: Any,
    ) -> TrajVLAQwenPolicy:
        """加载本地 Policy 权重时跳过 2.6 GB Prismatic 重复初始化。"""
        if config is None:
            from lerobot.configs import PreTrainedConfig

            loaded = PreTrainedConfig.from_pretrained(pretrained_name_or_path)
            if not isinstance(loaded, TrajVLAQwenConfig):
                raise ValueError("checkpoint is not a TrajVLA-Qwen policy")
            config = loaded
        if not isinstance(config, TrajVLAQwenConfig):
            raise ValueError("checkpoint config is not TrajVLA-Qwen")
        if str(pretrained_name_or_path) == config.prismatic_repo_id:
            return cls.make_peft_base(config)
        config.load_prismatic_weights = False
        config.load_base_weights = False
        config.pair_load_teacher_weights = False
        return super().from_pretrained(
            pretrained_name_or_path,
            config=config,
            **kwargs,
        )

    @classmethod
    def make_peft_base(cls, config: TrajVLAQwenConfig) -> TrajVLAQwenPolicy:
        """从 Prismatic 权重重建没有独立 policy 路径的 LoRA 基模型。"""
        config.load_prismatic_weights = True
        config.load_base_weights = True
        # 调用方接着加载完整策略/PEFT 权重，教师已嵌入其中，无需阶段一目录。
        config.pair_load_teacher_weights = False
        return cls(config)

    def wrap_with_peft(
        self,
        peft_config: Any | None = None,
        peft_cli_overrides: dict[str, Any] | None = None,
    ) -> Any:
        """让 PEFT checkpoint 记录可重建内部加载基座的 Prismatic 来源。"""
        if not self.config.pretrained_path and self.config.load_prismatic_weights:
            self.name_or_path = self.config.prismatic_repo_id
        policy = super().wrap_with_peft(peft_config, peft_cli_overrides)
        if self.config.use_pair_bridge:
            self.model.pair_teacher.requires_grad_(False)
        if self.config.use_state_history and not self.config.train_state_proj:
            self.model.state_history_encoder.requires_grad_(False)
        if self.config.use_task_condition_attention and not self.config.train_expert:
            self.model.vlm_with_expert.decoder.task_condition_kv.requires_grad_(False)
        if self.config.use_full_context_attention and not self.config.train_expert:
            self.model.vlm_with_expert.decoder.full_context_kv.requires_grad_(False)
        if self.config.use_wrist_roi:
            # 新增模块即使冻结也必须保存；不能依赖 Prismatic 重建其随机初始化权重。
            decoder = self.model.vlm_with_expert.decoder
            if not self.config.train_geometry_encoder:
                decoder.wrist_roi_encoder.requires_grad_(False)
            if not self.config.train_expert:
                decoder.wrist_roi_kv.requires_grad_(False)
                decoder.wrist_roi_attention.requires_grad_(False)
        return policy

    def prepare_state(self, batch: dict[str, Tensor]) -> Tensor:
        """保持归一化后的当前状态不变，仅在模型内部附加已按物理尺度处理的运动。"""
        state = super().prepare_state(batch)
        if self.config.use_state_history:
            state = torch.cat((state, batch[MOTION_FEATURES].to(state)), dim=-1)
        return state

    def drop_state_history(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """仅在训练时屏蔽完整运动向量，保留当前状态、动作锚点和原始输入。

        记忆窗口按序列展平，在拆分预热段与监督段前共享一次采样。
        保留的运动特征维持原始尺度，屏蔽值与历史缺失时一致。
        """
        probability = self.config.state_history_dropout
        if not self.training or not probability:
            return batch
        motion = batch[MOTION_FEATURES]
        length = int(batch[WINDOW][0]) if self.config.use_task_memory else 1
        drop = torch.rand(len(motion) // length, 1, device=motion.device) < probability
        return {**batch, MOTION_FEATURES: motion.masked_fill(drop.repeat_interleave(length, 0), 0)}

    def prepare_images(
        self,
        batch: dict[str, Tensor],
    ) -> tuple[list[Tensor], list[Tensor]]:
        """全图和腕部原图裁剪区域分别缩放到各自的编码尺寸。"""
        images: list[Tensor] = []
        masks: list[Tensor] = []
        # 固定全局/腕部顺序，缺失相机以显式 mask 表示，禁止错位。
        if self.config.use_ms_vla:
            keys = self.config.geometry_camera_keys
            source = next((batch[key] for key in keys if key in batch), None)
            if source is None:
                raise ValueError("all configured image features are missing")
            batch = dict(batch)
            for key in keys:
                if key not in batch:
                    batch[key] = torch.zeros_like(source)
                    batch[f"{key}_padding_mask"] = source.new_zeros(len(source), dtype=torch.bool)
        else:
            keys = self.config.image_features
        present = [key for key in keys if key in batch]
        missing = [key for key in self.config.image_features if key not in batch]
        if not present:
            raise ValueError("all configured image features are missing")

        target = tuple(self.config.resize_imgs_with_padding)
        for key in present:
            image = batch[key][:, -1] if batch[key].ndim == 5 else batch[key]
            image = F.interpolate(
                image,
                size=target,
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            images.append(image.clamp(0, 1))
            masks.append(
                batch.get(
                    f"{key}_padding_mask",
                    torch.ones(image.shape[0], dtype=torch.bool, device=image.device),
                ).bool()
            )
        for _ in range(min(len(missing), self.config.empty_cameras)):
            images.append(torch.zeros_like(images[0]))
            masks.append(torch.zeros_like(masks[0]))
        if self.config.use_wrist_roi:
            key = self.config.wrist_roi_camera_key
            if key not in present:
                raise ValueError(f"wrist ROI camera is missing: {key}")
            source = batch[key][:, -1] if batch[key].ndim == 5 else batch[key]
            height, width = source.shape[-2:]
            left, top, right, bottom = self.config.wrist_roi_box
            # 必须在原图上裁剪；不能把已缩小的全图再次放大冒充高分辨率。
            crop = source[
                ...,
                round(top * height) : round(bottom * height),
                round(left * width) : round(right * width),
            ]
            images.append(
                F.interpolate(
                    crop,
                    size=self.config.wrist_roi_size or target,
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).clamp(0, 1)
            )
            masks.append(masks[present.index(key)])
        return images, masks

    @torch.no_grad()
    def predict_output(self, batch, previous=None, reuse_memory=False, **options) -> PolicyOutput:
        """一次编码同时获取动作和控制表征，不在策略对象内提交记忆。"""
        self.eval()
        inputs = self.model_inputs(batch)
        context = self.model.encode_context(*inputs, previous=previous, reuse_memory=reuse_memory)
        actions = self.model.sample_trajectory(
            *inputs, context=context, rtc_processor=self.rtc_processor, **options
        )
        output = context.auxiliary_outputs
        completion = output.get("completion_logits")
        return PolicyOutput(
            action_chunk=actions[..., : self.config.action_feature.shape[0]],
            rl_features=output.get("rl_features"),
            phase_logits=output.get("phase_logits"),
            progress=output.get("progress"),
            completion=completion.sigmoid() if completion is not None else None,
            view_weights=output.get("view_weights"),
            next_memory=output.get("next_memory"),
        )

    @torch.no_grad()
    def evaluate_decision(self, batch, previous):
        """离线评测共用观测条件，动作标签只送入流匹配损失。"""
        inputs = self.model_inputs(batch)
        context = self.model.encode_context(*inputs, previous=previous)
        actions = self.model.sample_trajectory(*inputs, context=context)
        output = self.model.flow_matching_output(
            *inputs,
            self.prepare_action(batch),
            action_padding_mask=batch.get("action_is_pad"),
            context=context,
        )
        loss = self.reduce_losses(output.losses, output.action_loss_mask, "mean")
        return (
            loss,
            actions[..., : self.config.action_feature.shape[0]],
            context.auxiliary_outputs["next_memory"],
        )

    @torch.no_grad()
    def observe_memory(self, batch, previous=None):
        """离线重放或人工接管时只重建任务状态，不产生动作。"""
        self.eval()
        context = self.model.encode_context(
            *self.model_inputs(batch), previous=previous, memory_only=True
        )
        return context.auxiliary_outputs["next_memory"]

    def predict_action_chunk_with_features(self, batch, *, feature_mode="auto", **options):
        """遵守 FlexRLT 原生接口，返回同一次预测的控制特征。"""
        if not self.config.use_control_readout or feature_mode not in {
            "auto",
            "control",
            "query_mean",
        }:
            raise ValueError("MS-VLA features require use_control_readout and feature_mode=control")
        output = self.predict_output(batch, **options)
        return output.action_chunk, output.rl_features

    def forward_spatial(self, batch, noise, time, reduction):
        """在历史段无梯度恢复记忆，在训练段跨决策反传，仍用官方逐帧处理器。"""
        config = self.config
        previous, targets = None, None
        valid = None
        if config.use_task_memory:
            if VALID not in batch or TARGETS not in batch:
                raise ValueError("Task memory training requires DecisionWindows and memory targets")
            burn, steps = config.memory_burn_in, config.memory_unroll
            if burn is None:
                burn = int(batch[WINDOW][0]) - steps
            flags = batch[VALID].reshape(-1, burn + steps)
            indices = torch.arange(flags.numel(), device=flags.device).reshape_as(flags)

            def frames(selection):
                """只取模型所需张量，保持每个序列独立的时间顺序。"""
                return {
                    key: value[selection.flatten()]
                    for key, value in batch.items()
                    if isinstance(value, Tensor) and value.ndim and len(value) == flags.numel()
                }

            with torch.no_grad():
                for start in range(0, burn, steps):
                    end = min(start + steps, burn)
                    history = self.model.encode_context(
                        *self.model_inputs(frames(indices[:, start:end])),
                        previous=previous,
                        valid=flags[:, start:end],
                        memory_only=True,
                    )
                    previous = history.auxiliary_outputs["next_memory"]
                    del history
            valid = flags[:, burn:]
            batch = frames(indices[:, burn:])
            targets = batch[TARGETS]

        inputs = self.model_inputs(batch)
        context = self.model.encode_context(*inputs, previous=previous, valid=valid)
        output = self.model.flow_matching_output(
            *inputs,
            self.prepare_action(batch),
            noise,
            time,
            batch.get("action_is_pad"),
            context=context,
        )
        losses = auxiliary_losses(
            output.auxiliary_outputs, targets, batch["action"], batch.get("action_is_pad")
        )
        weights = dict(
            zip(("phase", "progress", "completion"), config.memory_loss_weights, strict=True)
        )
        weights["control"] = config.control_loss_weight
        flow = self.reduce_losses(output.losses, output.action_loss_mask, "none")
        total = flow + sum(weights[name] * value for name, value in losses.items())

        def reduce_frames(values):
            """尾部补齐帧不计入分子和分母，逐序列约简供样本加权。"""
            if valid is None:
                return values
            return (values.reshape_as(valid) * valid).sum(1) / valid.sum(1).clamp_min(1)

        info = {
            f"{name}_loss": float(reduce_frames(value).mean().detach())
            for name, value in {"flow": flow, **losses}.items()
        }
        loss = reduce_frames(total)
        info["loss"] = float(loss.mean().detach())
        return loss if reduction == "none" else loss.mean(), info

    def get_optim_params(self) -> Any:
        """只返回显式解冻的模块参数。"""
        if self.config.use_pair_bridge:
            # PEFT 的 modules_to_save 默认解冻，恢复训练也必须重新冻结动作教师。
            self.model.pair_teacher.requires_grad_(False)
        if self.config.use_state_history and not self.config.train_state_proj:
            # PEFT 续训会重新解冻 modules_to_save；创建优化器时恢复用户的冻结约束。
            self.model.state_history_encoder.requires_grad_(False)
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def disable_pair_injection(self) -> None:
        """在加载部署权重后关闭残差注入，保留相同的 Bridge 计算与去噪路径。"""
        if not self.config.use_pair_bridge:
            raise ValueError("zero_pair_residual 需要启用 Bridge 的 checkpoint")
        self.model.zero_pair_residual = True

    def prepare_for_inference(self) -> None:
        """删除只在训练期使用的 grounding heads 与 motion posterior。"""
        self.model.geometry_grounding_heads = None
        if hasattr(self.model, "pair_teacher"):
            self.model.pair_teacher = None
        if hasattr(self.model.vlm_with_expert.decoder, "motion_latent"):
            motion = self.model.vlm_with_expert.decoder.motion_latent
            if motion is not None:
                motion.discard_posterior()

    def forward_grounding_intermediates(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """返回 Stage 1 的几何 readout、预测和 patch 诊断张量。"""
        images, masks, language, language_mask, state = self.model_inputs(batch)
        context = self.model.encode_context(images, masks, language, language_mask, state)
        return self.model.grounding_intermediates(context)

    def reduce_auxiliary_loss(self, loss: Tensor, reduction: str) -> Tensor:
        """保持与 Flow Matching 相同的 mean/none 训练约定。"""
        return loss if reduction == "none" else loss.mean()

    def forward(
        self,
        batch: dict[str, Tensor],
        noise: Tensor | None = None,
        time: Tensor | None = None,
        reduction: str = "mean",
    ) -> tuple[Tensor, dict[str, Any]]:
        """按训练阶段组合 Flow Matching、几何辅助损失和诊断日志。"""
        batch = self.drop_state_history(batch)
        if self.config.use_task_memory or self.config.use_control_readout:
            return self.forward_spatial(batch, noise, time, reduction)
        output: FlowMatchingOutput | None = None
        if self.config.training_stage == "grounding_warmup":
            auxiliary = self.forward_grounding_intermediates(batch)
            flow_loss: Tensor | None = None
        else:
            output = self.forward_intermediates(batch, noise, time)
            auxiliary = output.auxiliary_outputs
            flow_loss = self.reduce_losses(output.losses, output.action_loss_mask, reduction)

        auxiliary_losses = (
            geometry_grounding_losses(auxiliary, batch)
            if self.config.use_geometry_grounding
            else {}
        )
        weights = self.config.geometry_aux_loss_weights
        if auxiliary_losses:
            first_loss = next(iter(auxiliary_losses.values()))
            weighted = torch.zeros_like(self.reduce_auxiliary_loss(first_loss, reduction))
            for name, weight in zip(("seam", "tangent", "orientation"), weights, strict=True):
                weighted = weighted + weight * self.reduce_auxiliary_loss(
                    auxiliary_losses[name],
                    reduction,
                )
        elif flow_loss is not None:
            weighted = torch.zeros_like(flow_loss)
        else:
            raise ValueError("grounding warm-up did not produce auxiliary losses")
        motion_kl = auxiliary.get("motion.kl")
        if motion_kl is not None:
            weighted = weighted + self.config.motion_kl_weight * self.reduce_auxiliary_loss(
                motion_kl,
                reduction,
            )
        loss = weighted if flow_loss is None else flow_loss + weighted
        pair_loss = None
        if self.config.use_pair_bridge:
            if self.model.pair_teacher is None:
                raise RuntimeError("PAIR teacher was discarded for deployment; reload to train")
            padding = batch.get("action_is_pad")
            if padding is None:
                padding = torch.zeros(
                    batch["action"].shape[:2], dtype=torch.bool, device=batch["action"].device
                )
            # 只使用 processor 输出的 9D clean action，不使用补齐维或带噪动作。
            target = self.model.pair_teacher(batch["action"], padding)
            pair_loss = pair_alignment_loss(auxiliary["pair.prediction"], target, padding)
            loss = loss + self.config.pair_alignment_weight * self.reduce_auxiliary_loss(
                pair_loss, reduction
            )
        logged = loss.mean() if loss.ndim else loss
        info: dict[str, Any] = {"loss": float(logged.detach())}
        if flow_loss is not None and output is not None:
            info["flow_loss"] = float((flow_loss.mean() if flow_loss.ndim else flow_loss).detach())
            info["flow_time_mean"] = float(output.time.mean().detach())
            info["target_velocity_norm"] = float(
                output.target_velocity.norm(dim=-1).mean().detach()
            )
            info["predicted_velocity_norm"] = float(
                output.predicted_velocity.norm(dim=-1).mean().detach()
            )
        info.update(
            {
                f"geometry_{name}_loss": float(value.mean().detach())
                for name, value in auxiliary_losses.items()
            }
        )
        if motion_kl is not None:
            info["motion_kl_loss"] = float(motion_kl.mean().detach())
        if pair_loss is not None:
            info["pair_alignment_loss"] = float(pair_loss.mean().detach())
            info["pair_gate_abs"] = float(auxiliary["pair.gate"].detach().abs().mean())
        return loss, info

    def _get_default_peft_targets(self) -> dict[str, Any]:
        """按主干选择 LoRA；vision/qwen/all 可同时全量训练动作与几何模块。"""
        targets = {
            "expert": r"model\.vlm_with_expert\.expert\.layers\.\d+\.self_attn\.(q|v)_proj",
            "qwen": (
                r"model\.vlm_with_expert\.qwen\.model\.layers\.\d+"
                r"\.self_attn\.(q|v)_proj"
            ),
        }
        selected = (
            []
            if self.config.lora_target == "vision"
            else [targets["qwen" if self.config.lora_target == "all" else self.config.lora_target]]
        )
        if self.config.lora_target in {"vision", "all"}:
            vision = self.model.vlm_with_expert.vision_encoder
            projections = r"attn\.(qkv|proj)"
            if self.config.vision_lora_include_mlp:
                projections = rf"({projections}|mlp\.(fc1|fc2))"
            if self.config.vision_lora_per_view:
                projections += r"\.(global_proj|wrist_proj)"
            for encoder in ("dino", "siglip"):
                # 只适配参与特征输出的末端 block，早期视觉层仍保持冻结。
                output_layer = getattr(vision, f"{encoder}_layer")
                first_layer = max(0, output_layer + 1 - self.config.vision_lora_last_n_blocks)
                blocks = "|".join(str(index) for index in range(first_layer, output_layer + 1))
                selected.append(
                    rf"model\.vlm_with_expert\.vision_encoder\.{encoder}_featurizer"
                    rf"\.blocks\.({blocks})\.{projections}"
                )
        modules_to_save = [
            "model.action_in_proj",
            "model.action_out_proj",
            "model.action_time_mlp_in",
            "model.action_time_mlp_out",
        ]
        if self.config.use_ms_vla:
            modules_to_save.append("model.spatial")
        if self.config.use_view_router:
            modules_to_save.append("model.vlm_with_expert.decoder.view_router")
        if self.config.use_pair_bridge:
            modules_to_save.extend(["model.pair_bridge", "model.pair_teacher"])
        if self.config.train_state_proj:
            modules_to_save.append("model.state_proj")
        if self.config.use_state_history:
            # 包括冻结场景，确保新增模块能够从 PEFT checkpoint 精确恢复。
            modules_to_save.append("model.state_history_encoder")
        if self.config.train_token_merger:
            modules_to_save.append("model.vlm_with_expert.token_merger")
        if self.config.train_projector:
            modules_to_save.append("model.vlm_with_expert.projector")
        if self.config.use_geometry_branch:
            if self.config.geometry_attention_mode == "direct":
                if self.config.train_geometry_encoder:
                    modules_to_save.append("model.vlm_with_expert.decoder.direct_geometry_encoder")
            elif self.config.train_geometry_resampler:
                modules_to_save.append("model.vlm_with_expert.decoder.geometry_resampler")
        if self.config.use_geometry_grounding:
            modules_to_save.append("model.geometry_grounding_heads")
        if self.config.use_full_context_attention:
            # 逐层保存投影和门控；即使冻结也保存，确保恢复时不依赖随机初始化。
            modules_to_save.extend(
                f"model.vlm_with_expert.decoder.full_context_kv.{index}"
                for index in range(self.config.num_expert_layers)
                if index % self.config.self_attn_every_n_layers != 0
            )
        if self.config.use_task_condition_attention:
            # 逐层保存有 forward 的模块，避免 PEFT 漏训条件投影或重载后随机初始化。
            modules_to_save.extend(
                f"model.vlm_with_expert.decoder.task_condition_kv.{index}"
                for index in range(self.config.num_expert_layers)
                if index % self.config.self_attn_every_n_layers != 0
            )
        if self.config.use_wrist_roi:
            modules_to_save.append("model.vlm_with_expert.decoder.wrist_roi_encoder")
            decoder = self.model.vlm_with_expert.decoder
            for index in decoder.wrist_roi_attention:
                modules_to_save.extend(
                    [
                        f"model.vlm_with_expert.decoder.wrist_roi_kv.{index}",
                        f"model.vlm_with_expert.decoder.wrist_roi_attention.{index}",
                    ]
                )
        if self.config.use_motion_latent:
            modules_to_save.append("model.vlm_with_expert.decoder.motion_latent")
        if self.config.use_dense_geometry_attention and self.config.train_expert:
            # 逐层包装有 forward 的门控模块，避免 PEFT 冻结新增的残差门控。
            modules_to_save.extend(
                f"model.vlm_with_expert.decoder.dense_geometry_attention.{index}"
                for index in self.config.dense_geometry_attention_layers
            )
        if self.config.lora_target in {"qwen", "vision", "all"} and self.config.train_expert:
            # decoder 持有 Expert 的别名；必须包装实际参与前向的引用。
            modules_to_save.append("model.vlm_with_expert.decoder.expert_model")
        return {
            "target_modules": f"({'|'.join(selected)})",  # 需要 LoRA 的模块
            "modules_to_save": modules_to_save,  # 需要全量训练的模块
        }

    def _validate_peft_config(self, peft_config: Any) -> None:
        """把外部 Prismatic 权重视为有效的 PEFT 预训练来源。"""
        if self.config.load_prismatic_weights:
            return
        # 在标准 PEFT / Transformers 库中，父类 super()._validate_peft_config(peft_config)
        # 会检查预训练权重的结构与传入的 peft_config 是否严格匹配（例如检查配置文件中的 peft_type、
        # 适配器层名是否能在已加载的权重文件中找到等）。

        # 当从外部来源（例如 Prismatic VLM 架构）加载自定义的预训练权重时，
        # 权重的命名空间或保存格式可能与标准 PEFT 规范略有不同，这会导致父类的 _validate_peft_config
        # 抛出 ValueError 或警告，误判为“非法/不兼容的 PEFT 适配器配置文件”。
        super()._validate_peft_config(peft_config)


__all__ = ["QwenTrajectoryFlowModel", "TrajVLAQwenPolicy"]
