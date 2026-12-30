"""Prismatic-Qwen Trajectory-VLA 的模型与训练配置。"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite
from typing import Any

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.optim.schedulers import LRSchedulerConfig
from lerobot.utils.constants import OBS_IMAGES
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from welding_path_vla.policies.rtc import validate_rtc_training_delay


@LRSchedulerConfig.register_subclass("fixed_cosine_decay_with_warmup")
@dataclass
class FixedCosineDecayWithWarmupSchedulerConfig(CosineDecayWithWarmupSchedulerConfig):
    """固定 warmup/decay 周期，使提前停止和恢复训练不重排学习率曲线。"""

    def build(self, optimizer: Optimizer, num_training_steps: int) -> LambdaLR:
        """复用 LeRobot 的余弦公式，仅阻止短实验自动压缩周期。

        Args:
            optimizer: 当前训练使用的优化器。
            num_training_steps: 本次停止步数，不参与缩短配置中的调度周期。

        Returns:
            保留显式 warmup/decay 周期的调度器。
        """
        return super().build(optimizer, max(num_training_steps, self.num_decay_steps))


@PreTrainedConfig.register_subclass("traj_vla_qwen")
@dataclass
class TrajVLAQwenConfig(PreTrainedConfig):
    """逐层交织式 Prismatic-Qwen 策略配置。

    版本相关参数集中在 ``language_model_family`` 与 ``language_model_name``；
    动作专家只依赖统一 decoder adapter，后续增加 Qwen3 时不需要修改
    Flow Matching、LeRobot Policy 或数据处理代码。
    """

    n_obs_steps: int = 1
    chunk_size: int = 30
    n_action_steps: int = 8
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    max_state_dim: int = 32
    max_action_dim: int = 32
    resize_imgs_with_padding: tuple[int, int] = (224, 224)
    empty_cameras: int = 0
    tokenizer_max_length: int = 160
    pad_language_to: str = "max_length"

    num_steps: int = 10
    # 训练时模拟的最大推理延迟（动作步数）；0 表示普通 Flow Matching。
    rtc_training_max_delay: int = 0
    use_cache: bool = True
    flow_beta_alpha: float = 1.5
    flow_beta_beta: float = 1.0
    flow_time_scale: float = 0.999
    flow_time_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    language_model_family: str = "qwen2_5"
    language_model_name: str = "Qwen/Qwen2.5-0.5B"
    prismatic_repo_id: str = "Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b"
    prismatic_checkpoint_file: str = "checkpoints/step-020792-epoch-01-loss=0.5268.pt"
    load_prismatic_weights: bool = True
    load_base_weights: bool = True
    num_extra_tokens: int = 256
    # 默认保留已有 checkpoint 的 sqrt(hidden_size) 缩放；false 使用原始 Qwen 输入幅值。
    scale_context_embeddings: bool = True

    dino_model_name: str = "vit_large_patch14_reg4_dinov2.lvd142m"
    siglip_model_name: str = "vit_so400m_patch14_siglip_224"
    vision_patch_grid: int = 16
    token_merge_factor: int = 2
    # 非对称编码只压缩全局语义，几何注意力仍逐块读取两张全图。
    merge_global_only: bool = False
    vision_lora_per_view: bool = False
    add_image_special_tokens: bool = False
    prefix_length: int = 0

    num_vlm_layers: int = 16
    num_expert_layers: int = 16
    expert_width_multiplier: float = 0.75
    # self_attn 保留第一版逐层联合注意力；cross_attn 使用周期性 SA / CA。
    attention_mode: str = "self_attn"
    self_attn_every_n_layers: int = 2
    use_geometry_branch: bool = False
    # latent 保留重采样路径；direct 在全部几何 CA 层直接读取完整 patch。
    geometry_attention_mode: str = "latent"
    # 每个 direct CA 层独立读取 Qwen 文本与状态，不与视觉 patch 共用 softmax。
    use_task_condition_attention: bool = False
    # 每个 direct CA 读取当前 Qwen 层更新后的完整视觉/文本/状态；默认关闭。
    use_full_context_attention: bool = False
    # MS-VLA 消融开关。记忆以决策为单位，每步跨 n_action_steps 帧。
    use_task_memory: bool = False
    memory_tokens: int = 8
    memory_dim: int = 256
    # 设为 None 时从回合开头完整重建，按 unroll 大小分块预热。
    memory_burn_in: int | None = 16
    memory_unroll: int = 16
    # 分别对应阶段交叉熵、进度 Huber 和跟踪完成二分类。
    memory_loss_weights: tuple[float, float, float] = (0.1, 0.1, 0.05)
    use_view_router: bool = False
    use_control_readout: bool = False
    control_queries: int = 8
    # 未指定时保持旧模型的查询宽度，独立于最终 512 维控制表征。
    control_query_dim: int | None = None
    # 直接从控制特征预测归一化动作块，缺省只通过 Flow Matching 学习。
    control_loss_weight: float = 0.0
    # PAIR 关闭时不构造新参数；阶段一教师与旧 grounding 两阶段完全独立。
    use_pair_bridge: bool = False
    pair_teacher_checkpoint: str | None = None
    pair_bridge_dim: int = 256
    pair_bridge_heads: int = 8
    pair_alignment_weight: float = 0.1
    # 在训练数据工厂填充，并随策略保存；恢复/部署不依赖阶段一外部路径。
    pair_teacher_metadata: dict[str, Any] = field(default_factory=dict)
    pair_load_teacher_weights: bool = True
    # 仅新增一个运动状态 token；图像仍只采当前帧，旧 checkpoint 默认关闭。
    use_state_history: bool = False
    # 训练时整条样本或记忆窗口屏蔽运动特征的概率，旧权重默认不屏蔽。
    state_history_dropout: float = 0.0
    state_history_offsets_s: tuple[float, ...] = (-8 / 30, -4 / 30, 0.0)
    state_history_hidden_dim: int = 256
    # 分别为关节 rad/s、TCP m/s、6D 旋转变化率 1/s 的输入尺度。
    state_history_velocity_scales: tuple[float, float, float] = (0.1, 0.01, 0.1)
    geometry_num_queries: int = 16
    geometry_num_heads: int = 8
    # 从原图裁剪的局部区域供动作专家和控制读出共享，不增加 Qwen token。
    use_wrist_roi: bool = False
    # 单独指定局部正方形边长；旧模型默认与全图同尺寸。
    wrist_roi_size: int | None = None
    wrist_roi_camera_key: str = "observation.images.wrist"
    # 原图归一化边界 (left, top, right, bottom)；640×480 下为尖端附近 256×256。
    wrist_roi_box: tuple[float, float, float, float] = (0.35, 0.25, 0.75, 0.7833333333)
    # 少量 CA 层额外读取未重采样的 DINO patch；关闭时不创建任何新参数。
    use_dense_geometry_attention: bool = False
    dense_geometry_attention_layers: tuple[int, ...] = (7, 15)
    use_geometry_grounding: bool = False
    # 辅助 readout 经动作 latent 读取视觉信息；缺省关闭以兼容已有 checkpoint。
    geometry_readout_from_latents: bool = False
    geometry_corridor_radius_px: float = 8.0
    geometry_aux_loss_weights: tuple[float, float, float] = (0.1, 0.05, 0.05)
    geometry_camera_keys: tuple[str, str] = (
        "observation.images.global",
        "observation.images.wrist",
    )
    geometry_camera_fovy_deg: tuple[float, float] = (55.0, 85.0)
    # 当前仿真标定的 world_from_global_camera 与 tcp_from_wrist_camera 位姿。
    geometry_global_camera_pose_world: tuple[float, ...] = (
        1.25,
        0.0,
        1.05,
        0.64952979,
        0.27948354,
        0.27948354,
        0.64952979,
    )
    geometry_wrist_camera_pose_tcp: tuple[float, ...] = (
        -0.12672863,
        -0.07579556,
        0.17303227,
        0.87218524,
        0.05562066,
        -0.34143130,
        0.34586690,
    )

    use_motion_latent: bool = False
    motion_latent_dim: int = 16
    motion_kl_weight: float = 1e-3
    training_stage: str = "standard"

    train_vision_encoder: bool = False
    train_token_merger: bool = True
    train_projector: bool = True
    train_geometry_resampler: bool = True
    train_geometry_encoder: bool = True
    train_language_model: bool = False
    train_language_last_n_layers: int = 0
    train_expert: bool = True
    train_state_proj: bool = True

    frozen_vision_dtype: str = "float32"
    # all：Qwen/视觉 LoRA；qwen、vision：仅适配指定主干，并可全量训练 Expert。
    # expert：仅对 Expert 使用 LoRA，不包装整个 Expert。
    lora_target: str = "expert"
    # 从实际输出特征的层向前计数，不包含视觉塔未参与输出的最后一层。
    vision_lora_last_n_blocks: int = 4
    # 在所选视觉 block 内同时适配 MLP；默认关闭，保持已有 attention-only adapter。
    vision_lora_include_mlp: bool = False
    gradient_checkpointing_qwen: bool = False
    gradient_checkpointing_expert: bool = False

    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 10.0
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6
    # 保留已有训练的自动压缩行为；false 使短实验沿原周期提前停止。
    scheduler_auto_scale: bool = True

    compile_model: bool = False
    compile_mode: str = "max-autotune"

    @property
    def use_ms_vla(self) -> bool:
        """仅开启至少一个实验模块时才引入新的参数和输入约束。"""
        return self.use_task_memory or self.use_view_router or self.use_control_readout

    @property
    def wrist_roi_grid(self) -> int:
        """按全图的物理 patch 边长推导局部图网格，避免复用全图位置编码。"""
        if self.wrist_roi_size is None:
            return self.vision_patch_grid
        patch, remainder = divmod(self.resize_imgs_with_padding[0], self.vision_patch_grid)
        if remainder or patch < 1:
            raise ValueError("Full-image resolution must match the vision patch grid")
        if self.wrist_roi_size <= 0 or self.wrist_roi_size % patch:
            raise ValueError("wrist_roi_size must be a positive multiple of the patch size")
        return self.wrist_roi_size // patch

    def __post_init__(self) -> None:
        """验证层配对、视觉网格和训练范围。"""
        super().__post_init__()
        validate_rtc_training_delay(self.rtc_training_max_delay, self.chunk_size)
        if self.rtc_training_max_delay and self.training_stage == "grounding_warmup":
            raise ValueError("rtc_training_max_delay requires a stage that trains the action head")
        if self.n_action_steps > self.chunk_size:
            raise ValueError("n_action_steps cannot exceed chunk_size")
        if self.language_model_family != "qwen2_5":
            raise ValueError(
                "only qwen2_5 is implemented; Qwen3 uses the reserved adapter interface"
            )
        if not 0 < self.expert_width_multiplier <= 1:
            raise ValueError("expert_width_multiplier must be in (0, 1]")
        if self.num_vlm_layers < 1 or self.num_expert_layers < 1:
            raise ValueError("Qwen and expert layer counts must be positive")
        if self.num_vlm_layers != self.num_expert_layers:
            raise ValueError("the first paired-layer version requires equal Qwen and expert depths")
        if self.attention_mode not in {"self_attn", "cross_attn"}:
            raise ValueError("attention_mode must be self_attn or cross_attn")
        if self.frozen_vision_dtype not in {"float32", "bfloat16"}:
            raise ValueError("frozen_vision_dtype must be float32 or bfloat16")
        if self.lora_target not in {"expert", "qwen", "vision", "all"}:
            raise ValueError("lora_target must be expert, qwen, vision or all")
        if self.vision_lora_last_n_blocks < 1:
            raise ValueError("vision_lora_last_n_blocks must be positive")
        if self.self_attn_every_n_layers < 1:
            raise ValueError("self_attn_every_n_layers must be positive")
        if self.use_geometry_branch and self.attention_mode != "cross_attn":
            raise ValueError("the geometry branch requires attention_mode=cross_attn")
        if self.use_geometry_branch and self.self_attn_every_n_layers == 1:
            raise ValueError("the geometry branch requires at least one cross-attention layer")
        if self.use_geometry_branch and self.num_vlm_layers < 2:
            raise ValueError("the geometry branch requires at least two paired layers")
        if self.geometry_attention_mode not in {"latent", "direct"}:
            raise ValueError("geometry_attention_mode must be latent or direct")
        if self.geometry_attention_mode == "direct":
            if not self.use_geometry_branch:
                raise ValueError("direct geometry attention requires use_geometry_branch=true")
            if (
                self.use_dense_geometry_attention
                or self.use_geometry_grounding
                or self.geometry_readout_from_latents
                or self.use_motion_latent
                or self.training_stage != "standard"
            ):
                raise ValueError(
                    "direct geometry attention requires standard training without latent features"
                )
        if self.geometry_num_queries < 1 or self.geometry_num_heads < 1:
            raise ValueError("geometry query and head counts must be positive")
        if self.use_task_condition_attention and (
            not self.use_geometry_branch or self.geometry_attention_mode != "direct"
        ):
            raise ValueError("task condition attention requires direct geometry attention")
        if self.use_full_context_attention:
            if not self.use_geometry_branch or self.geometry_attention_mode != "direct":
                raise ValueError("full context attention requires direct geometry attention")
            if self.use_task_condition_attention:
                raise ValueError("full context and task condition attention are mutually exclusive")
        if (self.merge_global_only or self.vision_lora_per_view) and not self.use_ms_vla:
            raise ValueError("Asymmetric encoding requires ordered MS-VLA camera inputs")
        if self.vision_lora_per_view and (
            self.lora_target not in {"vision", "all"} or self.train_vision_encoder
        ):
            raise ValueError("Per-view LoRA requires frozen vision towers and vision LoRA")
        if self.control_query_dim is not None and (
            self.control_query_dim < 1 or self.control_query_dim % self.geometry_num_heads
        ):
            raise ValueError(
                "control_query_dim must be positive and divisible by geometry_num_heads"
            )
        if self.use_ms_vla:
            if self.geometry_attention_mode != "direct":
                raise ValueError("MS-VLA requires direct geometry attention")
            if (
                min(
                    self.n_action_steps,
                    self.memory_tokens,
                    self.memory_dim,
                    self.memory_unroll,
                    self.control_queries,
                )
                < 1
                or (self.memory_burn_in is not None and self.memory_burn_in < 0)
                or self.memory_dim % self.geometry_num_heads
            ):
                raise ValueError("Invalid memory size, attention heads or window length")
            if len(self.memory_loss_weights) != 3 or any(
                not isfinite(w) or w < 0
                for w in (*self.memory_loss_weights, self.control_loss_weight)
            ):
                raise ValueError("Invalid MS-VLA loss weights")
            if self.use_pair_bridge:
                raise ValueError("MS-VLA and PAIR require separate action conditioning")
        if self.control_loss_weight and not self.use_control_readout:
            raise ValueError("Control supervision requires use_control_readout")
        if self.use_pair_bridge:
            if self.training_stage != "standard" or self.use_motion_latent:
                raise ValueError("PAIR requires standard training without motion latent slots")
            if min(self.pair_bridge_dim, self.pair_bridge_heads) < 1 or (
                self.pair_bridge_dim % self.pair_bridge_heads
            ):
                raise ValueError("PAIR bridge width must be positive and divisible by heads")
            if not isfinite(self.pair_alignment_weight) or self.pair_alignment_weight < 0:
                raise ValueError("pair_alignment_weight must be finite and nonnegative")
            if self.normalization_mapping["ACTION"] != NormalizationMode.MEAN_STD:
                raise ValueError("PAIR action teacher requires ACTION MEAN_STD normalization")
        if not 0 <= self.state_history_dropout <= 1:
            raise ValueError("state_history_dropout must be in [0, 1]")
        if self.state_history_dropout and not self.use_state_history:
            raise ValueError("state_history_dropout requires use_state_history=true")
        if self.use_state_history:
            offsets = self.state_history_offsets_s
            if (
                len(offsets) < 2
                or offsets[-1] != 0
                or any(not isfinite(left) or left >= right for left, right in pairwise(offsets))
            ):
                raise ValueError("state history offsets must strictly increase from the past to 0")
            if self.state_history_hidden_dim < 1 or (
                len(self.state_history_velocity_scales) != 3
                or any(not isfinite(v) or v <= 0 for v in self.state_history_velocity_scales)
            ):
                raise ValueError(
                    "state history hidden dimension and velocity scales must be positive"
                )
        if self.wrist_roi_size is not None and (not self.use_wrist_roi or self.wrist_roi_grid < 1):
            raise ValueError("wrist_roi_size requires a valid wrist ROI")
        if self.use_wrist_roi:
            if not self.use_geometry_branch or self.geometry_attention_mode != "direct":
                raise ValueError("wrist ROI requires direct geometry attention")
            if len(self.wrist_roi_box) != 4:
                raise ValueError("wrist_roi_box must contain left, top, right, bottom")
            left, top, right, bottom = self.wrist_roi_box
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError("wrist_roi_box must define a nonempty normalized crop")
        if self.use_dense_geometry_attention:
            layers = self.dense_geometry_attention_layers
            if not self.use_geometry_branch:
                raise ValueError("dense geometry attention requires use_geometry_branch=true")
            if (
                not layers
                or len(set(layers)) != len(layers)
                or any(
                    index < 0
                    or index >= self.num_expert_layers
                    or index % self.self_attn_every_n_layers == 0
                    for index in layers
                )
            ):
                raise ValueError(
                    "dense geometry attention layers must be distinct valid CA indices"
                )
        if self.use_geometry_grounding and not self.use_geometry_branch:
            raise ValueError("geometry grounding requires use_geometry_branch=true")
        if self.geometry_readout_from_latents and not self.use_geometry_branch:
            raise ValueError("geometry_readout_from_latents requires use_geometry_branch=true")
        if self.use_motion_latent and not self.use_geometry_branch:
            raise ValueError("motion latent requires use_geometry_branch=true")
        if self.training_stage not in {"standard", "grounding_warmup", "policy_joint"}:
            raise ValueError("training_stage must be standard, grounding_warmup or policy_joint")
        if self.training_stage == "grounding_warmup" and not self.use_geometry_grounding:
            raise ValueError("grounding_warmup requires use_geometry_grounding=true")
        if self.training_stage == "grounding_warmup" and self.use_motion_latent:
            raise ValueError("grounding_warmup does not train motion latent")
        if self.training_stage == "grounding_warmup" and not self.train_geometry_resampler:
            raise ValueError("grounding_warmup requires train_geometry_resampler=true")
        if self.training_stage == "policy_joint" and not self.use_geometry_grounding:
            raise ValueError("policy_joint requires use_geometry_grounding=true")
        if self.geometry_corridor_radius_px <= 0 or self.motion_latent_dim < 1:
            raise ValueError("grounding radius and motion latent dimension must be positive")
        if len(self.geometry_aux_loss_weights) != 3 or min(self.geometry_aux_loss_weights) < 0:
            raise ValueError("geometry_aux_loss_weights must contain three non-negative values")
        if len(self.geometry_camera_keys) != 2 or len(self.geometry_camera_fovy_deg) != 2:
            raise ValueError("geometry grounding currently requires global and wrist cameras")
        if any(not 0 < fovy < 180 for fovy in self.geometry_camera_fovy_deg):
            raise ValueError("geometry camera vertical FOV must be in (0, 180)")
        if len(self.geometry_global_camera_pose_world) != 7:
            raise ValueError("global camera pose must contain xyz and wxyz")
        if len(self.geometry_wrist_camera_pose_tcp) != 7:
            raise ValueError("wrist camera pose must contain xyz and wxyz")
        if self.motion_kl_weight < 0:
            raise ValueError("motion_kl_weight must be non-negative")
        if self.vision_patch_grid % self.token_merge_factor:
            raise ValueError("token_merge_factor must divide vision_patch_grid")
        if not 0 <= self.train_language_last_n_layers <= self.num_vlm_layers:
            raise ValueError("train_language_last_n_layers is outside the retained Qwen depth")
        if self.train_vision_encoder and self.frozen_vision_dtype != "float32":
            raise ValueError("frozen_vision_dtype only applies to a frozen vision encoder")

    def validate_features(self) -> None:
        """补齐空相机并确认视觉与动作 feature 存在。"""
        if self.input_features is None:
            self.input_features = {}
        for index in range(self.empty_cameras):
            self.input_features[f"{OBS_IMAGES}.empty_camera_{index}"] = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, 480, 640),
            )
        if self.use_ms_vla and (
            set(self.image_features) != set(self.geometry_camera_keys)
            or self.geometry_camera_keys[1] != self.wrist_roi_camera_key
        ):
            raise ValueError("MS-VLA expects global and wrist camera features")
        if not self.image_features:
            raise ValueError("TrajVLA-Qwen requires at least one image feature")
        if self.action_feature is None:
            raise ValueError("TrajVLA-Qwen requires an action feature")

    def get_optimizer_preset(self) -> AdamWConfig:
        """返回动作专家训练使用的 AdamW 配置。"""
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
        """按配置选择自动压缩或固定周期的 warmup 与余弦调度器。"""
        scheduler_class = (
            CosineDecayWithWarmupSchedulerConfig
            if self.scheduler_auto_scale
            else FixedCosineDecayWithWarmupSchedulerConfig
        )
        return scheduler_class(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list[int]:
        """只读取当前观测。"""
        return [0]

    @property
    def action_delta_indices(self) -> list[int]:
        """读取完整未来动作块。"""
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        """行为克隆策略不读取 reward。"""
        return None


__all__ = ["TrajVLAQwenConfig"]
