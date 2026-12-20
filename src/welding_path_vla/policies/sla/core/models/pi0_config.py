import dataclasses
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

import welding_path_vla.policies.sla.core.models.gemma as _gemma
import welding_path_vla.policies.sla.core.shared.nnx_utils as nnx_utils
from welding_path_vla.core.rtc import validate_rtc_training_delay
from welding_path_vla.policies.sla.core.models import model as _model
from welding_path_vla.policies.sla.core.shared import array_typing as at

if TYPE_CHECKING:
    from welding_path_vla.policies.sla.core.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"
    # 解冻 SigLIP 参数；默认冻结以保留现有实验的训练配方。
    train_vision_encoder: bool = False
    # 仅更新动作专家及动作和时间投影。
    action_expert_only: bool = False

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    # 训练期模拟的最大延迟动作步数，0 沿用普通 Flow Matching。
    rtc_training_max_delay: int = 0
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    def __post_init__(self):
        validate_rtc_training_delay(self.rtc_training_max_delay, self.action_horizon)
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from welding_path_vla.policies.sla.core.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """根据视觉微调和 LoRA 设置生成参数冻结规则。

        Returns:
            选中需冻结的参数，LoRA 因子仍可训练。
        """
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if self.action_expert_only:
            # Gemma 中后缀 _1 标记动作专家，顶部投影负责动作及时间条件。
            projections = nnx_utils.PathRegex("(action_.*|time_mlp_.*|state_proj)/.*")
            return nnx.Not(nnx.Any(action_expert_params_filter, projections))

        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        frozen = [nnx.All(*filters)] if filters else []
        if not self.train_vision_encoder:
            frozen.append(nnx_utils.PathRegex("PaliGemma/img/.*"))
        return nnx.Any(*frozen)
