import json
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from accelerate import Accelerator
from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.processor import PolicyProcessorPipeline
from lerobot.scripts.lerobot_train import update_policy
from lerobot.transforms import ImageTransforms
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from safetensors.torch import load_file

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.checkpoint import ensure_peft_base_reference
from welding_path_vla.policies.factory import get_policy_pipeline
from welding_path_vla.policies.lerobot_training import (
    FiniteGradientAccelerator,
    make_train_config,
)
from welding_path_vla.policies.rtc import make_trained_rtc_prefix
from welding_path_vla.policies.spec import VLA_ADAPTER
from welding_path_vla.policies.vla_adapter.bridge import ProBridgeBlock
from welding_path_vla.policies.vla_adapter.configuration_vla_adapter import (
    VLAAdapterConfig,
)
from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import (
    BridgeContext,
    VLAAdapterModel,
)
from welding_path_vla.policies.vla_adapter.processor_vla_adapter import (
    make_vla_adapter_pre_post_processors,
)


def tiny_features() -> tuple[dict[str, PolicyFeature], dict[str, PolicyFeature]]:
    """构造双相机、13D 状态和 9D 动作的最小 feature schema。"""
    inputs = {
        "observation.images.global": PolicyFeature(FeatureType.VISUAL, (3, 32, 32)),
        "observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, 32, 32)),
        "observation.state": PolicyFeature(FeatureType.STATE, (13,)),
    }
    outputs = {"action": PolicyFeature(FeatureType.ACTION, (9,))}
    return inputs, outputs


class TinyBackbone(torch.nn.Module):
    """避免下载预训练权重的逐层条件替身。"""

    def __init__(self, config: VLAAdapterConfig) -> None:
        super().__init__()
        self.hidden_size = 32
        self.config = config
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.projector = torch.nn.Linear(32, 32)
        self.vision_encoder = torch.nn.Sequential(torch.nn.Linear(32, 32))
        self.qwen = torch.nn.Module()
        self.qwen.model = torch.nn.Module()
        self.qwen.model.layers = torch.nn.ModuleList()
        for _ in range(config.num_bridge_layers):
            layer = torch.nn.Module()
            layer.self_attn = torch.nn.Module()
            layer.self_attn.q_proj = torch.nn.Linear(32, 32)
            layer.self_attn.k_proj = torch.nn.Linear(32, 32)
            layer.self_attn.v_proj = torch.nn.Linear(32, 32)
            layer.self_attn.o_proj = torch.nn.Linear(32, 32)
            self.qwen.model.layers.append(layer)

    def forward(
        self,
        images: list[torch.Tensor],
        image_masks: list[torch.Tensor],
        language_tokens: torch.Tensor,
        language_mask: torch.Tensor,
        action_queries: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], torch.Tensor]:
        batch = language_tokens.shape[0]
        image_features = images[0].flatten(1).mean(1, keepdim=True).expand(-1, self.hidden_size)
        visual = self.projector(self.vision_encoder(image_features))
        raw = visual[:, None].expand(-1, 8, -1) + self.anchor
        query = action_queries[None].expand(batch, -1, -1)
        mask = torch.ones(batch, 8, dtype=torch.bool, device=language_tokens.device)
        return (
            tuple(raw for _ in range(self.config.num_bridge_layers)),
            tuple(query for _ in range(self.config.num_bridge_layers)),
            mask,
        )


def make_tiny_config(action_head: str = "l1") -> VLAAdapterConfig:
    """返回可直接实例化 tiny 动作模型的配置。"""
    inputs, outputs = tiny_features()
    return VLAAdapterConfig(
        input_features=inputs,
        output_features=outputs,
        action_head=action_head,
        chunk_size=5,
        n_action_steps=2,
        num_action_queries=4,
        num_bridge_layers=2,
        bridge_num_heads=4,
        num_steps=2,
        device="cpu",
        load_prismatic_weights=False,
        load_base_weights=False,
    )


def test_vla_adapter_configs_register_both_heads() -> None:
    """默认入口使用 L1，Flow 示例只覆盖动作头。"""
    l1 = AppConfig.load("configs/vla_adapter.yaml")
    a100 = AppConfig.load("configs/vla_adapter_a100.yaml")
    flow = AppConfig.load("configs/vla_adapter_flow.yaml")
    assert l1.policy.family == "vla_adapter"
    assert l1.policy.parameters["action_head"] == "l1"
    assert flow.policy.parameters["action_head"] == "flow_matching"
    assert l1.policy.parameters["num_action_queries"] == 64
    assert l1.policy.parameters["num_bridge_layers"] == 24
    assert l1.policy.parameters["use_vision_lora"] is True
    assert "compile_model" not in l1.policy.parameters
    assert "compile_model" not in a100.policy.parameters
    assert l1.training.image_aug and a100.training.image_aug and flow.training.image_aug
    assert get_policy_pipeline("vla_adapter").spec is VLA_ADAPTER


def test_nonfinite_gradient_stops_before_optimizer_step(monkeypatch: Any) -> None:
    """梯度裁剪返回非有限范数时，训练必须立即失败。"""
    accelerator = object.__new__(FiniteGradientAccelerator)
    monkeypatch.setattr(Accelerator, "clip_grad_norm_", lambda *args: torch.tensor(float("nan")))
    with pytest.raises(FloatingPointError, match="optimizer step skipped"):
        accelerator.clip_grad_norm_([], 10)


def test_nonfinite_gradient_preserves_trainable_weight() -> None:
    """真实训练步骤中，NaN 梯度不能进入优化器。"""

    class NonfinitePolicy(torch.nn.Module):
        """返回 NaN 梯度的最小策略。"""

        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict]:
            """构造非有限损失。"""
            return self.weight * torch.tensor(float("nan")), {}

    policy = NonfinitePolicy()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    accelerator = FiniteGradientAccelerator(cpu=True)
    with pytest.raises(FloatingPointError, match="optimizer step skipped"):
        update_policy(SimpleNamespace(), policy, {}, optimizer, 10, accelerator)
    assert policy.weight.item() == 1.0


def test_image_augmentation_uses_photometric_transforms_only() -> None:
    """训练开启颜色增强，不对焊接位置和姿态引入随机几何变换。"""
    app = AppConfig.load("configs/vla_adapter.yaml")
    train_config = make_train_config(app.policy, app.training, VLA_ADAPTER)
    transform_config = train_config.dataset.image_transforms
    assert transform_config.enable
    assert tuple(transform_config.tfs) == ("brightness", "contrast", "saturation", "hue")
    image = torch.randint(0, 256, (3, 64, 64), dtype=torch.uint8)
    augmented = ImageTransforms(transform_config)(image)
    assert augmented.shape == image.shape
    assert augmented.dtype == image.dtype
    assert not torch.equal(augmented, image)


def test_vla_adapter_config_round_trip(tmp_path: Path) -> None:
    """动作头及旧编译字段应随 checkpoint 稳定加载。"""
    config = make_tiny_config("flow_matching")
    config.compile_model = True
    config.compile_mode = "reduce-overhead"
    config.save_pretrained(tmp_path)
    restored = PreTrainedConfig.from_pretrained(tmp_path)
    assert isinstance(restored, VLAAdapterConfig)
    assert restored.action_head == "flow_matching"
    assert restored.num_action_queries == 4
    assert restored.num_bridge_layers == 2
    assert restored.compile_model
    assert restored.compile_mode == "reduce-overhead"


def test_legacy_compile_flag_does_not_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    """旧 checkpoint 即使记录编译开关，也始终使用普通前向。"""
    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    monkeypatch.setattr(
        modeling_vla_adapter.torch,
        "compile",
        lambda *args, **kwargs: pytest.fail("VLA-Adapter must not compile"),
    )
    config = make_tiny_config()
    config.compile_model = True
    modeling_vla_adapter.VLAAdapterPolicy(config)


def test_pro_bridge_uses_three_sources_and_backpropagates_gate() -> None:
    """Pro Bridge 应保持动作长度并让 raw gate 获得梯度。"""
    block = ProBridgeBlock(hidden_size=32, num_heads=4)
    action = torch.randn(2, 5, 32, requires_grad=True)
    query = torch.randn(2, 4, 32)
    raw = torch.randn(2, 8, 32)
    state = torch.randn(2, 1, 32)
    output = block(action, query, raw, state, torch.ones(2, 8, dtype=torch.bool))
    output.square().mean().backward()
    assert output.shape == action.shape
    assert block.raw_gate.item() == pytest.approx(0)
    assert block.raw_gate.grad is not None


@pytest.mark.parametrize("action_head", ["l1", "flow_matching"])
def test_shared_bridge_heads_predict_9d_chunks(
    action_head: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """两个动作头应共享逐层条件并输出当前数据的 5×9 动作块。"""
    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = make_tiny_config(action_head)
    model = VLAAdapterModel(config)
    images = [torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)]
    masks = [torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool)]
    language = torch.ones(2, 6, dtype=torch.long)
    context = model.encode_context(images, masks, language, language.bool(), torch.randn(2, 13))
    if action_head == "l1":
        prediction = model.predict_l1(context)
    else:
        prediction = model.sample_flow(context, noise=torch.zeros(2, 5, 9))
    assert prediction.shape == (2, 5, 9)


@pytest.mark.parametrize("max_delay", [0, 1])
def test_flow_target_and_euler_steps_are_deterministic(monkeypatch, max_delay) -> None:
    """固定 noise/time 时应复现直线 Flow 目标与反向 Euler 更新。"""

    class TinyFlow(VLAAdapterModel):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.config = SimpleNamespace(
                flow_beta_alpha=1.5,
                flow_beta_beta=1.0,
                flow_time_scale=0.999,
                flow_time_offset=0.001,
                chunk_size=2,
                num_steps=2,
                rtc_training_max_delay=max_delay,
            )
            self.action_dim = 3

        def predict_velocity(
            self,
            context: BridgeContext,
            actions: torch.Tensor,
            time: torch.Tensor,
        ) -> torch.Tensor:
            return torch.ones_like(actions)

    model = TinyFlow()
    context = BridgeContext((), (), torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 1, 4))
    actions = torch.zeros(1, 2, 3)
    noise = torch.full_like(actions, 2)
    monkeypatch.setattr(
        torch, "randint", lambda high, size, **kwargs: torch.ones(size, dtype=torch.long)
    )
    output = model.flow_matching_output(context, actions, noise, torch.tensor([0.25]))
    expected = torch.full_like(actions, 0.5)
    expected[:, :max_delay] = 0
    assert torch.equal(output.noisy_actions, expected)
    assert torch.allclose(output.target_velocity, torch.full_like(actions, 2))
    assert torch.allclose(output.losses, torch.ones_like(actions))
    prefix = make_trained_rtc_prefix(torch.full((1, 3), 3.0), max_delay, max_delay, 2)
    steps = []
    sampled = model.sample_flow(
        context, noise=actions, on_step=steps.append, cache_conditions=False, rtc_prefix=prefix
    )
    expected.fill_(-1)
    expected[:, :max_delay] = 3
    assert torch.equal(sampled, expected)
    if max_delay:
        assert torch.equal(output.action_loss_mask, torch.tensor([[True, False]]))
        assert all(
            step.time[0, 0] == 0 and torch.equal(step.actions[:, :1], expected[:, :1])
            for step in steps
        )
    else:
        assert output.action_loss_mask is None


def test_flow_reuses_static_bridge_projections_within_one_chunk(monkeypatch) -> None:
    """十步 Flow 中不变的视觉/状态条件应只投影一次，新动作块必须重新计算。"""
    from unittest.mock import patch

    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = make_tiny_config("flow_matching")
    config.num_steps = 10
    model = VLAAdapterModel(config).eval()
    images = [torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)]
    masks = [torch.ones(1, dtype=torch.bool) for _ in images]
    language = torch.ones(1, 6, dtype=torch.long)
    state = torch.zeros(1, 13)
    with torch.no_grad():
        context = model.encode_context(images, masks, language, language.bool(), state)
        projection = model.bridge.layers[0].raw_key
        with patch.object(projection, "forward", wraps=projection.forward) as measured:
            model.sample_flow(context, noise=torch.zeros(1, 5, 9))
            assert measured.call_count == 1
            new_context = model.encode_context(images, masks, language, language.bool(), state)
            model.sample_flow(new_context, noise=torch.zeros(1, 5, 9))
            assert measured.call_count == 2


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
        ),
    ],
)
@pytest.mark.parametrize("autocast", [False, True])
def test_cached_flow_preserves_outputs_and_context(monkeypatch, device, autocast) -> None:
    """固定噪声与遮罩时缓存不改变动作，且不会污染原观测或后续动作块。"""
    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = make_tiny_config("flow_matching")
    config.num_steps = 10
    model = VLAAdapterModel(config).to(device).eval()
    for layer in model.bridge.layers:
        layer.raw_gate.data.fill_(0.3)
    context = BridgeContext(
        tuple(torch.randn(2, 8, 32, device=device) for _ in model.bridge.layers),
        tuple(torch.randn(2, 4, 32, device=device) for _ in model.bridge.layers),
        torch.tensor([[True] * 8, [True] * 5 + [False] * 3], device=device),
        torch.randn(2, 1, 32, device=device),
    )
    noise = torch.randn(2, 5, 9, device=device)
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
        expected = model.sample_flow(context, noise=noise, cache_conditions=False)
        actual = model.sample_flow(context, noise=noise)
        repeated = model.sample_flow(context, noise=noise)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(repeated, actual)
    assert context.conditions is None


def test_flow_training_does_not_cache_condition_graphs(monkeypatch) -> None:
    """训练速度场仍按调用重新投影条件，梯度不会来自推理缓存。"""
    from unittest.mock import patch

    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    model = VLAAdapterModel(make_tiny_config("flow_matching")).train()
    context = BridgeContext(
        tuple(torch.randn(1, 8, 32) for _ in model.bridge.layers),
        tuple(torch.randn(1, 4, 32) for _ in model.bridge.layers),
        torch.ones(1, 8, dtype=torch.bool),
        torch.randn(1, 1, 32),
    )
    projection = model.bridge.layers[0].raw_value
    with patch.object(projection, "forward", wraps=projection.forward) as measured:
        first = model.predict_velocity(context, torch.randn(1, 5, 9), torch.tensor([0.8]))
        second = model.predict_velocity(context, torch.randn(1, 5, 9), torch.tensor([0.2]))
        (first.square().mean() + second.square().mean()).backward()
    assert measured.call_count == 2
    assert projection.weight.grad is not None
    assert torch.isfinite(projection.weight.grad).all()


def test_processor_reuses_qwen_prompt_and_standard_normalization(tmp_path: Path) -> None:
    """VLA-Adapter 应补齐上游动作提问，且不改变公共 processor 链。"""
    config = make_tiny_config()
    preprocessor, postprocessor = make_vla_adapter_pre_post_processors(config)
    names = [type(step).__name__ for step in preprocessor.steps]
    assert "VLAAdapterActionPromptProcessorStep" in names
    assert "NormalizerProcessorStep" in names
    assert type(postprocessor.steps[0]).__name__ == "UnnormalizerProcessorStep"
    prompt_step = next(step for step in preprocessor.steps if hasattr(step, "wrap"))
    prompt = prompt_step.wrap("Weld the seam?")
    assert "<|im_start|>user\nWhat action should the robot take to weld the seam?" in prompt
    assert prompt.endswith("<|im_start|>assistant\n")
    detailed_prompt = prompt_step.wrap("Weld the seam.\nMove in the forward direction.")
    assert "weld the seam?\nmove in the forward direction." in detailed_prompt
    preprocessor.save_pretrained(tmp_path, config_filename="vla_processor.json")
    restored = PolicyProcessorPipeline.from_pretrained(
        tmp_path, config_filename="vla_processor.json"
    )
    assert type(restored.steps[2]).__name__ == "VLAAdapterActionPromptProcessorStep"


def test_peft_keeps_bridge_queries_and_selected_head(monkeypatch: pytest.MonkeyPatch) -> None:
    """LoRA 应覆盖 Qwen 与视觉线性层，并完整保存新增动作模块。"""
    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    policy = VLAAdapterPolicy(make_tiny_config())
    targets = policy._get_default_peft_targets()
    assert "model.action_queries" in targets["modules_to_save"]
    assert "model.bridge" in targets["modules_to_save"]
    assert "model.l1_output" in targets["modules_to_save"]
    assert "model.backbone.qwen.model.layers.0.self_attn.q_proj" in targets["target_modules"]
    assert "model.backbone.vision_encoder.0" in targets["target_modules"]
    policy.config.use_vision_lora = False
    frozen_targets = policy._get_default_peft_targets()["target_modules"]
    assert "model.backbone.vision_encoder.0" not in frozen_targets


@pytest.mark.parametrize("action_head", ["l1", "flow_matching"])
def test_tiny_policy_can_run_forward_after_lora_wrapping(
    action_head: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """PEFT 包装后两个动作头都应能完成前向、反向与保存。"""
    from peft import PeftModel

    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = make_tiny_config(action_head)
    config.load_prismatic_weights = True
    policy = VLAAdapterPolicy(config)
    wrapped = policy.wrap_with_peft(
        peft_cli_overrides={"method_type": "LORA", "r": 2, "lora_alpha": 4}
    )
    assert isinstance(wrapped, PeftModel)
    assert any(
        "lora_" in name for name, parameter in wrapped.named_parameters() if parameter.requires_grad
    )
    assert any(
        "vision_encoder.0.lora_" in name
        for name, parameter in wrapped.named_parameters()
        if parameter.requires_grad
    )
    assert not any(
        "vision_encoder.0.base_layer" in name and parameter.requires_grad
        for name, parameter in wrapped.named_parameters()
    )
    batch = {
        "observation.images.global": torch.rand(2, 3, 32, 32),
        "observation.images.wrist": torch.rand(2, 3, 32, 32),
        OBS_STATE: torch.randn(2, 13),
        OBS_LANGUAGE_TOKENS: torch.ones(2, 6, dtype=torch.long),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(2, 6, dtype=torch.bool),
        ACTION: torch.randn(2, config.chunk_size, 9),
    }
    loss, _ = wrapped(batch)
    loss.backward()
    assert any(
        "vision_encoder.0.lora_" in name and parameter.grad is not None
        for name, parameter in wrapped.named_parameters()
    )
    wrapped.save_pretrained(tmp_path)
    adapter_weights = load_file(tmp_path / "adapter_model.safetensors")
    assert any("vision_encoder.0.lora_" in name for name in adapter_weights)
    adapter_config = json.loads((tmp_path / "adapter_config.json").read_text())
    assert adapter_config["base_model_name_or_path"] == config.prismatic_repo_id


def test_peft_resume_rebuilds_prismatic_base_and_loads_adapter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """PEFT 恢复应通过 Prismatic 来源重建基座并应用 adapter。"""
    from peft import PeftModel

    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = make_tiny_config()
    config.load_prismatic_weights = True
    policy = VLAAdapterPolicy(config)
    wrapped = policy.wrap_with_peft(
        peft_cli_overrides={"method_type": "LORA", "r": 2, "lora_alpha": 4}
    )
    config.use_peft = True
    config.save_pretrained(tmp_path)
    wrapped.save_pretrained(tmp_path)

    base = VLAAdapterPolicy.from_pretrained(config.prismatic_repo_id, config=config)
    resumed = PeftModel.from_pretrained(base, tmp_path, is_trainable=True)
    assert any("lora_" in name for name, _ in resumed.named_parameters())


def test_old_peft_checkpoint_gets_only_missing_base_reference(tmp_path: Path) -> None:
    """旧 checkpoint 只补基座标识，保留其余 PEFT 元数据。"""
    adapter = tmp_path / "adapter_config.json"
    adapter.write_text(json.dumps({"base_model_name_or_path": None, "r": 64}))

    ensure_peft_base_reference(tmp_path, "prismatic/base")

    restored = json.loads(adapter.read_text())
    assert restored == {"base_model_name_or_path": "prismatic/base", "r": 64}


def test_flow_input_skip_resumes_peft_without_changing_initial_prediction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """旁路续训须保留旧输出和 AdamW 动量，并能更新及保存新增权重。"""
    from lerobot.common.train_utils import load_training_state, save_training_state
    from peft import PeftModel

    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = make_tiny_config("flow_matching")
    assert not config.flow_input_skip
    config.load_prismatic_weights = True
    torch.manual_seed(42)
    old = VLAAdapterPolicy(config).wrap_with_peft(
        peft_cli_overrides={"method_type": "LORA", "r": 2, "lora_alpha": 4}
    )
    optimizer = config.get_optimizer_preset().build(old.get_optim_params())
    scheduler = config.get_scheduler_preset().build(optimizer, 100)
    batch = {
        "observation.images.global": torch.rand(2, 3, 32, 32),
        "observation.images.wrist": torch.rand(2, 3, 32, 32),
        OBS_STATE: torch.randn(2, 13),
        OBS_LANGUAGE_TOKENS: torch.ones(2, 6, dtype=torch.long),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(2, 6, dtype=torch.bool),
        ACTION: torch.randn(2, config.chunk_size, 9),
    }
    noise = torch.randn_like(batch[ACTION])
    time = torch.tensor([0.25, 0.75])
    old(batch, noise=noise, time=time)[0].backward()
    optimizer.step()
    scheduler.step()

    source = tmp_path / "000001"
    model = source / "pretrained_model"
    old.save_pretrained(model)
    config.use_peft = True
    config.save_pretrained(model)
    (model / "train_config.json").write_text(
        json.dumps({"policy": {}, "wandb": {}, "output_dir": str(tmp_path)})
    )
    save_training_state(source, 1, optimizer, scheduler)
    initialize = run_path("scripts/initialize_vla_adapter_flow_skip.py")["initialize"]
    checkpoint = initialize(source, tmp_path / "skip")
    migrated = checkpoint / "pretrained_model"
    restored_config = PreTrainedConfig.from_pretrained(migrated)
    assert isinstance(restored_config, VLAAdapterConfig) and restored_config.flow_input_skip
    torch.manual_seed(42)
    restored = PeftModel.from_pretrained(
        VLAAdapterPolicy(restored_config), migrated, is_trainable=True
    )
    old_names = [name for name, param in old.named_parameters() if param.requires_grad]
    new_names = [name for name, param in restored.named_parameters() if param.requires_grad]
    assert new_names[:-1] == old_names
    assert new_names[-1].endswith("flow_input_skip.modules_to_save.default.weight")
    optimizer_new = config.get_optimizer_preset().build(restored.get_optim_params())
    scheduler_new = config.get_scheduler_preset().build(optimizer_new, 100)
    step, optimizer_new, scheduler_new = load_training_state(
        checkpoint, optimizer_new, scheduler_new
    )
    assert step == 1 and scheduler_new.state_dict() == scheduler.state_dict()
    assert optimizer_new.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    for index, state in optimizer.state_dict()["state"].items():
        torch.testing.assert_close(optimizer_new.state_dict()["state"][index], state)

    torch.testing.assert_close(
        old.predict_action_chunk(batch, noise=noise),
        restored.predict_action_chunk(batch, noise=noise),
        rtol=0,
        atol=0,
    )
    skip = dict(restored.named_parameters())[new_names[-1]]
    assert torch.count_nonzero(skip) == 0 and skip not in optimizer_new.state
    restored(batch, noise=noise, time=time)[0].backward()
    optimizer_new.step()
    assert torch.count_nonzero(skip) > 0
    restored.save_pretrained(tmp_path / "updated")
    weights = load_file(tmp_path / "updated" / "adapter_model.safetensors")
    torch.testing.assert_close(weights["base_model.model.model.flow_input_skip.weight"], skip)


def test_tiny_policy_checkpoint_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """完整 LeRobot checkpoint 应恢复配置与新增动作模块权重。"""
    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    policy = VLAAdapterPolicy(make_tiny_config())
    with torch.no_grad():
        policy.model.action_queries.weight.fill_(0.25)
    policy.save_pretrained(tmp_path)
    restored = VLAAdapterPolicy.from_pretrained(tmp_path)
    assert restored.config.action_head == "l1"
    assert torch.allclose(
        restored.model.action_queries.weight,
        torch.full_like(restored.model.action_queries.weight, 0.25),
    )


@pytest.mark.parametrize("use_bf16", [False, True])
def test_flow_rtc_guidance_pulls_prefix_and_keeps_condition_cache(
    monkeypatch: pytest.MonkeyPatch,
    use_bf16: bool,
) -> None:
    """Flow 动作头启用 RTC 后应沿前缀引导去噪，且与静态条件缓存兼容。"""
    from lerobot.configs import RTCAttentionSchedule
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = make_tiny_config("flow_matching")
    config.num_steps = 4
    policy = VLAAdapterPolicy(config).eval()
    if use_bf16:
        policy = policy.to(dtype=torch.bfloat16)

    batch = {
        "observation.images.global": torch.rand(1, 3, 32, 32),
        "observation.images.wrist": torch.rand(1, 3, 32, 32),
        OBS_STATE: torch.randn(1, 13),
        OBS_LANGUAGE_TOKENS: torch.ones(1, 6, dtype=torch.long),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 6, dtype=torch.bool),
    }
    noise = torch.zeros(1, config.chunk_size, 9)
    prefix = torch.full((3, 9), 2.0)

    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
        plain = policy.predict_action_chunk(batch, noise=noise)
        policy.config.rtc_config = RTCConfig(
            enabled=True,
            prefix_attention_schedule=RTCAttentionSchedule.EXP,
            max_guidance_weight=5.0,
            execution_horizon=3,
        )
        policy.init_rtc_processor()
        assert policy.rtc_processor is not None
        guided = policy.predict_action_chunk(
            batch,
            noise=noise,
            inference_delay=2,
            prev_chunk_left_over=prefix,
        )

    assert guided.shape == plain.shape == (1, config.chunk_size, 9)
    assert torch.isfinite(guided).all()
    # 前缀引导后，前 2 步应明显更靠近目标前缀。
    assert (guided[0, :2] - prefix[:2]).abs().mean() < (plain[0, :2] - prefix[:2]).abs().mean()


def test_l1_head_rejects_rtc_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    """L1 一次性回归动作头不支持 RTC，初始化时应显式报错。"""
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = make_tiny_config("l1")
    config.rtc_config = RTCConfig(enabled=True)
    with pytest.raises(ValueError, match="仅 flow_matching 动作头支持 RTC"):
        VLAAdapterPolicy(config)


@pytest.mark.parametrize("flow_input_skip", [False, True])
def test_runtime_merges_peft_and_supports_bfloat16_inference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    flow_input_skip: bool,
) -> None:
    """验证 PEFT 权重合并后的 BF16 推理，包括带已训练旁路的动作头。"""
    import numpy as np
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        DeviceProcessorStep,
        RenameObservationsProcessorStep,
    )
    from peft import PeftModel

    from welding_path_vla.policies.action_processors import (
        AbsoluteEEActionsProcessorStep,
        RelativeEEActionsProcessorStep,
        connect_relative_processors,
    )
    from welding_path_vla.policies.base import Observation
    from welding_path_vla.policies.runtime import LeRobotRuntime
    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = make_tiny_config("flow_matching")
    config.load_prismatic_weights = True
    config.flow_input_skip = flow_input_skip
    policy = VLAAdapterPolicy(config)
    if policy.model.flow_input_skip is not None:
        torch.nn.init.eye_(policy.model.flow_input_skip.weight)
    wrapped = policy.wrap_with_peft(
        peft_cli_overrides={"method_type": "LORA", "r": 2, "lora_alpha": 4}
    )
    config.use_peft = True
    config.save_pretrained(tmp_path)
    wrapped.save_pretrained(tmp_path)

    preprocessor = PolicyProcessorPipeline(
        steps=[
            RenameObservationsProcessorStep(),
            AddBatchDimensionProcessorStep(),
            DeviceProcessorStep(device="cpu"),
            RelativeEEActionsProcessorStep(),
        ]
    )
    postprocessor = PolicyProcessorPipeline(steps=[AbsoluteEEActionsProcessorStep()])
    connect_relative_processors(preprocessor, postprocessor, require_saved=True)
    preprocessor.save_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    postprocessor.save_pretrained(tmp_path, config_filename="policy_postprocessor.json")

    monkeypatch.setattr(
        VLAAdapterPolicy,
        "from_pretrained",
        classmethod(lambda cls, path, config=None, **kwargs: cls(config)),
    )
    runtime = LeRobotRuntime.from_pretrained(
        tmp_path,
        "cpu",
        VLA_ADAPTER,
        inference_dtype="bfloat16",
    )

    assert not isinstance(runtime.policy, PeftModel)
    assert all("lora_" not in name for name, _ in runtime.policy.named_parameters())
    assert next(runtime.policy.parameters()).dtype == torch.bfloat16

    obs = Observation(
        timestamp=0.0,
        images={
            "global": np.zeros((32, 32, 3), dtype=np.uint8),
            "wrist": np.zeros((32, 32, 3), dtype=np.uint8),
        },
        state=np.array([0, 0, 0, 0, 0, 0, 0.3, 0.1, 0.4, 1, 0, 0, 0], dtype=np.float32),
        instruction="Weld along the seam.",
    )
    # 简化的 processor 不含 tokenizer，直接验证 bfloat16 下模型前向与 FP32 后处理完整通路。
    sample = runtime.observation_sample(obs)
    sample[OBS_LANGUAGE_TOKENS] = torch.ones(1, 6, dtype=torch.long)
    sample[OBS_LANGUAGE_ATTENTION_MASK] = torch.ones(1, 6, dtype=torch.bool)
    processed = runtime.preprocessor(sample)
    with torch.inference_mode():
        with runtime.autocast_context():
            relative = runtime.policy.predict_action_chunk(processed)
        absolute = runtime.postprocessor(relative)
    assert absolute.shape == (1, config.chunk_size, 9)
    assert absolute.dtype == torch.float32
    assert torch.isfinite(absolute).all()


def test_real_deploy_vla_adapter_pipe_top_config_loads() -> None:
    """真机圆管顶部 VLA-Adapter 部署配置应加载有效策略与反向条件。"""
    app = AppConfig.load("configs/real_deploy_vla_adapter_pipe_top.yaml")
    assert app.policy.family == "vla_adapter"
    assert app.policy.checkpoint is not None
    checkpoint = Path(app.policy.checkpoint)
    assert checkpoint.parent.parent == Path("outputs/train/vla_adapter_flow_real_pipe_top_full")
    assert checkpoint.parent.name.isdecimal() and checkpoint.name == "pretrained_model"
    assert app.deployment.inference_dtype in {None, "float32", "bfloat16"}
    assert app.task.direction == "reverse"


def test_flow_noise_scale_zero_is_deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    """flow_noise_scale=0 时应以全零起点做确定性去噪，不受随机种子影响。"""
    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = make_tiny_config("flow_matching")
    config.flow_noise_scale = 0.0
    policy = VLAAdapterPolicy(config).eval()
    batch = {
        "observation.images.global": torch.rand(1, 3, 32, 32),
        "observation.images.wrist": torch.rand(1, 3, 32, 32),
        OBS_STATE: torch.randn(1, 13),
        OBS_LANGUAGE_TOKENS: torch.ones(1, 6, dtype=torch.long),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 6, dtype=torch.bool),
    }
    torch.manual_seed(1)
    first = policy.predict_action_chunk(batch)
    torch.manual_seed(2)
    second = policy.predict_action_chunk(batch)
    explicit = policy.predict_action_chunk(batch, noise=torch.zeros(1, config.chunk_size, 9))
    torch.testing.assert_close(first, second)
    torch.testing.assert_close(first, explicit)


@pytest.mark.parametrize("enable_rtc", [False, True])
def test_flow_num_samples_reuses_single_vlm_and_supports_rtc(
    monkeypatch: pytest.MonkeyPatch,
    enable_rtc: bool,
) -> None:
    """多噪声平均只运行一次 VLM 编码，并在普通与 RTC 模式下均输出平均动作块。"""
    from unittest.mock import patch

    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    from welding_path_vla.policies.vla_adapter import modeling_vla_adapter
    from welding_path_vla.policies.vla_adapter.modeling_vla_adapter import VLAAdapterPolicy

    monkeypatch.setattr(modeling_vla_adapter, "VLAAdapterBackbone", TinyBackbone)
    config = make_tiny_config("flow_matching")
    config.flow_num_samples = 4
    config.flow_noise_scale = 0.3
    if enable_rtc:
        config.rtc_config = RTCConfig(enabled=True, execution_horizon=3)
    policy = VLAAdapterPolicy(config).eval()
    batch = {
        "observation.images.global": torch.rand(1, 3, 32, 32),
        "observation.images.wrist": torch.rand(1, 3, 32, 32),
        OBS_STATE: torch.randn(1, 13),
        OBS_LANGUAGE_TOKENS: torch.ones(1, 6, dtype=torch.long),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 6, dtype=torch.bool),
    }
    kwargs = (
        {"inference_delay": 1, "prev_chunk_left_over": torch.zeros(3, 9)} if enable_rtc else {}
    )
    with patch.object(policy.model.backbone, "forward", wraps=policy.model.backbone.forward) as vlm:
        chunk = policy.predict_action_chunk(batch, **kwargs)
    assert vlm.call_count == 1
    assert chunk.shape == (1, config.chunk_size, 9)
    assert torch.isfinite(chunk).all()
