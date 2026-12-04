"""用小张量验证原生 LeRobot 策略的 TT-RTC 适配。"""

from types import SimpleNamespace

import pytest
import torch
from lerobot.configs import RTCAttentionSchedule
from lerobot.policies.factory import get_policy_class
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.policies.xvla.action_hub import AutoActionSpace
from lerobot.policies.xvla.soft_transformer import SoftPromptedTransformer
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from welding_path_vla.core.config import PolicyConfig
from welding_path_vla.core.rtc import rtc_guidance_scale, rtc_prefix_weights
from welding_path_vla.policies.lerobot_pipeline import LeRobotPipeline
from welding_path_vla.policies.lerobot_training import make_policy_config
from welding_path_vla.policies.rtc import make_trained_rtc_prefix
from welding_path_vla.policies.runtime import LeRobotRuntime, load_policy_config
from welding_path_vla.policies.smolvla.modeling_smolvla_rtc import SmolVLAFlowRTC, SmolVLARTCPolicy
from welding_path_vla.policies.spec import RTC_POLICY_SPECS, SMOLVLA, XVLA
from welding_path_vla.policies.xvla.modeling_xvla_rtc import (
    XVLARTCPolicy,
    masked_action_losses,
    predict_clean_actions,
)


@pytest.mark.parametrize("spec", [SMOLVLA, XVLA])
def test_native_rtc_promotes_and_loads_registered_config(spec, tmp_path):
    """使用原生配置初始化 RTC 同族策略，旧配置仍解析为原生类型。"""
    base_dir = tmp_path / "base"
    base = spec.config_class()(device="cpu")
    base.save_pretrained(base_dir)
    requested = PolicyConfig(
        family=spec.family,
        checkpoint=str(base_dir),
        device="cpu",
        action_horizon=5,
        action_steps=2,
        parameters={"rtc_training_max_delay": 2},
    )
    config = make_policy_config(requested, spec)
    assert type(config) is RTC_POLICY_SPECS[spec.family].config_class()
    assert config.chunk_size == 5 and config.rtc_training_max_delay == 2
    assert config.normalization_mapping == base.normalization_mapping
    overrides = LeRobotPipeline(spec).training_overrides(requested)
    assert overrides["policy.type"] == config.type
    assert overrides["policy.pretrained_path"] == str(base_dir)
    config.save_pretrained(tmp_path)
    assert load_policy_config(tmp_path, spec.config_class()).type == config.type
    assert get_policy_class(config.type) is RTC_POLICY_SPECS[spec.family].policy_class()
    requested.parameters["rtc_training_max_delay"] = 0
    assert type(make_policy_config(requested, spec)) is type(base)


def test_smolvla_native_time_and_prefix():
    """时间广播保留原生数值，去噪器每一步都看到相同的干净前缀。"""
    flow = SmolVLAFlowRTC.__new__(SmolVLAFlowRTC)
    torch.nn.Module.__init__(flow)
    flow.config = SimpleNamespace(
        chunk_size=3, min_period=0.004, max_period=4.0, use_cache=True, num_steps=2
    )
    flow.vlm_with_expert = SimpleNamespace(
        expert_hidden_size=4, forward=lambda **kwargs: (None, {})
    )
    flow.action_in_proj = torch.nn.Linear(2, 4)
    flow.action_time_mlp_in = torch.nn.Linear(8, 4)
    flow.action_time_mlp_out = torch.nn.Linear(4, 4)
    noise = torch.zeros(1, 3, 2)
    time = torch.tensor([0.5])
    for native, mixed in zip(
        flow.embed_suffix(noise, time),
        flow.embed_suffix(noise, time[:, None].expand(-1, 3)),
        strict=True,
    ):
        torch.testing.assert_close(native, mixed)
    valid = torch.ones(1, 1, dtype=torch.bool)
    flow.embed_prefix = lambda *args, **kwargs: (torch.zeros(1, 1, 4), valid, valid)
    observed = []

    def denoise(_valid, _cache, actions, time):
        observed.append((actions.clone(), time.clone()))
        return torch.ones_like(actions)

    flow.denoise_step = denoise
    prefix = make_trained_rtc_prefix(torch.tensor([[2.0, 3.0]]), 1, 2, 3)
    prediction = flow.sample_actions(
        [], [], None, None, torch.zeros(1, 2), noise, rtc_prefix=prefix
    )
    torch.testing.assert_close(prediction, torch.tensor([[[2.0, 3.0], [-1.0, -1.0], [-1.0, -1.0]]]))
    assert all(
        time[0, 0] == 0 and torch.equal(actions[:, :1], prediction[:, :1])
        for actions, time in observed
    )


def test_smolvla_training_masks_prefix_and_padding(monkeypatch):
    """原生策略只归约尚未承诺的有效后缀。"""
    policy = SmolVLARTCPolicy.__new__(SmolVLARTCPolicy)
    torch.nn.Module.__init__(policy)
    policy.config = SimpleNamespace(
        rtc_training_max_delay=2,
        max_action_dim=2,
        adapt_to_pi_aloha=False,
        action_feature=SimpleNamespace(shape=(2,)),
    )
    seen = []

    def forward(*inputs):
        seen.append(inputs[-1])
        return torch.tensor([10.0, 3.0, 20.0])[None, :, None].expand(-1, -1, 2)

    policy.model = SimpleNamespace(forward=forward)
    policy.prepare_images = lambda batch: ([], [])
    policy.prepare_state = lambda batch: None
    policy.prepare_action = lambda batch: batch["action"]
    monkeypatch.setattr(torch, "randint", lambda high, shape, **kwargs: torch.full(shape, 2))
    batch = {
        "action": torch.zeros(1, 3, 2),
        "action_is_pad": torch.tensor([[False, False, True]]),
        OBS_LANGUAGE_TOKENS: None,
        OBS_LANGUAGE_ATTENTION_MASK: None,
    }
    loss, _ = policy(batch, time=torch.tensor([0.5]), reduction="none")
    torch.testing.assert_close(seen[0], torch.tensor([[0.0, 0.5, 0.5]]))
    torch.testing.assert_close(loss, torch.tensor([3.0]))


def test_xvla_native_time_loss_and_prefix():
    """保留原生 transformer 与损失，迭代前后都固定动作前缀。"""
    transformer = SoftPromptedTransformer(
        hidden_size=8,
        multi_modal_input_size=4,
        depth=1,
        num_heads=2,
        num_domains=1,
        dim_action=2,
        dim_propio=2,
        len_soft_prompts=1,
        dim_time=4,
        max_len_seq=12,
    ).eval()
    actions = torch.zeros(1, 3, 2)
    inputs = dict(
        domain_id=torch.zeros(1, dtype=torch.long),
        vlm_features=torch.ones(1, 1, 4),
        aux_visual_inputs=torch.ones(1, 1, 4),
        proprio=torch.zeros(1, 2),
    )
    time = torch.tensor([0.5])
    expected = transformer(**inputs, action_with_noise=actions, t=time)
    actual = predict_clean_actions(
        transformer, **inputs, actions=actions, time=time[:, None].expand(-1, 3)
    )
    torch.testing.assert_close(actual, expected)
    space = AutoActionSpace(real_dim=2, max_dim=2)
    targets = torch.ones_like(actions)
    valid = torch.tensor([[False, True, False]])
    losses = masked_action_losses(space, actual, targets, valid)
    assert losses == space.compute_loss(actual[:, 1:2], targets[:, 1:2])
    assert masked_action_losses(space, actual, targets, ~torch.ones_like(valid))["joints_loss"] == 0

    policy = XVLARTCPolicy.__new__(XVLARTCPolicy)
    torch.nn.Module.__init__(policy)
    policy.config = SimpleNamespace(chunk_size=3, num_denoising_steps=2)
    policy.model = SimpleNamespace(action_space=space)
    policy.rtc_context = lambda batch: (inputs["domain_id"], inputs["proprio"], {})
    seen = []

    def predict(domain, proprio, encoded, actions, time):
        seen.append((actions, time))
        return torch.full_like(actions, -1)

    policy.rtc_prediction = predict
    prefix = make_trained_rtc_prefix(torch.tensor([[2.0, 3.0]]), 1, 2, 3)
    prediction = policy.predict_action_chunk({}, noise=actions, rtc_prefix=prefix)
    torch.testing.assert_close(prediction, torch.tensor([[[2.0, 3.0], [-1.0, -1.0], [-1.0, -1.0]]]))
    assert all(
        time[0, 0] == 0 and torch.equal(actions[:, :1], prediction[:, :1]) for actions, time in seen
    )


def test_rtc_prefix_weights_and_guidance_scale_match_lerobot():
    """公共 IT-RTC 前缀权重与引导权重公式应与 LeRobot RTCProcessor 严格对齐。"""
    for schedule in RTCAttentionSchedule:
        processor = RTCProcessor(
            RTCConfig(enabled=True, execution_horizon=8, prefix_attention_schedule=schedule)
        )
        expected = processor.get_prefix_weights(3, 8, 12).numpy()
        actual = rtc_prefix_weights(3, 8, 12, schedule.name)
        torch.testing.assert_close(torch.from_numpy(actual), torch.from_numpy(expected))

    assert rtc_guidance_scale(1.0, 10.0) == pytest.approx(10.0)
    assert rtc_guidance_scale(0.0, 10.0) == pytest.approx(0.0)
    assert rtc_guidance_scale(0.5, 10.0) == pytest.approx(2.0)


def test_xvla_and_xvla_rtc_support_guided_it_rtc():
    """原生 XVLAPolicy 与 XVLARTCPolicy 均应支持统一 IT-RTC 引导去噪。"""
    from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

    transformer = SoftPromptedTransformer(
        hidden_size=8,
        multi_modal_input_size=4,
        depth=1,
        num_heads=2,
        num_domains=1,
        dim_action=4,
        dim_propio=2,
        len_soft_prompts=1,
        dim_time=4,
        max_len_seq=12,
    ).eval()
    space = AutoActionSpace(real_dim=2, max_dim=4)
    model_stub = SimpleNamespace(
        transformer=transformer,
        action_space=space,
        dim_action=4,
        _get_target_dtype=lambda: torch.float32,
        forward_vlm=lambda ids, imgs, mask: {
            "vlm_features": torch.ones(1, 1, 4),
            "aux_visual_inputs": torch.ones(1, 1, 4),
        },
    )
    inputs_stub = {
        "input_ids": torch.zeros((1, 1), dtype=torch.long),
        "image_input": torch.zeros((1, 1, 3, 4, 4)),
        "image_mask": torch.ones((1, 1), dtype=torch.bool),
        "domain_id": torch.zeros((1,), dtype=torch.long),
        "proprio": torch.zeros((1, 2)),
    }

    # 1. XVLARTCPolicy 通过 init_rtc_processor 直接执行 IT-RTC 引导
    xvla_rtc = XVLARTCPolicy.__new__(XVLARTCPolicy)
    torch.nn.Module.__init__(xvla_rtc)
    xvla_rtc.config = SimpleNamespace(
        type="xvla_rtc", chunk_size=4, n_action_steps=2, num_denoising_steps=4, rtc_config=None
    )
    xvla_rtc.model = model_stub
    xvla_rtc._build_model_inputs = lambda batch: inputs_stub
    xvla_rtc.rtc_processor = None
    noise = torch.zeros(1, 4, 4)
    target_prefix = torch.full((3, 2), 3.0)

    xvla_rtc.config.rtc_config = RTCConfig(
        enabled=True,
        execution_horizon=3,
        max_guidance_weight=5.0,
        prefix_attention_schedule=RTCAttentionSchedule.EXP,
    )
    xvla_rtc.init_rtc_processor()
    plain = xvla_rtc.predict_action_chunk({}, noise=noise, inference_delay=0)
    guided = xvla_rtc.predict_action_chunk(
        {}, noise=noise, inference_delay=2, prev_chunk_left_over=target_prefix
    )
    assert guided.shape == plain.shape == (1, 4, 2)
    assert (guided[0, :2] - target_prefix[:2]).abs().mean() < (
        plain[0, :2] - target_prefix[:2]
    ).abs().mean()

    # 2. 原生 XVLAPolicy 无 init_rtc_processor 时由 LeRobotRuntime 自动启用统一 IT-RTC 适配
    plain_xvla = XVLAPolicy.__new__(XVLAPolicy)
    torch.nn.Module.__init__(plain_xvla)
    plain_xvla.config = SimpleNamespace(
        type="xvla", chunk_size=4, n_action_steps=2, num_denoising_steps=4
    )
    plain_xvla.model = model_stub
    plain_xvla._build_model_inputs = lambda batch: inputs_stub
    class IdentityProcessor:
        steps = ()

        def __call__(self, value):
            return value

        def reset(self):
            pass

    runtime = LeRobotRuntime(plain_xvla, IdentityProcessor(), IdentityProcessor(), "cpu", XVLA)
    assert runtime.runtime_info()["rtc_supported"] is True
    runtime.configure_rtc(
        RTCConfig(
            enabled=True,
            execution_horizon=3,
            max_guidance_weight=5.0,
            prefix_attention_schedule=RTCAttentionSchedule.EXP,
        )
    )
    from welding_path_vla.policies.base import Observation

    obs = Observation(
        timestamp=0.0,
        images={"global": torch.zeros((4, 4, 3), dtype=torch.uint8).numpy()},
        state=torch.zeros(13).numpy(),
        instruction="weld",
    )
    orig, abs_chunk = runtime.predict_rtc_chunk(
        obs, prev_orig=target_prefix, inference_delay=2, execution_horizon=3
    )
    assert orig.shape == abs_chunk.shape == (4, 2)
    assert torch.isfinite(abs_chunk).all()
