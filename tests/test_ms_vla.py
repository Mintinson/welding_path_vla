"""MS-VLA 的时序因果性、视角隔离、特征接口和运行时回归。"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from test_traj_vla_qwen import make_tiny_paired_decoder
from torch import nn

from welding_path_vla.core.config import AppConfig
from welding_path_vla.policies.base import Observation
from welding_path_vla.policies.lerobot_training import make_policy_config
from welding_path_vla.policies.runtime import LeRobotRuntime
from welding_path_vla.policies.spec import TRAJ_VLA_QWEN
from welding_path_vla.policies.state_history import MOTION_FEATURES
from welding_path_vla.policies.traj_vla_qwen import modeling_traj_vla_qwen as modeling
from welding_path_vla.policies.traj_vla_qwen.memory_data import TARGETS, VALID, DecisionWindows
from welding_path_vla.policies.traj_vla_qwen.qwen_with_expert import make_expert_decoder
from welding_path_vla.rl.config import FlexRLTConfig


class TinyBackbone(nn.Module):
    """以小图像投影替代预训练视觉塔，保留真实 Qwen2 双流注意力。"""

    language_hidden_size = 32
    expert_hidden_size = 24

    def __init__(self, config):
        super().__init__()
        tiny = make_tiny_paired_decoder()
        self.decoder = make_expert_decoder(
            config, tiny.language_model, tiny.expert_model, tiny.adapter, 12
        )
        self.vision_encoder = SimpleNamespace(dino_hidden_size=12, forward_dino=self.patches)
        self.project = nn.Linear(12, 32)

    def patches(self, image):
        return torch.nn.functional.unfold(image, kernel_size=2, stride=2).transpose(1, 2)

    def embed_image_with_geometry(self, image):
        tokens = self.patches(image)
        return self.project(tokens), tokens

    def embed_language_tokens(self, tokens):
        return self.decoder.language_model.embed_tokens(tokens)

    def forward(self, **kwargs):
        return self.decoder(**kwargs)


def policy_for(monkeypatch, stage=5, history=False):
    """沿用实验 YAML，以两层小模型覆盖生产训练和缓存推理。"""
    monkeypatch.setattr(modeling, "PrismaticQwenWithExpert", TinyBackbone)
    app = AppConfig.load(f"configs/ms_vla_e{stage}.yaml")
    config = make_policy_config(app.policy, TRAJ_VLA_QWEN)
    if history:
        config.use_state_history = True
    config.input_features = {
        key: PolicyFeature(FeatureType.VISUAL, (3, 8, 8))
        for key in reversed(config.geometry_camera_keys)
    }
    config.output_features = {"action": PolicyFeature(FeatureType.ACTION, (9,))}
    config.vision_patch_grid = 2
    config.resize_imgs_with_padding = (4, 4)
    if config.wrist_roi_size is not None:
        config.wrist_roi_size = 6
    config.chunk_size, config.n_action_steps = 4, 2
    config.memory_dim, config.memory_unroll, config.memory_burn_in = 16, 2, 1
    config.num_vlm_layers = config.num_expert_layers = config.num_steps = 2
    config.control_loss_weight = 0.2 if config.use_control_readout else 0
    return modeling.TrajVLAQwenPolicy(config)


def inputs(n=1):
    """构造已通过 processor 的连续决策。"""
    return {
        "observation.images.global": torch.rand(n, 3, 8, 8),
        "observation.images.wrist": torch.rand(n, 3, 8, 8),
        "observation.state": torch.randn(n, 13),
        OBS_LANGUAGE_TOKENS: torch.randint(32, (n, 3)),
        OBS_LANGUAGE_ATTENTION_MASK: torch.ones(n, 3, dtype=torch.bool),
        "action": torch.randn(n, 4, 9),
        "action_is_pad": torch.zeros(n, 4, dtype=torch.bool),
    }


def test_ms_vla_history_defaults():
    """E0–E5 均关闭语义缩放和短时运动，E1、E3、E5 保留递归任务记忆。"""
    for stage in range(6):
        app = AppConfig.load(f"configs/ms_vla_e{stage}.yaml")
        config = make_policy_config(app.policy, TRAJ_VLA_QWEN)
        assert config.scale_context_embeddings is False
        assert config.use_state_history is False
        assert config.use_task_memory == (stage in (1, 3, 5))
        assert config.state_history_dropout == 0


@pytest.mark.parametrize("stage", [0, 1])
def test_history_dropout_in_training(monkeypatch, stage):
    """捕获编码器的真实输入，验证整向量屏蔽、跨预热段共享及评测关闭。"""
    from welding_path_vla.policies.traj_vla_qwen.memory_data import WINDOW

    policy = policy_for(monkeypatch, stage, history=True)
    policy.config.state_history_dropout = 0.5
    length = 3 if stage else 1
    batch = inputs(2 * length)
    batch[MOTION_FEATURES] = torch.ones(2 * length, 34)
    if stage:
        batch[WINDOW] = torch.full((6,), length)
        batch[VALID] = torch.ones(6, dtype=torch.bool)
        batch[TARGETS] = torch.zeros(6, 3)
    original = {key: value.clone() for key, value in batch.items()}
    captured = []
    policy.model.state_history_encoder.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].clone())
    )
    policy.train()
    torch.manual_seed(0)  # 两次采样分别低于和高于 0.5。
    loss, _ = policy(batch)
    loss.backward()
    assert loss.isfinite() and len(captured) == (2 if stage else 1)
    for features in captured:
        dropped, kept = features.chunk(2)
        assert not dropped.any() and (kept == 1).all()
    torch.testing.assert_close(batch, original)
    captured.clear()
    policy.eval()
    policy(batch)
    assert captured and all((features == 1).all() for features in captured)


@pytest.mark.parametrize("stage", range(6))
def test_supervised_stages(monkeypatch, stage):
    """逐个检查消融组合，监督梯度不得穿过预热、无效帧或回合边界。"""
    policy = policy_for(monkeypatch, stage)
    config = policy.config
    batch = inputs(6)
    state = batch["observation.state"].requires_grad_()
    if config.use_task_memory:
        batch[VALID] = torch.tensor([False, True, True, True, True, False])
        batch[TARGETS] = torch.tensor([[2.0, 0.3, 0.0]]).expand(6, -1)
    loss, logs = policy(batch, reduction="none")
    assert loss.shape == (2 if config.use_task_memory else 6,)
    assert torch.isfinite(loss).all()
    loss.mean().backward()
    if config.use_task_memory:
        assert {"phase_loss", "progress_loss", "completion_loss"} <= logs.keys()
        assert state.grad[[0, 3, 5]].count_nonzero() == 0
        assert state.grad[[1, 2, 4]].abs().sum() > 0
        assert policy.model.spatial.memory.gate.weight.grad.abs().sum() > 0
    if config.use_view_router:
        assert (
            policy.model.vlm_with_expert.decoder.view_router.score[-1].weight.grad.abs().sum() > 0
        )
    if config.use_control_readout:
        assert logs["control_loss"] > 0
        assert policy.model.spatial.control.queries.grad.abs().sum() > 0


def test_predict_output_and_cache(monkeypatch):
    """单次更新共享给所有积分步；遮挡相机和训练标签不影响动作。"""
    policy = policy_for(monkeypatch)
    batch, noise = inputs(), torch.randn(1, 4, 32)
    calls = []
    policy.model.spatial.memory.register_forward_hook(lambda *args: calls.append(1))
    result = policy.predict_output(batch, noise=noise)
    assert calls == [1]
    assert result.next_memory.shape == (1, 8, 16)
    assert result.phase_logits.shape == (1, 4)
    assert result.rl_features.shape == (1, 512)
    assert result.view_weights.shape == (1, 4, 2)
    torch.testing.assert_close(result.view_weights.sum(-1), torch.ones(1, 4))
    later = policy.predict_output(batch, previous=result.next_memory, noise=noise)
    assert not torch.allclose(result.action_chunk, later.action_chunk)
    policy.config.use_cache = False
    batch["action"].fill_(100)
    repeat = policy.predict_output(batch, noise=noise)
    for name in ("action_chunk", "next_memory", "view_weights", "rl_features"):
        torch.testing.assert_close(
            getattr(result, name), getattr(repeat, name), atol=1e-5, rtol=1e-5
        )
    del batch["observation.images.global"]
    masked = policy.predict_output(batch, noise=noise)
    assert masked.view_weights[..., 0].count_nonzero() == 0
    assert masked.view_weights[..., 1].eq(1).all()
    batch["observation.images.wrist_padding_mask"] = torch.tensor([False])
    hidden = policy.predict_output(batch, noise=noise)
    assert hidden.view_weights.count_nonzero() == 0
    assert hidden.rl_features[:, -256:].count_nonzero() == 0
    assert torch.isfinite(hidden.action_chunk).all()


def test_runtime_memory_lifetime(monkeypatch):
    """普通动作和 RL 接口共享状态；重复观测、重置、任务变化均不串扰。"""
    policy = policy_for(monkeypatch)
    batch = inputs()
    processor = SimpleNamespace(reset=lambda: None)
    runtime = LeRobotRuntime(policy, processor, processor, "cpu", TRAJ_VLA_QWEN)
    noise = torch.randn(1, 4, 32)

    def decide(timestamp, instruction="pipe"):
        obs = Observation(timestamp, {}, np.zeros(13), instruction)
        runtime.record_state(obs)
        return runtime.predict_processed(obs, batch, "control", noise=noise)

    first, features = decide(1)
    assert features.shape == (1, 512)
    memory = runtime.memory
    torch.testing.assert_close(decide(1)[0], first)
    assert runtime.memory is memory
    assert not torch.allclose(decide(2)[0], first)
    with pytest.raises(ValueError, match="Out-of-order"):
        decide(1)
    torch.testing.assert_close(decide(3, "square")[0], first)
    runtime.reset()
    assert runtime.memory is runtime.last_prediction is None


def test_window_boundaries_and_filtered_indices():
    """筛选后的相对索引只用于数据访问，目标仍按全局索引对齐。"""

    class Frames:
        episodes = (1,)
        meta = SimpleNamespace(episodes=[{}, {"dataset_from_index": 5, "dataset_to_index": 10}])

        def __init__(self):
            self.absolute_to_relative_idx = {i: i - 5 for i in range(5, 10)}

        num_episodes, num_frames = 1, 5

        def __getitem__(self, index):
            return {"index": index}

    config = SimpleNamespace(n_action_steps=2, memory_burn_in=1, memory_unroll=2)
    dataset = DecisionWindows(Frames(), config, torch.arange(10))
    assert dataset.num_frames == len(dataset) == 3
    assert dataset.dataset.num_frames == 5
    assert [row[VALID] for row in dataset[0]] == [False, True, True]
    assert [row[VALID] for row in dataset[1]] == [True, True, False]
    assert [row["index"] for row in dataset[1]] == [2, 4, 4]
    supervised = [row[TARGETS].item() for window in dataset for row in window[1:] if row[VALID]]
    assert sorted(supervised) == list(range(5, 10))


def test_flexrlt_profiles():
    """对照组与完整模型只更换基座及特征，保持同样的采样步距。"""
    for stage, mode in ((6, "action_chunk"), (7, "control")):
        cfg = FlexRLTConfig.from_yaml(f"configs/ms_vla_e{stage}.yaml")
        assert cfg.feature_mode == mode
        assert cfg.chunk_len == AppConfig.load(cfg.app_config).policy.action_steps
    training = AppConfig.load("configs/ms_vla_e5.yaml").training
    assert training.dataset_root == "datasets/lerobot/weldpath_all_v3_5"
    assert training.dataset_repo_id == "huayan/weldpath_all_v3_5"
    e7 = FlexRLTConfig.from_yaml("configs/ms_vla_e7.yaml")
    assert str(e7.base_checkpoint) == f"{training.output_dir}/checkpoints/last/pretrained_model"


def test_exact_replay_and_truncated_gradient(monkeypatch):
    """完整预热与在线递推一致，最后窗口的梯度不穿过预热边界。"""
    from welding_path_vla.policies.traj_vla_qwen.memory_data import WINDOW

    policy = policy_for(monkeypatch)
    policy.config.memory_burn_in = None
    batch = inputs(5)
    batch[VALID] = torch.ones(5, dtype=torch.bool)
    batch[WINDOW] = torch.full((5,), 5)
    batch[TARGETS] = torch.zeros(5, 3)
    batch["observation.state"].requires_grad_()
    updates = []
    hook = policy.model.spatial.memory.register_forward_hook(
        lambda module, args, output: updates.append(output[1]["next_memory"].detach())
    )
    loss, _ = policy(batch)
    loss.backward()
    hook.remove()
    assert len(updates) == 3
    assert not batch["observation.state"].grad[:3].count_nonzero()
    memory = None
    for i in range(5):
        frame = {key: value[i : i + 1] for key, value in batch.items()}
        memory = policy.observe_memory(frame, memory)
    torch.testing.assert_close(memory, updates[-1], atol=1e-5, rtol=1e-5)
    loss, actions, next_memory = policy.evaluate_decision(frame, memory)
    assert loss.isfinite() and actions.shape == (1, 4, 9)
    assert not torch.allclose(next_memory, memory)


def test_memory_eval_schedule():
    """评估帧可以落在两个决策间，不能使下一决策多更新一次。"""
    from welding_path_vla.policies.offline_evaluation import memory_schedule

    data = SimpleNamespace(hf_dataset={"episode_index": [1] * 5 + [3] * 6})
    assert list(memory_schedule(data, [1, 4, 8], 2)) == [
        (0, True, True, False),
        (1, False, False, True),
        (2, False, True, False),
        (4, False, True, True),
        (5, True, True, False),
        (7, False, True, False),
        (8, False, False, True),
    ]


def test_bfloat16_and_peft_modules(monkeypatch, tmp_path):
    """检查 PEFT 确实保存新模块，部署在 BF16 下使用同一套控制接口。"""
    from copy import deepcopy

    from peft import LoraConfig, PeftModel, get_peft_model

    policy = policy_for(monkeypatch)
    policy.config.lora_target = "qwen"
    policy.config.train_projector = False
    targets = policy._get_default_peft_targets()
    targets["target_modules"] = ["project"]
    saved = targets["modules_to_save"]
    assert "model.spatial" in saved and "model.vlm_with_expert.decoder.view_router" in saved
    base = deepcopy(policy)
    wrapped = get_peft_model(policy, LoraConfig(r=2, **targets))
    with torch.no_grad():
        for name, param in wrapped.named_parameters():
            if param.requires_grad and ("spatial" in name or "view_router" in name):
                param.add_(0.1)
    batch, noise = inputs(), torch.randn(1, 4, 32)
    expected = wrapped.predict_output(batch, noise=noise)
    wrapped.save_pretrained(tmp_path)
    restored = PeftModel.from_pretrained(base, tmp_path).merge_and_unload()
    output = restored.predict_output(batch, noise=noise)
    for key in ("action_chunk", "view_weights", "next_memory", "rl_features"):
        torch.testing.assert_close(getattr(output, key), getattr(expected, key))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = restored.bfloat16().predict_output(batch, noise=noise)
        assert result.action_chunk.isfinite().all()


def test_replay_preserves_decision_clock(monkeypatch):
    """补算任意帧的特征不得改变后续动作锚点的历史。"""
    from test_flexrlt import make_dummy_observation

    class Processor:
        def reset(self):
            pass

        def __call__(self, batch):
            return {
                **batch,
                OBS_LANGUAGE_TOKENS: torch.ones(1, 3, dtype=torch.long),
                OBS_LANGUAGE_ATTENTION_MASK: torch.ones(1, 3, dtype=torch.bool),
            }

    policy = policy_for(monkeypatch)
    runtime = LeRobotRuntime(policy, Processor(), Processor(), "cpu", TRAJ_VLA_QWEN)
    observations = [make_dummy_observation(i) for i in range(5)]
    packets = runtime.replay_rl_inputs(observations, {1, 4}, "control")
    assert runtime.memory is None
    reference = runtime.extract_rl_inputs_batch(observations[::2], feature_mode="auto")
    np.testing.assert_allclose(packets[4].z_rl, reference[2].z_rl, atol=1e-5)


def test_guided_prefix_does_not_advance_memory(monkeypatch):
    """同帧有前缀与无前缀的动作允许不同，记忆写入只能发生一次。"""
    from welding_path_vla.policies.rtc import make_rtc_config

    policy = policy_for(monkeypatch)
    runtime = LeRobotRuntime(policy, None, None, "cpu", TRAJ_VLA_QWEN)
    runtime.configure_rtc(make_rtc_config("guided", 2, 5.0, "EXP"))
    obs = Observation(0, {}, np.zeros(13), "pipe")
    runtime.record_state(obs)
    batch = inputs()
    writes = []
    policy.model.spatial.memory.gate.register_forward_hook(lambda *args: writes.append(1))
    actions, _ = runtime.predict_processed(obs, batch)
    memory = runtime.memory
    guided, features = runtime.predict_processed(
        obs,
        batch,
        "control",
        prev_chunk_left_over=actions[0, :2],
        inference_delay=1,
        execution_horizon=2,
    )
    assert guided.isfinite().all() and features.shape == (1, 512)
    assert writes == [1] and runtime.memory is memory


def test_e5_asymmetric_vision_and_peft(monkeypatch, tmp_path):
    """保留 E5 的实际图像尺寸，用小型 ViT 验证分视角梯度和部署合并结果。"""
    from copy import deepcopy

    import timm
    from peft import LoraConfig, PeftModel, get_peft_model
    from timm.models.vision_transformer import VisionTransformer
    from transformers import AutoConfig, AutoTokenizer, Qwen2Config

    def small_tower(name, pretrained, num_classes, **kwargs):
        """沿用实际 patch 边长和位置插值，只缩小宽度和深度。"""
        return VisionTransformer(
            patch_size=14, embed_dim=24, num_heads=4, depth=3, num_classes=num_classes, **kwargs
        )

    monkeypatch.setattr(timm, "create_model", small_tower)

    class TinyTokenizer(list):
        """仅提供初始化 Qwen 嵌入层所需的词表接口。"""

        add_tokens = list.extend

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **k: TinyTokenizer())
    monkeypatch.setattr(
        AutoConfig,
        "from_pretrained",
        lambda *a, **k: Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        ),
    )

    app = AppConfig.load("configs/ms_vla_e5.yaml")
    config = make_policy_config(app.policy, TRAJ_VLA_QWEN)
    config.load_base_weights = config.load_prismatic_weights = False
    config.num_vlm_layers = config.num_expert_layers = 2
    config.input_features = {
        key: PolicyFeature(FeatureType.VISUAL, (3, 480, 640)) for key in config.geometry_camera_keys
    }
    config.output_features = {"action": PolicyFeature(FeatureType.ACTION, (9,))}
    policy = modeling.TrajVLAQwenPolicy(config).float()
    base = deepcopy(policy)
    peft = LoraConfig(r=2, **policy._get_default_peft_targets())
    wrapped = get_peft_model(policy, peft)
    batch = inputs()
    for key in config.geometry_camera_keys:
        batch[key] = torch.rand(1, 3, 480, 640)
    images, masks, *rest = policy.model_inputs(batch)
    assert [x.shape[-1] for x in images] == [224, 224, 336]
    original = batch["observation.images.wrist"][:, :, 120:376, 224:480]
    expected = torch.nn.functional.interpolate(
        original, size=336, mode="bicubic", align_corners=False, antialias=True
    )
    torch.testing.assert_close(images[2], expected.clamp(0, 1))
    context = policy.model.encode_context(images, masks, *rest)
    geometry = context.expert_context
    assert geometry.condition_start == 64 + 256
    assert geometry.patch_tokens.shape[1:3] == (2, 256)
    assert geometry.wrist_roi_tokens.shape[1] == 576
    assert context.auxiliary_outputs["rl_features"].shape == (1, 512)
    assert policy.model.spatial.modules_to_save["default"].control.queries.shape == (8, 512)
    # 只反传 ROI 路径，确保只调用腕部 DINO 的 LoRA，避免全局与局部梯度串用。
    geometry.wrist_roi_tokens.square().mean().backward()
    grads = [n for n, p in wrapped.named_parameters() if p.grad is not None]
    assert grads and all("wrist_proj.lora_" in n and "dino_featurizer" in n for n in grads)
    # 用动作损失检查所有视角均获得有效梯度，包括仅由语义路径使用的 SigLIP。
    wrapped.zero_grad(set_to_none=True)
    config.memory_burn_in, config.memory_unroll = 0, 1
    batch[VALID] = torch.tensor([True])
    batch[TARGETS] = torch.tensor([[2.0, 0.3, 0.0]])
    batch["action"] = torch.randn(1, 20, 9)
    batch["action_is_pad"] = torch.zeros(1, 20, dtype=torch.bool)
    loss, _ = wrapped(batch)
    loss.backward()
    updates = [v.grad for n, v in wrapped.named_parameters() if "lora_B" in n]
    assert len(updates) == 16 and all(g is not None and g.abs().sum() > 0 for g in updates)
    # 让两组增量非零，验证标准 PEFT 合并不会把不同视角的更新叠加。
    with torch.no_grad():
        for name, param in wrapped.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.01)
        expected = policy.model.encode_context(images, masks, *rest)
        wrapped.save_pretrained(tmp_path)
        merged = PeftModel.from_pretrained(base, tmp_path).merge_and_unload()
        result = merged.model.encode_context(images, masks, *rest)
    torch.testing.assert_close(result.embeddings, expected.embeddings, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(
        result.expert_context.wrist_roi_tokens,
        expected.expert_context.wrist_roi_tokens,
        atol=1e-5,
        rtol=1e-4,
    )
