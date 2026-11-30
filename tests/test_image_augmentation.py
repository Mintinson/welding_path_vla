"""检查增强的数值语义、训练隔离和断点恢复，而非只检查配置字段。"""

import json
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
from torchvision.transforms.v2 import functional as vision

from welding_path_vla.core.config import AppConfig, TrainingConfig
from welding_path_vla.policies import image_augmentation
from welding_path_vla.policies.color_transforms import BatchedColorTransforms
from welding_path_vla.policies.image_augmentation import (
    TrainingImageAugmenter,
    gpu_image_augmentation,
)
from welding_path_vla.policies.lerobot_training import (
    apply_training_overrides,
    image_transforms_config,
    make_train_config,
)
from welding_path_vla.policies.spec import ACT

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")
    ),
]
IMAGE_KEYS = ["observation.images.global", "observation.images.wrist"]


def make_state(device: str = "cpu", rank: int = 0, world_size: int = 1) -> SimpleNamespace:
    """构造可控的 Accelerate 设备和 rank，用于验证恢复与进程隔离。"""
    return SimpleNamespace(
        device=torch.device(device),
        process_index=rank,
        num_processes=world_size,
        is_main_process=rank == 0,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("history", [False, True])
def test_color_transform_matches_torchvision(device, dtype, history) -> None:
    """每个样本的四种算子应与 torchvision 浮点参考计算一致。"""
    config = image_transforms_config(True)
    transform = BatchedColorTransforms(config, chunk_size=2)
    shape = (3, 2, 3, 12, 16) if history else (3, 3, 12, 16)
    frames = torch.randint(0, 256, shape, device=device, dtype=torch.uint8)
    frames = frames if dtype == torch.uint8 else (frames.float() / 255).to(dtype)
    reference_generator = torch.Generator(device).manual_seed(17)
    parameters = [
        torch.empty(shape[0], device=device).uniform_(
            *config.tfs[name].kwargs[name], generator=reference_generator
        )
        for name in transform.names
    ]
    expected = []
    for index in range(shape[0]):
        frame = frames[index].float()
        if dtype == torch.uint8:
            frame = frame / 255
        for operation, values in zip(
            [
                vision.adjust_brightness,
                vision.adjust_contrast,
                vision.adjust_saturation,
                vision.adjust_hue,
            ],
            parameters,
            strict=True,
        ):
            frame = operation(frame, values[index].item())
        expected.append(frame)
    reference = torch.stack(expected)
    if dtype == torch.uint8:
        reference = (reference * 255).round().clamp(0, 255)
    result = transform(frames, torch.Generator(device).manual_seed(17))
    assert result.shape == frames.shape and result.dtype == dtype and result.device == frames.device
    torch.testing.assert_close(
        result,
        reference.to(dtype),
        atol=1 if dtype == torch.uint8 else 2e-5,
        # BF16 在取整边界附近允许一个尾数单位；float32 保持严格绝对误差。
        rtol=torch.finfo(dtype).eps if dtype == torch.bfloat16 else 0,
    )
    assert torch.isfinite(result).all()
    assert result.min() >= 0 and result.max() <= (255 if dtype == torch.uint8 else 1)


@pytest.mark.parametrize("device", DEVICES)
def test_chunking_history_and_rng_are_independent(device) -> None:
    """分块不改变结果，历史帧共享参数，样本独立且不消耗全局随机数。"""
    frames = torch.rand(1, 1, 3, 12, 16, device=device).expand(5, 2, -1, -1, -1).clone()
    config = image_transforms_config(True)
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if device == "cuda" else None
    whole = BatchedColorTransforms(config, chunk_size=None)(
        frames, torch.Generator(device).manual_seed(23)
    )
    for size in [1, 2, 4]:
        chunked = BatchedColorTransforms(config, chunk_size=size)(
            frames, torch.Generator(device).manual_seed(23)
        )
        assert torch.equal(whole, chunked)
    assert torch.equal(whole[:, 0], whole[:, 1])
    assert not torch.equal(whole[0], whole[1])
    assert torch.equal(cpu_state, torch.get_rng_state())
    if cuda_state is not None:
        assert torch.equal(cuda_state, torch.cuda.get_rng_state())


@pytest.mark.parametrize("device", DEVICES)
def test_resume_and_rank_preserve_step_randomness(device) -> None:
    """恢复到相同 step 应得到相同增强，不同 rank 和相机使用不同参数。"""
    transform = BatchedColorTransforms(image_transforms_config(True))
    image = torch.rand(4, 3, 12, 16)
    batch = {key: image for key in IMAGE_KEYS}
    state = make_state(device, rank=1, world_size=2)
    uninterrupted = TrainingImageAugmenter(transform, IMAGE_KEYS, state, seed=91)
    uninterrupted(batch)
    uninterrupted(batch)
    expected = uninterrupted(batch)
    resumed = TrainingImageAugmenter(transform, IMAGE_KEYS, state, seed=91, start_step=2)
    actual = resumed(batch)
    other_rank = TrainingImageAugmenter(
        transform, IMAGE_KEYS, make_state(device, 0, 2), seed=91, start_step=2
    )(batch)
    for key in IMAGE_KEYS:
        assert torch.equal(expected[key], actual[key])
        assert not torch.equal(expected[key], other_rank[key])
    assert not torch.equal(actual[IMAGE_KEYS[0]], actual[IMAGE_KEYS[1]])
    assert batch[IMAGE_KEYS[0]] is image


class BatchLoader:
    """提供数据集模态元信息，模拟已由 Accelerate 准备好的训练 loader。"""

    def __init__(self, batch) -> None:
        self.batch = batch
        self.dataset = SimpleNamespace(
            meta=SimpleNamespace(
                camera_keys=[*IMAGE_KEYS, "observation.images.depth"],
                depth_keys=["observation.images.depth"],
            )
        )

    def __iter__(self):
        return iter([self.batch])


def test_adapter_only_augments_training_and_restores_on_exception(tmp_path, monkeypatch) -> None:
    """训练迭代器应只增强 RGB；留出数据、其他列和保存的 processor 不受影响。"""
    train_module = import_module("lerobot.scripts.lerobot_train")
    original_cycle = train_module.cycle
    monkeypatch.setattr(image_augmentation, "PartialState", make_state)
    batch = {
        **{key: torch.full((2, 3, 12, 16), 128, dtype=torch.uint8) for key in IMAGE_KEYS},
        "observation.images.depth": torch.ones(2, 1, 12, 16),
        "observation.images.wrist_padding_mask": torch.ones(2, dtype=torch.bool),
        "observation.state": torch.ones(2, 13),
        "action": torch.ones(2, 3, 9),
        "task": ["weld", "weld"],
        "custom": object(),
    }
    loader = BatchLoader(batch)
    output = tmp_path / "run"
    training = TrainingConfig(image_aug=True, image_aug_backend="gpu", output_dir=str(output))
    with (
        pytest.raises(RuntimeError, match="training failed"),
        gpu_image_augmentation(training, image_transforms_config(True)),
    ):
        # 进入上下文不能提前创建目录，否则官方 cfg.validate 会拒绝新训练。
        assert not output.exists()
        output.mkdir()
        processed = next(train_module.cycle(loader))
        assert set(processed) == set(batch)
        for key in batch:
            if key in IMAGE_KEYS:
                assert not torch.equal(processed[key], batch[key])
            else:
                assert processed[key] is batch[key]
        assert next(iter(loader)) is batch  # 官方评估是直接迭代，不经过 cycle。
        settings = json.loads((output / "image_augmentation.json").read_text())
        assert settings["camera_keys"] == IMAGE_KEYS
        assert settings["transforms"]["enable"]
        raise RuntimeError("training failed")
    assert train_module.cycle is original_cycle


@pytest.mark.parametrize("enabled,backend", [(False, "gpu"), (True, "dataloader")])
def test_adapter_leaves_disabled_and_cpu_paths_untouched(enabled, backend) -> None:
    """关闭增强或使用 CPU 时不替换官方函数。"""
    train_module = import_module("lerobot.scripts.lerobot_train")
    original_cycle = train_module.cycle
    training = TrainingConfig(image_aug=enabled, image_aug_backend=backend)
    with gpu_image_augmentation(training, image_transforms_config(enabled)):
        assert train_module.cycle is original_cycle
    assert train_module.cycle is original_cycle


def test_adapter_loads_resume_step_and_only_main_rank_writes(tmp_path, monkeypatch) -> None:
    """恢复 seed 应从 checkpoint step 开始，副 rank 不写实验元数据。"""
    train_module = import_module("lerobot.scripts.lerobot_train")
    state = make_state(rank=1, world_size=2)
    monkeypatch.setattr(image_augmentation, "PartialState", lambda: state)
    monkeypatch.setattr(
        image_augmentation, "find_resume_checkpoint", lambda path: SimpleNamespace(step=12)
    )
    training = TrainingConfig(
        image_aug=True, image_aug_backend="gpu", resume=True, output_dir=str(tmp_path)
    )
    batch = {key: torch.rand(2, 3, 12, 16) for key in IMAGE_KEYS}
    expected = TrainingImageAugmenter(
        BatchedColorTransforms(image_transforms_config(True)),
        IMAGE_KEYS,
        state,
        training.seed,
        start_step=12,
    )(batch)
    with gpu_image_augmentation(training, image_transforms_config(True)):
        actual = next(train_module.cycle(BatchLoader(batch)))
    assert all(torch.equal(actual[key], expected[key]) for key in IMAGE_KEYS)
    assert not (tmp_path / "image_augmentation.json").exists()


@pytest.mark.parametrize("backend,cpu_enabled", [("gpu", False), ("dataloader", True)])
def test_new_and_resumed_configs_avoid_double_augmentation(backend, cpu_enabled) -> None:
    """新建配置和恢复覆盖都必须只启用所选后端。"""
    app = AppConfig.load("configs/act.yaml")
    settings = replace(app.training, image_aug=True, image_aug_backend=backend, resume=False)
    config = make_train_config(app.policy, settings, ACT)
    assert config.dataset.image_transforms.enable is cpu_enabled
    config.resume = True
    apply_training_overrides(config, app.policy, replace(settings, resume=True))
    assert config.dataset.image_transforms.enable is cpu_enabled
    assert tuple(config.dataset.image_transforms.tfs) == (
        "brightness",
        "contrast",
        "saturation",
        "hue",
    )


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_invalid_chunk_size_is_rejected(chunk_size) -> None:
    """无效块大小在配置校验时拒绝，不拖到训练中才报错。"""
    app = AppConfig.load("configs/act.yaml")
    app.training.image_aug_gpu_chunk_size = chunk_size
    with pytest.raises(ValueError, match="image_aug_gpu_chunk_size"):
        app.validate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 编译器")
def test_cuda_compilation_matches_eager() -> None:
    """在真实 GPU 上比较完整四种增强的编译和 eager 路径。"""
    frames = torch.rand(3, 3, 12, 16, device="cuda")
    config = image_transforms_config(True)
    expected = BatchedColorTransforms(config)(frames, torch.Generator("cuda").manual_seed(5))
    actual = BatchedColorTransforms(config, chunk_size=2, compile_model=True)(
        frames, torch.Generator("cuda").manual_seed(5)
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
