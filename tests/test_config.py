"""校验 v3 统一配置组合、四任务约束与策略训练配置。"""

from pathlib import Path

import pytest

from welding_path_vla.core.config import AppConfig, TimingConfig
from welding_path_vla.core.config_files import compose_config


def test_pipe_top_config_is_valid() -> None:
    """默认 v3 圆管配置应继承 20 Hz 标定工位与探针末端参数。"""
    config = AppConfig.load(Path("configs/pipe_top.yaml"))
    assert config.timing.physics_steps_per_control == 5
    assert config.timing.controls_per_policy == 6
    assert config.timing.policy_hz == 20
    assert config.camera.width == 640
    assert config.camera.offscreen_backend == "egl"
    assert config.scene.robot_base_yaw_deg == -90.0
    assert config.robot.initial_joint_deg == [90.0, 0.0, 90.0, 0.0, 90.0, 25.0]
    assert config.workpiece.kind == "pipe_on_plate"
    assert config.task.seam_id == "pipe_top"
    assert config.randomization.joint_degs == [10.0] * 6
    assert config.randomization.initial_joint1_range_deg == [80.0, 100.0]
    assert config.randomization.reverse_probability == pytest.approx(0.5)
    assert config.policy.family == "smolvla"
    assert config.policy.action_source == "executed"
    assert not config.real_robot.enabled


def test_deployment_inference_overrides_must_be_positive() -> None:
    """部署覆盖允许留空，但显式设置时必须是正整数。"""
    config = AppConfig.load(Path("configs/pipe_top.yaml"))
    config.deployment.action_steps = 0

    with pytest.raises(ValueError, match="deployment inference counts"):
        config.validate()


@pytest.mark.parametrize("limit", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_tcp_angular_speed_limit_must_be_finite_and_positive(limit: float) -> None:
    """拒绝不能形成有效控制周期角度上限的配置值。"""
    config = AppConfig.load(Path("configs/pipe_top.yaml"))
    config.robot.tcp_angular_speed_limit_rad_s = limit
    with pytest.raises(ValueError, match="tcp_angular_speed_limit_rad_s"):
        config.validate()


@pytest.mark.parametrize(
    ("path", "kind", "seam_id"),
    [
        ("configs/pipe_top.yaml", "pipe_on_plate", "pipe_top"),
        ("configs/path_plate.yaml", "flat_butt_plate", "butt_seam"),
        ("configs/trihedral_vertical_v3.yaml", "t_gusset_corner", "vertical_corner"),
        ("configs/square_v3.yaml", "square_tube_channel", "square_front_corner"),
    ],
)
def test_v3_task_configs_select_matching_workpiece_and_seam(
    path: str, kind: str, seam_id: str
) -> None:
    """四套 v3 任务入口应正确选择工件、焊缝并继承统一 20 Hz 标定工位参数。"""
    config = AppConfig.load(path)
    assert config.workpiece.kind == kind
    assert config.task.seam_id == seam_id
    assert config.timing.policy_hz == 20
    assert config.robot.model_asset == "elfin5/elfin5pro_robot.xml"
    assert config.task.approach_speed_mps > config.task.speed_mps
    assert config.randomization.reverse_probability == pytest.approx(0.5)
    assert config.camera.effects_enabled is True
    assert config.camera.global_delay_ms_range == [30.0, 62.0]
    assert config.camera.wrist_delay_ms_range == [10.0, 30.0]


@pytest.mark.parametrize(
    ("path", "seam_id", "max_steps"),
    [
        ("configs/deploy/smolvla_pipe_top.yaml", "pipe_top", 1800),
        ("configs/deploy/smolvla_trihedral_vertical.yaml", "vertical_corner", 1500),
    ],
)
def test_deployment_profiles_select_complete_task(
    path: str,
    seam_id: str,
    max_steps: int,
) -> None:
    """单个部署入口应同时选定模型、工件、焊缝和运行参数。"""
    config = AppConfig.load(path)
    assert config.policy.family == "smolvla"
    assert config.policy.checkpoint
    assert config.task.seam_id == seam_id
    assert config.deployment.max_steps == max_steps


def test_config_includes_merge_nested_sections_in_order(tmp_path: Path) -> None:
    """入口文件和后置模块应只覆盖自己声明的嵌套字段。"""
    (tmp_path / "base.yaml").write_text(
        "deployment:\n  episodes: 1\n  max_steps: 1000\n",
        encoding="utf-8",
    )
    (tmp_path / "task.yaml").write_text(
        "deployment:\n  max_steps: 1800\n",
        encoding="utf-8",
    )
    entry = tmp_path / "entry.yaml"
    entry.write_text(
        "includes: [base.yaml, task.yaml]\ndeployment:\n  episodes: 5\n",
        encoding="utf-8",
    )
    assert compose_config(entry)["deployment"] == {"episodes": 5, "max_steps": 1800}


def test_frequency_layers_must_be_integral() -> None:
    with pytest.raises(ValueError, match="frequencies"):
        TimingConfig(physics_hz=500, control_hz=120, policy_hz=20).validate()


def test_training_task_filters_cannot_overlap() -> None:
    """同一任务不能同时包含和排除。"""
    config = AppConfig()
    config.training.include_tasks = ["pipe_top"]
    config.training.exclude_tasks = ["pipe_top"]
    with pytest.raises(ValueError, match="task filters overlap"):
        config.validate()


@pytest.mark.parametrize(
    ("path", "steps"),
    [
        ("configs/act.yaml", 1_837_012),
        ("configs/smolvla.yaml", 229_627),
        ("configs/trajectory_vla.yaml", 229_627),
        ("configs/traj_vla_qwen.yaml", 918_506),
        ("configs/pi0.yaml", 3_674_023),
        ("configs/pi0_5.yaml", 3_674_023),
        ("configs/pi0_a100.yaml", 459_253),
        ("configs/pi0_5_a100.yaml", 459_253),
        ("configs/act_a100.yaml", 57_407),
        ("configs/smolvla_a100.yaml", 57_407),
        ("configs/trajectory_vla_a100.yaml", 57_407),
        ("configs/traj_vla_qwen_a100.yaml", 114_814),
    ],
)
def test_training_steps_cover_current_large_dataset_once(path: str, steps: int) -> None:
    """正式策略配置应保持既定训练步数与离线 W&B 记录。"""
    config = AppConfig.load(path)
    assert config.training.steps == steps
    assert config.training.wandb
    assert config.training.wandb_mode == "offline"


@pytest.mark.parametrize(
    ("path", "batch_size", "compiled"),
    [
        ("configs/act_a100.yaml", 32, False),
        ("configs/smolvla_a100.yaml", 32, True),
        ("configs/trajectory_vla_a100.yaml", 32, True),
        ("configs/traj_vla_qwen_a100.yaml", 16, True),
        ("configs/pi0_a100.yaml", 4, True),
        ("configs/pi0_5_a100.yaml", 4, True),
    ],
)
def test_a100_profiles_use_large_per_gpu_batches(
    path: str,
    batch_size: int,
    compiled: bool,
) -> None:
    """双 A100 配置应提高每卡利用率，并只启用模型支持的编译优化。"""
    config = AppConfig.load(path)
    assert config.training.batch_size == batch_size
    assert config.policy.parameters.get("compile_model", False) is compiled
