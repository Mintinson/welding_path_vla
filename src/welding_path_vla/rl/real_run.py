"""真机训练、独立评测和部署共享设备与模型加载。"""

import json
import logging
import os
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from draccus.parsers.decoding import decode
from lerobot.robots.config import RobotConfig
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import init_logging
from lerobot_robot_welding import BlackCamera, ElfinWelding

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.config_files import compose_config
from welding_path_vla.policies.checkpoint import resolve_checkpoint
from welding_path_vla.policies.factory import get_policy_pipeline
from welding_path_vla.policies.rtc import make_rtc_config
from welding_path_vla.policies.runtime import LeRobotRuntime, RLReferencePacket
from welding_path_vla.rl.config import FlexRLTRealConfig
from welding_path_vla.rl.real_env import RealPhase, RealWeldingChunkEnv, TerminalKeyMonitor
from welding_path_vla.rl.real_replay import save_episode, score_episode
from welding_path_vla.rl.reference_seam import RealReferenceSeam
from welding_path_vla.rl.session import run_episode
from welding_path_vla.robot.box_do_monitor import BoxDOMonitor

logger = logging.getLogger(__name__)


class OperatorFormatter(logging.Formatter):
    """仅为交互终端高亮操作提示，保留 LeRobot 原生时间、级别与源码位置。"""

    def __init__(self, original):
        super().__init__()
        self.original = original

    def format(self, record):
        line = self.original.format(record)
        message = record.getMessage()
        if record.levelno >= logging.ERROR:
            color = 31  # 红色故障
        elif record.levelno >= logging.WARNING or message.startswith("[PASSIVE]"):
            color = 33  # 黄色警告或接管
        elif message.startswith(("[KEY ", "[READY]")):
            color = 36  # 青色按键或等待确认
        elif message.startswith(("[PHASE]", "[POLICY]")):
            color = 32  # 绿色阶段或策略
        else:
            return line
        return f"\033[1;{color}m{line}\033[0m"


def base_digest(checkpoint, app, action_hz=None):
    """摘要覆盖模型、归一化器、任务、方向与动作节拍，阻止同路径静默换基座。"""
    root = resolve_checkpoint(checkpoint)
    digest = sha256(
        json.dumps(
            [app.policy.family, asdict(app.task), app.policy.action_stride, action_hz],
            sort_keys=True,
            default=str,
        ).encode()
    )
    for path in sorted(root.iterdir()):
        if path.suffix in {".safetensors", ".json"} and path.name != "train_config.json":
            digest.update(path.name.encode())
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024**2), b""):
                    digest.update(block)
    return digest.hexdigest()


def load_frozen_runtime(
    config: FlexRLTRealConfig, app: AppConfig, action_hz=None
) -> LeRobotRuntime:
    """复用部署加载器，固定 Flow 噪声并禁用基座参数梯度。"""
    checkpoint = config.base_checkpoint or app.policy.checkpoint
    if not checkpoint:
        raise ValueError("FlexRLT requires a frozen checkpoint")
    config.base_checkpoint = str(checkpoint)
    digest = base_digest(checkpoint, app, action_hz)
    if config.base_digest and config.base_digest != digest:
        raise ValueError("Frozen base or task digest mismatch")
    config.base_digest = digest
    runtime = get_policy_pipeline(app.policy.family).load_runtime(
        app,
        checkpoint,
        device=config.device,
        action_steps=config.chunk_len,
        inference_steps=config.inference_steps,
        inference_dtype=config.inference_dtype,
        flow_noise_scale=config.flow_noise_scale,
        flow_num_samples=1,
    )
    runtime.configure_rtc(None)
    runtime.policy.requires_grad_(False).eval()
    runtime.seed_inference(config.seed)
    return runtime


def check_devices(env: RealWeldingChunkEnv, runtime: LeRobotRuntime) -> RLReferencePacket:
    """检查实际双相机、两个 Box 和冻结基座单次前向延迟，并记录会话锁定的标定。"""
    observation = env.observe()
    if set(observation.images) != {"global", "wrist"} or any(
        isinstance(camera, BlackCamera) for camera in env.robot.cameras.values()
    ):
        raise RuntimeError("FlexRLT requires both physical cameras (global and wrist)")
    if any(
        image.ndim != 3 or image.shape[-1] != 3 or not image.size
        for image in observation.images.values()
    ):
        raise RuntimeError("Camera check failed: expected two nonempty RGB frames")
    state = env.servo.read_robot_state()
    do = env.do_monitor.read()
    started = perf_counter()
    packet = runtime.extract_rl_inputs(observation, feature_mode=env.config.feature_mode)
    if packet.ref_chunk.shape[1] != 9:
        raise ValueError("Expected normalized relative xyz + rot6d actions")
    if env.config.rtc_mode == "guided":
        rtc = make_rtc_config(
            "guided",
            env.config.rtc_execution_horizon,
            env.config.rtc_max_guidance_weight,
            env.config.rtc_prefix_attention_schedule,
        )
        runtime.configure_rtc(rtc)
        try:
            anchor = packet.anchor_position, packet.anchor_quaternion_wxyz
            absolute = runtime.decode_normalized_chunk(packet.ref_chunk, *anchor)
            runtime.extract_rtc_rl_inputs(
                observation,
                prev_abs=torch.as_tensor(absolute),
                prev_orig=torch.as_tensor(packet.ref_chunk),
                inference_delay=1,
                execution_horizon=rtc.execution_horizon,
                feature_mode=env.config.feature_mode,
            )
        finally:
            runtime.configure_rtc(None)
    if len(packet.ref_chunk) < env.config.chunk_len:
        raise ValueError("FlexRLT chunk_len exceeds the base model chunk size")
    logger.info(
        "Self-check: cameras=%s box_id=0 state=%s do_box_id=%d do_bit=%d do=%d "
        "inference_dtype=%s inference_ms=%.1f tcp=%s ucs=%s",
        {name: image.shape for name, image in observation.images.items()},
        state,
        env.do_monitor.box_id,
        env.do_monitor.bit,
        do,
        runtime.inference_dtype,
        (perf_counter() - started) * 1000,
        env.robot.reader.tcp.round(3).tolist(),
        env.robot.reader.ucs.round(3).tolist(),
    )
    return packet


def wait_episode_start(env: RealWeldingChunkEnv, episode: int, total: int, stage: str) -> bool:
    """在初始位姿等待本回合的启动确认，退出键保留会话级优先权。"""
    if env.keys.quit.is_set():
        return False
    if not env.config.confirm_before_episode:
        return True
    if not env.at_initial():
        raise RuntimeError("Robot is not at the recorded initial joints")
    # 复位或训练期间的按键不作为下一回合的确认。
    env.keys.drain()
    logger.info(
        "[READY] Episode %d/%d (%s) ready at initial pose. Press g or Enter to start (q to quit)",
        episode,
        total,
        stage,
    )
    while not env.keys.quit.is_set():
        keys = env.keys.drain()
        if keys.intersection("g\r\n"):
            return not env.keys.quit.is_set()
        if keys and not env.keys.quit.is_set():
            logger.warning("[READY] Ignored input. Press g or Enter to start (q to quit)")
        env.keys.quit.wait(0.05)
    return False


@contextmanager
def real_hardware(config):
    """显式授权限于本次进程，三端使用同一工位锁和只读自检。"""
    init_logging()
    if "NO_COLOR" not in os.environ and os.getenv("TERM") != "dumb":
        for handler in logging.getLogger().handlers:
            if isinstance(handler, logging.StreamHandler) and handler.stream.isatty():
                handler.setFormatter(OperatorFormatter(handler.formatter))
    keys = TerminalKeyMonitor()
    if config.execute and not keys.enabled:
        raise RuntimeError("Real execution requires an interactive terminal for a/s/i/c/r/q")
    set_seed(config.seed)
    settings = compose_config(config.record_config)
    recorded = decode(RobotConfig, settings["robot"])
    app = AppConfig.load(config.app_config)
    robot = ElfinWelding(
        replace(recorded, host=config.host or recorded.host, box_id=0, active=config.execute)
    )
    robot.reader.lock_calibration = True
    robot.task = app.task
    runtime = load_frozen_runtime(config, app, recorded.fps / app.policy.action_stride)
    with (
        robot,
        BoxDOMonitor(
            robot.config.host,
            robot.config.port,
            config.do_box_id,
            config.do_bit,
            poll_hz=config.do_poll_hz,
        ) as do_monitor,
        keys,
    ):
        env = RealWeldingChunkEnv(
            robot,
            app,
            config,
            do_monitor,
            keys,
            app.task.instruction,
            recorded.fps / app.policy.action_stride,
        )
        if config.duration_s is not None:
            budget = int(config.duration_s * env.action_hz)
            if budget < 1:
                raise ValueError("duration_s must allow at least one action")
            config.max_steps_per_episode = min(env.max_steps, budget)
        probe = check_devices(env, runtime)
        if config.workcell_path:
            env.workcell = json.loads(Path(config.workcell_path).read_text())
            env.initial_joints()
        yield env, runtime, probe


def run_inference(config, agent=None, *, evaluate=False):
    """只读推理包和回合后评分。部署不读评分参考，也不自动复位。"""
    with real_hardware(config) as (env, runtime, probe):
        if agent and (probe.z_rl.size, probe.proprio.size + 2, probe.ref_chunk.shape[1]) != (
            agent.z_dim,
            agent.proprio_dim,
            agent.action_dim,
        ):
            raise ValueError("Actor dimensions do not match the frozen policy")
        if not config.execute:
            return
        env.initial_joints()
        output = Path(config.output_dir)
        total = config.eval_episodes if evaluate else 1
        for i in range(total):
            if not wait_episode_start(
                env, i + 1, total, "evaluation" if evaluate else "deployment"
            ):
                break
            runtime.seed_inference(config.seed + i)
            final, _ = run_episode(env, runtime, agent, output / "hil_episodes", i + 1)
            if evaluate:
                if config.reference_seam_path:
                    env.reference = RealReferenceSeam.load(
                        config.reference_seam_path,
                        projection_window_m=config.projection_window_mm / 1000,
                    )
                    score_episode(env, final)
                    env.reference = None
                env.scores["success"] = (
                    bool(
                        env.scores["completed"]
                        and env.scores["aligned"]
                        and not env.failed
                        and env.phase == RealPhase.TRACKING
                    )
                    if env.scores
                    else None
                )
                save_episode(env, final, output / "episodes", i + 1)
                with (output / "evaluation.jsonl").open("a") as log:
                    log.write(
                        json.dumps(
                            dict(
                                episode=i + 1,
                                seed=config.seed + i,
                                reason=env.reason,
                                intervention=env.phase == RealPhase.PASSIVE,
                                **env.scores,
                            )
                        )
                        + "\n"
                    )
            if not env.can_reset or i + 1 == total:
                break
            env.reset_to_initial()
