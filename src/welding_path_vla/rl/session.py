"""真机三端共享的提案、阶段门控、RTC 和动作来源记录。"""

import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread

import numpy as np
import torch
from lerobot.policies.rtc.action_queue import ActionQueue
from lerobot.policies.rtc.latency_tracker import LatencyTracker
from lerobot_robot_welding.rollout import WeldingRTCInferenceEngine

from welding_path_vla.policies.rtc import make_rtc_config
from welding_path_vla.policies.runtime import RLReferencePacket
from welding_path_vla.rl.real_env import RealPhase

logger = logging.getLogger(__name__)


def phase_state(proprio, phase):
    """两个公开阶段位，接近段均为零，示范与在线提案编码相同。"""
    return np.append(proprio, [phase == "alignment", phase == "tracking"]).astype(np.float32)


@dataclass
class Decision:
    """一次真实前向的观测索引、未修改基座块、行为窗口及预估/实际消费数。"""

    index: int
    phase: str
    packet: RLReferencePacket
    behavior: np.ndarray
    delay: int
    consumed: int = 0

    @property
    def reference(self):
        return self.packet.ref_chunk[self.delay : self.delay + len(self.behavior)]


def propose_and_refine(runtime, cfg, observation, phase, index, agent, explore, *, rtc=None):
    """同一次前向提供参考和特征，只改完整可用窗口，保留旧世界系前缀。"""
    if rtc is None:
        packet = runtime.extract_rl_inputs(observation, feature_mode=cfg.feature_mode)
        delay = 0
    else:
        previous = rtc["prev_abs"]
        delay = rtc["inference_delay"]
        packet, normalized, absolute = runtime.extract_rtc_rl_inputs(
            observation, feature_mode=cfg.feature_mode, **rtc
        )
        # CPU 上 packet 和 normalized 可能共享内存。
        normalized = normalized.clone()
    anchor = packet.anchor_position, packet.anchor_quaternion_wxyz
    window = slice(delay, delay + cfg.chunk_len)
    base = packet.ref_chunk[window].copy()
    chosen = base
    if agent is not None and phase in cfg.rl_phases and len(base) == cfg.chunk_len:
        chosen = agent.select_action(
            packet.z_rl, phase_state(packet.proprio, phase), base, explore=explore
        )
    decision = Decision(index, phase, packet, chosen.copy(), delay)
    if rtc is None:
        return (
            decision,
            torch.from_numpy(chosen),
            torch.from_numpy(runtime.decode_normalized_chunk(chosen, *anchor)),
        )
    if delay:
        absolute[:delay] = previous[:delay]
        normalized[:delay] = torch.from_numpy(
            runtime.encode_absolute_chunk(previous[:delay].numpy(), *anchor)
        )
    if not np.array_equal(chosen, base):
        normalized[window] = torch.from_numpy(chosen)
        absolute[window] = torch.from_numpy(runtime.decode_normalized_chunk(chosen, *anchor))
    return decision, normalized, absolute


class GuidedSession(WeldingRTCInferenceEngine):
    """复用生产 RTC 推理引擎，以真机回执观测驱动后台线程。"""

    chunk_log_level = logging.DEBUG

    def __init__(self, env, runtime, agent, explore):
        cfg = env.config
        rtc = make_rtc_config(
            "guided",
            cfg.rtc_execution_horizon,
            cfg.rtc_max_guidance_weight,
            cfg.rtc_prefix_attention_schedule,
        )
        super().__init__(
            runtime, env.instruction, env.robot, {}, [], rtc, env.action_hz, cfg.rtc_queue_threshold
        )
        self.env, self.agent, self.explore = env, agent, explore
        self.queue = ActionQueue(rtc)
        self.origins = deque()
        self.wake = Event()
        self.ending = Event()
        self.latest = None
        self.error = None
        self.thread = Thread(target=self.run, name="flexrlt-rtc", daemon=True)

    def request_stop(self):
        """按键线程不等待模型前向结束。"""
        self.ending.set()
        self.wake.set()

    def stale_phase(self, snapshot):
        """基座与阶段无关，只有旧阶段可能包含 Actor 残差时才使提案失效。"""
        return (
            snapshot[3] != self.env.phase_version
            and self.agent is not None
            and (
                snapshot[1] in self.env.config.rl_phases or self.env.phase_version > snapshot[3] + 1
            )
        )

    def get_action(self):
        """保留基座前缀和原来源。丢弃旧阶段残差时不重置在途推理的消费索引。"""
        if self.error is not None:
            raise RuntimeError(f"Guided RTC inference failed: {self.error}") from self.error
        env = self.env
        with self.queue_lock:
            if self.latest and self.stale_phase(self.latest):
                self.queue = ActionQueue(self.rtc_config)
                self.origins.clear()
            self.latest = (env.observation, env.phase.value, len(env.frames), env.phase_version)
            target = self.queue.get()
            if target is not None:
                env.source = self.origins.popleft()
            elif self.inference_count:
                env.empty_ticks += 1
        self.wake.set()
        return None if target is None else target.numpy()

    def build_observation(self, raw_obs):
        """真机环境已完成双相机与状态组装，保留同一时刻的阶段信息。"""
        self.snapshot = raw_obs
        return raw_obs[0]

    def propose_chunk(self, observation, **options):
        """推理时只读取快照，限幅前缀长度不能超过未播动作数。"""
        options.pop("pad_to_horizon")
        prev = options["prev_abs"]
        options["inference_delay"] = min(
            options["inference_delay"],
            options["execution_horizon"],
            0 if prev is None else len(prev),
        )
        self.candidate, original, absolute = propose_and_refine(
            self.runtime,
            self.env.config,
            observation,
            *self.snapshot[1:3],
            self.agent,
            self.explore,
            rtc=options,
        )
        return original, absolute

    def accept_chunk(self, raw_obs, real_delay, length):
        """按实际消费量合并，k < d 时保留旧前缀来源，k > d 时跳过迟到点。"""
        env = self.env
        if (
            self.ending.is_set()
            or env.halt_requested.is_set()
            or self.stale_phase(raw_obs)
            or real_delay < 0
            or real_delay >= length
        ):
            return False
        decision = self.candidate
        decision.consumed = real_delay
        keep = max(0, decision.delay - real_delay)
        number = len(env.decisions)
        self.origins = deque(list(self.origins)[:keep])
        self.origins.extend(
            (number, i - decision.delay) for i in range(max(real_delay, decision.delay), length)
        )
        env.decisions.append(decision)
        return True

    def run(self):
        """每个观测至多发起一次前向，避免用同一状态循环覆盖队列。"""
        latency = LatencyTracker(maxlen=30)
        last = None
        try:
            while not self.ending.is_set():
                self.wake.wait()
                self.wake.clear()
                with self.queue_lock:
                    snap = self.latest
                    if self.ending.is_set():
                        return
                    queue = self.queue
                    # 预热时按键只改变标注，同一观测不应额外采样一次基座。
                    key = snap[2:] if self.agent is not None else snap[2]
                    if queue.qsize() > self.queue_threshold or last == key:
                        continue
                elapsed = self.infer_once(snap, queue, latency, 1 / self.fps)
                latency.add(elapsed)
                last = key
        except Exception as error:
            self.error = error
            self.env.request_stop()
            self.request_stop()


def run_guided_episode(env, runtime, agent, explore):
    """先停止下发，再等待正在运行的基座前向退出。"""
    worker = GuidedSession(env, runtime, agent, explore)
    env.on_autonomy_stop = worker.request_stop
    try:
        runtime.configure_rtc(worker.rtc_config)
        worker.thread.start()
        while not env.done and env.phase != RealPhase.PASSIVE:
            env.step_chunk((worker.get_action,), wait_at_end=False)
    finally:
        env.request_stop()
        if worker.thread.ident is not None:
            worker.thread.join()
        env.on_autonomy_stop = None
        runtime.configure_rtc(None)
        env.telemetry = worker.telemetry
    return env.observation


def run_episode(env, runtime, agent, hil_dir: Path, episode: int, *, explore=False):
    """训练、评测和部署共用。仅显式训练采集允许探索。"""
    runtime.reset()
    observation = env.start_episode()
    try:
        logger.info(
            "[POLICY] RTC=%s | %s",
            env.config.rtc_mode,
            "frozen base only (Actor OFF)"
            if agent is None
            else f"Actor enabled in {', '.join(env.config.rl_phases)} | explore={explore}",
        )
        if env.config.rtc_mode == "guided":
            observation = run_guided_episode(env, runtime, agent, explore)
        else:
            while not env.done and env.phase != RealPhase.PASSIVE:
                if env.step_chunk(())[2] or env.phase == RealPhase.PASSIVE:
                    break
                decision, _, absolute = propose_and_refine(
                    runtime,
                    env.config,
                    env.observation,
                    env.phase.value,
                    len(env.frames),
                    agent,
                    explore,
                )
                number = len(env.decisions)
                env.decisions.append(decision)

                def targets(absolute=absolute, number=number):
                    for slot, target in enumerate(absolute.numpy()):
                        env.source = number, slot
                        yield target

                observation = env.step_chunk(targets())[0]
        observation = env.observation
        if env.phase == RealPhase.PASSIVE and not env.done:
            index = episode
            while (hil_dir / f"episode_{index:04d}.npz").exists():
                index += 1
            env.record_human_intervention(hil_dir / f"episode_{index:04d}.npz", episode)
    except KeyboardInterrupt:
        # 与 q 一样禁止复位，保留已完成的自主回执供离线检查。
        env.keys.quit.set()
        env.request_stop()
        env.reason = "quit"
        observation = env.observation
        logger.warning("[KEY Ctrl+C] Quitting without reset")
    except (OSError, RuntimeError, ValueError) as error:
        # 示教器已接管时不得再发任何自主控制命令。
        if env.phase == RealPhase.PASSIVE:
            env.failed, env.error, env.reason = True, str(error), "passive_capture_error"
        else:
            observation = env.observation
            env.fail(error)
    finally:
        try:
            env.stop_autonomy()
        except (OSError, RuntimeError, ValueError) as error:
            env.fail(error)
    return observation, env.decisions
