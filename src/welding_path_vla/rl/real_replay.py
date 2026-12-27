"""停稳后的真机标注与回放。参考焊缝不参与动作生成或阶段切换。"""

import json
import logging
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from welding_path_vla.core.geometry import rotation_error
from welding_path_vla.dataset.video import VideoRecorder
from welding_path_vla.rl.real_env import even_video_images
from welding_path_vla.rl.reference_seam import SeamProjection
from welding_path_vla.rl.session import phase_state

logger = logging.getLogger(__name__)


def alignment_projection(seam, position, mode):
    """局部入缝以最近点为目标，其余任务仍要求示教起点。"""
    if mode == "closed_local":
        return seam.nearest(position)
    start = seam.positions[0]
    return SeamProjection(0.0, float(np.linalg.norm(position - start)), start)


def geometry(env, obs, projection, progress):
    """局部投影决定姿态和法平面，Critic 的进度位独立记录本回合有效进度。"""
    seam = env.reference
    tangent = seam.tangent(projection.progress)
    # 选取与切向最不平行的坐标轴，构造局部法平面。
    normal = np.cross(tangent, np.eye(3)[np.argmin(abs(tangent))])
    normal /= np.linalg.norm(normal)
    error = obs.state[6:9] - projection.position
    distance = np.linalg.norm(error)
    rot = rotation_error(seam.target_quaternion_for_progress(projection.progress), obs.state[9:13])
    quality = np.exp(
        -0.5
        * (
            (distance * 1000 / env.config.completion_tolerance_mm) ** 2
            + (np.linalg.norm(rot) / np.deg2rad(env.config.orientation_tolerance_deg)) ** 2
        )
    )
    return np.r_[
        error @ normal, error @ np.cross(tangent, normal), rot, progress, quality, 1
    ].astype(np.float32), distance


def score_episode(env, final):
    """仅标注自主段。阶段切换切断 bootstrap，按 s 或 c 均不直接奖励。"""
    env.progress, env.coverage, env.prior_position = 0.0, 0.0, None
    cfg, seam = env.config, env.reference
    tolerance = cfg.completion_tolerance_mm / 1000
    mode = seam.resolve_mode(cfg.seam_mode, tolerance)
    band = env.app.evaluation.tracking_band_m
    labels, distances, angles = {}, [], []
    completed = aligned = False
    alignment_mm = return_mm = None
    entry = previous = None
    laps = frontier = 0.0
    for i, frame in enumerate(env.frames):
        if frame.phase not in ("alignment", "tracking"):
            continue
        following = env.frames[i + 1] if i + 1 < len(env.frames) else None
        before = frame.observation
        after = following.observation if following else final
        start, end = before.state[6:9], after.state[6:9]
        boundary = following is None or following.phase != frame.phase
        if frame.phase == "alignment":
            previous = alignment_projection(seam, start, mode)
            current = alignment_projection(seam, end, mode)
        elif mode == "open":
            previous, current = seam.project(start, env.progress), seam.project(end, env.progress)
        else:
            if entry is None:
                entry = previous = seam.nearest(start)
            current = seam.nearest(end)
        before_g, before_d = geometry(env, before, previous, env.progress)
        after_g, after_d = geometry(env, after, current, env.progress)
        labels[i] = before_g
        angle = float(np.rad2deg(np.linalg.norm(after_g[2:5])))
        if frame.phase == "alignment":
            reward = (before_d - after_d) * cfg.reward.cte_weight
            reward += cfg.reward.orientation_weight * (
                np.linalg.norm(before_g[2:5]) - np.linalg.norm(after_g[2:5])
            )
            if boundary and following and following.phase == "tracking":
                # 对准时允许静止，明确的反向运动不算沿示教方向入缝。
                alignment_mm = float(after_d * 1000)
                forward = (end - start) @ seam.tangent(current.progress)
                aligned = (
                    after_d <= tolerance
                    and angle <= cfg.orientation_tolerance_deg
                    and (mode != "closed_local" or forward >= -cfg.motion_gate_mm / 1000)
                )
                reward += cfg.approach_bonus if aligned else -cfg.approach_bonus
        else:
            distances.append(float(after_d * 1000))
            angles.append(angle)
            old_coverage = env.coverage
            if mode == "open":
                progress = current.progress if after_d <= band else env.progress
                env.coverage += min(
                    progress - env.progress, np.linalg.norm(end - start) / seam.length_m
                )
                at_end = (1 - current.progress) * seam.length_m <= tolerance
                goal = seam.positions[-1]
            else:
                # 有符号最短弧差跨越首尾。反向、重复、离带与跳变不重复赚取进度。
                delta = (current.progress - previous.progress + 0.5) % 1.0 - 0.5
                laps += delta
                new_frontier = min(1.0, max(frontier, laps))
                if (
                    max(before_d, after_d) <= band
                    and abs(delta) * seam.length_m <= seam.projection_window_m
                ):
                    env.coverage += new_frontier - frontier
                frontier = new_frontier
                progress = frontier
                at_end = abs(laps - 1.0) * seam.length_m <= tolerance
                goal = entry.position if mode == "closed_local" else seam.positions[0]
            return_mm = float(np.linalg.norm(end - goal) * 1000)
            completed = bool(
                boundary
                and env.reason == "operator_end"
                and angle <= cfg.orientation_tolerance_deg
                and after_d <= band
                and env.coverage >= env.app.evaluation.pcr_min
                and at_end
                and return_mm <= cfg.completion_tolerance_mm
            )
            reward = env.tracking_reward(
                before,
                after,
                projection=current,
                progress=progress,
                completed=completed,
                prior_coverage=old_coverage if mode != "open" else None,
            )
            if boundary and not completed and not frame.terminated:
                reward -= cfg.reward.failure_penalty
            previous = current
        env.frames[i] = replace(
            frame, reward=float(frame.reward + reward), terminated=frame.terminated or boundary
        )
    env.scores = dict(
        seam_mode=mode,
        alignment_mm=alignment_mm,
        return_mm=return_mm,
        entry_progress=entry.progress if entry else None,
        laps=float(laps) if entry else None,
        aligned=bool(aligned),
        completed=bool(completed),
        progress=float(env.progress),
        coverage=float(env.coverage),
        reward=sum(f.reward for f in env.frames),
    )
    for name, values in (("distance_mm", distances), ("rotation_deg", angles)):
        env.scores[name] = np.percentile(values, [50, 95]).tolist() if values else None
    return labels


def ingest_decisions(env, buffer, decisions, labels):
    """每次真实前向至多产生一条 TD 样本，掩码来自完成回执，不重算基座。"""
    cfg, frames = env.config, env.frames
    masks = np.zeros((len(decisions), cfg.chunk_len), bool)
    for frame in frames:
        # 基座前缀可跨阶段执行，但不能给旧阶段的决策记入新阶段的动作。
        if (
            frame.decision_id >= 0
            and 0 <= frame.slot < cfg.chunk_len
            and not frame.partial
            and decisions[frame.decision_id].phase == frame.phase
        ):
            masks[frame.decision_id, frame.slot] = True
    valid = [
        d.index in labels
        and frames[d.index].phase == d.phase
        and d.phase in cfg.rl_phases
        and len(d.behavior) == cfg.chunk_len
        and mask.any()
        for d, mask in zip(decisions, masks, strict=True)
    ]
    count = 0
    terminals = dict(alignment=0, tracking=0)
    for number, current in enumerate(decisions):
        if not valid[number]:
            continue
        next_d = decisions[number + 1] if number + 1 < len(decisions) else None
        start = current.index
        end = next_d.index if next_d else len(frames)
        # 在途提案可能从未播放。其前缀仍可属于更早的决策，但末帧必须归
        # 当前决策，且中间不能出现新来源、未知来源或跨阶段回执。
        if next_d and not valid[number + 1]:
            for i in range(end, len(frames)):
                tail = frames[i]
                if tail.phase != current.phase or not 0 <= tail.decision_id <= number:
                    break
                if tail.terminated:
                    if tail.decision_id == number:
                        end = i + 1
                    break
        if end <= start:
            continue
        for i in range(start, end):
            if frames[i].terminated:
                end = i + 1
                break
        last = frames[end - 1]
        if not last.terminated and (
            next_d is None or not valid[number + 1] or next_d.phase != current.phase
        ):
            continue
        successor = current if last.terminated else next_d
        reward = sum(cfg.gamma**i * f.reward for i, f in enumerate(frames[start:end]))
        buffer.add(
            z_rl=current.packet.z_rl,
            proprio=phase_state(current.packet.proprio, current.phase),
            ref_chunk=current.reference,
            action_chunk=current.behavior,
            reward=reward,
            next_z_rl=successor.packet.z_rl,
            next_proprio=phase_state(successor.packet.proprio, successor.phase),
            next_ref_chunk=successor.reference,
            terminated=last.terminated,
            effective_steps=end - start,
            geometry=labels[start],
            next_geometry=labels[successor.index],
            point_mask=masks[number],
            anchor=not (last.terminated and (env.reason == "human_end" or last.reward < 0)),
        )
        count += 1
        if last.terminated:
            terminals[current.phase] += 1
    eligible = [i for i, d in enumerate(decisions) if d.phase in cfg.rl_phases]
    env.scores.update(
        td_count=count,
        td_terminals=terminals,
        decisions=len(eligible),
        empty_ticks=env.empty_ticks,
        played_fraction=float(masks[eligible].mean()) if eligible else 0.0,
        zero_played=int((~masks[eligible].any(axis=1)).sum()),
    )
    return count


def demo_windows(env):
    """只在同一连续 DO 段切窗。恢复仅取首个高电平前接近对准目标的局部运动。"""
    cfg, samples = env.config, env.hil_samples
    first = next((i for i, sample in enumerate(samples) if sample.do or sample.next_do), None)
    # 无人工 RTC 历史时，以本回合估计延迟中位数匹配同一锚点的提案与目标窗口。
    mode = env.reference.resolve_mode(cfg.seam_mode, cfg.completion_tolerance_mm / 1000)
    # 从接管点离开圆环的回程也可能紧贴焊缝，只采真正入缝位置附近的恢复。
    start = env.reference.positions[0]
    if mode == "closed_local" and first is not None:
        edge = samples[first]
        entry = edge.frame.observation if edge.do else edge.successor
        start = env.reference.nearest(entry.state[6:9]).position
    delays = [d.delay for d in env.decisions if d.phase in cfg.rl_phases]
    offset = int(np.median(delays)) if delays else 0
    segment, phase = [], None
    for i in range(len(samples) + 1):
        sample = samples[i] if i < len(samples) else None
        label = None
        if sample and sample.do and sample.next_do:
            label = "tracking"
        elif (
            sample
            and first is not None
            and i < first
            and all(
                np.linalg.norm(o.state[6:9] - start) * 1000 <= cfg.recovery_radius_mm
                for o in (sample.frame.observation, sample.successor)
            )
        ):
            label = "alignment"
        if segment and (label != phase or segment[-1].successor is not sample.frame.observation):
            for j in range(0, len(segment) - offset, cfg.subsample_stride):
                targets = [
                    x.frame.executed_abs_action
                    for x in segment[j + offset : j + offset + cfg.chunk_len]
                ]
                yield phase, segment[j].frame.observation, offset, np.asarray(targets)
            segment = []
        phase = label
        if label in cfg.rl_phases:
            segment.append(sample)


def ingest_episode(env, buffer, runtime, final_observation, decisions):
    """先标注真实决策，后重算示范。示范不参与 TD，超限点与补齐点不反传。"""
    if env.failed or env.reason in {"operator_reset", "quit"} or env.reference is None:
        return 0
    cfg = env.config
    labels = score_episode(env, final_observation)
    added = ingest_decisions(env, buffer, decisions, labels)
    windows = list(demo_windows(env))
    counts = {"alignment": 0, "tracking": 0}
    candidates, usable = counts.copy(), counts.copy()
    packets = []
    if windows and getattr(runtime, "uses_memory", False):
        # 接管期间只记录实测运动。停稳后从自主段起点重建，避免把孤立示范当作新回合。
        observations = [frame.observation for frame in env.frames]
        observations.extend(sample.frame.observation for sample in env.hil_samples)
        positions = {id(obs): i for i, obs in enumerate(observations)}
        indices = [positions[id(window[1])] for window in windows]
        replay = runtime.replay_rl_inputs(observations, set(indices), cfg.feature_mode)
        packets = [replay[i] for i in indices]
    elif windows:
        packets = runtime.extract_rl_inputs_batch(
            [w[1] for w in windows],
            batch_size=cfg.feature_batch_size,
            feature_mode=cfg.feature_mode,
        )
    for (phase, _, offset, actions), packet in zip(windows, packets, strict=True):
        candidates[phase] += len(actions)
        base = packet.ref_chunk[offset : offset + cfg.chunk_len]
        if len(base) < cfg.chunk_len:
            continue
        expert = runtime.encode_absolute_chunk(
            actions, packet.anchor_position, packet.anchor_quaternion_wxyz
        )
        mask = np.zeros(cfg.chunk_len, bool)
        mask[: len(expert)] = (
            np.max(np.abs(expert - base[: len(expert)]), axis=1) <= cfg.max_delta_std
        )
        if not mask.any():
            continue
        target = base.copy()
        target[mask] = expert[mask[: len(expert)]]
        state = phase_state(packet.proprio, phase)
        buffer.add(
            z_rl=packet.z_rl,
            proprio=state,
            ref_chunk=base,
            action_chunk=target,
            next_z_rl=packet.z_rl,
            next_proprio=state,
            next_ref_chunk=base,
            reward=0.0,
            terminated=True,
            effective_steps=len(expert),
            point_mask=mask,
            is_intervention=True,
            anchor=False,
        )
        counts[phase] += 1
        usable[phase] += int(mask.sum())
        added += 1
    env.scores.update(
        demo_windows=len(windows),
        bc_windows=counts,
        demo_points=candidates,
        bc_points=usable,
        demo_source="offline_recomputed",
    )
    return added


def save_episode(env, final, output: Path, episode: int):
    """停稳后持久化原始观测、决策和回执，复用视频编码器，避免覆盖作废回合。"""
    frames, decisions = env.frames, env.decisions
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"episode_{episode:04d}.npz"
    while path.exists():
        episode += 1
        path = output / f"episode_{episode:04d}.npz"
    observations = [f.observation for f in frames] + [final]
    video = VideoRecorder.start(
        path.with_name(path.stem + "_videos"), tuple(final.images), round(env.action_hz)
    )
    try:
        for obs in observations:
            video.append(even_video_images(obs.images))
    finally:
        videos = video.finish()
    meta = dict(
        task=env.app.task.task_id,
        direction=env.app.task.direction,
        instruction=env.instruction,
        base_digest=env.config.base_digest,
        workcell=env.workcell,
        reason=env.reason,
        error=env.error,
        events=env.events,
        empty_ticks=env.empty_ticks,
        rejected_target=env.last_rejected_target,
        videos=[str(Path(v).relative_to(output)) for v in videos],
        telemetry=[asdict(item) for item in env.telemetry],
        scores=env.scores,
    )
    with NamedTemporaryFile(dir=output, delete=False) as handle:
        np.savez_compressed(
            handle,
            metadata=json.dumps(meta),
            states=[o.state for o in observations],
            timestamps=[o.timestamp for o in observations],
            actions=[f.executed_abs_action for f in frames],
            phases=[f.phase for f in frames],
            origins=[(f.decision_id, f.slot) for f in frames],
            receipts=[(f.submitted, f.completed, f.partial) for f in frames],
            decision_phase=[d.phase for d in decisions],
            timing=[(d.index, d.delay, d.consumed) for d in decisions],
            z_rl=[d.packet.z_rl for d in decisions],
            proprio=[d.packet.proprio for d in decisions],
            anchors=[
                np.r_[d.packet.anchor_position, d.packet.anchor_quaternion_wxyz] for d in decisions
            ],
            base=[d.packet.ref_chunk for d in decisions],
            behavior=[
                np.pad(
                    d.behavior,
                    ((0, env.config.chunk_len - len(d.behavior)), (0, 0)),
                    constant_values=np.nan,
                )
                for d in decisions
            ],
        )
    Path(handle.name).replace(path)
    logger.info("Saved episode %s (reason=%s, frames=%d)", path, env.reason, len(frames))
