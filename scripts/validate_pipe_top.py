"""核验真机关节正解、圆周分布、双相机及 30 Hz 下一帧动作回放。"""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import av
import cv2
import mujoco
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from scipy.stats import wasserstein_distance

from welding_path_vla.core.config import AppConfig
from welding_path_vla.core.geometry import absolute_ee_action_to_pose
from welding_path_vla.simulation import WeldingEnv
from welding_path_vla.simulation.pipe_top_replay import PipeTrack, fit_track, replay_config
from welding_path_vla.simulation.task_sampling import (
    sample_episode_task_config,
    sample_feasible_trajectory,
)


def stats(values) -> dict[str, float]:
    """汇总误差分位数，避免平均值掩盖局部偏差。"""
    return dict(
        zip(
            ("min", "median", "p95", "max"),
            np.percentile(values, [0, 50, 95, 100]).tolist(),
            strict=True,
        )
    )


def forward_errors(config: AppConfig, states: np.ndarray) -> dict:
    """只给定关节角，由 MuJoCo 独立计算世界 TCP，姿态误差取最短旋转角。"""
    env = WeldingEnv(config, camera_observations=False)
    try:
        model, data = env.mj_model, env.mj_data
        predicted = np.empty((len(states), 12))
        for row, state in zip(predicted, states, strict=True):
            data.qpos[:] = state[:6]
            mujoco.mj_fwdPosition(model, data)
            row[:3] = data.site_xpos[env.tcp_id]
            row[3:] = data.site_xmat[env.tcp_id]
        rotation = Rotation.from_matrix(predicted[:, 3:].reshape(-1, 3, 3))
        measured = Rotation.from_quat(states[:, 9:], scalar_first=True)
        return {
            "position_mm": stats(1000 * np.linalg.norm(predicted[:, :3] - states[:, 6:9], axis=1)),
            "angle_deg": stats(np.degrees((rotation.inv() * measured).magnitude())),
        }
    finally:
        env.close()


def real_image(root: Path, row: dict, name: str, index: int, fps: int) -> np.ndarray:
    """按每路视频的分片号与起始时间定位 AV1 帧。"""
    key = f"observation.images.{name}"
    prefix = f"videos/{key}/"
    chunk, file = row[prefix + "chunk_index"], row[prefix + "file_index"]
    path = root / f"videos/{key}/chunk-{chunk:03d}/file-{file:03d}.mp4"
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        target = round((row[prefix + "from_timestamp"] + index / fps) / stream.time_base)
        video.seek(target, stream=stream)
        for frame in video.decode(stream):
            if abs(frame.pts - target) * stream.time_base < 0.5 / fps:
                return frame.to_ndarray(format="rgb24")
    raise ValueError(f"Missing video frame {index} in {path}")


def rim_center(rgb: np.ndarray, name: str) -> np.ndarray | None:
    """在全局首帧或腕部起焊帧提取暗色管腔的椭圆中心，剔除遮挡及歧义。"""
    mask = (rgb.mean(axis=2) < 37).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    centers = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 360 or len(contour) < 10:
            continue
        (x, y), (minor, major), _ = cv2.fitEllipse(contour)
        if area / (np.pi * minor * major / 4) < 0.96:
            continue
        if name == "global":
            valid = 120 < x < 590 and 180 < y < 360 and 18 < minor < 38 and 26 < major < 45
        else:
            valid = 80 < x < 440 and y < 200 and 115 < minor < 210 and 170 < major < 255
        if valid:
            centers.append(np.array([x, y]))
    return centers[0] if len(centers) == 1 else None


def project(env: WeldingEnv, name: str, points: np.ndarray) -> np.ndarray:
    """将世界坐标投影至相机像素，MuJoCo 的视轴为负 Z，图像 Y 轴向下。"""
    camera = env.mj_data.camera(name)
    xyz = (points - camera.xpos) @ camera.xmat.reshape(3, 3)
    height, width = env.config.camera.height, env.config.camera.width
    focal = height / (2 * np.tan(np.radians(env.mj_model.camera(name).fovy[0]) / 2))
    center = np.array([width - 1, height - 1]) / 2
    return (center + xyz[..., :2] * [-focal, focal] / xyz[..., 2:]).astype(np.float32)


def plate_yaw(env: WeldingEnv, image: np.ndarray) -> float:
    """在全局首帧搜索方板四条边的最大灰度梯度，正方形偏航角以 90° 为周期。"""
    center = env.mj_data.xpos[env.workpiece_id].copy()
    side, _, depth = env.config.workpiece.pipe_plate_size_m
    center[2] += depth / 2
    angles = np.radians(np.arange(-45, 45, 0.5))
    # 边缘内外各取两排像素，去掉容易受另一条边干扰的角点。
    radial = side / 2 + np.array([-0.003, -0.001, 0.001, 0.003])
    line = radial[:, None] + 1j * np.linspace(-0.4 * side, 0.4 * side, 60)
    square = line.ravel()[:, None] * np.array([1, 1j, -1, -1j])
    samples = square[None] * np.exp(1j * angles[:, None, None])
    points = center + np.stack([samples.real, samples.imag, np.zeros_like(samples.real)], axis=-1)
    uv = project(env, "global", points).reshape(len(angles), -1, 2)
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (5, 5), 1)
    strips = cv2.remap(gray, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR).reshape(len(angles), 4, -1)
    score = np.abs(np.diff(strips.astype(float), axis=1)).mean(axis=(1, 2))
    return float(angles[score.argmax()])


def camera_errors(config, root, meta, states, groups, tracks) -> dict:
    """用 MuJoCo 相机投影标称管口内圈，与独立提取的真实图像椭圆比较。"""
    # 早期相机有转动，稳定安装后每批次共用同一组外参。
    errors = {"global": [], "wrist": []}
    phi = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    radius = config.workpiece.pipe_outer_radius_m - config.workpiece.pipe_wall_thickness_m
    circle = radius * np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi)))
    cuts = sorted({n for n in (*range(12), 80, len(groups)) if n <= len(groups)})
    for lower, upper in pairwise(cuts):
        profile = replay_config(config, tracks[lower], lower, states[groups[lower][0]])
        env = WeldingEnv(profile, camera_observations=False)
        try:
            height = env.active_seam().start.position[2] - config.task.tcp_clearance_m
            for ep in range(lower, upper):
                row = meta.slice(ep, 1).to_pylist()[0]
                points = circle + np.array([*tracks[ep].center[:2], height])
                for name, index in (("global", 0), ("wrist", tracks[ep].first)):
                    rgb = real_image(root, row, name, index, config.timing.policy_hz)
                    observed = rim_center(rgb, name)
                    if observed is None:
                        continue
                    env.set_joint_position(states[groups[ep][index], :6])
                    center = cv2.fitEllipse(project(env, name, points))[0]
                    errors[name].append(np.linalg.norm(observed - center))
        finally:
            env.close()
    return {
        key: {"detected": len(v), "center_px": stats(v) if v else None} for key, v in errors.items()
    }


def compare_images(config: AppConfig, states, track, row, root, output) -> None:
    """用相同关节角渲染接近、跟踪、退出画面，逐帧上下排列真机和仿真。"""
    env = WeldingEnv(config)
    try:
        first = real_image(root, row, "global", 0, config.timing.policy_hz)
        yaw = plate_yaw(env, first)
        env.mj_model.body_quat[env.workpiece_id] = Rotation.from_euler("z", yaw).as_quat(
            scalar_first=True
        )
        for index in (0, track.first, (track.first + track.last) // 2, len(states) - 1):
            env.set_joint_position(states[index, :6])
            images = env.images_from_observation(env.observe())
            real = [real_image(root, row, name, index, config.timing.policy_hz) for name in images]
            pair = np.vstack((np.hstack(real), np.hstack(list(images.values()))))
            path = output / f"episode_{row['episode_index']:03d}_frame_{index:04d}.jpg"
            if not cv2.imwrite(str(path), pair[:, :, ::-1]):
                raise OSError(path)
    finally:
        env.close()


def follow_actions(
    config: AppConfig, states: np.ndarray, actions: np.ndarray, track: PipeTrack
) -> dict:
    """仅设置一次初态，后续由仿真 IK、执行器和物理步推进，不逐帧重置。"""
    env = WeldingEnv(config, camera_observations=False, ignore_done=True)
    errors = []
    contacts = 0
    try:
        env.reset()
        for action, state in zip(actions[:-1], states[1:], strict=True):
            target = absolute_ee_action_to_pose(action)
            _, _, _, info = env.step(np.r_[target.position, target.quaternion_wxyz])
            contacts += bool(info["collision_pairs"])
            pose = env.tcp_pose()
            rotation = Rotation.from_quat(pose.quaternion_wxyz, scalar_first=True)
            delta = rotation.inv() * Rotation.from_quat(state[9:], scalar_first=True)
            errors.append(
                [1000 * np.linalg.norm(pose.position - state[6:9]), np.degrees(delta.magnitude())]
            )
    finally:
        env.close()
    position, angle = np.asarray(errors).T
    return {
        "steps": len(errors),
        "contact_steps": contacts,
        "position_mm": stats(position),
        "angle_deg": stats(angle),
        "track_position_mm": stats(position[track.first - 1 : track.last]),
    }


def collected_states(root: Path, fps: int) -> list[np.ndarray]:
    """读取仿真原始采集的实测位姿并核对时钟，不使用专家指令或阶段标签。"""
    episodes = []
    for path in sorted(root.glob("episodes/*/trajectory.npz")):
        with np.load(path) as data:
            if not np.allclose(np.diff(data["timestamp"]), 1 / fps, atol=1e-6):
                raise ValueError(f"Unexpected sampling interval: {path}")
            episodes.append(
                np.column_stack(
                    (data["joint_position"], data["tcp_position"], data["tcp_quaternion_wxyz"])
                )
            )
    if not episodes:
        raise ValueError(f"No raw simulation episodes found in {root}")
    return episodes


def simulate_states(base: AppConfig, index: int) -> np.ndarray:
    """用采集器相同的场景、初态、规划和控制时钟执行一段，省略图像录制。"""
    config = sample_episode_task_config(base, index)
    seed = config.collection.seed + index
    env = WeldingEnv(config, seed, camera_observations=False, ignore_done=True)
    try:
        sample = sample_feasible_trajectory(env, config, np.random.default_rng(seed))

        def observation() -> np.ndarray:
            """对齐真机的 13 维关节与 TCP 观测。"""
            state = env.state()
            return np.r_[state.joint_position, state.tcp.position, state.tcp.quaternion_wxyz]

        states = [observation()]
        for frame in sample.expert.frames:
            _, _, _, info = env.step(np.r_[frame.pose.position, frame.pose.quaternion_wxyz])
            if info["collision_pairs"]:
                raise RuntimeError(f"Collision in episode {index}, step {len(states)}")
            states.append(observation())
        return np.asarray(states)
    finally:
        env.close()


def speed_comparison(real: list[np.ndarray], simulated: list[np.ndarray], fps: int) -> dict:
    """按相同的圆弧几何边界分段，以帧为权重对比两个数据集的 TCP 线速度。"""

    def speeds(episodes: list[np.ndarray]) -> dict[str, np.ndarray]:
        """每段单独差分，保证不同轨迹间的跳变不参与统计。"""
        parts = []
        for states in episodes:
            track = fit_track(states, fps)
            speed = np.linalg.norm(np.diff(states[:, 6:9], axis=0), axis=1) * fps * 1000
            parts.append(
                (speed, speed[: track.first], speed[track.first : track.last], speed[track.last :])
            )
        names = ("overall", "approach", "track", "retreat")
        return dict(zip(names, map(np.concatenate, zip(*parts, strict=True)), strict=True))

    def describe(values: np.ndarray) -> dict:
        """单位为 mm/s，低于 2 mm/s 记为近静止。"""
        return {
            "steps": len(values),
            "mean": float(values.mean()),
            "p05": float(np.percentile(values, 5)),
            **stats(values),
            "stationary_fraction": float(np.mean(values < 2)),
        }

    def angular_speeds(episodes: list[np.ndarray]) -> dict:
        """通过相邻姿态的相对旋转和关节差分，分别计算角速度绝对值。"""
        tcp, joints = [], []
        for states in episodes:
            pose = Rotation.from_quat(states[:, 9:13], scalar_first=True)
            tcp.append(np.degrees((pose[:-1].inv() * pose[1:]).magnitude()) * fps)
            joints.append(np.abs(np.degrees(np.diff(states[:, :6], axis=0))) * fps)
        return {
            "tcp_deg_s": stats(np.concatenate(tcp)),
            "joint_p95_deg_s": np.percentile(np.concatenate(joints), 95, axis=0).tolist(),
        }

    measured, executed = speeds(real), speeds(simulated)
    return {
        "real_episodes": len(real),
        "sim_episodes": len(simulated),
        "angular": {"real": angular_speeds(real), "sim": angular_speeds(simulated)},
        "phases": {
            phase: {
                "real": describe(values),
                "sim": describe(executed[phase]),
                "wasserstein_mm_s": float(wasserstein_distance(values, executed[phase])),
            }
            for phase, values in measured.items()
        },
    }


def main() -> None:
    """全量比较正运动学，按需对指定 episode 做动态回放和视频抽查。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("datasets/real/elfin_welding_pipe_top_fix")
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/pipe_top_validation"))
    parser.add_argument("--episodes", type=int, nargs="*", default=[0, 69, 99])
    parser.add_argument("--all", action="store_true", help="Replay all 30 Hz action sequences")
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--camera-metrics", action="store_true")
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument("--speed-root", type=Path, help="Compare recorded simulation TCP speeds")
    speed.add_argument(
        "--speed-samples",
        type=int,
        help="Generate N independent headless episodes for speed comparison",
    )
    args = parser.parse_args()
    if args.speed_samples is not None and args.speed_samples < 1:
        parser.error("--speed-samples must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    config = AppConfig.load("configs/pipe_top.yaml")
    fps = json.loads((args.root / "meta/info.json").read_text())["fps"]
    if fps != config.timing.policy_hz:
        raise ValueError("dataset fps must match simulation policy_hz")
    data = pq.read_table(args.root / "data").sort_by("index")
    meta = pq.read_table(args.root / "meta/episodes").sort_by("episode_index")
    states = np.asarray(data["observation.state"].to_pylist())
    actions = np.asarray(data["action"].to_pylist())
    directions = np.asarray(data["task.direction"].to_pylist()).ravel()
    episodes = data["episode_index"].to_numpy()
    groups = {int(ep): np.flatnonzero(episodes == ep) for ep in np.unique(episodes)}
    tracks = {ep: fit_track(states[indices], fps) for ep, indices in groups.items()}
    report = {
        "episodes": len(groups),
        "frames": len(states),
        "radius_mm": stats([1000 * t.radius for t in tracks.values()]),
        "height_mm": stats([1000 * t.center[2] for t in tracks.values()]),
        "speed_mm_s": stats([1000 * t.speed_mps for t in tracks.values()]),
        "start_deg": stats([t.start_deg for t in tracks.values()]),
        "abs_sweep_deg": stats([abs(t.sweep_deg) for t in tracks.values()]),
        "direction_mismatch": [
            ep
            for ep, t in tracks.items()
            if not np.all(directions[groups[ep]] == int(t.sweep_deg > 0))
        ],
        "original_fk": forward_errors(AppConfig.load("configs/base.yaml"), states),
        "calibrated_fk": forward_errors(config, states),
        "action_replay": {},
    }
    if args.speed_samples is not None:
        simulated = [simulate_states(config, i) for i in range(args.speed_samples)]
    elif args.speed_root is not None:
        simulated = collected_states(args.speed_root, fps)
    else:
        simulated = []
    if simulated:
        report["tcp_speed_mm_s"] = speed_comparison(
            [states[indices] for indices in groups.values()], simulated, fps
        )
    if args.camera_metrics:
        report["camera"] = camera_errors(config, args.root, meta, states, groups, tracks)
    for ep in groups if args.all else args.episodes:
        indices = groups[ep]
        track = tracks[ep]
        replay = replay_config(config, track, ep, states[indices[0]])
        if args.images and ep in args.episodes:
            compare_images(
                replay,
                states[indices],
                track,
                meta.slice(ep, 1).to_pylist()[0],
                args.root,
                args.output,
            )
        report["action_replay"][ep] = follow_actions(
            replay, states[indices], actions[indices], track
        )
    if args.all:
        (args.output / "action_replay_all.json").write_text(
            json.dumps(report["action_replay"], indent=2)
        )
    document = json.dumps(report, indent=2)
    (args.output / "report.json").write_text(document + "\n")
    print(document)


if __name__ == "__main__":
    main()
