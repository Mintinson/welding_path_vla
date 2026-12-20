"""用真实 LeRobot 双相机回放评测本地 SmolVLA。一次进程只运行一组，隔离编译缓存与显存。"""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from welding_path_vla.policies.benchmark import summarize_series
from welding_path_vla.policies.data import dataset_feature_array, episode_row_ranges
from welding_path_vla.policies.open_loop import build_dataset_observation, rotation_geodesic_deg
from welding_path_vla.policies.runtime import LeRobotRuntime
from welding_path_vla.policies.spec import SMOLVLA


class ReplayRuntime(LeRobotRuntime):
    """沿用项目在线预测流程，仅在评测进程扩展 FP16 和混合精度选项。"""

    def autocast_context(self):
        dtype = self.inference_dtype.removeprefix("amp_")
        if dtype in ("float16", "bfloat16"):
            return torch.autocast("cuda", dtype=getattr(torch, dtype))
        return nullcontext()


def stamp():
    """等待本轮设备工作完成后取得墙钟毫秒数。"""
    torch.cuda.synchronize()
    return perf_counter() * 1000


def stages(runtime, observation):
    """单独同步各阶段，避免同步开销污染正式整段计时。"""
    start = stamp()
    sample = runtime.observation_sample(observation)
    prepared = stamp()
    batch = runtime.preprocessor(sample)
    ready = stamp()
    with torch.inference_mode():
        with runtime.autocast_context():
            actions = runtime.policy.predict_action_chunk(batch)
        predicted = stamp()
        runtime.postprocessor(actions)[
            0, : runtime.policy.config.n_action_steps
        ].double().cpu().numpy()
    return np.diff([start, prepared, ready, predicted, stamp()])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dtype",
        choices=["native", "float32", "tf32", "float16", "bfloat16", "amp_float16", "amp_bfloat16"],
    )
    parser.add_argument("mode", choices=["eager", "default", "reduce-overhead"])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/train/smolvla_real_pipe_top_full_eager/checkpoints/030000"),
    )
    parser.add_argument(
        "--data", type=Path, default=Path("datasets/real/elfin_welding_pipe_top_fix")
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/benchmarks/smolvla_030000"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.dtype}_{args.mode}_{args.steps}"
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = args.dtype == "tf32"
    torch.backends.cudnn.allow_tf32 = args.dtype == "tf32"
    runtime = ReplayRuntime.from_pretrained(
        args.checkpoint,
        "cuda",
        SMOLVLA,
        action_steps=10,
        inference_steps=args.steps,
        inference_dtype=args.dtype,
    )
    if args.dtype == "float16":
        runtime.policy.half()
    elif args.dtype not in ("native", "bfloat16"):
        runtime.policy.float()  # SmolVLM 默认可能含 BF16 参数，显式统一 FP32 基准。
    model = runtime.policy.model
    if args.mode != "eager":
        model.sample_actions = torch.compile(model.sample_actions, mode=args.mode)
    data = LeRobotDataset(args.data.name, root=args.data, video_backend="torchcodec")
    ranges = episode_row_ranges(dataset_feature_array(data, "episode_index", np.int64))
    # 每条轨迹均匀取 20 个起点，保证 10 步参考标签都来自同一回合。
    indices = [
        int(row)
        for ep in (0, 20, 40, 60, 79)
        for row in np.linspace(ranges[ep][1], ranges[ep][2] - 10, 20, dtype=int)
    ]
    labels = np.asarray(data.hf_dataset.data.column("action").to_pylist(), dtype=float)

    def read(index):
        return build_dataset_observation(data[index])

    obs = read(indices[0])
    print(name, torch.cuda.get_device_name(), runtime.runtime_info(), flush=True)
    start = stamp()
    runtime.predict_absolute_chunk(obs)
    first = stamp() - start
    print("First prediction (ms)", first, flush=True)
    for i in range(10):
        runtime.predict_absolute_chunk(read(indices[i]))
    runtime.reset()
    torch.manual_seed(2026)
    torch.cuda.reset_peak_memory_stats()
    times, observations, predictions = [], [], []
    for index in indices:
        start = stamp()
        obs = read(index)
        ready = perf_counter() * 1000
        prediction = runtime.predict_absolute_chunk(obs)
        end = stamp()
        times.append([ready - start, end - ready, end - start])
        observations.append(obs)
        predictions.append(prediction)
    peak = torch.cuda.max_memory_allocated() / 2**20
    # 不含视频读取的连续推理，单独测量，区分回放间隔对频率的影响。
    cached = []
    for obs in observations:
        start = stamp()
        runtime.predict_absolute_chunk(obs)
        cached.append(stamp() - start)
    parts = [stages(runtime, obs) for obs in observations[::2]]
    samples = dict(zip(("read", "policy", "replay"), np.array(times).T.tolist(), strict=True))
    samples["cached"] = cached
    samples.update(zip(("sample", "pre", "model", "post"), np.array(parts).T.tolist(), strict=True))
    pred = np.stack(predictions).reshape(-1, 9)
    target = np.concatenate([labels[i : i + 10] for i in indices])
    finite = np.isfinite(pred).all(axis=1)
    errors = {}
    if finite.all():
        errors["position_mm"] = asdict(
            summarize_series((np.linalg.norm(pred[:, :3] - target[:, :3], axis=1) * 1000).tolist())
        )
        errors["rotation_deg"] = asdict(
            summarize_series(rotation_geodesic_deg(pred[:, 3:], target[:, 3:]).tolist())
        )
    result = dict(
        name=name,
        checkpoint=str(args.checkpoint),
        data=str(args.data),
        indices=indices,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        weights=sorted({str(p.dtype) for p in model.parameters()}),
        load_s=runtime.model_load_s,
        first_ms=first,
        peak_mib=peak,
        invalid_actions=int((~finite).sum()),
        errors=errors,
        summary_ms={k: asdict(summarize_series(v)) for k, v in samples.items()},
        samples_ms=samples,
    )
    print(name, result["summary_ms"]["policy"], "invalid", result["invalid_actions"])
    (args.out / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
