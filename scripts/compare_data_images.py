"""比较真机 LeRobot 数据集中正反向示范的双相机平均图像。

在仓库根目录运行 ``pixi run python scripts/compare_data_images.py``。
修改 ``DATASET_ROOT`` 可切换本地数据集，修改 ``STRIDE`` 可按固定帧间隔抽样。
数据集需提供全局和腕部两路 640×480 RGB 图像，以及 ``task.direction`` 标签
（0 为正向，1 为反向）。每帧在所属方向组内等权参与像素均值计算。

脚本将两组均值图、绝对差值图、带符号差值图和拼接总览写入
``mean_compare_out/<数据集名>/``，并输出方向帧数及归一化像素差异指标。
结果可用于排查方向标签是否与视角、亮度或画面内容相关。差值基于整组均值，
解读时需要考虑两组样本的场景构成及相机视角。
"""

from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image
from torch.utils.data import DataLoader, Subset

DATASET_ROOT = Path("datasets/real/elfin_welding_pipe_top")
OUT_DIR = Path("./mean_compare_out") / DATASET_ROOT.stem
OUT_DIR.mkdir(parents=True, exist_ok=True)

CAMERA_KEYS = ["observation.images.global", "observation.images.wrist"]
# 每批解码帧数和 DataLoader worker 数，可按本机可用内存和 CPU 调整。
BATCH_SIZE = 64
NUM_WORKERS = 8
STRIDE = 1  # 1 使用全部帧，5 表示每隔 5 帧取一帧。

# 按原始帧顺序读取，保证固定间隔抽样可复现。
dataset = LeRobotDataset(
    repo_id="local/elfin_welding",
    root=DATASET_ROOT,
)
target_ds = Subset(dataset, range(0, len(dataset), STRIDE)) if STRIDE > 1 else dataset
loader = DataLoader(
    target_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
)

# 按相机和方向分别累加 CHW 图像，使用 float64 减少长序列求和误差。
sums = {
    cam: {
        0: np.zeros((3, 480, 640), dtype=np.float64),
        1: np.zeros((3, 480, 640), dtype=np.float64),
    }
    for cam in CAMERA_KEYS
}
counts = {0: 0, 1: 0}

# 每批按方向标签分组，并分别累计两组的图像和帧数。
for batch in loader:
    dirs = batch["task.direction"].view(-1)
    mask0 = dirs == 0
    mask1 = dirs == 1
    n0 = int(mask0.sum().item())
    n1 = int(mask1.sum().item())
    counts[0] += n0
    counts[1] += n1

    for cam in CAMERA_KEYS:
        imgs = batch[cam]  # [B, 3, 480, 640], float32, [0, 1]
        if n0 > 0:
            sums[cam][0] += imgs[mask0].sum(dim=0, dtype=torch.float64).numpy()
        if n1 > 0:
            sums[cam][1] += imgs[mask1].sum(dim=0, dtype=torch.float64).numpy()

print(f"统计帧数 -> direction=0: {counts[0]} 帧, direction=1: {counts[1]} 帧")


def to_uint8(img_float: np.ndarray) -> np.ndarray:
    """将归一化图像从 [0, 1] 转为 PNG 使用的 8 位像素值。

    Args:
        img_float: 浮点图像，超出显示范围的值会先裁剪。

    Returns:
        与输入形状相同的 uint8 图像。
    """
    return (np.clip(img_float, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def make_signed_diff_rgb(diff_gray: np.ndarray) -> np.ndarray:
    """按当前相机的最大绝对差缩放，并将差值映射为红白蓝图。

    Args:
        diff_gray: 反向组均值减去正向组均值，再沿 RGB 通道取平均的差值。

    Returns:
        uint8 RGB 图像，红色表示反向组更亮，蓝色表示正向组更亮，白色表示差值为零。
    """
    vmax = max(float(np.abs(diff_gray).max()), 1e-6)
    norm = diff_gray / vmax  # [-1, 1]
    pos = np.clip(norm, 0.0, 1.0)
    neg = np.clip(-norm, 0.0, 1.0)
    rgb = np.stack([1.0 - neg, 1.0 - pos - neg, 1.0 - pos], axis=-1)
    return to_uint8(rgb)


# 将 CHW 均值图转换为 HWC，再计算差异并保存。
sep = np.full((480, 6, 3), 200, dtype=np.uint8)  # 6px 灰色分隔条

for cam in CAMERA_KEYS:
    if counts[0] == 0 or counts[1] == 0:
        raise ValueError(f"direction=0 ({counts[0]}) 或 direction=1 ({counts[1]}) 帧数为 0")

    m0 = np.transpose(sums[cam][0] / counts[0], (1, 2, 0))  # [480, 640, 3]
    m1 = np.transpose(sums[cam][1] / counts[1], (1, 2, 0))

    abs_diff = np.abs(m1 - m0)
    # MAE、RMSE 按所有像素及 RGB 通道统计，单位为归一化像素值。
    mae = abs_diff.mean()
    rmse = np.sqrt(((m1 - m0) ** 2).mean())

    # RGB 绝对差先按通道取均值。MaxAbsDiff 取该图最大值，显示时再拉伸到 [0, 1]。
    abs_gray = abs_diff.mean(axis=-1)
    abs_vis = to_uint8(
        np.repeat((abs_gray / max(float(abs_gray.max()), 1e-6))[..., None], 3, axis=-1)
    )

    # 带符号差值显示明暗变化的方向，两个相机分别使用各自的色阶。
    signed_vis = make_signed_diff_rgb((m1 - m0).mean(axis=-1))

    img0 = to_uint8(m0)
    img1 = to_uint8(m1)

    short_name = cam.split(".")[-1]  # global / wrist
    Image.fromarray(img0).save(OUT_DIR / f"{short_name}_dir0_mean.png")
    Image.fromarray(img1).save(OUT_DIR / f"{short_name}_dir1_mean.png")
    Image.fromarray(abs_vis).save(OUT_DIR / f"{short_name}_abs_diff.png")
    Image.fromarray(signed_vis).save(OUT_DIR / f"{short_name}_signed_diff.png")

    # 横向拼成一张总览图：[dir0均值 | dir1均值 | 绝对差异 | 红蓝带符号差异]
    grid = np.concatenate([img0, sep, img1, sep, abs_vis, sep, signed_vis], axis=1)
    Image.fromarray(grid).save(OUT_DIR / f"{short_name}_comparison.png")

    print(
        f"[{cam}] MAE={mae:.4f}, RMSE={rmse:.4f}, MaxAbsDiff={abs_gray.max():.4f} "
        f"-> 已保存至 {OUT_DIR / f'{short_name}_comparison.png'}"
    )
