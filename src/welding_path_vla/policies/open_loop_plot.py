"""开环推理 3D 轨迹与逐帧误差可视化。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def set_equal_3d_limits(axes: Any, points_mm: np.ndarray) -> None:
    """将 3D 坐标轴设置为等比例立方包围盒，避免圆弧与焊缝轨迹被拉伸失真。

    Args:
        axes: Matplotlib 3D 坐标轴对象。
        points_mm: 合并后的所有轨迹点，形状为 ``[N, 3]``，单位为毫米。
    """
    mins = np.min(points_mm, axis=0)
    maxs = np.max(points_mm, axis=0)
    center = 0.5 * (mins + maxs)
    # 至少保留 10 mm 半跨度，防止静止轨迹导致坐标轴退化。
    half_span = max(float(np.max(maxs - mins)) * 0.55, 10.0)
    axes.set_xlim(center[0] - half_span, center[0] + half_span)
    axes.set_ylim(center[1] - half_span, center[1] + half_span)
    axes.set_zlim(center[2] - half_span, center[2] + half_span)
    axes.set_box_aspect((1.0, 1.0, 1.0))


def plot_open_loop_trajectory(
    trajectory: dict[str, np.ndarray],
    episode_index: int,
    mode: str,
    stride: int,
    pos_error_mean_mm: float,
    pos_error_max_mm: float,
    boundary_jump_max_mm: float,
    save_path: Path | None = None,
) -> Any:
    """绘制数据集真值轨迹与模型预测轨迹的 3D 对比图及逐帧误差曲线。

    左侧为主 3D TCP 轨迹视图（含起终点与换块点标记），右侧为分轴 XYZ 曲线与位置误差曲线。
    当提供 ``save_path`` 时直接保存 PNG 并关闭画布；为 ``None`` 时保留画布供交互弹窗显示。

    Args:
        trajectory: 单条 episode 的开环轨迹数组字典，包含 ``gt_actions``、``pred_actions`` 等键。
        episode_index: 当前 episode 编号。
        mode: 推理模式（``sync`` 或 ``rtc``）。
        stride: 每次重新输入观测的步长。
        pos_error_mean_mm: 全程平均位置误差（毫米）。
        pos_error_max_mm: 全程最大位置误差（毫米）。
        boundary_jump_max_mm: 换块边界最大位置跳变（毫米）。
        save_path: 可选图片保存路径；为 ``None`` 时不写盘且不关闭画布。

    Returns:
        Matplotlib ``Figure`` 对象；若已保存并关闭则返回该关闭后的对象。
    """
    import matplotlib

    if save_path is not None and not matplotlib.get_backend().lower().startswith("agg"):
        # 仅写盘保存时优先使用非交互后端，确保无显示环境也可正常渲染。
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gt_xyz_mm = np.asarray(trajectory["gt_actions"], dtype=np.float64)[:, :3] * 1000.0
    pred_xyz_mm = np.asarray(trajectory["pred_actions"], dtype=np.float64)[:, :3] * 1000.0
    frames = np.asarray(trajectory["frame_indices"], dtype=np.int64)
    pos_error_mm = np.asarray(trajectory["pos_error_mm"], dtype=np.float64)
    switches = np.asarray(trajectory["switch_indices"], dtype=np.int64)
    valid_switches = switches[(switches > 0) & (switches < len(pred_xyz_mm))]

    figure = plt.figure(figsize=(14.0, 6.8), constrained_layout=True)
    grid = figure.add_gridspec(2, 2, width_ratios=[1.35, 1.0])

    # 左侧：3D 世界系 TCP 轨迹对比（数据集真值 vs 模型预测）。
    ax_3d = figure.add_subplot(grid[:, 0], projection="3d")
    ax_3d.plot(
        gt_xyz_mm[:, 0],
        gt_xyz_mm[:, 1],
        gt_xyz_mm[:, 2],
        color="#1f77b4",
        linewidth=2.2,
        label="Dataset GT",
    )
    ax_3d.plot(
        pred_xyz_mm[:, 0],
        pred_xyz_mm[:, 1],
        pred_xyz_mm[:, 2],
        color="#e6550d",
        linewidth=1.6,
        alpha=0.92,
        label="Model Pred",
    )
    if valid_switches.size:
        ax_3d.scatter(
            pred_xyz_mm[valid_switches, 0],
            pred_xyz_mm[valid_switches, 1],
            pred_xyz_mm[valid_switches, 2],
            color="#d62728",
            s=14,
            alpha=0.75,
            label="Chunk Switch",
        )
    ax_3d.scatter(
        gt_xyz_mm[0, 0],
        gt_xyz_mm[0, 1],
        gt_xyz_mm[0, 2],
        color="#2ca02c",
        marker="o",
        s=55,
        label="Start",
    )
    ax_3d.scatter(
        gt_xyz_mm[-1, 0],
        gt_xyz_mm[-1, 1],
        gt_xyz_mm[-1, 2],
        color="#111111",
        marker="s",
        s=45,
        label="GT End",
    )
    set_equal_3d_limits(ax_3d, np.vstack((gt_xyz_mm, pred_xyz_mm)))
    ax_3d.set_xlabel("X (mm)")
    ax_3d.set_ylabel("Y (mm)")
    ax_3d.set_zlabel("Z (mm)")
    ax_3d.set_title("3D TCP Trajectory (World Frame)")
    ax_3d.legend(loc="upper right", fontsize=8.5)

    # 右上：X / Y / Z 三轴随帧号对比，便于定位单轴偏置或反向漂移。
    ax_xyz = figure.add_subplot(grid[0, 1])
    axis_specs = (("X", "#1f77b4"), ("Y", "#2ca02c"), ("Z", "#9467bd"))
    for axis_index, (axis_name, color) in enumerate(axis_specs):
        ax_xyz.plot(
            frames,
            gt_xyz_mm[:, axis_index],
            color=color,
            linewidth=1.5,
            alpha=0.7,
            label=f"GT {axis_name}",
        )
        ax_xyz.plot(
            frames,
            pred_xyz_mm[:, axis_index],
            color=color,
            linewidth=1.3,
            linestyle="--",
            label=f"Pred {axis_name}",
        )
    ax_xyz.set_ylabel("Position (mm)")
    ax_xyz.set_title("World XYZ: Dataset GT vs Model Pred")
    ax_xyz.grid(True, alpha=0.3)
    ax_xyz.legend(ncol=3, fontsize=7.5, loc="best")

    # 右下：逐帧位置误差与换块边界，便于观察块内漂移和换块跳变。
    ax_err = figure.add_subplot(grid[1, 1], sharex=ax_xyz)
    ax_err.plot(frames, pos_error_mm, color="#d62728", linewidth=1.4, label="Position Error")
    for switch in valid_switches:
        ax_err.axvline(int(frames[switch]), color="#888888", linewidth=0.5, alpha=0.25)
    ax_err.set_xlabel("Frame Index")
    ax_err.set_ylabel("Error (mm)")
    ax_err.set_title("Position Error Over Frames (gray lines = chunk switches)")
    ax_err.grid(True, alpha=0.3)
    ax_err.legend(loc="upper right", fontsize=8.5)

    figure.suptitle(
        f"Episode {episode_index} | mode={mode}, stride={stride} | "
        f"pos mean={pos_error_mean_mm:.2f} mm, max={pos_error_max_mm:.2f} mm | "
        f"boundary max={boundary_jump_max_mm:.2f} mm",
        fontsize=11,
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(save_path, dpi=180)
        plt.close(figure)
    return figure


def show_open_loop_plots() -> None:
    """阻塞显示已创建的交互式 3D 轨迹窗口，用于未指定输出目录的场景。"""
    import matplotlib.pyplot as plt

    plt.show()


__all__ = ["plot_open_loop_trajectory", "set_equal_3d_limits", "show_open_loop_plots"]
