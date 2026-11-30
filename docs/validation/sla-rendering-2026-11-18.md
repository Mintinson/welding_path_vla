# SLA 部署花屏修复，2026-11-18

## 原因与修改

`outputs/deploy/sla_curve_plate_a100/2026-11-18-00-40/curve_plate/episode_000000`
的双相机视频包含阴影区域的方块花屏。原始 MP4 各 1368 帧均可完整解码。
真实 SLA rollout 中保存的编码前 PNG 已经有同样花屏；编码前后平均像素差小于 1.5/255，
不是 MP4 解码失败，也不是 H.264 参数导致。

SLA 部署原先设置 `CUDA_VISIBLE_DEVICES=0`。robosuite 1.5.1 的
`create_initialized_egl_device_display` 优先读取 `MUJOCO_EGL_DEVICE_ID`，其次读取
`CUDA_VISIBLE_DEVICES`，因此原先配置的 `render_gpu_device_id=1` 被覆盖，EGL 实际选择 GPU0。
本机在真实 SLA 推理与 EGL 共用 GPU0 时复现阴影污染；简单 JAX 矩阵乘法不触发。
关闭阴影可消除方块，但本次修复保留原始光照、阴影、图像尺寸及 H.264 参数。
对照实验中，将 EGL 指向 GPU1 后花屏消失。未进一步归因到驱动内部实现。

修改 `SLAPipeline.deploy_simulation`：不再限制整个进程的 CUDA 可见设备，
JAX 继续由 `policy.device` 选卡；按相机配置显式设置 EGL 设备，尊重调用方已有 EGL 覆盖。
没有安装或升级 CUDA、编解码器及其他依赖。

## 回归与实际入口验收

```zsh
SLA_RENDER_CHECKPOINT=/root/.cache/welding_path_vla/outputs/sla_curve_plate_a100/30000 \
  zsh scripts/sla_env.zsh -m pytest -q tests/test_sla_rendering.py
```

- 修复前，真实推理后静止腕部图像 MAE 为 5.5087/255，像素不变性断言失败。
- 修复后，三个设备选择测试和一个真实权重双卡测试全部通过；两次连续观测的双相机
  MAE 均小于 0.1/255。真实测试使用原始阴影，不依赖视频编码器。
- 公共视频录制相关的三个现有测试通过，修改文件的 Ruff 检查通过。
- 实际 `deploy_simulation_policy.py` 入口完成一个固定场景的 64 步闭环测试；
  两个视频均为 65 帧，完整解码，抽查双视角未见原先方块。这只是渲染链路验收。
- 详细日志、前后截图和视频校验位于 `outputs/validation/sla_render_fix/`。

## 已有视频修复

增加 `scripts/rerender_simulation_rollout.py`，读取 episode 保存的 `config.json`、
`summary.json`、`rollout.npz` 及固定 scene bank，按执行前关节状态重建相机帧，
恢复焊缝颜色更新并追加原终态帧。脚本只写新目录，不覆盖原始视频。

已将上述 episode 的两段视频重建、完整解码验证后放回原路径。分辨率 640×480、
帧率 30、帧数 1368 均保持一致。旧视频保存在 episode 内 `video_before_gpu_fix/`。
轨迹、动作、summary 和评价指标未变。

同一关节状态第 100 帧，相对独立重建原图的平均绝对像素差：

| 相机 | 修复前 | 修复后 |
| --- | ---: | ---: |
| global | 3.411 | 1.279 |
| wrist | 9.753 | 1.263 |

修复后差异主要来自 H.264 有损编码。文件 SHA256、完整帧数与格式核对记录在
`outputs/validation/sla_render_fix/video_verification.json`。

旧 rollout 的策略输入也受到花屏影响，重建视频不能重新评估策略能力。
需要用修复后的部署入口重新运行正式场景评价；不需要重新训练或重新下载权重。
