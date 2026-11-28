# 数据采集与训练工作流

本文描述当前推荐链路：仿真原始 episode → 质量验证 → LeRobot Dataset v3 → 策略训练 →
离线评估或闭环部署。本文侧重实际操作；几何专家、逐步时间对齐、raw 字段和 LeRobot 文件结构见
[仿真数据采集原理与格式](data-collection.md)，命令入口和配置覆盖规则见
[脚本入口与配置规则](script-entrypoints.md)。

## 1. 数据分层

项目把原始事实、训练表示和模型输出分开：

```text
robosuite / 真机
  → 原始 episode（绝对状态、绝对命令、视频、任务与质量信息）
  → LeRobot Dataset（视频 feature、13D state、9D absolute EE target）
  → relative-action processor（以当前 TCP 为共享锚点）
  → policy（预测短时 relative action chunk）
  → postprocessor（恢复世界系 absolute EE target）
  → 安全门、IK 与控制器
```

原始 episode 是唯一事实源，不绑定某个策略或动作块长度。一个目录包含：

```text
episode_000000/
├── metadata.json      # seed、任务参数、完整配置、质量状态和坐标约定
├── trajectory.npz     # 状态、参考轨迹、命令、执行结果和诊断信号
├── global.mp4         # 640×480、30 FPS、H.264
└── wrist.mp4          # 640×480、30 FPS、H.264
```

当前时间尺度为 600 Hz MuJoCo 物理、120 Hz IK/位置控制和 30 Hz 策略观测。原始视频、
关节状态与 TCP 状态按策略频率同步；需要研究底层控制动态时，应另建高频控制流，不重复写图像。
各数组的形状、单位及 `N` 条动作与 `N+1` 个状态的对应关系见
[原始 episode 保存了什么](data-collection.md#4-原始-episode-保存了什么)。

## 2. 任务随机化与质量门

初始化顺序为：采样成组任务参数 → 随机化工件 → 求解 staging → 随机化关节和 TCP →
预检完整参考轨迹 → 执行并验证。不可达、跳解、限位或预检碰撞会触发重采样，不进入正式录制。

任务方向、姿态、速度、圆弧参数和曲线参数默认每
`randomization.task_group_size=10` 个全局 episode 编号变化一次，并按字段精度取整。工件位姿、
初始关节、TCP 偏移和恢复扰动仍逐条变化。英文 `task.instruction` 在同一任务内保持固定；具体
速度、方向和几何变化写入 `task_parameters`，避免语言标签随样本产生无意义的细碎变化。

### 2.1 结构化参数与运行时 Prompt

LeRobot 数据集不复制每条样本的长自然语言。它保存稳定的 `task`，并把 raw
`task_parameters` 中模型需要的部分映射为：

```text
task.direction   int64 [1]   0=forward, 1=reverse
task.parameters  float32 [4] welding_speed_mps, work_angle_deg,
                              travel_angle_deg, tool_roll_deg
```

公共 `WeldingPromptBuilder` 在 batch 已建立、各 VLM 的 chat template 或 tokenizer 尚未运行时
拼接文本，因此不依赖 SmolVLM、Qwen 或 PaliGemma。默认完整文本包含方向、焊接速度、工作角、
行走角和工具滚转角。字段选择位于 `policy.welding_prompt_fields`；设置为空列表可得到只使用原始
任务文本的对照实验。未选中的结构化字段不会进入 prompt，数据集本身不需要重新导出。

训练保存的 `policy_preprocessor.json` 会记录 builder 和字段列表。离线评估及部署必须加载同一
checkpoint processor；旧 checkpoint 没有 builder，仍保持旧任务文本语义。

当前任务及数据目录见[工件与焊缝任务](simulation/workpieces.md)。调整随机性时遵循两条规则：

1. 先保证完整轨迹可达、无碰撞，再扩大范围；
2. 一次只扩大一类因素，持续监测拒绝率、IK 残差和关节覆盖。

执行后的 episode 只有满足进度、横向误差、姿态、IK 和碰撞条件才标记为
`valid_success` 或 `valid_recovery`。`quality.failure_reasons` 和 `collision_pairs` 保留具体原因，
不能用视频观感替代结构化碰撞判定。

## 3. 仿真采集

先以单 worker 检查场景和一小批数据：

```bash
pixi install
pixi run sim-view --config_path=configs/default.yaml
pixi run sim-collect \
  --config_path=configs/default.yaml \
  --collection.episodes=5 \
  --collection.workers=1
pixi run data-validate \
  --config_path=configs/default.yaml \
  --collection.dataset_root=datasets/weldpath_raw_v2
```

回放一条数据：

```bash
pixi run sim-replay \
  --episode=datasets/weldpath_raw_v2/episodes/episode_000000
```

确认机器人外观、双相机、焊枪姿态、进度和碰撞信号后再并行采集：

```bash
pixi run sim-collect \
  --config_path=configs/curve_plate.yaml \
  --collection.episodes=500 \
  --collection.workers=4
```

每个 worker 独立持有 MuJoCo、EGL 和视频编码器。增加 worker 会同时提高 GPU 渲染、CPU 编码
和内存压力；从 2 开始测量吞吐，出现显存不足或驱动不稳定时退回 1。交互式采集自动使用单进程。

无头采集默认使用 `camera.offscreen_backend: egl`。若目标机器没有可用 EGL，可在确认 X11
会话存在后临时使用 `MUJOCO_GL=glfw`；OSMesa 需要系统软件渲染库。服务器部署前应先用
`sim-view` 或单 episode 验证图形后端。

## 4. 动作表示

状态向量固定为：

```text
[joint_1 … joint_6, tcp_x, tcp_y, tcp_z, tcp_qw, tcp_qx, tcp_qy, tcp_qz]
```

动作固定为 9D 末端目标：三维位置加旋转矩阵前两行的 rotation-6D。原始数据和 LeRobot
Parquet 保存世界系 absolute EE target；训练 preprocessor 在归一化之前把一个 future chunk
统一变换到预测时刻的 TCP 局部坐标系。块内所有目标共享同一个锚点，不是逐步 delta。

完整的帧映射、Parquet schema、视频 shard 和 relative-action 公式见
[LeRobot Dataset 保存了什么](data-collection.md#6-lerobot-dataset-保存了什么)。

策略输出 relative action；postprocessor 使用同一次观测缓存的 TCP 锚点恢复世界系目标，
再交给安全门和 IK。动作统计也在 relative 空间计算，因此不能用旧 absolute/delta 数据集的
`meta/stats.json` 训练当前 checkpoint。

需要在研究代码中直接构造动作块时使用：

```python
from welding_path_vla.dataset.actions import build_relative_actions
from welding_path_vla.dataset.raw_schema import EpisodeReader

episode = EpisodeReader("datasets/weldpath_raw_v2/episodes/episode_000000")
chunk = build_relative_actions(
    episode,
    frame_index=100,
    horizon=30,
    stride=1,
    source="safe_command",
)
actions = chunk.values       # (30, 9)
valid_mask = chunk.valid_mask
```

尾部填充必须由 `valid_mask` 屏蔽。默认标签源 `safe_command` 表示经过 IK 和速度约束后真正
发送给控制器的目标；`reference` 只用于几何专家消融，`executed` 适合没有显式命令的示教数据。

## 5. 导出 LeRobot Dataset

新建一个视频数据集：

```bash
pixi install
pixi run export-lerobot \
  --config_path=configs/smolvla.yaml \
  --dataset_glob='datasets/*_raw_v2' \
  --output=datasets/weldpath_lerobot_relative_v1 \
  --repo_id=USER/weldpath_relative_v1
```

默认只保存视频 feature，不保留逐帧图片。LeRobot 使用 AV1、`yuv420p`、CRF 30、preset 12；
双相机由两个编码线程并行处理，但多个 raw 数据源顺序追加，避免多个 writer 竞争 metadata。
默认流式编码直接完成“raw MP4 解码帧 → AV1 MP4”，不会执行临时 PNG 的写入和读取；每路相机
最多排队 30 帧，每路编码器使用 4 个线程。终端只显示数据集、episode 和帧进度，隐藏 Hugging
Face `Map` 进度及 SVT 初始化信息。可用以下参数调节：

- `lerobot_export.parallel_video_encoding`：关闭流式模式时，并行编码双相机；
- `lerobot_export.encoder_queue_maxsize`：每路编码器最大排队帧数，默认 30；
- `lerobot_export.encoder_threads`：每个编码器线程数；
- `lerobot_export.streaming_encoding=false`：仅在编码兼容问题时退回较慢的临时 PNG 流程；
- `lerobot_export.save_images=true`：改为图片 feature，不生成视频 feature。
- `lerobot_export.video_codec=h264`：愿意降低画质换取速度时改用 H.264 编码。

不要用外层 episode 多进程同时写一个 LeRobot 目标。内存紧张时先减小编码队列或编码线程数；
`collection.workers` 只影响仿真采集，不影响数据导出。

### 5.1 为旧数据补录焊缝状态

旧 raw 仿真数据已经保存完整配置、工件位姿和逐帧关节/TCP 状态，因此无需重新运行专家或物理控制，
可以只恢复每帧场景并重新渲染双相机视频：

```bash
pixi run rerender-dataset \
  --dataset=datasets/weldpath_trihedral_vertical_raw_v2
```

脚本先在 episode 内的临时目录录制并校验两路视频帧数，成功后才替换 `global.mp4` 和
`wrist.mp4`；`trajectory.npz`、`metadata.json`、初始姿态、状态和动作均不写入。

LeRobot 数据必须能找到 manifest 中对应的 raw 唯一事实源：

```bash
pixi run rerender-dataset \
  --dataset=datasets/weldpath_lerobot_relative_v1 \
  --raw_dataset_glob='datasets/*_raw_v2'
```

该模式先同步重渲染涉及的 raw episode，再在同一磁盘的临时目录重建 LeRobot 视觉数据。替换前会
逐列验证 `observation.state`、`action`、时间戳、frame/episode/index 和任务映射完全相等；验证失败
时保留原 LeRobot 数据集。默认成功后删除旧目录，也可加 `--keep_backup=true` 保留
`<dataset>_before_rerender`。运行前必须结束该数据集上的采集、导出或训练写入进程。

按原始 episode 编号选择闭区间：

```bash
pixi run export-lerobot \
  --config_path=configs/smolvla.yaml \
  --dataset=datasets/weldpath_raw_v2 \
  --output=datasets/weldpath_lerobot_relative_v1 \
  --lerobot_export.start_episode=100 \
  --lerobot_export.end_episode=199
```

原始数据增加后增量追加：

```bash
pixi run export-lerobot \
  --config_path=configs/smolvla.yaml \
  --dataset_glob='datasets/*_raw_v2' \
  --output=datasets/weldpath_lerobot_relative_v1 \
  --lerobot_export.incremental=true
```

`meta/welding_path_vla_export.json` 记录源目录、已导出 episode 和动作契约；重复源 episode 会跳过。
同一目标不得混用图片/视频 schema、动作 horizon 或 stride。

## 6. Hugging Face Dataset Hub

令牌保存在 Hugging Face 凭据库，不写入 YAML：

```bash
pixi run hf auth whoami
pixi run hf auth login
```

转换完成后自动上传：

```bash
HF_XET_HIGH_PERFORMANCE=1 pixi run export-lerobot \
  --config_path=configs/smolvla.yaml \
  --dataset_glob='datasets/*_raw_v2' \
  --output=/path/to/weldpath_lerobot_relative_v1 \
  --repo_id=mintinson/weldpath_relative_v1 \
  --lerobot_export.push_to_hub=true
```

上传发生在数据集 `finalize()` 之后，不是边转换边发布；否则 Parquet footer、视频索引和 metadata
尚不完整。网络中断但本地转换已完成时，只重新上传现有目录：

```bash
HF_XET_HIGH_PERFORMANCE=1 pixi run upload-lerobot \
  --dataset=/run/media/mintinson/DataDiskD/welding_path_vla/lerobot/weldpath_relative_v1 \
  --repo_id=mintinson/weldpath_relative_v1
```

重复执行上传会复用 Hub/Xet 已有文件，不重新转换 raw episode。不要使用 `sudo`：它会改变 PATH、
文件所有者和 Hugging Face 凭据。目录权限有问题时只修正专用数据目录的所有者。

## 7. 训练、恢复与评估

所有 LeRobot 策略共用相同入口。先检查数据和最终训练计划：

```bash
pixi install
pixi run policy-data-check --config_path=configs/smolvla.yaml
pixi run train-policy \
  --config_path=configs/smolvla.yaml \
  --dry_run=true
pixi run train-policy \
  --config_path=configs/smolvla.yaml \
  --training.resume=false
```

使用 LeRobot 原生 episode 子集训练单一任务：

```bash
pixi run lerobot-info --config_path=configs/smolvla.yaml
pixi run train-policy \
  --config_path=configs/smolvla.yaml \
  --training.include_tasks='["pipe_top"]'
```

`training.include_tasks` 与 `training.exclude_tasks` 只接受 `configs/tasks` 下的任务 ID，例如
`curve_plate`、`l_joint` 和 `pipe_top`。
筛选先转换为 LeRobot `DatasetConfig.episodes`，再由官方 factory 对所选 episode 建立
train/eval 划分；训练集的状态与 relative EE action 统计也会按筛选结果重算。

### 7.1 CPU / GPU 图像增强

保留 LeRobot 0.6.0，不需要更新依赖。`training.image_aug` 是总开关；
`training.image_aug_backend` 默认为 `dataloader`，沿用原来的 CPU worker 增强。
通过项目训练入口开启 GPU 后端：

```bash
pixi run --as-is train-policy \
  --config_path=configs/traj_vla_qwen_a100.yaml \
  --training.image_aug=true \
  --training.image_aug_backend=gpu \
  --training.image_aug_gpu_chunk_size=8
```

也可以在项目 YAML 的 `training` 中设置这些字段。增强仍只包含亮度、对比度、
饱和度和色相，范围与现有 CPU 配置相同；不加入平移、旋转或裁剪。GPU 后端关闭
DataLoader 增强，在训练 batch 进入原有 processor 前执行。留出集评估和部署不增强，
checkpoint 的 policy processor 不包含随机增强步骤。这些选项属于项目入口，不能直接
传给 LeRobot 0.6 的 `lerobot-train`。

每个样本独立采样，同一相机的历史帧共享颜色参数；全局和腕部相机独立采样，与现有
CPU 路径一致，不代表模拟了共享的物理光照。腕部全图与 ROI 来自同一次原图增强，
避免独立扰动两份输入。GPU 在 float32 中完成全部增强后才对 uint8 取整，与旧 CPU
逐算子取整的结果可能略有差异，因此 CPU/GPU 消融不应要求逐像素一致。

`image_aug_gpu_compile` 默认为 `false`，确认训练正常后可设为 `true`；首次调用有编译
开销，图像形状或块大小变化可能重新编译。`image_aug_gpu_chunk_size` 默认 32，显存有限
时可降到 8 或 4，`null` 表示整批计算。分块不改变同一种子的增强结果，但整批输入、
输出的显存占用仍然存在。增强在 Accelerate 为当前 rank 选择的设备执行；CPU 训练也可
用相同批量实现调试，只有 CUDA 设备才会在 GPU 上计算。

GPU 模式将参数、种子规则、相机键和起始 step 记录到
`<training.output_dir>/image_augmentation.json`，dry-run 也会显示后端、编译和分块设置。
随机数生成器独立于模型，按 `(seed + global_step * world_size + rank) % 2**63` 采样。
恢复时从 checkpoint step 继续；在设备、样本、batch、world size、种子和增强设置相同的
条件下，增强与连续训练一致。恢复仍以本次传入的项目 YAML/CLI 为准，不会从 sidecar
自动覆盖设置；sidecar 更新为本次运行的配置。CPU/GPU 的速度、显存和闭环效果需要分别测量。

本机 ACT 的 24 组训练及独立算子测试见
[GPU 增强性能实测](act-gpu-augmentation-benchmark-2026-11-12.md)。当前 batch=2、4 workers
下吞吐基本不变，主要收益是减少 CPU 开销；workers=0 时加速更明显。

### 7.2 按轨迹阶段重采样

新导出的 LeRobot 数据集会在每次 `export-lerobot` / `export_lerobot_many` 完成一个 source 后，自动
写入 `meta/phase_index.npz`，并在 `meta/welding_path_vla_export.json` 记录其编码方式。该 sidecar
按 LeRobot 全局 frame index 保存 `approach=0`、`track=1`、`retreat=2`，不会改变 Parquet feature
schema。

对于本功能加入前已经存在、但还没有 phase sidecar 的旧数据集，可根据导出 manifest 补建：

```bash
pixi run python scripts/build_phase_index.py \
  --dataset-root datasets/lerobot/weldpath_lerobot_relative_v3 \
  --raw-root datasets/raw_v3 \
  --output datasets/lerobot/weldpath_lerobot_relative_v3/meta/phase_index.npz
```

所有模型都通过公共训练入口使用同一个采样器，默认关闭，不需要修改各模型配置。确认 sidecar
完整后，在任意模型配置或命令行打开：

```bash
pixi run train-policy \
  --config_path=configs/xvla_a100.yaml \
  --training.phase_sampling.enabled=true \
  --training.phase_sampling.index_path=datasets/lerobot/weldpath_lerobot_relative_v3/meta/phase_index.npz
```

默认每个 epoch 按 `approach/track/retreat = 0.40/0.50/0.10` 重采样。`track_threshold=0.50`
表示 future action chunk 中至少一半属于 track 才归入 track bucket；这比只看当前帧更符合动作块
训练。可通过 `approach_ratio`、`track_ratio`、`retreat_ratio` 和 `track_threshold` 调整。该功能
只改变训练 sampler，不修改原始数据、视频、动作标签或评估采样；启用后仍应重新运行
`policy-data-check`，确认筛选任务与 sidecar 属于同一个数据集版本。

训练日志写入 `<training.output_dir>/train.log`；W&B 默认以 offline 模式写入同目录的 `wandb/`。
联网后使用 `wandb sync` 上传。训练中断后保持原 `training.output_dir`：

```bash
pixi run train-policy \
  --config_path=configs/smolvla.yaml \
  --training.resume=true
```

`training.steps` 是结束时的总 optimizer step，不是本次追加量。只加载权重、但不恢复 optimizer、
scheduler 和全局 step 时，使用 `policy.checkpoint` 并指定新的输出目录。

双 A100 使用对应的 `_a100.yaml` 和 DDP 入口：

```bash
pixi run train-policy-2gpu \
  --config_path=configs/trajectory_vla_a100.yaml
```

batch、step 和数据遍历量的计算见[训练规模指南](training-scale-guide.md)。模型特有设置见
[ACT](act-pipeline.md)、[SmolVLA](smolvla-pipeline.md)、[π0 / π0.5](pi-pipeline.md)和
[Trajectory-VLA](trajectory-vla.md)。

离线评估只衡量留出数据拟合，不等价于闭环成功率：

```bash
pixi run policy-evaluate \
  --config_path=configs/smolvla.yaml \
  --policy.checkpoint=CHECKPOINT
```

SmolVLA、π0、π0.5 和 Trajectory-VLA 的闭环任务使用
`configs/deploy/{policy}_{task}.yaml`；ACT 与 Traj-VLA-Qwen 当前使用策略组合入口和命令行
checkpoint。所有 rollout 都应结合[统一评估规范](evaluation.md)解释 `summary.json`。

## 8. 数据规模快照与扩展顺序

2026-08-10 的本地 LeRobot 数据集快照为 4,250 个 episode、4,096,853 帧、15 个 task index；
按当前 10% episode 留出规则，训练划分为 3,674,023 帧。该数字只用于复现实验配置，数据增加后
应重新运行 `policy-data-check`，不要继续照抄旧 step。

扩大多样性时建议依次加入：

1. 工件和焊缝几何、执行方向与焊缝长度；
2. 机器人初态与工件位姿；
3. 速度、工作角、行走角和滚转角；
4. 可恢复的轨迹扰动；
5. 光照、材质、背景和小范围相机误差；
6. 经实测约束的 TCP、关节零偏、延迟和摩擦；
7. 使用同一 schema 的高质量真机数据。

训练、验证和测试必须按 episode / scene seed 划分，不能按帧随机拆分。每次扩大采集前至少检查：

- 有效 episode 数和失败原因分布；
- 碰撞对、IK 残差、关节限位与初态覆盖；
- 全局相机包含机器人和工件，腕部相机没有结构性遮挡；
- `reference`、`safe_command` 和 `executed` 的差异符合控制链；
- 动作 source、frame、rotation、horizon 和 stride 已写入实验配置。
