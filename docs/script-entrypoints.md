# 脚本入口与配置规则

所有人工执行的入口位于仓库根目录 `scripts/`；`src/welding_path_vla/` 只包含可复用代码。
推荐通过 Pixi 任务运行，以避免误用系统 Python 或错误的 CUDA、TorchCodec、MuJoCo 依赖。

## Pixi 环境

项目只维护一个默认环境 `.pixi/envs/default`，包含仿真、数据处理、真机采集、GPU 训练、
策略部署及开发工具。首次执行 `pixi install`，日常执行 `pixi run TASK` 或 `pixi shell`，
无需指定 `-e`。PyTorch、TorchVision 和 TorchCodec 使用一组配套的 GPU 训练版本。

迁移时保留旧命名环境目录，确认默认环境可用后再按需删除，避免中断已有工作。
不要复制 `.pixi/` 到服务器；同步源码、`pyproject.toml` 和 `pixi.lock` 后在目标机器重新安装。

## 任务与脚本映射

| Pixi 任务 | 脚本 | 职责 |
|---|---|---|
| `sim-view` | `view_simulation.py` | 打开场景并检查机器人、工件和相机 |
| `sim-collect` | `collect_simulation_data.py` | 采集通过质量门的仿真 episode |
| `sim-replay` | `replay_episode.py` | 同步回放双相机视频 |
| `rerender-dataset` | `rerender_dataset.py` | 按旧状态原地重渲染 raw 或 LeRobot 视觉数据 |
| `data-validate` | `validate_dataset.py` | 汇总原始数据质量状态 |
| `export-lerobot` | `export_lerobot.py` | 单源或多源导出 LeRobot Dataset v3（支持 `--lerobot_export.trim_leading_idle_frames` / `trim_trailing_idle_frames` 关键帧对齐去静止段裁剪） |
| `upload-lerobot` | `upload_lerobot_dataset.py` | 上传已经完成的 LeRobot 数据集 |
| `policy-data-check` | `check_policy_data.py` | 检查数据 schema、规模和策略输入契约 |
| `record-real` | `record_real.py` → 原生 `lerobot_record.record` | 薄配置扩展，附加方向/自定义标签并被动采集完整路径 |
| `check-real-devices` | `check_real_devices.py` | 独立开关机器人和相机，短时轮询状态并预览画面 |
| `preview-real` | `preview_real.py` → 原生 `lerobot_teleoperate.teleop_loop` | 复用录制配置，只读显示机器人状态和双相机，不保存数据 |
| `prepare-real-data` | `prepare_real_dataset.py` | 校验真机数据并补齐 relative action 训练统计 |
| — | `resample_real_dataset.py` | 将已采集高频真机 LeRobot 数据集离线降频重采样（如 30 → 20 Hz）并校验格式与轨迹质量 |
| `lerobot-info` | `inspect_lerobot_dataset.py` | 按任务汇总 LeRobot episode 和帧数 |
| `train-policy` | `train_policy.py` | 单进程训练、恢复训练或命令预览 |
| `train-policy-2gpu` | `train_policy.py` | 用 Accelerate 启动两个 DDP 进程 |
| `policy-evaluate` | `evaluate_policy.py` | 在 LeRobot 留出数据上评估 checkpoint |
| `policy-sim-deploy` | `deploy_simulation_policy.py` | 在 robosuite 中执行[闭环 rollout](simulation-deployment.md)（支持 `full_cycle` / `track_handoff` 协议与 Sim-RTC 延迟） |
| — | `evaluate_sim2real_suite.py` | 单次加载模型执行[五层 Sim2Real 闭环与真机锚点评测](fixed-scene-evaluation.md)（`T0/T1/T2/T3/real_anchor`），支持在线高效录制与自动轨迹诊断图 |
| — | `visualize_rollouts.py` | 从已有 `rollout.npz` 离线高保真还原双相机预览视频（`preview.mp4` / `global+wrist`）与按任务轨迹诊断总览图（无需重新推理 VLA） |
| — | `generate_evaluation_scenes.py` | 生成 v3 分层固定场景库 `configs/evaluation_scenes_v3.json`（每任务 8 `T0` + 4 `T1`、正反 50/50、工作区与腕部可见性标注） |
| `evaluate-episode` | `evaluate.py --mode=episode` | 计算单条仿真或真机 episode 指标 |
| `evaluate-dataset` | `evaluate.py --mode=dataset` | 聚合原始数据集指标 |
| `robot-config` | `show_robot_config.py` | 输出机器人、安装外参与安全配置 |
| `policy-config` | `show_policy_config.py` | 输出策略、训练和部署配置 |

`fix_lerobot_state_names.py` 和 `fix_task_language.py` 是历史数据的一次性迁移脚本，
不属于日常 pipeline；新数据已经直接使用正确的状态名称和英文任务指令。

## 模块化 YAML

配置按职责组织：

```text
configs/
├── base.yaml                       # 频率、相机、场景、机器人、安全及公共默认值
├── tasks/                          # 工件、焊缝、任务随机化和数据目录
├── policies/                       # 策略及本机 / A100 训练参数
├── deploy/                         # checkpoint + policy + task 的部署入口
└── *.yaml                          # 常用组合入口和兼容入口
```

入口文件通过 `includes` 递归组合 YAML。相对路径以当前 YAML 所在目录为基准；合并优先级为：

```text
较早 include < 较晚 include < 入口文件本身 < 命令行覆盖
```

例如 `configs/deploy/smolvla_pipe_top.yaml` 依次组合基础配置、SmolVLA checkpoint 和
管口任务。临时改变 episode 数不需要复制配置：

```bash
pixi run policy-sim-deploy \
  --config_path=configs/deploy/smolvla_pipe_top.yaml \
  --deployment.episodes=10
```

目录默认命名为 `outputs/deploy/{checkpoint_experiment}/YYYY-MM-DD-HH-MM/{task_id}`。默认运行全部任务；只运行指定任务时传入
`--deployment.include_tasks='["curve_plate"]'`。

项目的组合层只识别 `--config_path=PATH` 形式。其他字段由 Draccus 直接解析，使用
`--section.field=value` 覆盖；布尔值显式写成 `true` 或 `false`。

## 常用调用

```bash
# 检查场景并采集 5 条小样本
pixi run sim-view --config_path=configs/default.yaml
pixi run sim-collect \
  --config_path=configs/default.yaml \
  --collection.episodes=5 \
  --collection.workers=1

# 依次采集全部任务，并输出每项成功率和初态覆盖
pixi run sim-collect-all \
  --dataset-root=datasetss \
  --episodes=10 \
  --workers=4

# 验证原始数据
pixi run data-validate \
  --config_path=configs/default.yaml \
  --collection.dataset_root=datasets/weldpath_raw_v2

# 预览训练计划，不创建正式训练
pixi run train-policy \
  --config_path=configs/smolvla.yaml \
  --dry_run=true

# 运行仓库检查
pixi run check
```

进入默认环境后可以直接执行脚本，参数语义不变：

```bash
pixi shell
python scripts/collect_simulation_data.py \
  --config_path=configs/default.yaml \
  --collection.episodes=5
```

## 包内边界

- `core/`：类型化配置、领域对象、配置组合和坐标几何；
- `simulation/models/`：Elfin5-Pro、Arena 和可替换工件；
- `simulation/tasks/`：焊缝采样、投影和局部标架；
- `simulation/`：robosuite 环境、专家轨迹和采集业务；
- `dataset/`：原始 episode、录制、动作构造和 LeRobot 导出；
- `evaluation/`：轨迹指标、聚合规则和仿真/真机适配；
- `robot/`：真机驱动、实时控制和安全门；
- `policies/`：共享训练、评估、部署流程及本地策略实现。

新增可执行流程时，应先在对应包中实现业务逻辑，再在 `scripts/` 增加薄入口；不要重新建立
集中式总 CLI。策略公共接口见[策略扩展方式](policy-extension.md)。
