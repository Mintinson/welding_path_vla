# 仿真策略部署与闭环 Rollout

v3 正式模型对比与 Sim2Real 保真评估默认使用[v3 固定场景与分层 Sim2Real 评测指南](fixed-scene-evaluation.md)：
固定场景库 `configs/evaluation_scenes_v3.json`（4 任务 × 12 条 = 48 条，每任务 `8 T0 + 4 T1`、正反 50/50），
支持全流程 `full_cycle`、因果预热跟踪专项 `track_handoff`、Sim-RTC 异步延迟与 50 ms 伺服滞后。
需要一键运行 `T0/T1/T2/T3 + real_anchor` 五层套件并生成 Markdown 报告时，优先使用
`scripts/evaluate_sim2real_suite.py`；需要单层自定义参数或录制双相机视频时，使用下文的
`scripts/deploy_simulation_policy.py`（`pixi run policy-sim-deploy`）。需要随机生成场景时
使用 `--deployment.mode=random`。

`deploy_simulation_policy.py` 将训练完成的 LeRobot checkpoint 放入项目的 robosuite / MuJoCo
焊接环境中执行闭环 rollout。它用于观察策略能否在自身预测造成的状态分布上完成任务，并同步
保存视频、逐步控制日志、诊断摘要和论文级轨迹指标。

该入口不是数据集离线评估，也不是几何专家数据采集：

| 流程 | 输入 | 执行者 | 主要输出 |
| --- | --- | --- | --- |
| `policy-evaluate` | LeRobot 留出数据 | 模型前向 | loss、动作 MAE |
| `sim-collect` | 随机仿真任务 | 几何专家 | 训练数据 |
| `policy-sim-deploy` | 模型 checkpoint | 训练后的策略 | 闭环轨迹、视频、成功与安全指标 |

## 1. 快速开始

v3 四任务（`pipe_top`、`path_plate`、`trihedral_vertical`、`square_tube_corner`，20 Hz）推荐优先使用
v3 部署入口 `configs/deploy/smolvla_v3*.yaml` 或五层一键套件 `scripts/evaluate_sim2real_suite.py`：

```bash
# 方式一（推荐）：一键跑完 T0 / T1 / T2 / T3 + 真机开环锚点，生成 suite_report.md
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/evaluate_sim2real_suite.py \
  --app_config=configs/deploy/smolvla_v3.yaml \
  --checkpoint=outputs/train/smolvla_sim_all_v3/checkpoints/130000/pretrained_model

# 方式二：直接用 deploy_simulation_policy.py 跑固定场景或录制视频
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/deploy_simulation_policy.py \
  --config_path=configs/deploy/smolvla_v3_pipe_top.yaml \
  --policy.checkpoint=outputs/train/smolvla_sim_all_v3/checkpoints/130000/pretrained_model \
  --deployment.scene_limit=2 \
  --deployment.record_video=true
```

若使用传统 Pixi 任务调用：

```bash
pixi run policy-sim-deploy \
  --config_path=configs/deploy/smolvla_v3.yaml \
  --deployment.include_tasks='["pipe_top"]' \
  --deployment.scene_limit=2
```

输出目录会自动使用 checkpoint 的实验目录名。上述 checkpoint 会写入
`outputs/deploy/RUN/YYYY-MM-DD-HH-MM/pipe_top`。一次执行全部任务时，模型只加载一次：

```bash
pixi run policy-sim-deploy \
  --config_path=configs/deploy/smolvla.yaml \
  --deployment.episodes=5
```

默认执行全部任务；只运行一个任务时传入任务 ID：

```bash
pixi run policy-sim-deploy \
  --config_path=configs/deploy/smolvla.yaml \
  --deployment.include_tasks='["pipe_top"]'
```

进入环境后也可以直接运行脚本：

```bash
pixi shell
python scripts/deploy_simulation_policy.py \
  --config_path=configs/deploy/smolvla_pipe_top.yaml
```

服务器已经缓存完整模型、但无法访问 Hugging Face 时，可关闭远端探测：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/deploy_simulation_policy.py \
  --config_path=configs/deploy/smolvla_pipe_top.yaml
```

checkpoint 参数可以指向以下任一层级，程序会定位其中包含 `config.json` 的
`pretrained_model`：

```text
outputs/train/RUN/
outputs/train/RUN/checkpoints/last/
outputs/train/RUN/checkpoints/last/pretrained_model/
```

checkpoint 必须同时保存模型配置、权重、preprocessor 和 postprocessor。当前项目要求其中
包含 `relative_action` processor；旧的 delta-action checkpoint 不能直接部署。

## 2. 配置如何组合

通用模型部署配置先组合基础场景与策略，单任务入口只需在其上追加任务：

```yaml
includes:
  - smolvla.yaml              # 已包含基础场景、策略类型及 checkpoint
  - ../tasks/pipe_top.yaml    # 工件、焊缝、指令和稳定 task_id
```

合并优先级为“较早 include < 较晚 include < 当前文件 < 命令行覆盖”。常用部署参数如下：

| 参数 | 含义 |
| --- | --- |
| `policy.family` | 从公共注册表选择 ACT、SmolVLA、Trajectory-VLA、Qwen 或 π 系列 pipeline |
| `policy.checkpoint` | 待加载的 LeRobot checkpoint；部署时必须提供 |
| `policy.device` | 首选推理设备，例如 `cuda`；不可用时自动选择可用设备 |
| `camera.render_gpu_device_id` | EGL 离屏渲染使用的 GPU；默认 1，与 GPU 0 上的策略推理解耦 |
| `deployment.mode` | 默认 `scene`（固定场景库 `configs/evaluation_scenes_v3.json`）；传 `random` 切换随机场景 |
| `deployment.output_root` | checkpoint 实验目录的公共根目录，固定为 `outputs/deploy` |
| `deployment.scene_bank_path` | 固定场景清单路径（v3 默认 `configs/evaluation_scenes_v3.json`）；随机模式不读取 |
| `deployment.include_tasks` | scene 和 random 模式通用的任务 ID 过滤器；空列表表示全部任务，不会改变 `deployment.mode` |
| `deployment.include_tiers` | scene 模式按 `metadata.tier` 筛选分层（如 `'["T0"]'` 或 `'["T1"]'`）；空列表跑全部 |
| `deployment.episodes` | random 模式连续执行的 episode 数量；scene 模式不使用此字段 |
| `deployment.scene_limit` | scene 模式每任务只运行前 N 个固定场景；默认 null，执行全部场景 |
| `deployment.protocol` | `full_cycle`（端到端全流程）或 `track_handoff`（专家因果预热到起焊点后交策略接管） |
| `deployment.handoff_position_offset_m` | `track_handoff` 起焊入口无碰撞位置扰动（米，如 `0.005`） |
| `deployment.handoff_rotation_offset_deg` | `track_handoff` 起焊入口无碰撞姿态扰动（度，如 `3.0`） |
| `deployment.handoff_clear_state_history` | 默认 `true`，成功施加偏置后清空短时运动历史，保留本地任务记忆。用 `false` 复现原接管方式。套件参数为 `--t3_clear_state_history`。 |
| `deployment.sim_delay_mode` | Sim-RTC 异步推理延迟：`off`（同步）/ `fixed`（固定步数）/ `profile`（实测延迟分布） |
| `deployment.sim_delay_steps` | `sim_delay_mode=fixed` 时的固定延迟步数（20 Hz 下每步 50 ms） |
| `deployment.sim_latency_profile` | `sim_delay_mode=profile` 时读取的 `benchmark_inference.py` JSON 路径；留空自动本机测速 |
| `deployment.sim_servo_lookahead_s` | 模拟真机 `ServoP` 前瞻滞后（秒；`0.05` 对齐真机 50 ms，`0.0` 关闭） |
| `deployment.simulate_remote_jpeg` | 是否叠加远端 `serve_policy` 同款长边缩放 + JPEG 有损压缩伪影 |
| `deployment.check_real_base_fence` | 是否按真机 Elfin Base 软围栏统计越界步数 `base_fence_violations` |
| `deployment.profile` | 将阶段耗时、实际预测次数与动作复用率写入 episode summary |
| `deployment.max_steps` | 每条 episode 的最大策略步数（`track_handoff` 仅计入接管后的策略步数） |
| `deployment.seed` | 随机模式第 0 条 episode 的随机种子 |
| `deployment.record_video` | 是否录制视频（默认采用极速 `preview` H.264 异步编码档位） |
| `deployment.video_layout` | `split`（`global.mp4` + `wrist.mp4`）或 `side_by_side`（单文件双视角+HUD `preview.mp4`） |
| `deployment.video_stride` | 视频抽帧步长（`1` 为全帧率，`2` 为半帧率轻量预览） |
| `deployment.video_keep_only_failed` | 为 `true` 时仅保留未通过 `success` 的失败回合视频，成功回合自动清理 |

焊缝完成判定阈值和碰撞帧保留时间由
[`src/welding_path_vla/core/deployment_rules.py`](../src/welding_path_vla/core/deployment_rules.py)
中的代码常量统一控制：焊缝进度至少 `0.85`、末端距离不超过 `0.015 m`、离缝距离增量至少
`0.01 m`，碰撞帧保留 `1 s`，不接受配置文件或命令行覆盖。实际使用值会写入每个 episode 的
`summary.json` 的 `diagnostics.deployment_rules` 字段；记录与详细指标开关无关。

模型结构、归一化统计、`chunk_size` 和 `n_action_steps` 从 checkpoint 自身配置恢复。外层 YAML
中的 `policy.action_horizon`、`policy.action_steps` 和 `policy.parameters` 主要用于训练构造，不能
在部署时覆盖一个已经训练好的模型结构。部署 YAML 主要决定策略家族、checkpoint、设备、仿真
任务和 rollout 参数。

默认输出路径为：

```text
{deployment.output_root}/{checkpoint_experiment}/{YYYY-MM-DD-HH-MM}/{task_id}
```

例如 checkpoint 为 `outputs/train_v2/trajvla_cross_with_dense_prompt_v3_2/checkpoints/last/pretrained_model`
时，管口任务会写入 `outputs/deploy/trajvla_cross_with_dense_prompt_v3_2/2026-09-17-10-30/pipe_top`。
`include_tasks` 在两种模式下都只负责筛选任务；是否使用固定场景仍由
`deployment.mode=scene` 决定，传入任务 ID 不会切换为随机模式。

## 3. 完整调用链

```text
scripts/deploy_simulation_policy.py
        │ 组合 YAML，设置 MUJOCO_GL
        ▼
policies/deployment.py
        │ 检查 checkpoint，按 policy.family 查找 pipeline
        ▼
LeRobotRuntime.from_pretrained()
        │ 加载模型、processor、归一化统计和可选 PEFT adapter
        ▼
deploy_episodes()
        │ 为每个 episode 创建独立 WeldingEnv 和输出目录
        ▼
rollout_episode()
        │ 任务采样 → 观测 → 策略动作块 → 安全门 → IK → MuJoCo step
        ▼
rollout.npz + 双相机 MP4 + episode summary.json
        │
        └── evaluate_trace() → PCR、CTE、姿态、速度、安全和 ESR 条件
```

入口只负责解析配置和输出最终 JSON；所有策略共享同一个 `LeRobotRuntime` 和
`simulation_rollout.py`，因此不同模型的闭环控制、安全门和评价口径保持一致。

## 4. Episode 初始化

随机模式下，第 $e$ 条 episode 使用确定性种子

$$
\mathrm{seed}_e=\mathrm{deployment.seed}+e.
$$

随机模式初始化依次执行：

1. 创建 `WeldingEnv`，加载 Elfin5-Pro、焊枪、桌面、双相机和任务工件；
2. 在配置范围内随机化工件位置和偏航角，并重采样不可达或碰撞的 staging pose；
3. 在 staging 构型附近采样无碰撞的初始关节位置；
4. 对初始 TCP 施加配置允许的小幅扰动；
5. 根据当前工件位姿建立 `SeamPath` 和 `ExpertTrajectory` 参考；
6. 创建 `SafetyMonitor`，并清空模型、processor 与动作队列的跨 episode 状态。

固定 scene 模式不执行上述随机化，而是直接从 scene bank 恢复光照、背景、工件表面与位姿、
机器人初始关节和任务工艺参数。这里的 `ExpertTrajectory` 只提供参考焊缝位姿和自动评估基准，
不会向机器人发送动作。闭环中的每一个动作都来自待评估策略。

部署与采集复用 `sample_task_config()`，因此方向、速度、圆弧、姿态角和工件尺寸按同一规则
采样。`deployment.task_group_size` 默认是 2，比采集分组更小；
`deployment.balance_directions=true` 时相邻组交替使用 forward/reverse，避免少量 rollout
恰好只覆盖一个方向。工件位姿、外观、初始关节和 TCP 仍逐 episode 变化。

## 5. 策略看到什么

每个策略周期构造一条统一 `Observation`：

| 输入 | 内容 |
| --- | --- |
| `observation.state` | 13D：6 个关节角 + TCP 世界位置 3D + TCP `wxyz` 四元数 4D |
| `observation.images.global` | 全局 RGB 图像 |
| `observation.images.wrist` | 腕部 RGB 图像 |
| `task` | 当前任务的英文指令；ACT 等无语言策略不会接收该字段 |

图像从 `uint8 HWC` 转为 `[0,1]` 范围的 `float32 CHW`，再交给 checkpoint 保存的
preprocessor。是否由 processor 添加 batch 维、图像 resize 和语言 tokenization 均由策略
规格和 checkpoint 决定。

部署使用动作块，而不是每一步重新运行大模型：

1. 动作队列为空时，preprocessor 缓存当前 TCP 作为本次预测的共享锚点；
2. `predict_action_chunk()` 输出归一化的 relative-action chunk；
3. postprocessor 先反归一化，再把整段相对动作恢复为世界系绝对末端目标；
4. 最多将 checkpoint 配置中的 `n_action_steps` 个目标加入队列；
5. 后续策略周期依次弹出目标，队列耗尽后再读取最新观测并重新预测。

因此，同一动作块中的目标共享“预测该块时”的 TCP 锚点，但每次新预测都会以最新 TCP 重新
闭环。保存到 `rollout.npz` 的 `action` 已经是 postprocessor 输出的 9D 世界系绝对目标：

```text
[x, y, z, rotation_6d(6)]
```

随后 `absolute_ee_action_to_pose()` 将其解码为仿真环境使用的 7D 位姿：

```text
[x, y, z, qw, qx, qy, qz]
```

## 6. 动作执行与多速率控制

v3 默认时序为（可在 `configs/base.yaml` 的 `timing:` 查看）：

```text
策略 / RGB：20 Hz（双相机独立 600 Hz 硬件延迟回溯：全局 30–62 ms，腕部 10–30 ms）
关节控制：120 Hz
MuJoCo 物理：600 Hz
```

每个 20 Hz 策略目标进入环境前依次经过：

1. **动作获取与可选 Sim-RTC 异步延迟**：同步模式直接弹出 `ActionQueue`；当 `sim_delay_mode != off` 或启用 `deployment.rtc` 时，由 `SimRTCDriver` 按实测/固定延迟消耗旧队列并调用 `predict_rtc_chunk` 合并新块；
2. **动作解码与平移增量限制**：检查 6D rotation 有效性，单步最大平移量为 `deployment.max_target_increment_m` 或 `safety.tcp_speed_limit_m_s / timing.policy_hz`；
3. **可选真机 Base 软围栏检测与伺服滞后**：`check_real_base_fence=true` 时记录越界诊断；`sim_servo_lookahead_s > 0` 时由 `ServoLagFilter` 施加指数 SLERP 前瞻滞后；
4. **IK 与安全门**：把执行位姿变为六关节目标并检查残差与关节软限位；
5. **控制插值与物理步进**：一个策略周期内以 120 Hz 更新关节目标、600 Hz 执行 MuJoCo 动力学与接触检测。

平移目标过大时不会立即终止。程序会把目标裁剪到单步上限，设置
`action_increment=true`，在 `step_error` 中记录裁剪前后数值，然后继续闭环。这能避免模型
偶发的大动作直接破坏仿真，但该事件仍属于论文评估中的安全违规。

IK 残差超过 `10 × robot.ik_tolerance`、关节命令越界、动作无法解码或出现不允许的 MuJoCo
接触时，episode 会立即停止。环境会汇总整个策略周期内出现过的碰撞对，而不是只检查周期末
最后一个物理帧。

环境的姿态参考采用闭环角速度限幅：每次从实测 TCP 姿态出发，沿最短旋转路径
（等价于 SLERP）走向策略目标，并将参考旋转步幅限制为
`robot.tcp_angular_speed_limit_rad_s / timing.control_hz`。默认上限为 1.57 rad/s，
在 120 Hz 下单次约 0.75°。误差在单次预算内时直接到达目标，不再额外按剩余控制次数
缩小误差，避免对正常小动作增加插值滞后。若执行器滞后，周期末次更新仍保持该限制，
不强行追完剩余角度。

```yaml
robot:
  tcp_angular_speed_limit_rad_s: 1.57
```

该参数只约束仿真中送入 IK 的姿态参考相对实测姿态的增量；它不是实际 TCP 角速度的
硬保证，也不提供角加速度或 jerk 限制。原有关节限幅继续生效。参数必须是有限正数，
过低会增加姿态跟踪滞后。真机 ServoP 的现有 SLERP 行为不受此仿真参数影响。

## 7. 终止原因与“成功”的区别

rollout 使用两阶段自然完成判定。第一阶段确认 TCP 已到达焊缝末端区域：

$$
\mathrm{progress}\geq0.85
\quad\land\quad
\mathrm{seam\_distance}\leq0.015\,\mathrm{m}.
$$

该条件只锁定“焊缝末端已到达”，不会立刻退出。随后记录此阶段 TCP 到焊缝的最小距离
$d_{min}$，继续闭环执行，直至满足：

$$
\mathrm{seam\_distance}-d_{min}
\geq0.01\,\mathrm{m}.
$$

此时才设置 `termination_reason=completed`。固定距离增量为 10 mm，不要求靠近专家轨迹的
`post` 点，也不约束退出方向；抬枪、侧向离开或越过焊缝终点都可以完成。fixed scene 与
random 模式使用同一判据。

`termination_reason` 可能为：

| 值 | 含义 |
| --- | --- |
| `completed` | 已到达焊缝末端，随后明显离开焊缝 |
| `timeout` | 执行到 `deployment.max_steps` 仍未自然完成 |
| `collision` | 当前策略周期出现不允许的接触 |
| `action_violation` | 9D 动作无法转换为有效位姿等动作错误 |
| `safety_violation: ...` | IK 残差过大、关节命令越界或其他安全门异常 |

必须区分四个字段：

- `completed`：是否以 `termination_reason == completed` 自然退出；
- `diagnostics.termination.natural`：同一自然退出状态的诊断表示；
- `evaluation.success`：**主任务成功率**（到达起焊 ≤ 10 mm、走至末端 5% 区域且闭环须经中段、5 mm 覆盖 ≥ 85%、方向 ≥ 80%、无硬碰撞/违规）；
- `evaluation.precision_success`：**精焊进阶参考档**，在 `success` 基础上额外要求纯跟踪核心窗口内 `3 mm 覆盖 ≥ 85%`、`CTE P95 ≤ 2.5 mm`、`CTE Max ≤ 5.0 mm` 且 `姿态 P95 ≤ 3.0°`。

因此视频看起来顺利且 `completed=true`，仍可能因覆盖不足、方向偏差或精焊误差超限导致 `evaluation.success=false` 或 `evaluation.precision_success=false`。完整精焊分解指标与分层汇报结构见[v3 固定场景与分层 Sim2Real 评测指南](fixed-scene-evaluation.md#4-评测指标字典与报告解读)。

## 8. 自动评价何时触发

每步执行后，程序把实际 TCP 投影到当前有向焊缝，并记录：

```text
seam_progress
seam_distance_m
track_mask = seam_distance_m <= evaluation.tracking_band_m
```

episode 结束后，只有 `track_mask` 至少包含 2 帧时才调用 `evaluate_trace()`；否则
`diagnostics.detailed_evaluation` 不生成。部署主评价 `evaluation` 仍会写入：它始终统计
coverage、到达和方向，只有没有 tracking 帧时才将 `cte_p95_m` 写为 `null`。自动评价使用
几何专家的 TRACK 段作为参考焊缝，并在仿真中将指令选择标记为正确，因为工件、焊缝和方向
由当前配置明确给出。

当前 rollout 没有把专家时间序列传入 jerk 对比，因此 `jerk_ratio` 通常为 `null`；默认
`require_smoothness_for_success=false` 时不影响 ESR。PCR、CTE、姿态、速度和安全仍会正常
计算。

## 9. 输出目录与字段

每个 checkpoint 的每个任务写入独立目录：

```text
outputs/deploy/
└── trajvla_cross_with_dense_prompt_v3_2/
    └── 2026-09-17-10-30/
        ├── metrics_summary.json      # 来源、总指标和分类索引
        └── pipe_top/
            ├── episode_000000/
            │   ├── config.json         # 本次执行的完整合并配置
            │   ├── rollout.npz         # 逐策略步轨迹和诊断原始量
            │   ├── global.mp4          # 全局相机 H.264 视频
            │   ├── wrist.mp4            # 腕部相机 H.264 视频
            │   └── summary.json        # 本 episode 的结构化报告
            └── episode_000001/
                └── ...
```

每次调用都从 `episode_000000` 开始，且 episode 目录使用 `exist_ok=false`。因此不能直接复用
含有同一 checkpoint、同一任务 episode 的目录；新一轮实验应使用新的 checkpoint 实验目录或先把旧结果移动到
归档位置。双相机分别由独立后台线程编码，每路 H.264 编码器使用 2 个线程，主 rollout 线程不等待
逐帧压缩。
若中途异常退出，已经完成的 episode 会保留，但根目录 `metrics_summary.json` 只在全部计划任务结束后生成。

批量模式在同一个 checkpoint 实验目录的日期目录中建立六个任务子目录，并额外写入跨任务摘要：

```text
outputs/deploy/
└── smolvla_weldpath_relative_v1/
    └── 2026-09-17-10-30/
        ├── l_joint/
        ├── pipe_bottom/
        ├── pipe_top/
        ├── curve_plate/
        ├── trihedral_horizontal/
        ├── trihedral_vertical/
        └── metrics_summary.json
```

根目录只生成一份 `metrics_summary.json`，不会再次计算时间戳，也不再生成聚合
`summary.json`。文件按总分结构组织：顶部记录 checkpoint 和入口 config 路径；`metrics` 放置
便于跨实验比较的整体指标；`episode_groups` 列出 complete、success、timeout 和 collision 对应的
任务及 episode 编号。单条 episode 的完整报告只保存在对应目录的 `summary.json`，避免聚合文件
重复存储。`complete_rate` 与
`evaluation.success` 的 `success_rate` 分开统计，并额外包含 `arrival_rate`、`timeout_rate`、
`collision_rate`、`coverage_ratio_mean`、`direction_ratio_mean`、`cte_p95_mean_m` 和
`cte_observed_episodes`。比率均以全部计划 episode 为分母，CTE 均值只以实际出现 tracking 帧的
episode 为分母。

```json
{
  "checkpoint": "outputs/train/RUN/checkpoints/last/pretrained_model",
  "config_path": "configs/deploy/MODEL_TASK.yaml",
  "metrics": {
    "episodes": 25,
    "complete_rate": 0.96,
    "success_rate": 0.88,
    "timeout_rate": 0.0,
    "collision_rate": 0.04
  },
  "episode_groups": {
    "complete": [{"task": "l_joint", "episode": 0}],
    "success": [{"task": "l_joint", "episode": 0}],
    "timeout": [],
    "collision": [{"task": "l_joint", "episode": 12}]
  }
}
```

### 9.1 `rollout.npz`

同一数组索引描述一次完整的 $state_t\rightarrow action_t\rightarrow state_{t+1}$ 转移：

| 类别 | 主要字段 |
| --- | --- |
| 策略前观测 | `observation_tcp_position`、`observation_tcp_quaternion_wxyz`、`observation_joint_position` |
| 模型与控制命令 | `action`、`command_tcp_position`、`command_tcp_quaternion_wxyz`、`joint_command` |
| 执行后状态 | `tcp_position`、`tcp_quaternion_wxyz`、`joint_position`、`joint_velocity` |
| 跟踪 | `seam_progress`、`seam_distance_m`、`track_mask` |
| 控制诊断 | `ik_residual_m`、`step_error` |
| 安全 | `collision`、`collision_pairs`、`joint_limit`、`joint_velocity_limit`、`joint_acceleration`、`action_increment` |

`command_tcp_position` 是经过单步平移限制后送给 IK 的目标；`action` 是限制前的模型绝对目标；
`tcp_position` 是执行一个策略周期后的真实反馈。三者同时保存是为了区分“模型预测有误”、
“安全门修改了命令”和“仿真执行没有跟上命令”。

### 9.2 episode `summary.json`

episode 报告包含：

- 基本信息：episode、seed、steps、completed、termination reason；
- 文件位置：rollout 轨迹和视频路径；
- `diagnostics.tracking`：最近/最终焊缝距离、最大/最终进度、track 帧数；
- `diagnostics.control`：最大命令增量、最大 IK 残差、最大 TCP 速度和错误文本；
- `diagnostics.safety`：各类违规帧数及具体碰撞对；
- `evaluation`：论文级单 episode 指标，未进入跟踪带时为 `null`。

视频帧率等于 `timing.policy_hz`，默认使用 H.264、CRF 23、`veryfast`。视频包含初始状态和
最后一次动作后的终止状态，因此帧数为 `steps + 1`；`frame_0` 是初始观测，`frame_n` 是
执行第 $n$ 个动作后的状态。碰撞终止是唯一例外：最后的碰撞状态会按固定规则重复写入
1 秒，便于定位接触发生时的姿态；该时长会记录在 `deployment_rules.collision_frame_hold_s`。

## 10. 切换策略与任务

v3 四任务部署入口位于 `configs/deploy/smolvla_v3*.yaml`，对应任务 ID：

```text
pipe_top
path_plate
trihedral_vertical
square_tube_corner
```

例如：

```bash
# 运行全部 4 个 v3 任务（默认读取 configs/evaluation_scenes_v3.json）
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/deploy_simulation_policy.py \
  --config_path=configs/deploy/smolvla_v3.yaml

# 只运行平板对接焊任务的 T0 分层，并叠加 Sim-RTC 固定 2 步延迟与 50 ms 伺服滞后
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/deploy_simulation_policy.py \
  --config_path=configs/deploy/smolvla_v3_path_plate.yaml \
  --deployment.include_tiers='["T0"]' \
  --deployment.sim_delay_mode=fixed \
  --deployment.sim_delay_steps=2 \
  --deployment.sim_servo_lookahead_s=0.05 \
  --deployment.check_real_base_fence=true
```

程序按文件名排序读取 `configs/tasks/*.yaml`，保留相同的模型、checkpoint、episode 数和安全
配置，同时应用每个任务自己的工件、焊缝、随机化范围及 `max_steps`。任务通过 YAML 中稳定的
`task.task_id` 命名输出目录。

若某个新策略尚无对应部署文件，只需增加一个薄组合配置，不要复制基础配置：

```yaml
includes:
  - ../base.yaml
  - ../policies/traj_vla_qwen.yaml
  - ../tasks/curve_plate.yaml

policy:
  checkpoint: outputs/train/RUN/checkpoints/last/pretrained_model

deployment:
  episodes: 5
```

## 11. 常见问题定位

### 输出目录已存在

若出现 `FileExistsError`，说明目标 `episode_XXXXXX` 已存在。为新实验指定新的
`--deployment.output_root`，避免覆盖可复查的旧结果。

### checkpoint 加载失败

确认路径下能解析到 `config.json`、权重及两个 processor 文件，并确认 `policy.family` 与
checkpoint 的配置类型一致。报错提示缺少 `relative_action processor` 时，该 checkpoint
使用旧动作语义，需要重新训练或执行明确的 checkpoint 迁移，不能只复制权重文件。

### 视频正常但 summary 显示失败

依次检查：

1. `termination_reason` 是否为 `completed`；
2. `diagnostics.safety` 是否存在动作裁剪、速度、加速度或接触事件；
3. `evaluation.conditions` 中具体失败的是 completion、position、orientation、speed 还是 safety；
4. `rollout.npz` 中模型 `action`、安全门 `command_tcp_position` 和真实 `tcp_position` 的差异。

视频只能显示肉眼可见的运动，无法可靠判断毫米级 CTE、瞬时接触或单周期速度/加速度越界。

### `evaluation` 为 `null`

这表示 TCP 进入 `evaluation.tracking_band_m` 的帧数少于 2。通常说明策略没有靠近目标焊缝，
应先检查初始画面、动作尺度、任务配置和 `diagnostics.tracking.closest_seam_distance_m`，而不是
直接放宽论文成功阈值。

### rollout 总是 timeout

比较 `deployment.max_steps / timing.policy_hz` 与任务所需实际时长，并查看最终进度。如果最大
进度接近 1 但最终距离过大，说明策略越过末端或没有进入完成距离；如果进度长期不增长，应检查
相对动作方向、processor、相机输入和任务指令。

### 服务器无显示或 OpenGL 初始化失败

仿真部署使用离屏渲染，默认应设置 `camera.offscreen_backend=egl`。脚本会在导入仿真环境前
设置 `MUJOCO_GL`；服务器需提供可用的 NVIDIA 驱动和 EGL。大型 CUDA 策略与 EGL 使用同一张
GPU 时可能污染渲染缓冲区，因此默认让策略在 GPU 0 推理、EGL 在 GPU 1 渲染。如果策略显式改用
`cuda:1`，应同时把 `camera.render_gpu_device_id` 改为其他 GPU。仅 CPU 环境可以尝试 OSMesa，
但大型策略推理和双相机渲染会很慢。

## 12. 推荐复现实验流程

1. 用独立 `output_root` 运行 1 条 episode，确认 checkpoint、processor、相机和动作语义正确；
2. 检查双相机视频以及 episode `summary.json`；
3. 检查 `rollout.npz` 中动作、命令、反馈和安全字段；
4. 固定策略、任务、随机种子、阈值和 episode 数执行正式评估；
5. 用根目录 `metrics_summary.json` 比较总指标和分类 episode，并保留每条 episode 的配置和轨迹以便复查。

不同策略对比时，应保持任务配置、seed、episode 数、相机、`relative_action` 语义、自然退出
条件和论文评估阈值一致。模型特有的图像尺寸、tokenizer 和去噪步数由各自 checkpoint 保持。

## 13. 部署耗时诊断与 VLA-Adapter Flow 加速

先用一个固定场景定位瓶颈，避免每次诊断都跑完整的 25 场景。

`configs/vla_adapter_flow.yaml` 继承 `configs/policies/vla_adapter.yaml` 中的
`deployment.max_steps=3300`。只筛选 `pipe_bottom` 不会改变它；25 个场景若全部 timeout，
最多执行 82,500 个策略步。默认是一个 runtime 串行执行场景，GPU 0 推理、GPU 1 渲染，
没有把两张 A100 合起来执行单次预测。

服务器在已激活的 `welding_vla` 环境中运行以下命令；本机通过 `pixi run --as-is` 执行：

```bash
python scripts/deploy_simulation_policy.py \
  --config_path=configs/vla_adapter_flow.yaml \
  --policy.checkpoint=outputs/train_v2/vla_adapter_pipe_bottom/checkpoints/180000/pretrained_model \
  --deployment.include_tasks='["pipe_bottom"]' \
  --deployment.scene_limit=1 \
  --deployment.max_steps=100 \
  --deployment.profile=true
```

`--deployment.episodes=1` 不会限制 scene 模式的场景数，必须使用 `scene_limit`。
正式评价去掉该覆盖或设为 `null`，根目录 `metrics_summary.json` 会记录实际的 `scene_limit`。
上述 100 步只用于快速诊断；正式评价还应去掉 `max_steps=100` 覆盖。
子集和截短 rollout 的成功率不能当作完整 25 场景结果。

每个 episode 的 `summary.json` 中新增 `diagnostics.performance`：

| 字段 | 如何解释 |
| --- | --- |
| `model_load_s` | 模型、processor、adapter 加载及设备搬运耗时；整次部署只发生一次，不能跨 episode 求和 |
| `phases_s.environment_init` | 创建 MuJoCo/EGL 环境的秒数 |
| `phases_s.scene_setup` | 固定场景重放、完整专家预检、初始观测等准备时间 |
| `phases_s.policy` | 动作获取总时间，包含图像/文本处理、模型、后处理和动作拷回 CPU |
| `phases_s.action` | 动作解码、外层 IK、安全检查及仿真总时间 |
| `phases_s.simulation` | `simulation.step` 的时间，包含 600 Hz 物理、120 Hz 控制 IK 和相机渲染 |
| `phases_s.video_append` | 控制循环中提交视频帧的时间，可反映编码队列阻塞 |
| `phases_s.finalization` | 末帧保留、轨迹压缩、评价、诊断和视频 flush 的时间 |
| `predictions` / `steps_per_prediction` | 真实预测次数 / 每次预测平均执行多少步 |
| `queue_clears` | 位移限幅后清空待执行动作队列的次数，包含原队列为空的情况 |
| `n_action_steps` / `num_steps` | 从实际加载的 checkpoint 读取的动作复用与 Flow 积分步数 |
| `renderer` | 当前 EGL context 的 OpenGL renderer；可检查是否为软件渲染 |

`loop` 包含 `policy`、`action` 和 `video_append`，`action` 又包含 `simulation`，这些时间不能
直接相加。`wall_s` 从环境创建开始，到视频 finish 及计时报告生成为止，不包含模型加载、
最后一次 summary 写盘和环境 close。计时不额外插入 CUDA 同步；实际模型动作拷回 CPU
已形成同步边界，因此 `policy` 计入完成该次预测所需的 GPU 执行等待。

若 `steps_per_prediction` 接近 1，而 checkpoint 的 `n_action_steps=8`，同时 `queue_clears`
很高，说明限幅频繁使动作复用失效。相同轨迹步数下预测次数可能接近理想复用时的 8 倍；
应检查动作尺度、轨迹和训练效果，不能为了速度取消限幅后的清队列或其他安全规则。
若 `simulation` 或 `scene_setup` 占主导，则继续 profile CPU、IK 和渲染；若
`video_append/finalization` 占主导，可用 `--deployment.record_video=false` 做一次对照。
关闭录制只改变视频输出，策略仍需要双相机观测，因此不会消除推理所需的渲染。

VLA-Adapter Flow 已默认缓存同一动作块内不变的 adapter/raw K/V、RoPE 表及 token mask。
以前 10 步 Flow 会在每层重复做 10 次条件投影，现在只做 1 次；动作本身的 Q/K/V、attention
和速度场仍逐步计算。缓存只存在于当前 `sample_flow` 调用，新动作块重新计算；训练保持正常
梯度路径。模型参数与 state_dict 名称未变，旧 checkpoint 可直接加载，不需要重新训练。

本机 RTX 4060 的独立对照采用 24 层、hidden=896、512 raw tokens、64 queries、30 动作、
10 步 Flow、FP32。旧版 Bridge/Flow 均值 172.50 ms，缓存后 83.66 ms（约 2.06 倍），
固定输入/噪声的输出最大绝对差为 0。该测试使用随机权重和条件，不包含视觉主干、Qwen、
模型加载、仿真或视频，不能作为双 A100 上整套 25 场景的加速倍数。
原始结果在 `outputs/benchmarks/deployment_speed_20261112/flow_bridge_comparison.json`。
本次未连接服务器，也未加载用户服务器上的 `180000` 权重，因此服务器完整 rollout 的
阶段占比和总加速倍数仍需用上述单场景 profile 命令确认。
