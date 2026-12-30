# v3 固定场景与分层 Sim2Real 闭环评测指南

本文档说明重构后的 **v3 仿真闭环部署与 Sim2Real 评测体系** 的设计口径、操作步骤、全部命令行参数含义及报告解读方式。

> 若需要排查单条 rollout 底层日志、视频录制、GPU 离屏渲染或性能 profile，请同时查阅[仿真策略部署与闭环 Rollout](simulation-deployment.md)；若需要将实机或远程服务的推理耗时注入仿真，请配合[Elfin 真机策略部署指南](elfin-policy-deployment.md#四推理延迟基准测量与-rtc-超参调优scriptsbenchmark_inferencepy)中的 `benchmark_inference.py`。

---

## 1. 体系概览：为什么分为五层与三段时序

旧版仿真评测存在三个主要 Sim2Real 盲区：
1. 固定场景库未持久化相机延迟、光学退化与动态台面反光，且仍停留在旧任务与 30 Hz；
2. 闭环采用零延迟同步步进、无真机 `ServoP(lookahead=50 ms)` 跟踪滞后；
3. 主指标 `success` 仅校验 5 mm 覆盖率，对“靠近阶段略偏”与“跟踪阶段不准”不加区分。

重构后的 v3 体系在**不污染仿真数据采集环境 `WeldingEnv`** 的前提下，将完整链路拆分为**三段零重叠时序模型**和**五层递进评测套件**：

### 1.1 三段式无重叠时序模型（严禁重复叠加）

| 阶段 | 物理/系统来源 | 仿真实现位置 | 说明 |
| :--- | :--- | :--- | :--- |
| **① 传感器与 USB 采集滞后** | 全局 D435i（30–62 ms）、腕部 Gemini 305（10–30 ms）相对 CPS（0 ms） | `WeldingEnv` 内置 `CameraDelayModel`（600 Hz 历史回溯） | 已在采集与评测中自动生效，**不要**再在外部重复计入相机延迟。 |
| **② 策略推理与网络 RTT（$\Delta t_{\text{infer}}$）** | 观测采出 $t_{\text{obs}}$ 后的模型前向、可选远程 HTTP+JPEG 编解码往返 | `SimRTCDriver`（`src/welding_path_vla/policies/sim_rtc.py`） | 通过 `sim_delay_mode`（`off` / `fixed` / `profile`）注入，异步消费 `ActionQueue` 并复用真实 `predict_rtc_chunk`。可选开启 `simulate_remote_jpeg` 复现远端有损图传。 |
| **③ 执行器伺服滞后** | 华沿 CPS `ServoP(lookahead=50 ms)` 平滑滞后（40 mm/s 约 2.0 mm、10 mm/s 约 0.5 mm） | `ServoLagFilter`（`sim_servo_lookahead_s=0.05`） | 在部署侧对下发 TCP 做连续一阶指数 SLERP 平滑，不影响采集环境。 |

### 1.2 五层递进评测套件（`T0` / `T1` / `T2` / `T3` / `real_anchor`）

| 层次 | 协议（`protocol`） | 场景集合 | 时序与扰动 | 核心回答的问题 |
| :--- | :--- | :--- | :--- | :--- |
| **`T0`** | `full_cycle` | 标称 32 条（4 任务 × 8） | 同步无外加推理延迟 | 模型在标称分布下的端到端基准精度、起焊到达率与盲区表现。 |
| **`T1`** | `full_cycle` | 视觉/位姿 OOD 16 条（4 任务 × 4） | 同步无外加推理延迟 | 光照、曝光、白平衡、噪声和工件位姿外推（1.35×/1.15×）下的鲁棒性。 |
| **`T2`** | `full_cycle` | 复用 `T0` 32 条 | `Sim-RTC` 异步延迟 + `50 ms` 伺服滞后 + Base 软围栏（+ 可选远程 JPEG） | **部署保真度检验**：上真机后是否会因推理延迟、换块回拉或伺服滞后掉精度/出围栏。 |
| **`T3`** | `track_handoff` | 复用 `T0` 32 条 | 专家因果预热到起焊点 + 施加可控位置/姿态偏置（默认 `5 mm / 3°`） | **跟踪与纠偏专项**：剥离靠近阶段失败后，模型纯跟踪精度有多高、起焊偏了能否迅速拉回。 |
| **`real_anchor`** | 真机开环 | 4 个真机 v3 数据集 | 零样本真实相机帧与真实 CPS 状态 | **防仿真过拟合锚点**：监控真机首帧卡死率、跟踪方向余弦、速度比与块末位姿误差。 |

### 1.3 T3 接管时怎样处理短时运动和任务记忆

未来模型引入 `TaskMemory`（递归记忆）或 `RobotStateHistory`（多时刻状态历史）时，若直接瞬移到起焊点，会导致记忆为空、历史槽全为 `is_pad=True` 且 600 Hz 相机延迟缓冲全为静止帧，造成严重的分布外失真。

本项目的 `track_handoff` 采用**专家因果预热接管**（`run_track_handoff_warmup` + `LeRobotRuntime.observe_warmup`）：
1. 机械臂仍从真实初始关节角出发，由专家轨迹走完整个 `APPROACH` 接近段；
2. 接近段每一步都实时推进 `WeldingEnv`（填满 600 Hz 相机延迟缓冲），并将真实观测喂给 `runtime.observe_warmup(obs, step_index)`，因果更新 `RobotStateHistory` 和递归 `TaskMemory`（不输出动作）；
3. 到达起焊入口后，按配置可选施加无碰撞受控偏置，再交由策略闭环接管跟踪与退刀全过程。

瞬时偏置会混入速度差分。默认 `--t3_clear_state_history=true` 在偏置成功后清空短时运动缓冲，保留本地预热的任务记忆。第一次接管观测成为新的起点，历史不足的时间段按无效处理。关闭此选项可保留扰动前的速度历史，复现原有测试。两种模式都不改变碰撞判定。位置和姿态偏置都为零、或所有扰动尝试均失败时，预热历史保持不变。

报告 `suite_report.md` 标明 `clear` 或 `keep`，表示请求的模式。核对单回合 `summary.json` 中的 `diagnostics.handoff`，其中 `clear_state_history` 是配置开关，`state_history_cleared` 表示是否真的清除了已有样本。无历史策略在两种模式下都不会清除任何样本。双卡分组命令见 [E0 闭环评测](ms-vla.md#e0-双卡并行闭环评测)。

---

## 2. 快速上手：高频操作命令

> **环境约定**：
> - **本机（Pixi）**：在仓库根目录使用 `.pixi/envs/default/bin/python`（或 `pixi run --as-is python`）；
> - **GPU 服务器**：优先使用 `zsh` + `micromamba run -n welding_vla python`（不要使用 `pixi`）；
> - **离屏渲染**：单卡机器设置 `CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl`；双卡服务器可用 `camera.render_gpu_device_id=1` 将渲染与 GPU 0 推理解耦。

### 2.1 一键运行完整四任务五层 Sim2Real 评测（正式对比推荐）

单次加载模型，顺序执行 `T0`、`T1`、`T2`、`T3` 与 `real_anchor`，在输出目录生成 `suite_report.md` 与 `suite_report.json`：

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/evaluate_sim2real_suite.py \
  --app_config=configs/deploy/smolvla_v3.yaml \
  --checkpoint=outputs/train/smolvla_sim_all_v3/checkpoints/130000/pretrained_model
```

服务器（`welding_vla` 环境）写法：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MUJOCO_GL=egl \
micromamba run -n welding_vla python scripts/evaluate_sim2real_suite.py \
  --app_config=configs/deploy/smolvla_v3.yaml \
  --checkpoint=outputs/train/RUN/checkpoints/last/pretrained_model
```

### 2.2 开发期快速抽检（每任务仅跑 2 条场景）

训练中途快速对比多个 checkpoint 时，用 `--scene_limit` 与 `--real_max_episodes` 缩短耗时：

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/evaluate_sim2real_suite.py \
  --app_config=configs/deploy/smolvla_v3.yaml \
  --checkpoint=outputs/train/RUN/checkpoints/last/pretrained_model \
  --include_tasks='["pipe_top","path_plate","trihedral_vertical","square_tube_corner"]' \
  --scene_limit=2 \
  --real_max_episodes=2 \
  --real_samples_per_episode=4
```

### 2.3 仅运行指定层次（如只看跟踪精度 `T3` 或只查真机锚点 `real_anchor`）

```bash
# 仅跑 T0 + T3（专注纯跟踪精度与 5mm/3° 纠偏，不做 T2 慢速 guided-RTC）
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/evaluate_sim2real_suite.py \
  --app_config=configs/deploy/smolvla_v3.yaml \
  --checkpoint=outputs/train/RUN/checkpoints/last/pretrained_model \
  --tiers='["T0","T3"]'

# 仅跑真机 v3 零样本开环锚点（秒级完成，用于快速排查是否过拟合仿真）
CUDA_VISIBLE_DEVICES=0 .pixi/envs/default/bin/python scripts/evaluate_sim2real_suite.py \
  --app_config=configs/deploy/smolvla_v3.yaml \
  --checkpoint=outputs/train/RUN/checkpoints/last/pretrained_model \
  --tiers='["real_anchor"]'
```

### 2.4 将实测远端推理延迟档案与 JPEG 压缩注入 `T2`

当目标模型需要通过 `serve_policy.py` 远程部署时，先实测延迟档案，再喂给 `T2`：

```bash
# 第一步：用 benchmark_inference.py 采集真实推理 + 网络延迟分布
.pixi/envs/default/bin/python scripts/benchmark_inference.py \
  --app_config=configs/real_deploy_pipe_top.yaml \
  --remote_url=http://127.0.0.1:8765 \
  --rtc_mode=guided --execution_horizon=15 --num_iters=20 \
  --json_out=outputs/bench_remote_latency.json

# 第二步：在 T2 中加载该延迟档案并叠加远端 JPEG 有损压缩
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/evaluate_sim2real_suite.py \
  --app_config=configs/deploy/smolvla_v3.yaml \
  --checkpoint=outputs/train/RUN/checkpoints/last/pretrained_model \
  --tiers='["T2"]' \
  --t2_delay_mode=profile \
  --t2_latency_profile=outputs/bench_remote_latency.json \
  --t2_simulate_remote_jpeg=true
```

> 若在 `T2` 中省略 `--t2_latency_profile` 且 `--t2_delay_mode=profile`（默认），`SimRTCDriver` 会在启动时自动对当前 GPU 预热测速 8 轮，用当前硬件实测延迟分布驱动异步仿真；若需跨硬件公平对比固定延迟抗性，传 `--t2_delay_mode=fixed --t2_delay_steps=2`（20 Hz 下 2 步 = 100 ms）。

### 2.5 套件在线高效录制、离线视频还原与单层部署

若要在五层套件中**边评测边高效录制视频**，直接传 `--video_mode=failed`（仅保留失败回合）或 `--video_mode=all`；若已有无视频的旧评测结果，可用 `scripts/visualize_rollouts.py` 从 `rollout.npz` 离线高保真还原（无需重新推理大模型）：

```bash
# 套件在线高效录制：复用策略已渲染双目画面（零额外渲染），默认单路 10 Hz 双画面+HUD（preview.mp4）
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/evaluate_sim2real_suite.py \
  --app_config=configs/deploy/smolvla_v3.yaml \
  --checkpoint=outputs/train/RUN/checkpoints/last/pretrained_model \
  --video_mode=failed --video_layout=side_by_side --video_stride=2

# 离线从已有 rollout.npz 高保真还原视频与轨迹诊断总览图（无需重新跑大模型）
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/visualize_rollouts.py \
  --root=outputs/evaluation/sim2real_suite/RUN/<timestamp>/T0 \
  --layout=side_by_side --stride=2

# 单层直接用 deploy_simulation_policy.py 录制 T3 因果预热纠偏视频（pipe_top 前 2 条）
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/deploy_simulation_policy.py \
  --config_path=configs/deploy/smolvla_v3_pipe_top.yaml \
  --policy.checkpoint=outputs/train/RUN/checkpoints/last/pretrained_model \
  --deployment.include_tiers='["T0"]' \
  --deployment.protocol=track_handoff \
  --deployment.handoff_position_offset_m=0.005 \
  --deployment.handoff_rotation_offset_deg=3.0 \
  --deployment.scene_limit=2 \
  --deployment.record_video=true \
  --deployment.video_layout=side_by_side \
  --deployment.video_stride=2
```

---

## 3. 命令行参数完整字典

### 3.1 `scripts/evaluate_sim2real_suite.py` 参数表

| 参数 | 类型 / 默认值 | 含义与使用建议 |
| :--- | :--- | :--- |
| `--app_config` | `Path` / `configs/deploy/smolvla_v3.yaml` | 基础部署 YAML（决定 `policy.family`、20 Hz 时序、场景库路径、默认 `max_steps` 与任务提示字段）。注意：因 `draccus` 保留了 `config_path`，本脚本统一使用 `--app_config`。 |
| `--checkpoint` | `str \| None` / `None` | 待评测模型目录（可指向 `RUN/`、`checkpoints/last/` 或 `pretrained_model/`）；留空时沿用 `--app_config` 中的 `policy.checkpoint`。 |
| `--tiers` | `list[str]` / `["T0","T1","T2","T3","real_anchor"]` | 要顺序执行的层次列表，可自由组合子集（JSON 数组格式，如 `--tiers='["T0","T3"]'`）。 |
| `--include_tasks` | `list[str]` / `[]` | 任务 ID 过滤器（如 `'["pipe_top","path_plate"]'`）；空列表表示评估场景库与真机锚点内的全部 4 个 v3 任务。 |
| `--scene_limit` | `int \| None` / `None` | 每个任务在每个仿真层最多执行的场景条数；`None` 跑完整场景库（`T0/T2/T3` 每任务 8 条、`T1` 每任务 4 条）。 |
| `--output_root` | `Path` / `outputs/evaluation/sim2real_suite` | 汇总报告与子层轨迹的输出根目录，自动按 `{output_root}/{checkpoint_experiment}/{YYYY-MM-DD-HH-MM}/` 建目录。 |
| `--t2_delay_mode` | `str` / `"profile"` | `T2` 异步推理延迟模式：`profile`（按实测分布采样）或 `fixed`（固定步数）；若设为 `off` 则退化为无推理延迟。 |
| `--t2_delay_steps` | `int` / `2` | 仅当 `--t2_delay_mode=fixed` 时生效，表示每块推理消耗的固定控制步数（20 Hz 下每步 50 ms）。 |
| `--t2_latency_profile` | `str \| None` / `None` | 可选 `benchmark_inference.py --json_out` 导出的延迟档案路径；为 `None` 且 `profile` 模式时自动在本机 GPU 预热测速 8 轮。 |
| `--t2_servo_lookahead_s` | `float` / `0.05` | `T2` 模拟真机 `CPS ServoP` 前瞻平滑时间常数（秒）；`0.05` 对齐真机 50 ms，`0.0` 关闭伺服滞后。 |
| `--t2_simulate_remote_jpeg` | `bool` / `false` | `T2` 送入策略前是否复现远端 `serve_policy` 的等比长边缩放 + JPEG 压缩伪影（`true` 模拟远程部署，`false` 模拟本地直跑）。 |
| `--t3_position_offset_m` | `float` / `0.005` | `T3` 预热后的初始位置偏置（米）。无扰动测试需同时将位置和姿态偏置设为 0。 |
| `--t3_clear_state_history` | `bool` / `true` | 接管扰动成功后清除短时运动历史。设为 `false` 保留历史。 |
| `--t3_rotation_offset_deg` | `float` / `3.0` | `T3` 因果预热到达起焊点后叠加的无碰撞初始姿态偏置角（度，默认 `3°`）。 |
| `--real_max_episodes` | `int` / `5` | `real_anchor` 每个真机参考数据集最多抽查的回合数。 |
| `--real_samples_per_episode` | `int` / `8` | `real_anchor` 每条真机回合在跟踪段内均匀采样的帧数（另外每回合必测第 0 帧用于统计首帧卡死率）。 |
| `--video_mode` | `str` / `"none"` | 在线高效视频录制策略：`none`（不录）、`failed`（仅保留未通过主任务成功率 `success=false` 的失败回合，通过回合自动删除省盘）或 `all`（全部保留）。在线录制复用策略刚渲染的画面，零额外 MuJoCo 渲染开销，采用 `ultrafast` 后台异步 H.264 编码。 |
| `--video_layout` | `str` / `"side_by_side"` | `side_by_side` 输出单文件双视角+实时 HUD 状态栏的 `preview.mp4`（单路编码更快、查看更直观）；`split` 分别输出 `global.mp4` 与 `wrist.mp4`。 |
| `--video_stride` | `int` / `2` | 录制抽帧步长（`2` = 10 Hz 流畅预览，耗时与体积再减半；`1` = 完整 20 Hz；始终保留末帧与碰撞停帧）。 |
| `--video_tiers` | `list[str]` / `[]` | 仅对指定层次录视频（如 `'["T0","T2"]'`）；空列表对全部选中仿真层生效。 |
| `--render_plots` | `bool` / `true` | 是否在每个仿真层结束后自动生成按任务汇总的 `trajectory_overview_{task}.png` 诊断总览图（零 GPU、秒级完成）。 |
| `--seed` | `int` / `42` | `real_anchor` 开环推理采样随机种子。 |

### 3.2 `scripts/deploy_simulation_policy.py` 新增 `deployment.*` / `evaluation.*` 覆盖项

通过 `--deployment.<field>=<value>` 与 `--evaluation.<field>=<value>` 均可直接覆盖：

| 配置字段 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `deployment.protocol` | `"full_cycle"` | `"full_cycle"`（端到端全流程）或 `"track_handoff"`（专家因果预热到起焊点后接管）。 |
| `deployment.handoff_position_offset_m` | `0.0` | `track_handoff` 接管点位置扰动幅值（米）。 |
| `deployment.handoff_rotation_offset_deg` | `0.0` | `track_handoff` 接管点姿态扰动角度（度）。 |
| `deployment.handoff_clear_state_history` | `true` | 直接部署脚本的接管历史开关，与套件的 `--t3_clear_state_history` 含义相同。 |
| `deployment.include_tiers` | `[]` | 按场景 `metadata.tier` 筛选（如 `'["T0"]'`、`'["T1"]'`）；空列表不过滤。 |
| `deployment.sim_delay_mode` | `"off"` | 仿真异步推理延迟：`off`（同步）/ `fixed`（固定步数）/ `profile`（实测延迟分布）。 |
| `deployment.sim_delay_steps` | `0` | `sim_delay_mode=fixed` 时的固定延迟步数。 |
| `deployment.sim_latency_profile` | `null` | `sim_delay_mode=profile` 时加载的延迟档案 JSON 路径。 |
| `deployment.sim_servo_lookahead_s` | `0.0` | 仿真部署侧 `ServoLagFilter` 前瞻时间常数（秒，真机为 `0.05`）。 |
| `deployment.simulate_remote_jpeg` | `false` | 是否对仿真输入图像施加远端 `serve_policy` 同款缩放 + JPEG 有损压缩。 |
| `deployment.check_real_base_fence` | `false` | 是否每步检查策略下发目标是否越过真机 Elfin Base 软围栏（统计 `base_fence_violations`）。 |
| `deployment.video_layout` | `"split"` | 录制布局：`"split"`（`global.mp4` + `wrist.mp4`）或 `"side_by_side"`（单文件双视角+HUD `preview.mp4`）。 |
| `deployment.video_stride` | `1` | 视频抽帧步长（`1` 为全 20 Hz，`2` 为 10 Hz 轻量预览）。 |
| `deployment.video_keep_only_failed` | `false` | 为 `true` 时，通过主任务成功率（`success=true`）的回合自动清理视频，仅保留失败案例。 |
| `deployment.rtc.mode` | `null` | `off` / `guided`（IT-RTC）/ `trained`（TT-RTC）；`sim_delay_mode != off` 且未显式指定时默认启用 `guided`（非 RTC 策略自动降级）。 |
| `evaluation.start_arrival_tolerance_m` | `0.010` | 放宽的起焊到达判定容差（10 mm），不苛求靠近阶段。 |
| `evaluation.coverage_ratio_min` | `0.85` | 主成功率 `success` 要求的 5 mm 有向覆盖率下限（85%）。 |
| `evaluation.direction_ratio_min` | `0.80` | 主成功率 `success` 要求的沿任务方向前进占比下限（80%）。 |
| `evaluation.core_track_trim_ratio` | `0.05` | 纯跟踪核心窗口两端截断比例（去首尾各 5%），剔除入缝/起收枪过渡噪声。 |
| `evaluation.precision_coverage_tolerance_m` | `0.003` | 精焊进阶档细粒度覆盖容差（3 mm）。 |
| `evaluation.precision_coverage_min` | `0.85` | 精焊进阶档 `precision_success` 要求的 3 mm 覆盖下限（85%）。 |
| `evaluation.precision_cte_p95_m` | `0.0025` | 精焊进阶档 `precision_success` 要求的纯跟踪 CTE P95 上限（2.5 mm）。 |
| `evaluation.precision_cte_max_m` | `0.005` | 精焊进阶档 `precision_success` 要求的纯跟踪 CTE Max 上限（5.0 mm）。 |
| `evaluation.precision_orientation_p95_deg` | `3.0` | 精焊进阶档 `precision_success` 要求的纯跟踪姿态误差 P95 上限（3.0°）。 |

### 3.3 `scripts/generate_evaluation_scenes.py`（重建或扩展固定场景库）

当前已生成的官方 v3 场景库位于 `configs/evaluation_scenes_v3.json`（4 任务 × 12 条 = 48 条），**日常评测无需重新生成**。如需为新任务或更大规模（如每任务 24 条）创建新版本清单，可运行：

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/generate_evaluation_scenes.py \
  --output=configs/evaluation_scenes_v3_large.json \
  --per-task=24 \
  --t0-per-task=16 \
  --seed=20261227
```

| 参数 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `--base-config` | `configs/base.yaml` | 基础环境、20 Hz 时序、相机与外观随机化默认配置。 |
| `--task-dir` | `configs/tasks` | 任务 YAML 目录（当前包含 `path_plate`、`pipe_top`、`square_tube_corner`、`trihedral_vertical` 四个 v3 任务）。 |
| `--output` | `configs/evaluation_scenes_v3.json` | 输出 JSON 路径；生成器采用原子写盘且**不会覆盖已完成的清单**（未完成中断时自动断点续生）。 |
| `--per-task` | `12` | 每个任务生成的总场景数（前 `t0-per-task` 条为 `T0`，其余为 `T1`；正反方向严格 50/50 交替）。 |
| `--t0-per-task` | `8` | 每个任务的 `T0` 标称场景数，且均匀分配到 `left / center / right` 三个桌面工作分区。 |
| `--seed` | `20261227` | 确定性主种子（与训练采集种子隔离）。 |
| `--max-candidates` | `40` | 单条场景允许尝试的最大候选种子数（须通过完整专家轨迹 IK、关节限位与无碰撞预检）。 |
| `--tasks` | 全部任务 | 可选空格分隔的任务名列表（如 `--tasks pipe_top path_plate`），便于小规模验证。 |

### 3.4 `scripts/visualize_rollouts.py`（从已有 `rollout.npz` 离线还原视频与轨迹图）

若历史评测运行时未开视频录制，无需重新推理大模型——直接从已保存的 `rollout.npz`、`summary.json`、`config.json` 与 `evaluation_scenes_v3.json` 离线高保真还原双相机预览视频（按任务复用单个 `WeldingEnv`，不做物理步进或 IK）并生成按任务汇总的轨迹与误差诊断图：

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
.pixi/envs/default/bin/python scripts/visualize_rollouts.py \
  --root=outputs/evaluation/sim2real_suite/<exp>/<timestamp>/T0 \
  --layout=side_by_side \
  --stride=2
```

| 参数 | 类型 / 默认值 | 含义 |
| :--- | :--- | :--- |
| `--root` | `Path`（必填） | 可指向整套 suite 目录、单个 Tier 目录、单个任务目录或单条 `episode_XXXXXX` 目录（自动递归扫描）。 |
| `--output_dir` | `Path \| None` / `None` | 可选独立输出目录；为 `None` 时视频原地写回各 `episode_XXXXXX/` 并更新 `summary.json`，总览图写入 `{root}/visualizations/`。 |
| `--layout` | `str` / `"side_by_side"` | `side_by_side` 输出单文件双视角+实时 HUD `preview.mp4`；`split` 分别输出 `global.mp4` 与 `wrist.mp4`。 |
| `--stride` | `int` / `2` | 抽帧步长（默认 `2` 输出 10 Hz 流畅预览，速度与体积翻倍优化；`1` 为全 20 Hz）。 |
| `--only_failed` | `bool` / `false` | 是否仅还原未通过主任务标准（`success=false`）的回合。 |
| `--tasks` | `list[str]` / `[]` | 可选任务过滤（如 `'["pipe_top","path_plate"]'`）。 |
| `--episodes` | `list[int]` / `[]` | 可选回合编号过滤（如 `'[0,3,5]'`）。 |
| `--skip_existing` | `bool` / `true` | 目标视频已存在时自动跳过，支持断点续渲染。 |
| `--render_videos` | `bool` / `true` | 是否还原 MP4 视频（设为 `false` 时仅零 GPU 秒级出轨迹诊断总览图）。 |
| `--render_plots` | `bool` / `true` | 是否生成按任务汇总的 `trajectory_overview_{task}.png`。 |
| `--workers` | `int` / `2` | 按任务并行的渲染进程数（每个任务复用 1 个环境；开启纯正运动学与静止帧 RGB 缓存，4 任务最高可设 `4`）。 |

---

## 4. 评测指标字典与报告解读

### 4.1 双档成功率：主任务成功率（`success`）vs 精焊进阶档（`precision_success`）

所有仿真闭环报告均只保留两档清晰成功率，日常横向对比优先看 **核心 6 项指标**（`success_rate`、`precision_success_rate`、`collision_rate`、`coverage_ratio_mean`、`cte_p95_mean_m`、`orientation_p95_mean_deg`），子分组（`per_task` / `by_tier` / `by_wrist_visibility`）仅输出紧凑的 8 项核心摘要：

- **`success`（主任务成功率，放宽门限）**：安全到达起焊点（≤ 10 mm）、走至焊缝末端 5% 区域（闭环圆管须先经过中段 35%–65%，防起点微抖动误判）、5 mm 覆盖率 ≥ 85%、方向一致率 ≥ 80%、无碰撞/动作违规/安全违规。
- **`precision_success`（精焊进阶参考档）**：在满足 `success` 的基础上，纯跟踪核心窗口（去首尾 5%）同时满足：
  - `coverage_precision >= 0.85`（3 mm 覆盖 ≥ 85%）
  - `cte_p95_m <= 0.0025`（CTE P95 ≤ 2.5 mm）
  - `cte_max_m <= 0.0050`（CTE Max ≤ 5.0 mm）
  - `orientation_p95_deg <= 3.0`（总姿态误差 P95 ≤ 3.0°）

### 4.2 核心跟踪与诊断字段速查

| 字段 | 单位 | 含义与排障指引 |
| :--- | :---: | :--- |
| `coverage_ratio` / `coverage_precision` | 比例 `[0,1]` | 5 mm（主任务）与 3 mm（精焊）100 等弧长区间覆盖率。 |
| `cte_p95_m` / `cte_max_m` | m | 纯跟踪核心窗口内的垂直横向误差 P95 与最大值；无跟踪帧时为 `null`。 |
| `normal_err_p95_m` / `lateral_err_p95_m` | m | **位置误差正交分解**：沿焊缝局部法向（焊高/离缝距离）与侧偏方向（左右跑偏）的 P95 误差，直接区分“高度不准”还是“左右跑偏”。 |
| `orientation_p95_deg` | ° | 纯跟踪段 SO(3) 测地姿态误差 P95。 |
| `tilt_p95_deg` / `roll_p95_deg` | ° | **姿态误差 Swing-Twist 分解**：工具轴倾角误差（影响焊枪角度）vs 绕工具轴自转滚转误差（影响腕部相机朝向）。 |
| `speed_mape` | 比例 | 纯跟踪段沿焊缝切向速度相对目标焊接速度的平均绝对百分比误差（如 `0.05` = 5%）。 |
| `chunk_seam_jump_p95_mm` | mm | 策略换块边界相邻步 TCP 位移相对局部正常步长的超额跳变 P95（量化换块抖动）。 |
| `recovery_arc_m` | m | 若入缝首帧误差 > 2.5 mm，首次收敛回 2.5 mm 以内所走过的焊缝弧长（`T3` 核心纠偏指标）。 |
| `corner_cte_p95_m` / `corner_orientation_p95_deg` | m / ° | 仅 `square_tube_corner` 输出：90° 转角过渡弧段（进度 40%–60%）专项位置与姿态误差。 |
| `clean_stop` / `premature_retreat` / `overrun_loop` | bool | **记忆与收尾诊断**：是否干净完成退出 / 未到 85% 进度就提前抬枪 / 闭合环（如圆管）绕圈超程（>115% 周长）或末端超时滞留。 |
| `diagnostics.sim_rtc` | dict | `T2` 遥测：总换块数 `chunks`、丢块数 `discarded_chunks`、回拉次数 `pullback_chunks`（有符号步长 < -0.5 mm）、平均/最大延迟步数、换块平移/姿态跳变 P95。 |
| `diagnostics.base_fence_violations` | int | `T2` 触发真机 Elfin Base 软围栏越界的指令步数（上真机前应为 `0`）。 |
| `metrics.success_ci95` / `cte_p95_ci95_m` | `[lo, hi]` | 确定性 Bootstrap 1000 次重采样得到的 95% 置信区间（样本 ≥ 2 条时生成）。 |
| `metrics.by_tier` / `by_wrist_visibility` | dict | 自动按 `T0/T1` 以及初始腕部视野 `visible/blind` 输出紧凑 8 项摘要，快速定位是否是腕部盲区卡死。 |
| `metrics.failure_breakdown` | dict | 未通过主任务成功率（`success=false`）回合的互斥主因计数：`setup_failure`、`collision`、`safety_or_action_violation`、`approach_missed_or_stalled`、`premature_retreat`、`overrun_or_no_stop`、`timeout_incomplete`、`incomplete_coverage_or_direction`。 |

### 4.3 `real_anchor` 真机开环锚点字段

默认自动扫描以下 4 个真机 v3 参考集（若某数据集目录不存在则自动跳过）：
- `datasets/real/elfin_welding_pipe_top_v3`
- `datasets/real/elfin_welding_path_plate_v3`
- `datasets/real/elfin_welding_vertical_v3`
- `datasets/real/elfin_welding_square_v3`

| 字段 | 含义与经验健康区间 |
| :--- | :--- |
| `start_stall_rate` | 真机第 0 帧预测整块末位位移 `< 1.5 mm` 的比例（检测 dwell 起点卡死，理想应接近 `0%`）。 |
| `track_dir_cos_mean` | 跟踪段预测块末位移与真机真实位移的余弦相似度（理想 `> 0.90`）。 |
| `track_speed_ratio_mean` | 跟踪段预测位移模长 / 真机真实位移模长（`1.0` 最佳，`< 0.5` 说明严重发虚/爬行）。 |
| `track_pos_err_mean_mm` / `track_rot_err_mean_deg` | 块末绝对 TCP 位置（mm）与姿态（°）零样本开环误差。 |

### 4.4 输出目录结构

运行 `scripts/evaluate_sim2real_suite.py` 后，产物统一写入：

```text
outputs/evaluation/sim2real_suite/{checkpoint_experiment}/{YYYY-MM-DD-HH-MM}/
├── suite_report.md         # 人类可读五层汇总 Markdown 表格（仿真闭环 + 真机锚点）
├── suite_report.json       # 机器可读完整 JSON（含 per_task / by_tier / by_wrist_visibility / CI95 / failure_breakdown）
├── T0/{exp}/{ts}/
│   ├── metrics_summary.json
│   └── {task_id}/episode_XXXXXX/{config.json, rollout.npz, summary.json}
├── T1/...
├── T2/...
└── T3/...
```
