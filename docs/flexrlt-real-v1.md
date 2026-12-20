# 真机 FlexRLT V1 · SmolVLA 与三阶段共享残差头

本版用于固定工位的 `pipe_top`。默认 [真机训练配置](../configs/flexrlt_smolvla_real_pipe_top.yaml) 从 [部署配置](../configs/real_deploy_pipe_top.yaml) 的 `policy.checkpoint` 读取冻结的 SmolVLA 检查点。真机跟踪能力、GPU 实时性和在线 RL 收益仍需现场验证。

## 1. 操作流程

| 控制阶段 | 进入方式 | 下发动作 | 回合后如何学习 |
|---|---|---|---|
| APPROACH | 初始位确认后按 `g` 或回车 | 只使用基座 | 保留轨迹，不入 TD 或 BC |
| ALIGNMENT | 接近局部对准区域按 `a` | 预热后允许共享 Actor 修正 | 奖励靠近对准目标的位置、姿态改善，使用可表达的局部恢复 BC |
| TRACKING | 对准后按 `s` | 预热后允许同一 Actor 修正 | 奖励沿缝进度、位置、姿态、速度和平滑度，使用纯跟踪 BC |
| PASSIVE | 按 `i` 停止自主输出并交接 | 本回合不再自主下发 | 记录完整示教轨迹，按 DO 与连续性分段 |

- 接近时直接按 `s` 无效。阶段由操作员给出，部署无需知道参考焊缝。没有基于未来按键或几何真值的在线阶段判断。
- 自主结束按 `c`。接管后须等示教脚本停止且 DO 低，再按 `c` 确认。按键只请求结束。回合后评分会分别检查起点位置与角度、有效覆盖、终点位置与角度以及是否介入。
- `r` 作废，`q` 退出。人工控制下的作废也须先确认停稳且 DO 低。两者都不训练、不推进预热计数。设备异常不补造停留动作，故障、未交接或退出会锁住自动复位。
- 首次训练在没有参考文件时采集完整示教，产生 `reference_seam.npz` 和独立 `workcell.json`。后者记录主机、任务、方向、TCP、UCS、基座外参和初始关节。已有参考但缺工位记录时不会猜测初始关节。另设参考路径时，工位文件写在其同目录，重启需用 `--workcell_path` 显式指定。
- 训练与多回合评测在允许复位时沿用现有复位流程。独立部署只跑一个回合，不自动复位。软件按键与残差限幅均不能代替现场独立保护。

### 终端反馈

交互终端用青色显示等待提示和按键回显，绿色显示阶段切换和策略，黄色显示接管和警告，红色显示错误。重定向日志或设置 `NO_COLOR=1` 后使用纯文本。`[KEY a] received` 表示收到按键，看到 `[PHASE] a accepted | APPROACH -> ALIGNMENT` 才表示阶段已切换。预热期间 `[POLICY]` 会显示 `Actor OFF`。

自主执行时每约两秒报告一组数据。比较 `cmd`（已提交目标）和 `tcp`（实测位姿）的净位移与净转角。`receipts` 是这段时间内完成的目标数，`empty_ticks` 是本回合首次推理完成后累计的空队列拍数。`[LOW TCP MOTION]` 表示实测净变化未超过运动门限，往返运动也可能出现该提示。`[NO RECEIPTS]` 表示没有新回执，无法据此判断 TCP 是否静止。提示不触发额外动作。逐块遥测保存在训练和评测回合的 NPZ 元数据中。

## 2. 同一推理链路

[真机加载入口](../src/welding_path_vla/rl/real_run.py) 调用策略工厂，校验基座内容摘要，冻结权重并运行设备及前缀自检。[公共回合函数](../src/welding_path_vla/rl/session.py) 统一调用 `propose_and_refine`，处理双相机观测、公开阶段、基座动作、同次前向特征、限幅、解码与控制权切换。同步和 guided 各有一种调度，三端都调用这里的同一个实现。

| 入口 | 仅该入口需要的行为 |
|---|---|
| [训练](../scripts/train_flexrlt_real.py) | 采集探索、原始留档、回合后标注和梯度更新。预热和纯 BC 关闭探索 |
| [独立评测](../scripts/eval_flexrlt_real.py) | 固定策略、按回合重设基座种子、可选回合后外部评分。无评分参考时成功为 null |
| [部署](../scripts/test_elfin_control.py) | 指定 `--flexrlt_checkpoint` 后只加载 Actor 包。不加载 Critic、优化器或焊缝参考 |

基座采样和 Actor 探索使用不同的配置。关闭探索不等于关闭 Flow 采样。对照时需配对基座权重、种子、精度、任务、RTC 调度与起始状态。真实线程延迟仍可能改变实际播放序列。

### 策略适配边界

[特征适配器](../src/welding_path_vla/policies/rl_features.py) 只处理如何在同一次前向取得 `[B,H,9]` 归一化相对动作与 `[B,Z]` 公开特征。

1. `feature_mode=auto` 优先复用策略的 `predict_action_chunk_with_features`。VLA-Adapter 沿用 query 池化。
2. SmolVLA 使用最后一个上下文化的前缀状态 token。本地模型为 960 维、30×9 动作、14 维本体与方向。当前实现依赖 LeRobot 的文本末层归一化及 `prefix_length=0`。升级模型后须重新回放。
3. 新策略可注册 `FEATURE_ADAPTERS[policy_type]`。只提供动作块的策略可显式选 `feature_mode=action_chunk`，把完整动作块展平作为特征。这一路没有额外视觉隐状态。未知策略在 auto 下报错。
4. 基座仍须有兼容的 LeRobot 加载器、相对 xyz + rot6d 编解码和归一化器。没有 guided 能力的策略使用 `--rtc_mode=off`，并按模型能力配置去噪参数。更换基座、动作表示或任务时使用新目录，不复用旧缓存和权重。

### Actor 和双 Q

一个 256×256 隐层残差头共享两个阶段。本体末尾追加 `[alignment, tracking]` 两个公开位。没有新历史特征。输出层权重与偏置置零，关闭参考丢弃。行为采样、目标平滑与 Actor 优化使用同一合成公式。

```text
delta = clamp(max_delta_std * tanh(raw) + noise, -max_delta_std, max_delta_std)
action = base + delta
```

默认 `max_delta_std=0.35`，单位为归一化动作标准差。解码后另查相邻位移、角差、实测跟随偏差及软围栏。配置中的 5 mm、5°、15 mm 为待现场核定的试验值。零修正时 guided 直接保留原世界系点。

双 Q 另读基座窗口与 8 维特权量，含两个带符号横向误差、三维旋转误差、进度、瞬时质量和有效位。对准时进度取零，质量由到对准目标的三维距离和姿态误差计算。缺参考不生成几何 TD。轨迹质量分数不代表焊缝成形质量。

### 圆环标注与入缝条件

真机训练和独立评测均在回合结束后调用同一个评分函数。配置 `seam_mode` 不改变运动、切换时机或 Actor 输入。SmolVLA 的 `pipe_top` 配置选用 `closed_local`，只适用于允许从圆环不同位置入缝的任务。要求固定工艺起点时，应在训练、重建、评测三处一致选择 `closed_fixed`。

| 模式 | 对准目标 | 跟踪结束位置 |
|---|---|---|
| `closed_local` | 整条参考折线上距 TCP 最近的位置和对应姿态，拒绝明显反向入缝 | 首个跟踪观测在参考上的投影 |
| `closed_fixed` | 示教起点和对应姿态 | 示教起点 |
| `open` | 示教起点和对应姿态 | 示教终点，保留前向局部投影 |
| `auto` | 首尾间距不超过完成容差、弧长超过两倍容差时按 `closed_local`，其余按 `open` | 随所选模式 |

闭合模式面向不自交的圆环。距离和姿态始终取最近投影。沿示教方向按相邻投影的有符号最短弧差累计 `laps`，因此跨过文件首尾后仍按实际位置计分。`progress` 为从本回合入缝点起已到达的最大正向进度，封顶 1。`coverage` 只累加首圈中新经过、相邻两点都在带内且弧差未超过投影窗口的部分。反复经过、反向、离带重入与多走的圈段不重复计进度奖励。

`alignment_mm` 是切换到跟踪时的对准距离，`return_mm` 是末帧到目标结束位置的距离。完成须在自主结束时同时满足一圈弧长容差、覆盖率、位置和姿态条件。覆盖率为 1 并不保证完成。评测成功还要求通过对准且未发生接管。超圈不会触发自动停机。

### 队列与回放

复用 [生产 RTC 引擎](../packages/lerobot_robot_welding/lerobot_robot_welding/rollout.py) 的延迟估计、队列合并及遥测。预计前缀为 d，实际消耗为 k。只精修完整窗口 `[d,d+C)`。k 小于 d 时保留旧前缀来源，k 大于 d 时跳过已经错过的点。预热时按 `a`、`s` 以及在线从接近进入对准时，保留与阶段无关的基座队列和在途提案。旧阶段可能带有 Actor 修正时，切换会丢弃其未提交点与在途结果，等待新阶段提案。停止后返回、无有效后缀的结果不入队。已提交点按原阶段归属，跨阶段播放的基座点不计入旧阶段的 TD 动作掩码。

[回合后标注](../src/welding_path_vla/rl/real_replay.py) 使用真实在线提案，按相邻决策观测区间聚合 L 步折扣回报，非终态使用 γ 的 L 次方。零播放与缺失后继不拼接，阶段和控制权边界不跨段 bootstrap。阶段末若在途提案从未播放，允许保留更早决策的已承诺前缀，把终奖给实际播出末帧的有效决策。`td_terminals` 分阶段报告入库终止样本数。部分播放按回执掩码加权。异步前缀仍带来因果归属近似，须检查 `played_fraction`、`zero_played` 与 `empty_ticks`。默认实际播放比例低于 0.5 暂停 TD 和后续回合。

人工轨迹只进 BC。两端 DO 高才是跟踪。首次高电平前、两端均在入缝位置 10 mm 内的低电平动作是恢复候选。局部模式用首次 DO 高电平时的参考投影确定人工入缝位置，排除从其他位置返程的动作。跨边沿、大跨度回程、离开和时间不连续动作不拼窗。基座与示范使用同一 TCP 锚点和窗口偏移。人工轨迹无法复原在线引导前缀，按当回合延迟中位数作离线近似。超限点和补齐点不反传。按 `bc_windows` 分阶段检查有效窗口数。`demo_points` 和 `bc_points` 分别统计候选与可监督点数，重叠窗口会重复计数。

## 3. 配置、验证和产物

### 从旧预热记录离线重建

旧版奖励快照不能直接与新标签混用。以下命令只读取本地文件，要求完整连续的预热回合、尚未覆盖的 Buffer、与 BC 一致的 Actor 和匹配的基座及工位摘要。输出目录必须尚不存在。

```bash
HF_HUB_OFFLINE=1 pixi run --as-is python scripts/rebuild_flexrlt_real.py \
  --source outputs/flexrlt/smolvla_pipe_top_real_v2 \
  --output outputs/flexrlt/smolvla_pipe_top_real_tracking \
  --seam-mode closed_local \
  --rl-phases tracking
```

重建复用当时真实的基座提案、回执和对应阶段的原有人工 BC 监督掩码，不会生成新的恢复示范；可通过 `--rl-phases` 过滤保留的公开阶段（如仅保留 `tracking`，让 `alignment` 阶段继续由冻结基座运行）。新目录包含原始记录副本、独立工位配置、参考、重算指标、Buffer、带最新阶段配置的 `actor_bc.pt` 与重新预热的双 Q。选择续训时需指定新目录、原预热回合数以及一致的模式。训练快照中的 `critic_ready` 只表示预热完成。

以下离线检查不连接设备。第二条需要本地检查点、SmolVLM 缓存和完整 HIL 示范。可通过 `FLEXRLT_REPLAY_ROOT` 设置回放目录。

```bash
pixi run --as-is python -m pytest -q tests/test_flexrlt.py tests/test_flexrlt_real.py
HF_HUB_OFFLINE=1 FLEXRLT_LOCAL_REPLAY=1 pixi run --as-is python -m pytest -q tests/test_flexrlt_real_replay.py
```

下列命令默认只做设备自检，会连接控制器和相机。后两条需已有推理包。实际运动另需显式授权 `--execute=true`、交互终端和工位核验。切勿将离线通过视为真机放行。

```bash
CFG=configs/flexrlt_smolvla_real_pipe_top.yaml
RUN=outputs/flexrlt/smolvla_pipe_top_real
pixi run --as-is python scripts/train_flexrlt_real.py --config_path="$CFG"
pixi run --as-is python scripts/eval_flexrlt_real.py --flexrlt_checkpoint="$RUN/actor.pt" --workcell_path="$RUN/workcell.json" --reference_seam_path="$RUN/reference_seam.npz"
pixi run --as-is python scripts/test_elfin_control.py --flexrlt_checkpoint="$RUN/actor.pt" --workcell_path="$RUN/workcell.json"
```

- 预热默认 20 回合。初始 BC 默认 100 步，随后复制目标 Actor，Critic 预热 500 步。缺少有效示范或自主数据时继续冻结基座。在线 UTD 默认 1，上限每回合 150 步。只做 BC 可设置 `--td_enabled=false`。预热回合数不代表训练质量。
- `episodes/` 保存自主视频、状态、决策、来源与回执，`hil_episodes/` 保存人工轨迹。原始文件在训练更新前写出。`metrics.jsonl` 记录训练结果。`latest_flexrlt.pt` 与 `buffer.npz` 用于 `--resume=true`。旧直接动作 Actor 不兼容。`actor_bc.pt` 和 `actor.pt` 分别是初始 BC 与当前推理包。
- 同一工位先做冻结基座与零残差的节拍、接管、停止和标定检查，再做 3+3 回合流程检验。评测冻结基座时用相同配置、省略推理包并单独设评测目录。比较基座、BC、TD3+BC 时保持相同示范预算。若在线阶段新增示范，须补齐纯 BC 对照。按独立回合汇总无纠偏成功率和误差分位数，不能拿人工完成当自主成功。
- V1 只实现逐点 9D 残差。12D 结构化残差、多任务联合训练和更多基座的真机验收留在[扩展设计](flexrlt-real-implementation.md)。
