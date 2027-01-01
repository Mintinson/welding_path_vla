# MS-VLA 分阶段实验

模型沿用 Traj-VLA-Qwen、DINOv2-L、SigLIP、Prismatic Qwen2.5、交织式动作专家和 Flow Matching。新增功能默认关闭。E0–E5 是使用同一预训练来源的独立监督实验。E6、E7 只训练 FlexRLT 的 Actor 和 Critic，依赖相应的监督模型。

新版 E5 直接使用原配置入口，网络结构与数据流见 [MS-VLA 架构说明](ms-vla-architecture.md) 和 [架构图](ms-vla-network.svg)。

## 实验顺序

| 阶段与配置 | 本阶段任务 | 对照与重点检查 |
| --- | --- | --- |
| [E0 基线](../configs/ms_vla_e0.yaml) | 双相机与任务条件保持不变，默认只读当前位姿，另测 50% 历史屏蔽。 | 比较 T3 接管纠偏、T0 全流程、圆环首尾和正常跟踪误差。 |
| [E1 时序记忆](../configs/ms_vla_e1.yaml) | 按序列训练持久记忆，联合预测阶段、进度和完成概率。 | 对比 E0 的首尾动作与退出时机，另查 E1 的阶段混淆和进度 MAE。 |
| [E2 视角路由](../configs/ms_vla_e2.yaml) | 在 E0 结构上为动作块的每个位置学习双相机权重。 | 对比 E0 的动作误差，按接近、跟踪、退出三段查看腕部权重。 |
| [E3 记忆与路由](../configs/ms_vla_e3.yaml) | 让记忆参与视角选择，联合训练两个模块。 | 对比 E1 看路由收益，对比 E2 看记忆是否改变圆环首尾的视角选择。 |
| [E4 局部控制](../configs/ms_vla_e4.yaml) | 在 E0 结构上加入腕部原图 ROI、局部查询和控制读出。 | 对比 E0 的跟踪段误差和动作块交界处的跳变。 |
| [E5 完整策略](../configs/ms_vla_e5.yaml) | 在 E3 上启用非对称视觉编码、分视角 LoRA 和 8 × 512 控制查询，导出 512 维特征供 E7 使用。 | 与 E3、E4 比较整体跟踪误差和退出时机，避免把多处改动归因于单个模块。 |
| [E6 残差基线](../configs/ms_vla_e6.yaml) | 冻结 E0，用展平的动作块训练残差策略。 | 与冻结的 E0 比较完成率、碰撞率和横向跟踪误差（CTE）。 |
| [E7 控制特征](../configs/ms_vla_e7.yaml) | 冻结 E5，用控制特征训练残差策略。 | 先与冻结的 E5 比较，再与相同交互和更新预算下的 E6 比较。 |

在同一组独立仿真场景上比较各组。当前配置关闭自动留出和训练中评估。E5 使用 v3.5 的全部 920 个回合，E0–E4 仍使用 v3 的 320 个回合。跨版本结果同时反映数据与架构变化，单模块消融应使用同一份数据。E0–E5 各自从 Prismatic 初始化，YAML 的 `includes` 只继承配置。E6、E7 分别加载 E0、E5 的 `checkpoints/last/pretrained_model`。若要单独衡量控制特征的收益，用同一 E5 权重增跑一次 E7，追加 `--feature_mode=action_chunk --output_dir=outputs/flexrlt/ms_vla_e7_action`。

## 1. 准备监督数据

E5 使用 `datasets/lerobot/weldpath_all_v3_5`，四任务共 920 个回合、425,050 帧。20 Hz，每次生成 20 个 9 维动作，默认执行 8 步后重新决策。启用短时运动时，状态采样时刻为 −0.4、−0.2 和 0 秒。

以下命令均在服务器仓库根目录执行。每个新开的 Zsh 终端先激活环境。

```zsh
micromamba activate welding_vla
```

E5 的记忆监督文件已生成在 `datasets/lerobot/weldpath_all_v3_5/meta/memory_targets.npz`。**Git 不同步 datasets 目录**，请把该文件随同一版数据复制到服务器的相同位置。E1、E3 使用各自数据集下的同名文件，不能跨版本复用。

只有重新导出、裁剪或缺失标注时才需要重建。脚本拒绝覆盖已有文件，可用 `--output` 另存。v3.5 合并了 v3 和 v3.5 共 8 个原始来源，重建需保留导出清单列出的原始轨迹和双相机视频。

```zsh
python scripts/build_memory_targets.py --dataset-root datasets/lerobot/weldpath_all_v3_5 --raw-root datasets
```

脚本按导出清单的 `idle_trim` 和 `video_storage` 复现每个回合的保留区间。v3.5 清单在运动前后分别保留 0 帧和 4 帧静止画面，H.264 直通模式还会把起点回退到双相机共同关键帧。旧清单没有 `idle_trim` 时使用完整轨迹。

原始命令 i 指向下一状态，因此脚本先将命令 i−1 的进度对齐到观测 i，再按导出区间截取并逐帧核对阶段和 TCP 位置。只有原始首帧补零。进度来自专家计划，实际回退或偏轨时可能与沿缝投影不同。

| 数组 | 形状 | 语义 |
| --- | --- | --- |
| phase | [N] | 0 接近，1 避障预对准，2 跟踪（含入缝纠偏），3 退出。 |
| progress | [N] | 有向参考弧长进度，范围 0 到 1。 |
| completion | [N] | 跟踪结束后为 1，仿真以进入退出段为准。 |
| recovery_window | [N] | 专家逐帧纠偏标记，供核验和分组统计，不输入模型。 |

N 为 LeRobot 总帧数，原三类 `phase_index.npz` 保持不变。普通示范 522 条，含纠偏的示范 398 条。阶段与窗口以当前命令为准，只有进度使用上一条命令。训练仍从前三个数组读取监督，部署无需这些标签。

- **避障预对准**共 237 条。只把 `pre_align` 横移窗口的 3,462 帧标为对准，其后的正常下探恢复为接近。
- **入缝纠偏**共 161 条。`entry_recovery` 的 2,970 帧已沿焊缝前进，保留跟踪阶段和参考进度。纠偏结束不触发完成，进入退出段才标记完成。

## 2. E0–E5 单机双卡监督训练

E0–E5 新训练默认关闭短时运动输入（`use_state_history: false`）和额外语义缩放（`scale_context_embeddings: false`）。送入 Qwen 的语义图像和文本向量不再额外乘以 √896，独立 DINO 几何分支和机器人状态保持原有尺度。无需追加命令行参数。旧检查点推理和续训沿用其保存的设置，比较历史输入时应确保各组缩放设置一致。

### E0 状态历史对照

直线匀速跟踪时，仅凭过去的速度就容易预测下一段轨迹。为检验偏离焊缝后的纠偏能力，两次训练使用同一份 E0 配置、同一数据和更新预算，只改变短时运动输入。当前 13 维状态、相对动作的 TCP 锚点、图片和监督标签都保持原样。

| E0 跑法 | `use_state_history` | `state_history_dropout` | 推理时的输入 |
| --- | --- | --- | --- |
| 无历史，当前默认 | false | 0 | 仅当前状态，无运动编码器 |
| 历史屏蔽 | true | 0.5 | 当前状态和实测运动，推理不随机屏蔽 |
| 完整历史对照 | true | 0 | 当前状态和实测运动 |

服务器上按顺序跑下面两条命令，每次均占用两张 A100。独立输出目录保留原来的 `outputs/train/ms_vla_e0`。可先在命令末尾追加 `--dry_run=true` 核对参数。两组均从预训练基座初始化，不能从旧 E0 续训来切换历史结构。

```zsh
micromamba activate welding_vla

# 先训练无历史 E0
CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
  --multi_gpu --num_machines=1 --num_processes=2 --mixed_precision=bf16 \
  scripts/train_policy.py --config_path=configs/ms_vla_e0.yaml \
  --training.resume=false --training.output_dir=outputs/train/ms_vla_e0_no_history

# 第一组结束后，再训练历史屏蔽 E0
CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
  --multi_gpu --num_machines=1 --num_processes=2 --mixed_precision=bf16 \
  scripts/train_policy.py --config_path=configs/ms_vla_e0.yaml \
  --use_state_history=true --state_history_dropout=0.5 \
  --training.resume=false --training.output_dir=outputs/train/ms_vla_e0_history_dropout
```

训练入口只覆盖指定的历史参数。恢复同一组训练时指定对应的 `--training.output_dir` 和 `--training.resume=true`，去掉两个历史参数，由检查点恢复。若要训练完整历史对照，使用第二条命令并将概率改为 0、输出目录改为新的空目录。比较 E1–E5 与 E0 时，使用同样关闭短时运动输入和额外缩放的 E0 权重。

### 直接训练当前 E5

在服务器仓库根目录执行。E5 从 Prismatic 和视觉预训练权重初始化，不需要先训练 E0–E4。预览应显示 920 个回合、425,050 帧，`steps` 和 `scheduler_decay_steps` 均为 150190，输出目录为 `outputs/train/ms_vla_e5_v3_5`。先核对训练预览，确认 `use_state_history` 和 `scale_context_embeddings` 都为 `false`，`use_task_memory`、`use_view_router`、`merge_global_only` 和 `vision_lora_per_view` 已开启，`wrist_roi_size=336`、`control_query_dim=512`。

```zsh
micromamba activate welding_vla
sha256sum datasets/lerobot/weldpath_all_v3_5/meta/memory_targets.npz
python scripts/train_policy.py --config_path=configs/ms_vla_e5.yaml --dry_run=true
```

本次生成的监督文件 SHA256 为 `6861a7417190e2bb62b1a583365b0069c2c7ba1a9236fb3efece6c868fc6f689`。核对无误后用两张 A100 从头训练，旧 v3 输出保留。

```zsh
CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
  --multi_gpu --num_machines=1 --num_processes=2 --mixed_precision=bf16 \
  scripts/train_policy.py --config_path=configs/ms_vla_e5.yaml \
  --training.resume=false
```

训练 E1–E4 时，将命令中的 `ms_vla_e5.yaml` 换成对应配置。E7 对应的基座改从 `outputs/train/ms_vla_e5_v3_5/checkpoints/last/pretrained_model` 读取新权重，需要重建回放特征并重新训练 Actor 和 Critic。

**E5 默认训练 10 个完整 epoch。** v3.5 共 30,037 个决策窗口，双卡每卡 1 条，每轮最后一批补齐 1 条，每轮 15,019 步，共 150,190 步。学习率预热保持 1,000 步，余弦衰减持续到最后一步。训练日志中的 `epch` 按窗口数计算。更换数据、卡数或每卡批量后，按 `10 × ceil(窗口数 / 全局批量)` 同步调整总步数和衰减步数。

`training.batch_size` 按每卡计算。E0、E2、E4 每卡 16 帧，双卡每步共 32 帧。E1、E3、E5 每卡 1 条序列，双卡每步最多 32 个有效监督决策，预热和补帧不计入。E0–E4 保持 100,000 步。各组每 10,000 步及训练结束时保存到各自的 `outputs/train/ms_vla_e*/checkpoints/`。

### 模块与训练细节

- **记忆**使用 8 个 256 维查询，从全局和腕部 DINO 特征、语言和当前状态中读取信息。关闭短时运动只会屏蔽第 5 路运动特征，跨决策的任务记忆照常更新。每个决策只更新一次。池化状态注入动作专家，并预测阶段、进度和完成概率。默认在流匹配损失上分别加权 0.1、0.1、0.05。
- **序列**按每 8 帧一次的决策间隔切窗，枚举全部起始偏移。LeRobot 按窗口打乱和分片，单个窗口不会跨回合。带记忆时 batch_size 计序列数，默认每卡 1 条。前 16 步在无梯度模式恢复状态，随后 16 步做截断反传。越界补帧不更新状态，不计损失。不能与逐帧阶段重采样同时启用。
- **长回合**默认 16 步预热覆盖 6.4 秒，窗口间不共享可变缓存。若需要复原完整历史，把 `memory_burn_in` 设为 `null`，将从该偏移的回合起点分块重建，增加解码和视觉计算开销。
- **路由**在每层几何交叉注意力中分别对全局和腕部做 softmax。动作隐状态、语言和任务状态决定每个动作位置的权重。缺失视角被屏蔽。显式掩码下两路都无效时，几何融合输出为零。
- **E5 非对称视觉**将两张全图缩放到 224 × 224，只合并全局语义网格。Qwen 读取全局 64 个和腕部 256 个视觉 token，几何分支仍保留每路 256 个位置。两台相机分别训练视觉末端 LoRA，腕部全图和 ROI 使用同一套腕部 DINO 适配器。
- **腕部读出**从原图裁剪固定 ROI。E4 保持 224 × 224 和 8 × 256 查询，E5 使用 336 × 336 和 8 × 512 查询。E5 的 576 个局部位置同时供动作专家和控制查询读取，查询结果池化后投影，最终拼接 128 维观测、128 维任务状态和 256 维局部特征。全部特征通过动作条件投影接受动作监督。独立的动作预测辅助损失默认关闭，可用 `control_loss_weight` 启用。

## 3. 评测

### E0 双卡并行闭环评测

训练结束后，在同一个 Zsh 终端运行。每卡独立加载一组模型，同一组内顺序执行 T0 全流程和 T3 接管测试。评测读取检查点里的网络和预处理配置。两组使用相同的 v3 场景、碰撞规则和 5 mm / 3° 扰动。首次冒烟测试可给脚本加 `--scene_limit=1`，每个任务只跑一个场景。

```zsh
micromamba activate welding_vla

evaluate_e0_history() {
  local gpu="$1" run="$2" clear="$3" tiers="$4"
  CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" MUJOCO_GL=egl \
    python scripts/evaluate_sim2real_suite.py \
    --app_config=configs/ms_vla_e0.yaml \
    --checkpoint="outputs/train/${run}/checkpoints/last/pretrained_model" \
    --tiers="$tiers" --t3_clear_state_history="$clear" \
    --t3_position_offset_m=0.005 --t3_rotation_offset_deg=3.0 \
    --output_root="outputs/evaluation/e0/${run}/clear_${clear}"
}

evaluate_e0_history 0 ms_vla_e0_no_history true '["T0","T3"]' &
evaluate_e0_history 1 ms_vla_e0_history_dropout true '["T0","T3"]' &
wait
```

**如何区分两种 T3。** 默认 `true` 在成功施加瞬时偏置后清空短时运动历史，防止 5 mm 的位移跳变在 0.2 秒差分中产生约 25 mm/s 的额外速度。任务记忆继续保留。设为 `false` 可复现原来的保留历史模式，观察模型对速度突变的敏感度。无历史 E0 无需重复跑这两种模式。

在同一终端中对历史屏蔽模型做配对测试，复用上面的函数。两条命令使用不同输出根目录，避免同时写入同名报告。

```zsh
evaluate_e0_history 0 ms_vla_e0_history_dropout true '["T3"]' &
evaluate_e0_history 1 ms_vla_e0_history_dropout false '["T3"]' &
wait
```

若第一轮已跑完，直接复用其 `true` 结果，只补跑 `false` 即可。旧 E0 也可按两种模式重测，将函数的第二个参数换成 `ms_vla_e0`，若权重按步数单独存放则把 `--checkpoint` 指向对应的 `pretrained_model`。固定同一步数、场景和仿真版本比较 `suite_report.md` 中的成功率、碰撞率、覆盖率和 CTE P95。单回合 `summary.json` 的 `diagnostics.handoff` 可核对实际扰动和历史是否清空。详见[固定场景评测](fixed-scene-evaluation.md)。

### 离线和开环验证

以下以 E5 v3.5 为例。评估其他阶段时，按实际使用的数据集、配置和检查点替换路径，保持评估回合与 RTC 延迟一致。

```zsh
python scripts/evaluate_policy.py --config_path=configs/ms_vla_e5.yaml --policy.checkpoint=outputs/train/ms_vla_e5_v3_5
python scripts/open_loop_eval.py --config_path=configs/ms_vla_e5.yaml --checkpoint=outputs/train/ms_vla_e5_v3_5 --episodes='[79,80,82]' --mode=sync --plot=false --output_dir=outputs/eval/ms_vla_e5_v3_5
python scripts/open_loop_eval.py --config_path=configs/ms_vla_e5.yaml --checkpoint=outputs/train/ms_vla_e5_v3_5 --episodes='[79,80,82]' --mode=rtc --rtc_delay=1 --plot=false --output_dir=outputs/eval/ms_vla_e5_v3_5
```

当前 v3.5 导出的管口示例中，回合 79 是普通示范，80 含预对准，82 含入缝纠偏。跨数据集比较时应确认回合与训练划分。离线抽帧评估先按回合恢复历史，只对目标帧计算流匹配损失与归一化动作 MAE。开环 NPZ 的 `phase_logits`、`progress`、`completion` 和 `view_weights` 随启用模块写出，第一维与 `chunk_starts` 对齐。视角权重取最后一次去噪的最后一层，末维顺序为全局、腕部。

优先检查首尾阶段混淆、退出时机和换块跳变。同步与 RTC 在完全相同的实测观测序列上应给出相同的记忆进度。闭环精度和恢复能力需另在相同仿真场景比较完成率、CTE RMSE、CTE P95 与姿态误差。

## 4. E6、E7 双卡并行仿真

确认 E0、E5 的权重已就绪。E6 原配置仍指向旧的 `outputs/train/ms_vla_e0`。如需使用本次无历史 E0，给 E6 追加 `--base_checkpoint=outputs/train/ms_vla_e0_no_history/checkpoints/last/pretrained_model` 并使用新的输出目录。FlexRLT 脚本使用单进程，每组独占一张卡完成推理、渲染和更新。可在两个已激活 `welding_vla` 的终端分别执行以下命令，保持两张卡均可见。

```zsh
# 终端 1
python scripts/train_flexrlt_sim.py --config_path=configs/ms_vla_e6.yaml \
  --device=cuda:0 --render_gpu_device_id=0
```

```zsh
# 终端 2
python scripts/train_flexrlt_sim.py --config_path=configs/ms_vla_e7.yaml \
  --device=cuda:1 --render_gpu_device_id=1
```

默认先用冻结基座采集 20 个预热回合，再训练 200 个回合，每 25 个回合评估一次。在各自的 `outputs/flexrlt/ms_vla_e*/metrics.jsonl` 中，对照 `eval_base` 和 `eval` 查看残差策略带来的变化。

两组默认跑 pipe_top，块长与子采样步距都是 8。冻结策略后优先使用真实决策缓存的特征，缺失的回放点从回合开头按时间顺序重建。人工接管沿用原有被动记录，停稳后再重放实测运动。更换基座或记忆权重后需要重建特征，不能直接混用旧缓冲区。

直接调用 `policy.predict_output(batch, previous=memory)` 返回动作、可选控制特征、诊断和下一记忆；调用方需要显式传回记忆。使用 `LeRobotRuntime` 时由运行时管理，回合开始调用 `reset()`。同一时间戳的重复推理只读快照，任务变化清空旧状态和动作队列。阶段与完成头仅供诊断，不接管操作员确认、控制器围栏或停止逻辑。

## 本次验证范围

- E0 无历史和 50% 历史屏蔽两组训练预览均读取 320 个回合、每卡 16 帧。对同一批两帧真实示范，分别读取 1 个和 3 个状态时刻，核对当前 13 维状态和全部 20 × 9 相对动作标签逐项一致。小模型验证了训练屏蔽、评测关闭、预热与监督共用窗口掩码。
- 用原始 E0 100k 权重在同一个 `path_plate` 场景（种子 20260806）试跑 T3，偏置均为 5 mm / 3°。保留历史时第 31 步碰撞，清空时第 214 步碰撞。两次均未成功。该检查仅验证评测链路，新 E0 仍需独立训练和完整场景评测。
- 旧 v3 裁剪后的 320 个回合均通过 TCP 和阶段对齐检查，进度从 0 单调非递减至 1。接近 65,151 帧、跟踪 77,321 帧、退出 11,189 帧，完成标签与退出阶段一致。
- E5 v3.5 共 30,037 个决策窗口。920 个回合均核对了 TCP、阶段、纠偏标记、进度和完成标签。进度均从 0 单调非递减至 1。接近 182,959 帧、对准 3,462 帧、跟踪 206,143 帧、退出 32,486 帧。已分别用两类纠偏的真实窗口验证完整预训练模型与 PEFT 的 BF16 前向，损失和各项输出均为有限值。
- 缩小模型测试覆盖原图裁剪、视角梯度隔离、PEFT 保存与合并重载，以及记忆、路由和缓存。工作站以 CPU 和 Gloo 运行双进程 BF16 测试，完成两次优化更新并检查两份模型的 LoRA 参数校验值。因本机 oneDNN 不支持该反向路径，仅在测试进程中关闭了 oneDNN。
- 完整预训练权重下的收敛、GPU 显存和延迟、跨任务效果与真机表现尚未验证。没有连接机械臂。
