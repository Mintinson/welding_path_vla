# MS-VLA 分阶段实验

模型沿用 Traj-VLA-Qwen、DINOv2-L、SigLIP、Prismatic Qwen2.5、交织式动作专家和 Flow Matching。新增功能默认关闭。E0–E5 是使用同一预训练来源的独立监督实验。E6、E7 只训练 FlexRLT 的 Actor 和 Critic，依赖相应的监督模型。

## 实验顺序

| 阶段与配置 | 本阶段任务 | 对照与重点检查 |
| --- | --- | --- |
| [E0 基线](../configs/ms_vla_e0.yaml) | 用双相机几何注意力、独立任务条件和短时状态历史训练四任务策略。 | 分任务记录动作 MAE，保留圆环起点、终点和退出段的预测轨迹。 |
| [E1 时序记忆](../configs/ms_vla_e1.yaml) | 按序列训练持久记忆，联合预测阶段、进度和完成概率。 | 对比 E0 的首尾动作与退出时机，另查 E1 的阶段混淆和进度 MAE。 |
| [E2 视角路由](../configs/ms_vla_e2.yaml) | 在 E0 结构上为动作块的每个位置学习双相机权重。 | 对比 E0 的动作误差，按接近、跟踪、退出三段查看腕部权重。 |
| [E3 记忆与路由](../configs/ms_vla_e3.yaml) | 让记忆参与视角选择，联合训练两个模块。 | 对比 E1 看路由收益，对比 E2 看记忆是否改变圆环首尾的视角选择。 |
| [E4 局部控制](../configs/ms_vla_e4.yaml) | 在 E0 结构上加入腕部原图 ROI、局部查询和控制读出。 | 对比 E0 的跟踪段误差和动作块交界处的跳变。 |
| [E5 完整策略](../configs/ms_vla_e5.yaml) | 将局部控制加入 E3，导出 512 维控制特征供 E7 使用。 | 对比 E3 看局部控制收益，对比 E4 看记忆与路由的联合收益。 |
| [E6 残差基线](../configs/ms_vla_e6.yaml) | 冻结 E0，用展平的动作块训练残差策略。 | 与冻结的 E0 比较完成率、碰撞率和横向跟踪误差（CTE）。 |
| [E7 控制特征](../configs/ms_vla_e7.yaml) | 冻结 E5，用控制特征训练残差策略。 | 先与冻结的 E5 比较，再与相同交互和更新预算下的 E6 比较。 |

先在同一组留出圆环上比较 E0、E1，再依次验证视角路由和局部控制。E0–E5 各自从 Prismatic 初始化，YAML 的 `includes` 只继承配置。E6、E7 分别加载 E0、E5 的 `checkpoints/last/pretrained_model`。若要单独衡量控制特征的收益，用同一 E5 权重增跑一次 E7，追加 `--feature_mode=action_chunk --output_dir=outputs/flexrlt/ms_vla_e7_action`。

## 1. 准备监督数据

当前默认数据为 `datasets/lerobot/weldpath_all_v3`，四任务共 320 个回合，首尾静止帧裁剪后共 153,661 帧。20 Hz，每次生成 20 个 9 维动作，默认执行 8 步后重新决策。训练、测试和部署均保留实测状态历史，采样时刻为 −0.4、−0.2 和 0 秒。

以下命令均在服务器仓库根目录执行。每个新开的 Zsh 终端先激活环境。

```zsh
micromamba activate welding_vla
```

E1、E3、E5 需要数据集内的 `meta/memory_targets.npz`。上传服务器时将它与本次导出的数据一起复制。重新裁剪或追加回合后需重新生成，旧文件请先移走。若文件缺失，在有原始轨迹和双相机视频的机器上执行以下命令。

```zsh
python scripts/build_memory_targets.py --dataset-root datasets/lerobot/weldpath_all_v3 --raw-root datasets
```

脚本按导出清单的 `idle_trim` 和 `video_storage` 复现每个回合的保留区间。当前配置在运动前后分别保留 2 帧和 4 帧静止画面，H.264 直通模式还会把起点回退到双相机共同关键帧。旧清单没有 `idle_trim` 时使用完整轨迹。

原始命令 i 指向下一状态，因此脚本先将命令 i−1 的进度对齐到观测 i，再按导出区间截取并逐帧核对阶段和 TCP 位置。只有原始首帧补零。进度来自专家计划，实际回退或偏轨时可能与沿缝投影不同。

| 数组 | 形状 | 语义 |
| --- | --- | --- |
| phase | [N] | 0 接近，1 对准，2 跟踪，3 退出。现有仿真只监督 0、2、3。 |
| progress | [N] | 有向参考弧长进度，范围 0 到 1。 |
| completion | [N] | 跟踪结束后为 1，仿真以进入退出段为准。 |

N 为 LeRobot 全局帧数。原三类 `phase_index.npz` 不变。真机数据需要独立生成同格式的标注，使用可靠的阶段信号和连续的沿缝投影。缺少对准正样本时不能将四类输出用于自动切换阶段。三个数组只用于监督，部署无需参考焊缝或进度标签。

## 2. E0–E5 单机双卡监督训练

先用单进程预览基线和记忆实验的训练计划，核对数据划分、批量和输出目录。预览不会启动训练。

```zsh
python scripts/train_policy.py --config_path=configs/ms_vla_e0.yaml --dry_run=true
python scripts/train_policy.py --config_path=configs/ms_vla_e1.yaml --dry_run=true
```

准备好 Prismatic 和视觉预训练权重后，在当前终端定义一次函数。Accelerate 会在 GPU 0 和 1 上各启动一个进程，共同训练一个模型。

```zsh
train_ms_vla() {
  CUDA_VISIBLE_DEVICES=0,1 accelerate launch \
    --multi_gpu --num_machines=1 --num_processes=2 --mixed_precision=bf16 \
    scripts/train_policy.py --config_path="configs/ms_vla_${1}.yaml"
}
```

按实验进度逐条运行，等当前训练结束再启动下一组。

```zsh
train_ms_vla e0
train_ms_vla e1
train_ms_vla e2
train_ms_vla e3
train_ms_vla e4
train_ms_vla e5
```

`training.batch_size` 按每卡计算。E0、E2、E4 每卡 16 帧，双卡每步共 32 帧。E1、E3、E5 每卡 1 条序列，双卡每步最多 32 个有效监督决策，预热和补帧不计入。默认训练 100,000 步，每 10,000 步保存到各自的 `outputs/train/ms_vla_e*/checkpoints/`。显存预算按 A100 配置，首次运行时检查两卡显存峰值和吞吐。

### 模块与训练细节

- **记忆**使用 8 个 256 维查询，从全局和腕部 DINO 特征、语言、状态与实测运动中读取信息。每个决策只更新一次。池化状态注入动作专家，并预测阶段、进度和完成概率。默认在流匹配损失上分别加权 0.1、0.1、0.05。
- **序列**按每 8 帧一次的决策间隔切窗，枚举全部起始偏移。LeRobot 按窗口打乱和分片，单个窗口不会跨回合。带记忆时 batch_size 计序列数，默认每卡 1 条。前 16 步在无梯度模式恢复状态，随后 16 步做截断反传。越界补帧不更新状态，不计损失。不能与逐帧阶段重采样同时启用。
- **长回合**默认 16 步预热覆盖 6.4 秒，窗口间不共享可变缓存。若需要复原完整历史，把 `memory_burn_in` 设为 `null`，将从该偏移的回合起点分块重建，增加解码和视觉计算开销。
- **路由**在每层几何交叉注意力中分别对全局和腕部做 softmax。动作隐状态、语言和任务状态决定每个动作位置的权重。缺失视角被屏蔽。显式掩码下两路都无效时，几何融合输出为零。
- **腕部读出**从原始腕部图像裁剪固定 ROI，复用 DINO。8 个局部控制查询读取适配后的 patch，拼接得到 128 维语义、128 维任务状态和 256 维局部特征。全部特征通过动作条件投影接受动作监督。独立的动作预测辅助损失默认关闭，可用 `control_loss_weight` 启用。

## 3. 离线和开环验证

以下以 E5 为例。评估其他阶段时，同步替换配置、权重和输出路径中的 `ms_vla_e5`，保持评估回合与 RTC 延迟一致。

```zsh
python scripts/evaluate_policy.py --config_path=configs/ms_vla_e5.yaml --policy.checkpoint=outputs/train/ms_vla_e5
python scripts/open_loop_eval.py --config_path=configs/ms_vla_e5.yaml --checkpoint=outputs/train/ms_vla_e5 --episodes='[79]' --mode=sync --plot=false --output_dir=outputs/eval/ms_vla_e5
python scripts/open_loop_eval.py --config_path=configs/ms_vla_e5.yaml --checkpoint=outputs/train/ms_vla_e5 --episodes='[79]' --mode=rtc --rtc_delay=1 --plot=false --output_dir=outputs/eval/ms_vla_e5
```

示例回合 79 对应当前数据集的圆环。跨数据集比较时应确认回合与训练划分。离线抽帧评估先按回合恢复历史，只对目标帧计算流匹配损失与归一化动作 MAE。开环 NPZ 的 `phase_logits`、`progress`、`completion` 和 `view_weights` 随启用模块写出，第一维与 `chunk_starts` 对齐。视角权重取最后一次去噪的最后一层，末维顺序为全局、腕部。

优先检查首尾阶段混淆、退出时机和换块跳变。同步与 RTC 在完全相同的实测观测序列上应给出相同的记忆进度。闭环精度和恢复能力需另在相同仿真场景比较完成率、CTE RMSE、CTE P95 与姿态误差。

## 4. E6、E7 双卡并行仿真

确认 E0、E5 的权重已就绪。FlexRLT 脚本使用单进程，每组独占一张卡完成推理、渲染和更新。可在两个已激活 `welding_vla` 的终端分别执行以下命令，保持两张卡均可见。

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

- 裁剪后的 320 个回合均通过 TCP 和阶段对齐检查，进度从 0 单调非递减至 1。接近 65,151 帧、跟踪 77,321 帧、退出 11,189 帧，完成标签与退出阶段一致。
- 工作站实测 E1、E3、E5 各读取 288 个训练回合和 32 个评估回合，分别构造 9,718 和 1,078 个窗口。两组窗口的有效监督位置合计覆盖全部 153,661 帧，每帧恰好一次。
- 按 E5 的实际层数、宽度和图像分辨率创建模型，关闭外部预训练加载，在包装 PEFT 前实测 1,227,572,544 个参数。其中 `spatial` 与 `view_router` 共 3,489,464 个参数，此数不含已有腕部 ROI 路径。使用随机权重、CPU BF16 和两次去噪对真实数据文件中的一个仿真样本完成动作预测与反归一化，全部输出有限。
- 缩小模型用 LeRobot 训练一步后重载 checkpoint，在仿真数据回合 0 上执行 83 次同步和 83 次 RTC 决策。延迟一步时两条进度序列在 1e−5 绝对容差内一致。FlexRLT 额外执行一次 10 步预热和一次 10 步训练，完成回放入库与网络更新。
- 这些检查只验证数据与模型接口。完整预训练权重下的收敛、GPU 显存和延迟、跨任务效果与真机表现尚未验证。没有连接机械臂。
