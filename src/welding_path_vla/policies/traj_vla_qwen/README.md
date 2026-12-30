# Trajectory-VLA Qwen

当前 E5 采用非对称视觉编码。Qwen 读取全局 64 个、腕部 256 个视觉 token。几何分支保留两路完整网格，336 × 336 的腕部 ROI 另外提供 576 个局部位置。双相机的视觉末端分开训练 LoRA，腕部全图和局部图共享腕部 DINO 适配器。下文的 Full-Token 和 latent 结构是其他配置。

参见 [MS-VLA 架构说明](../../../../docs/ms-vla-architecture.md)、[可编辑架构图](../../../../docs/ms-vla-network.drawio) 和 [双卡训练命令](../../../../docs/ms-vla.md)。

该策略把 MiniVLA 的预对齐 Prismatic 视觉—语言主干与 Trajectory-VLA 的
Flow Matching 动作生成结合起来，并从现有冻结 DINOv2-L 分叉独立的稠密几何支路。
Full-Token + Direct Geometry 支持视觉末端 LoRA 和独立任务条件注意力；默认 latent 模式结构如下：

```text
[双相机 RGB] ─► [DINOv2-L + SigLIP，一次视觉前向]
                    │                         │
             DINOv2 稠密 patch          融合视觉 patch
            [B, camera, 256, 1024]             │
                    │                    [TokenMerger + Projector]
                    │                         │
                    │                  [Qwen Context Stream]
                    │                         │
                    └─► [Seam Query Resampler]│
                         16 latent + 3 readout │
                           │       │           │
             可选 SEAM/TANGENT/ORIENTATION 监督 │
                           │       └─► [Motion Prior]
                           │                 │ z / motion token
                           └────────┬────────┘
                                    ▼
                         [Interleaved Expert Decoder]
                       偶数层：Context/Action Paired SA
                       奇数层：Action → Geometry CA
                                        │
                             [Flow Matching 速度场]
```

上下文始终不能读取带噪动作；动作通过偶数层读取语义 Context，通过奇数层读取
稠密几何。推理时视觉、Resampler 和 Context Stream 只计算一次，后续去噪步骤同时
复用语义与几何的逐层 KV cache。

## Full-Token + Direct Geometry：当前架构实验

`configs/traj_vla_qwen_direct_geometry_a100.yaml` 同时保留全量语义 patch，并在所有
几何 CA 层让动作直接读取稠密 DINO memory；不依赖精确焊缝坐标、相机外参或阶段标签。

```text
双相机 RGB → DINO + SigLIP（共享一次视觉前向）
                ├→ 每相机 256 个融合 token → Prismatic Projector → Qwen Context
                │                                               ↓ 偶数层联合 SA
                └→ 512 个 DINO patch → 几何投影 + 二维位置 + 相机编码
                                             ↓ 奇数层直接 CA
                                  Action Expert → Flow Matching 速度场
```

配置接口：

```yaml
policy:
  parameters:
    token_merge_factor: 1
    train_token_merger: false
    use_geometry_branch: true
    geometry_attention_mode: direct
    train_geometry_encoder: true
    use_dense_geometry_attention: false
    use_geometry_grounding: false
    geometry_readout_from_latents: false
    use_motion_latent: false
    training_stage: standard
```

- `token_merge_factor=1` 的冻结 merger 为单位投影，保留每相机的 256 个 DINO+SigLIP
  融合 token，不是把 DINO 单独塞进原语义 Projector。语义图像分辨率仍为 224×224。
- `geometry_attention_mode=direct` 不创建 Resampler，也没有 16-query 压缩或零门控旁路。
  第 1/3/5/7/9/11/13/15 层直接读完整 512 个 patch；偶数层保持原语义/动作联合注意力。
- `DirectGeometryEncoder` 使用线性投影、相机 embedding、归一化二维网格坐标的可学习
  投影和 LayerNorm。坐标是 patch 中心 `(x,y)`，不是焊缝真值或 TCP 的图像投影。
- 每个几何 CA 层自己的 K/V 仅服务该层几何 memory，与 Qwen 及其他层不共享，不额外
  保留一套不参与前向的 latent K/V。CA 使用 SDPA，有效相机 mask 随 K/V 缓存；全部
  相机无效时几何注意力输出为零。
- 推理 prefill 编码一次几何并准备逐层 K/V；后续 Flow 去噪只计算动作查询与注意力。
  `train_geometry_encoder` 控制几何编码器训练；CA 的 K/V 跟随 `train_expert`。
- 默认 `geometry_attention_mode=latent`，缺少新字段的 checkpoint 行为不变。
  direct 不兼容 grounding/readout/motion 或旧 dense bypass 的组合，配置会明确拒绝。
  后续 Qwen LoRA 的保存列表已包含新几何编码器，而不是不存在的 Resampler。

该独立配置保持 16 层 Qwen/Expert、原输入缩放与原 4k/200k 学习率轨迹，先训练 100k，
每 20k 保存一次；启用图像增强，仅训练 `curve_plate`。没有同时加入 LoRA 或更多层。
这是联合架构升级，不声称单独归因 no-merge 或 direct CA 的收益。

```bash
micromamba run -n welding_vla zsh -c '
accelerate launch --num_processes=2 scripts/train_policy.py \
  --config_path=configs/traj_vla_qwen_direct_geometry_a100.yaml
'
```

训练输出：`outputs/train_v2/traj_vla_qwen_direct_geometry_curve_plate`。
必须从 Prismatic 初始化新动作策略，不要加载或 resume 原 latent/merge checkpoint；
空间 merger 和几何分支的参数结构均已改变。评估 40k/80k/100k，例如：

```bash
micromamba run -n welding_vla zsh -c '
python scripts/deploy_simulation_policy.py \
  --config_path=configs/traj_vla_qwen_direct_geometry_a100.yaml \
  --policy.checkpoint=outputs/train_v2/traj_vla_qwen_direct_geometry_curve_plate/checkpoints/100000/pretrained_model
'
```

配置默认固定 scene、仅 `curve_plate`、每次执行 8 步。结果保留
`outputs/deploy/traj_vla_qwen_direct_geometry_curve_plate/日期到分钟/curve_plate` 结构。

相比每相机 64 个语义 token，新模式 Context 长度约从 289 增至 673（含 160 个文本及
1 个状态 token），几何 CA 的 memory 从 16 增至 512。视觉编码前向次数不变，但 Qwen
激活、注意力和几何缓存占用增加；不要把参数量变化小理解成计算成本不变。
首先比较跟踪覆盖、CTE、停滞场景和安全停止，不只用 complete 或离线 loss 选模型。

## Direct Geometry + 视觉末端 LoRA

`configs/traj_vla_qwen_direct_geometry_vision_lora_a100.yaml` 保持不 merge、全部几何 CA
和 16 层动作 Expert，仅为视觉特征增加任务适配，不需要焊缝坐标或阶段标签。

```yaml
policy:
  parameters:
    lora_target: vision
    vision_lora_last_n_blocks: 4
    train_vision_encoder: false
    train_language_model: false
    train_expert: true
    compile_model: false
training:
  peft:
    method_type: LORA
    r: 32
    lora_alpha: 64
```

- `vision` 默认只对 DINO/SigLIP 实际输出特征之前的末端 attention `qkv/proj` 加 LoRA。
  当前四层范围分别为 DINO 的 19–22 层、SigLIP 的 22–25 层（零基编号），排除未参与
  特征输出的末层。`vision_lora_last_n_blocks` 可以调整范围。
- `vision_lora_include_mlp=true` 额外适配这些 block 的 `mlp.fc1/fc2`；默认关闭，
  已有配置和 adapter 仍使用原来的 attention-only 范围。
- `train_vision_encoder=false` 冻结视觉基座权重，不会冻结 PEFT 注入的 LoRA 参数。
  Qwen 继续冻结；动作 Expert、动作头、状态投影、视觉投影器、直接几何编码器继续训练，
  并随 adapter 保存。两路相机共享同一组视觉 LoRA。
- 原有 `expert/qwen/all` 模式保留；`all` 默认仍适配四层视觉和 Qwen。
  缺少新字段的配置默认 `vision_lora_last_n_blocks=4`，非 PEFT 配置不受影响。
- 当前训练前向不经过 `model.forward` 的编译包装，实验显式关闭编译以避免歧义。
  这不是通过编译提升精度的实验，也没有修改原配置的编译行为。
- 新实验从 Prismatic 基座开始，曲板数据和增强不变，训练 200k，每 10k 保存和验证。
  以场景跟踪覆盖、CTE、停滞和安全停止选 checkpoint，不承诺最后一步效果最好。

已用两张 A100 40 GiB、每卡 batch=16 验证真实数据训练 40 步、两次验证/保存，
再从第 40 步恢复训练到第 45 步；分配显存峰值约 24.9 GiB/卡，保留当前 batch。
保存的全部 16 组视觉 LoRA B 权重均已更新，部署入口也能加载 adapter 和 processor
完成缓存去噪推理。短运行用于验证执行与恢复，不代表已验证长时间稳定性或 rollout 收益。

训练命令（项目根目录）：

```bash
micromamba run -n welding_vla zsh -c '
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 accelerate launch --num_processes=2 --mixed_precision=bf16 \
  scripts/train_policy.py --config_path=configs/traj_vla_qwen_direct_geometry_vision_lora_a100.yaml
'
```

输出目录：`outputs/train_v2/traj_vla_qwen_direct_geometry_vision_lora_curve_plate`。
中断后从最近一次完整 checkpoint 恢复，用同一命令追加 `--training.resume=true`；
不要把 LoRA adapter 当作完整非 PEFT 权重加载。部署沿用统一接口，例如：

```bash
micromamba run -n welding_vla zsh -c '
python scripts/deploy_simulation_policy.py \
  --config_path=configs/traj_vla_qwen_direct_geometry_vision_lora_a100.yaml \
  --policy.checkpoint=outputs/train_v2/traj_vla_qwen_direct_geometry_vision_lora_curve_plate/checkpoints/100000/pretrained_model
'
```

`SIGINT`/`SIGTERM` 不会自动保存当前步；恢复位置是最后一个已写完的 checkpoint。
后台训练应使用独立进程组启动。Accelerate 的 worker 可能拥有各自的进程组，停止前应
核对启动器与 worker 的 PID/PGID；向这些训练进程组发送 SIGTERM，避免留下 GPU 子进程。

### 扩展视觉适配：八层 attention + MLP

`configs/traj_vla_qwen_direct_geometry_vision_lora_plus_a100.yaml` 设置：

```yaml
policy:
  parameters:
    lora_target: vision
    vision_lora_last_n_blocks: 8
    vision_lora_include_mlp: true
```

实际范围为 DINO 15–22、SigLIP 18–25，每个 block 的 `attn.qkv/attn.proj/mlp.fc1/mlp.fc2`
共 64 组 LoRA，rank=32、alpha=64。保持 Qwen 冻结、完整 patch、Direct Geometry、
16 层 Expert、图像增强与单阶段训练；无需焊缝坐标和阶段标签。
从 Prismatic 基座开始训练 200k，不直接恢复四层 attention-only 实验的优化器状态。
该配置继承现有 eval 设置，但不以训练期 eval loss 选择 checkpoint；本实验不修改验证逻辑。
更多视觉 block 需要反向传播，短训练应检查峰值显存和梯度，不能按 LoRA 参数量推算耗时。

2026-10-19 已在双 A100 40 GiB 上验证每卡 batch=16：120 步真实数据训练，
从第 120 步恢复到第 125 步，保存/恢复和部署入口缓存推理均通过。
短测试用 20 步 warmup 提前达到峰值学习率 `5e-5`，正式配置仍为 4000 步 warmup。
可训练参数为 118,294,912；全部 64 组视觉 LoRA B 都已更新，稳定更新约 0.69–0.74 秒/步，
分配显存峰值约 28.6 GiB/卡。短测试验证执行可用性，不代表 rollout 收益或长期稳定性保证。

```bash
micromamba run -n welding_vla zsh -c '
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 accelerate launch \
  --num_processes=2 --num_machines=1 --mixed_precision=bf16 --dynamo_backend=no \
  scripts/train_policy.py \
  --config_path=configs/traj_vla_qwen_direct_geometry_vision_lora_plus_a100.yaml
'
```

输出根目录为 `outputs/train_v2/traj_vla_qwen_direct_geometry_vision_lora_plus_curve_plate`；
恢复同一实验时追加 `--training.resume=true`。部署使用同一配置并通过
`--policy.checkpoint=outputs/train_v2/traj_vla_qwen_direct_geometry_vision_lora_plus_curve_plate/checkpoints/200000/pretrained_model`
指定实际已保存的 checkpoint。

## 独立任务条件注意力：从 Prismatic 单阶段训练

`configs/traj_vla_qwen_task_condition_a100.yaml` 在四层视觉 LoRA 的 direct 架构上，
给每个几何 CA 层增加文本与机器人状态的独立注意力。训练从 Prismatic 权重开始，
动作 Expert 和条件模块重新初始化，不读取已有焊接策略或 ROI 热启动权重。

```text
同层动作 query ─┬→ 512 个 DINO patch 的 K/V → 几何 attention ─┐
                └→ 同层 Qwen 文本＋状态的 K/V → 条件 attention ─┴→ 相加 → Expert 输出投影/MLP
```

- 两条 CA 使用独立 softmax，文本不与 512 个 patch 竞争同一组注意力权重；方向、速度
  仍由现有 prompt 提供，不解析任务字符串，也不添加精确焊缝坐标或阶段监督。
- 条件 K/V 来自本层更新后的 Qwen 隐藏状态，只取文本和状态片段；保留各任务词而非
  平均池化。每层独立 LayerNorm 和 K/V 投影，padding token 被遮挡。
- 两条路径共用动作 query，残差直接相加，没有零初始化标量门控。原偶数层联合 SA
  不变，Context 仍不能读取带噪动作。只训练新增模块并不是本实验的训练方式。
- 条件 K/V 每次观测只投影一次，在所有 Flow 去噪步骤复用。没有新增视觉前向或
  Qwen token；增加的是八层条件投影、条件 CA 及缓存，不能声称训练速度完全不变。
- 开关为 `policy.parameters.use_task_condition_attention`，默认 `false`，关闭时不
  创建新参数。仅支持 `geometry_attention_mode=direct`；新 checkpoint 会保存开关及
  所有条件模块，部署时自动恢复，不能把新权重当作关闭开关的模型加载。
- 新配置关闭 ROI，保留四层 attention-only 视觉 LoRA、完整 patch、16 层 Expert、
  图像增强和现有学习率设置。单阶段训练 200k、每 10k 保存；每卡 batch=16，双卡
  global batch=32。不要加载已有焊接 checkpoint，也不要在首次训练时设置 resume。

训练命令（项目根目录）：

```bash
micromamba run -n welding_vla zsh -c '
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 accelerate launch \
  --num_processes=2 --num_machines=1 --mixed_precision=bf16 --dynamo_backend=no \
  scripts/train_policy.py \
  --config_path=configs/traj_vla_qwen_task_condition_a100.yaml
'
```

输出为 `outputs/train_v2/traj_vla_qwen_task_condition_curve_plate`。优先部署
80k/140k/200k，不以训练期 eval loss 或最后一个 checkpoint 代替闭环结果。除了总体
覆盖率、CTE 和安全停止，还要分 forward/reverse 比较；固定场景中两组场景不同，
方向分组差异不能直接解释成模型忽略了方向指令。

```bash
micromamba run -n welding_vla zsh -c '
python scripts/deploy_simulation_policy.py \
  --config_path=configs/traj_vla_qwen_task_condition_a100.yaml \
  --policy.checkpoint=outputs/train_v2/traj_vla_qwen_task_condition_curve_plate/checkpoints/080000/pretrained_model
'
```

部署沿用固定场景库与 `curve_plate` 过滤，输出保留
`outputs/deploy/traj_vla_qwen_task_condition_curve_plate/日期到分钟/curve_plate`。
此方案用于检验条件进入动作流的路径是否足够直接，不保证达到 VLA-Adapter 的性能。

2026-10-22 验证：89 项相关回归测试通过；单 A100 每卡 batch=16，从 Prismatic
初始化训练 40 步，短测以 10 步 warmup 达到正式峰值学习率 `5e-5`，分配显存峰值
约 25.04 GiB。随后双卡恢复到 45 步，global batch=32，更新与保存正常；这次改变
world size 的短测只验证恢复链路，不验证逐样本精确复现。正式配置仍使用 4000 步 warmup。
条件模块新增 1,851,392 个参数，全部八层已更新并保存；正式部署入口加载后，8 层条件
K/V 各计算一次并被 10 步去噪复用，动作有限。短测不代表长期稳定性或闭环质量保证。

## Qwen 输入缩放对照实验

`policy.parameters.scale_context_embeddings` 控制进入 Qwen 前的**语义图像 token 和
文本 embedding** 是否额外乘以 `sqrt(hidden_size)`。当前 Qwen 宽度为 896，缩放约为
29.93 倍；这不是像素归一化，也不是 attention 中的 `1/sqrt(head_dim)`。

- `true`：保留本项目原有缩放行为，也是配置缺省值。
- `false`：直接使用 Projector 和文本查表输出，不再施加该额外缩放。

状态 token、动作 token、原始 DINO 几何 patch 以及归一化统计均不变。开关不增加参数，
不改变 token 数量或注意力层数；训练和部署共用此逻辑，值随 checkpoint 配置保存。
缺少该字段的已有 checkpoint 默认使用 `true`，保持原来的前向结果；公共 SmolVLM
路径也保持原缩放。**不能把旧权重仅在部署时改为 `false` 当成优化结果**，需要重新训练
动作策略以适应不同输入幅值。这里测试的是输入约定差异是否影响学习，并不保证 rollout 改善。

独立配置 `configs/traj_vla_qwen_unscaled_fixedlr_a100.yaml` 对照
`traj_vla_qwen_aug_curve_plate` 的 16-query 实验：保持图像增强、16 层双流、
token merge factor=2、冻结 Qwen、无 LoRA，以及原有数据集和训练划分；关闭 dense bypass、
grounding 和 motion latent，只取消输入缩放。从 Prismatic 预训练主干初始化，
不续训已有动作 checkpoint。每卡 batch=16，两卡共 32，学习率 `5e-5`，种子 `20260806`。

先训练 40k 步，在 20k/40k 保存检查点。该配置显式设置
`scheduler_auto_scale: false`，使用本地注册的 `fixed_cosine_decay_with_warmup`
调度器，复用 LeRobot 余弦公式，但阻止它按训练总步数压缩周期。因此 warmup 为 4k、
decay 为 200k，40k 时实际 LR 约为 `4.5464e-5`。请在项目根目录执行：

```bash
micromamba run -n welding_vla zsh -c '
accelerate launch --num_processes=2 scripts/train_policy.py \
  --config_path=configs/traj_vla_qwen_unscaled_fixedlr_a100.yaml
'
```

训练输出为 `outputs/train_v2/traj_vla_qwen_unscaled_fixedlr_curve_plate`。训练后分别评估
`020000` 和 `040000`，例如：

```bash
micromamba run -n welding_vla zsh -c '
python scripts/deploy_simulation_policy.py \
  --config_path=configs/traj_vla_qwen_unscaled_fixedlr_a100.yaml \
  --policy.checkpoint=outputs/train_v2/traj_vla_qwen_unscaled_fixedlr_curve_plate/checkpoints/040000/pretrained_model
'
```

该配置按固定 scene 清单只评估 `curve_plate`，每次执行 8 步，结果写入
`outputs/deploy/traj_vla_qwen_unscaled_fixedlr_curve_plate/日期到分钟/curve_plate`。
用相同步数的原 16-query checkpoint、相同场景和执行步数进行对照，重点比较跟踪误差、
覆盖率、成功率和安全停止；不要只看离线 loss，也不要只与原模型的 200k 结果比较。
部署的随机动作噪声会带来波动，边际改善需重复 rollout 确认。

`scheduler_auto_scale` 缺省为 `true`，不改变已有 checkpoint 的调度行为。
`traj_vla_qwen_unscaled_a100.yaml` 对应已完成的自动压缩实验：虽然保存参数写着
4k/200k，LeRobot 实际按 800/40k 调度，40k 时 LR 已到 `2.5e-6`。
该实验是“取消输入缩放 + 短周期调度”的联合改动，不能当作纯缩放消融；保留其配置和
结果供比较，不能用它的权重续训来补做固定周期对照。详见
[部署审计与后续计划](../../../../docs/traj-vla-qwen-unscaled-analysis.md)。

### 固定周期结果与当前实验

固定周期 40k 已完成：覆盖率 28.44%、成功 2/25、CTE P95 8.95 mm，相比原 scaled
40k 没有稳定的跟踪精度收益，目前不优先续训至 100k。完整证据和单场景问题见
[固定周期消融审计](../../../../docs/traj-vla-qwen-fixedlr-analysis.md)。

此前准备的 `configs/traj_vla_qwen_scaled_shortlr_a100.yaml` 保留输入缩放，显式使用
800 warmup / 40k decay，与已完成的 unscaled 短周期逐步 LR 完全相同，只对照输入幅值。
原数据、增强、16-query 和 8 步执行频率不变，不引入新模型模块。研究方向现已转向
上文的 Full-Token + Direct Geometry，不再要求执行这组缩放/周期对照。

```bash
micromamba run -n welding_vla zsh -c '
accelerate launch --num_processes=2 scripts/train_policy.py \
  --config_path=configs/traj_vla_qwen_scaled_shortlr_a100.yaml
'
```

输出为 `outputs/train_v2/traj_vla_qwen_scaled_shortlr_curve_plate`，从 Prismatic 初始化，
不要恢复任何已有动作 checkpoint。训练后评估 `020000` 和 `040000`，与
`traj_vla_qwen_unscaled_curve_plate` 的同一步数短周期结果比较。不要在同一 checkpoint
上临时切换缩放或调度，再将其解释为单变量实验；也不要只挑最低 eval loss 的模型。

## 稠密几何与辅助监督接口

`use_geometry_branch: true` 时，每路相机的 256 个 DINO patch 不经过空间压缩，
由第 0 个 paired layer 后的语言和状态 hidden 调制 19 个 learned query。前 16 个
latent token 进入 Action Expert，后三个 readout token 固定对应 `SEAM`、`TANGENT`、
`ORIENTATION`。默认 `use_geometry_grounding: false`，因此旧训练仍不创建预测头或
辅助 loss；显式启用后才把 readout 用作轨迹监督的几何接地。

稠密 patch 设计参考 [Patch Policy](https://arxiv.org/html/2607.18236v1) 及其
[官方 DINOv2 patch 配置](https://github.com/gaoyuezhou/patch_policy/blob/main/configs/encoder/dino_patch.yaml)；
Task-Conditioned Seam Query 是本项目针对双相机焊缝控制增加的计算瓶颈。

训练期 `forward_intermediates()` 通过 `FlowMatchingOutput.auxiliary_outputs` 暴露：

- `geometry.patch_tokens` 与 `geometry.patch_mask`；
- `geometry.latent_tokens`；
- `geometry.readout_tokens`，顺序为 seam、tangent、orientation；
- `geometry.attention_weights`。

Grounding 开启后还会输出 `geometry.seam_logits`、
`geometry.tangent_prediction` 与 `geometry.orientation_6d`。常规配置仍只优化
Flow Matching；辅助监督不会改变 query 数量、动作表示或部署输出形状。

### 辅助监督经过动作 latent

`geometry_readout_from_latents: true` 时，先由动作 latent query 读取 DINO patch，
再由三个辅助 readout query 读取同一组动作 latent。没有 `detach`，因此 seam、tangent、
orientation 三项辅助损失都直接更新 Action Expert 使用的 latent query；Stage 1 即使
不运行 Action Expert，也会训练这些 query。这里的 latent 是几何动作 token，
不是 `use_motion_latent` 控制的 CVAE 运动隐变量，二者可以独立配置。

```text
DINO patch → 动作 latent ┬→ Action Expert → 动作
                        └→ 辅助 readout → grounding heads → 辅助损失
```

两级读取复用 Resampler 的注意力、归一化和前馈参数，不增加 state dict 键，也不改变
动作 latent 的数量。seam head 仍用 patch 特征对 readout 做逐 patch 打分；它的 readout
视觉输入经由 latent，不再与 latent 并行直接读取 patch。诊断输出
`geometry.attention_weights` 仍为 `[B,K+3,C,P]`：最后三行改为
`readout→latent` 与 `latent→patch` 的平均头注意力乘积，仅用于可视化，不是精确归因。

主配置及缺少新字段的已有 checkpoint 默认关闭该选项，保留原来的并行读取方式、
参数布局和前向结果，因此现有 `traj_vla_qwen_a100.yaml` 训练的权重仍可正常加载。
独立 grounding Stage 1 / Stage 2 配置均已开启。若只想在普通动作训练中增加此监督：

```yaml
policy:
  parameters:
    use_geometry_branch: true
    use_geometry_grounding: true
    geometry_readout_from_latents: true
    use_motion_latent: false
    training_stage: standard
```

设置 `geometry_readout_from_latents: false` 即恢复并行 readout；该开关随模型配置保存。
只有启用 `use_geometry_grounding` 并训练时才会产生辅助监督收益，不能仅在旧模型部署时
打开开关就期待性能改善。部署仍删除 grounding heads，动作输出接口与缓存规则不变。

### 轨迹监督标签

`GeometryGroundingTargetProcessorStep` 在 relative-action 转换和归一化之前读取当前
TCP、future absolute `safe_command` 和 `action_is_pad`，不修改 LeRobot 数据 schema：

1. 用固定 global 外参与当前 TCP 推导出的 wrist 外参投影未来轨迹；
2. 按原始相机 FOV 投影后，使用与模型相同的非等比缩放映射到 `224×224`；
3. 生成双相机 `16×16` patch corridor，以及当前 TCP 局部系的有向 tangent；
4. 把第一个有效 future target 的姿态转换为相对 TCP rotation-6D。

相机位姿、FOV 与 corridor 半径全部保存在 policy config 中，可在相机重新标定后覆盖。
视野外轨迹、缺失相机和 episode 尾部 padding 均通过独立 mask 排除。

### Conditional Motion Latent

`use_motion_latent: true` 时，训练期两层 tiny Transformer posterior 从 clean action
chunk 和状态预测 `q(z|A,s)`；prior 从第 0 层 Qwen task/state hidden 与 geometry
latent 预测 `p(z|o,l,s)`。训练使用重参数采样和解析 KL，推理固定取 prior mean，
不使用 `z=0`。

动作块前增加一个 motion slot，第 0 层后注入 `z`，速度输出仍只读取最后 30 个动作
token。Context cache 同时保存 motion token；Euler 去噪期间不会重复运行视觉编码、
Resampler、prior 或几何投影。

## Expert Attention 结构

Expert Decoder 提供两种可互换结构，配置名称及语义与 `trajectory_vla` 一致：

| `attention_mode` | 实现 | 注意力结构 |
| --- | --- | --- |
| `self_attn` | `PairedLayerDecoder` | 每层对 Context/Expert token 执行一次非对称联合 SA |
| `cross_attn` | `InterleavedSACADecoder` | 周期性联合 SA；启用几何支路时其余层改为 Expert query 读取 Geometry K/V |

当前训练配置采用 Interleaved SA/CA，每两层用一次联合 SA：

```yaml
policy:
  parameters:
    attention_mode: cross_attn
    self_attn_every_n_layers: 2
    use_geometry_branch: true
    geometry_num_queries: 16
    geometry_num_heads: 8
```

第 `0, 2, 4, ...` 层为联合 SA，第 `1, 3, 5, ...` 层为 Context SA 加
Action→Geometry CA。关闭几何支路时恢复原 Context→Expert CA。第一版 checkpoint
没有 `use_geometry_branch`，配置默认值为 `false`，因此旧权重仍构造原结构；当前训练
YAML 显式开启新支路，新结构需要重新训练，不能直接加载旧 Action Expert 权重。

## 可选：少量层直接读取稠密 patch

`use_dense_geometry_attention: true` 在指定的几何 CA 层增加动作到稠密 DINO patch
的连接。区别于增加 `geometry_num_queries`，动作查询可以绕过 latent 重采样瓶颈，
直接读取双相机的 512 个 patch；它们不会进入 Qwen 的长序列，也不会新增视觉编码器。

```yaml
policy:
  parameters:
    use_geometry_branch: true
    geometry_num_queries: 16
    use_dense_geometry_attention: true
    dense_geometry_attention_layers: [7, 15]
    use_geometry_grounding: false
    use_motion_latent: false
    training_stage: standard
```

层编号从 0 开始，必须是不重复、未越界的 CA 层；默认周期下即奇数层。
`[7, 15]` 表示仅第 8、16 层启用。设 `use_dense_geometry_attention: false` 即关闭，
不创建新参数或计算新注意力，缺少该字段的已有模型也默认关闭。

选定层保留原 latent 注意力，额外计算：

```text
原 latent 注意力 + tanh(gate) × 稠密 patch 注意力 → 原 Expert 输出投影与 MLP
```

新路径复用 Resampler 的 patch 投影、相机编码和归一化，以及当前 Expert 的 Q/K/V
和输出投影，每个连接仅新增一个可学习标量 `gate`，两层合计两个参数。门控从零开始，
在相同已有权重下初始输出不变，但门控可以收到梯度。稠密注意力使用 SDPA 并遵守相机
有效性 mask；推理预填充时缓存稠密 K/V 和 mask，后续去噪只重新计算动作查询和注意力。
新增计算并不为零，训练吞吐需实测，参数增量小不等于计算开销为零。

门控随 `train_expert` 冻结或训练，启用 PEFT 时也保存并训练这些门控。此分支不依赖
辅助标签、精确焊缝坐标或阶段标注；适用于包含图像和机器人状态的实机示教数据。
它是待 rollout 验证的结构实验，并不保证超过 16-query 或 Adapter。

独立配置保留 16-query，关闭 grounding/motion，仅改变稠密连接，按单阶段训练：

```bash
# 在已激活的 micromamba welding_vla 环境中执行。
accelerate launch --num_processes=2 scripts/train_policy.py \
  --config_path=configs/traj_vla_qwen_dense_a100.yaml
```

该配置默认训练 `curve_plate`，输出到 `outputs/train_v2/traj_vla_qwen_dense_curve_plate`。
建议先评估 40k、100k，再决定是否继续，不只依赖离线 eval loss 选择模型。
原主配置保持关闭；已有 16/32-query 权重仍按其保存配置部署。不能仅给旧权重打开开关
就获得新能力；新增门控需要训练。关闭开关兼容原权重布局，开启后保存的权重则包含门控。

## 默认训练显存估算

以下结果对应当前默认配置：双相机、`batch_size=4`、96 个语言 token、
30 步动作块、16 层 Qwen2.5 Context Stream、16 层 Action Expert、每两层一次
联合 SA、BF16
混合精度和 AdamW。参数量由当前环境中的实际模型配置统计，而非按模型名称估算。

### 1. 参数量与参数显存

当前实现显式把 Qwen 和 Action Expert 转成 BF16；冻结的 DINOv2、SigLIP
以及 Token Merger、Projector、Flow 投影仍为 FP32。AMP 只控制算子自动转换，
不会自动把这些 FP32 参数永久转换成 BF16。

| 模块 | 参数量 | 是否训练 | 常驻精度 | 参数显存 |
| --- | ---: | --- | --- | ---: |
| DINOv2 ViT-L | 303.231 M | 否 | FP32 | 1.130 GiB |
| SigLIP ViT-SO400M | 427.681 M | 否 | FP32 | 1.593 GiB |
| 截断后的 16 层 Qwen2.5 | 374.734 M | 否 | BF16 | 0.698 GiB |
| 16 层 Action Expert | 79.863 M | 是 | BF16 | 0.149 GiB |
| 2×2 Token Merger | 18.942 M | 是 | FP32 | 0.071 GiB |
| Prismatic Projector | 27.552 M | 是 | FP32 | 0.103 GiB |
| Seam Query Resampler | 5.531 M | 是 | FP32 | 0.021 GiB |
| 状态、动作与时间投影 | 1.429 M | 是 | FP32 | 0.005 GiB |
| **合计** | **1,238.964 M** | **133.318 M 可训练** | — | **3.769 GiB** |

上述合计对应三项增强关闭的主配置。按当前 `D_expert=672`、`D_qwen=896` 和
`motion_latent_dim=16` 实际实例化后，可选模块的增量为：

| 可选模块 | 参数量 | FP32 参数显存 | 训练/部署边界 |
| --- | ---: | ---: | --- |
| Geometry Grounding Heads | 0.909 M | 0.0034 GiB | 两阶段训练保留，部署删除 |
| Conditional Motion Latent | 0.720 M | 0.0027 GiB | 部署删除 posterior，保留 prior/slot/projection |
| **两者合计** | **1.629 M** | **0.0061 GiB** | 不改变动作 token 输出形状 |

Stage 1 只有 Resampler 与 heads 共 6.440 M 参数可训练；按 FP32 参数、梯度和
AdamW 两份状态估算，三者合计约 0.096 GiB。Stage 2 同时启用 grounding 与 motion
时，比现有 dense policy 增加约 0.024 GiB 的 FP32 参数/梯度/AdamW 常驻量；实际峰值
还包含 posterior Transformer 和监督 head 激活，应以 A100 训练日志为准。

以参数个数 `N` 和每个元素的字节数 `b` 计算：

```text
parameter_memory = N × b
FP32: b = 4 bytes
BF16: b = 2 bytes
```

例如两个视觉编码器虽然被冻结，仍必须常驻 GPU：

```text
(303,230,976 + 427,680,704) × 4 / 1024³ = 2.723 GiB
```

默认可训练参数由 `53.455 M FP32 + 79.863 M BF16` 组成，因此梯度需要：

```text
53,454,688 × 4 + 79,863,456 × 2 = 0.348 GiB
```

当前 PyTorch 2.11 的标准 AdamW 为每个参数保存一阶、二阶矩；状态精度与参数
精度相同，没有额外 FP32 master weights：

```text
2 × (53,454,688 × 4 + 79,863,456 × 2) = 0.696 GiB
```

由此得到不含激活的稳态下限：

```text
参数 3.769 + 梯度 0.348 + AdamW 状态 0.696 ≈ 4.812 GiB
```

### 2. 激活与实际峰值

每路相机由 256 个 patch token 经 Token Merger 压缩为 64 个 token。联合 SA
层的注意力长度为：

```text
2 × 64 个视觉 token + 96 个语言 token + 1 个状态 token + 30 个动作 token
= 255 tokens
```

注意力分数显式使用 FP32。仅一层联合 SA 的注意力矩阵就需要：

```text
batch × heads × tokens² × 4 bytes
= 4 × 14 × 255² × 4
= 13.9 MiB
```

默认配置中的几何 CA 层分别计算 225-token Context SA，以及 `30 × 16` 的
Expert→Geometry 注意力；因此其注意力激活显著小于联合 SA 层。每路相机仍保留
256 个 DINO patch，但它们只在一次 Resampler Cross-Attention 中出现，不进入
Qwen 或 Action Expert 的长序列。

此外还要保留 Q/K/V、Qwen 与 Expert 的 MLP 中间量、残差和反向传播状态。
冻结 Qwen 只能省去其梯度和优化器状态；为了把梯度传回可训练的 Projector，
Qwen 各层的部分激活仍需保留。视觉编码器的输入和参数都不求导，因此不会
保留完整的视觉反向图。

以下 RTX 4060 Laptop 实测来自第一版逐层联合 SA 结构，可视为当前默认结构的
保守参考；切换结构后应以新训练日志重新测量峰值：

| 项目 | 峰值 |
| --- | ---: |
| 除去两个视觉编码器权重的训练峰值 | 2.792 GiB |
| 两个 FP32 视觉编码器权重 | 2.723 GiB |
| **合并后的 Tensor allocated 峰值** | **约 5.52 GiB** |
| 预计 PyTorch reserved 显存 | **约 5.8–6.2 GiB** |
| 加上 CUDA context、内核 workspace 和输入 batch | **约 6.3–7.0 GiB** |

这里的 `allocated` 是模型真正占用的 Tensor 显存；`nvidia-smi` 通常更接近最后
一行。不同 CUDA、Triton、cuDNN 和 allocator 版本可能带来约 0.5–1 GiB 波动。

### 3. 当前机器是否能训练

本次测量时 RTX 4060 Laptop 总显存为 8188 MiB，空闲约 5520 MiB。桌面和其他
进程已经占用约 2.6 GiB，因此默认配置的理论 Tensor 峰值就已超过可用显存，
实际训练很可能 OOM。独占的 8 GiB GPU 理论上可能勉强运行，但余量很小；实际
建议至少使用 12 GiB，16 GiB 可以为评估、视频解码和 allocator 波动保留更合理
的余量。

仅把 `training.batch_size` 从 4 改为 1 不能解决大部分问题，因为 4.73 GiB
属于与 batch 无关的参数、梯度和优化器状态。可按收益从高到低考虑：

1. 将冻结的 DINOv2 与 SigLIP 以 BF16 常驻，可节省约 1.36 GiB；
2. 冻结 Token Merger 与 Projector，可减少约 0.52 GiB 梯度和 AdamW 状态；
3. 使用 LoRA 训练 Expert 或 Qwen，进一步减少可训练参数和优化器状态；
4. 再把 `training.batch_size` 降为 1，接受较小的有效 batch；
5. 为 Qwen/Expert 增加 gradient checkpointing，以计算时间换激活显存。

第 1、3、5 项会改变训练实现或实验定义，因此接口已经提供，但默认全部关闭。
正式实验应以 `train.log` 中 LeRobot 记录的 `gpu_mem_gb` 和 `nvidia-smi` 峰值
为最终依据。

### 4. 可选显存优化接口

默认值保持上述显存计算不变：视觉主干为 FP32、不开 gradient checkpointing，
并且 `training.peft: null` 不启用 LoRA。

| 配置 | 默认值 | 作用 |
| --- | --- | --- |
| `frozen_vision_dtype` | `float32` | 可设为 `bfloat16`，仅改变冻结视觉权重的常驻精度 |
| `gradient_checkpointing_qwen` | `false` | 重算 Qwen 的 QKV 和 MLP 中间量 |
| `gradient_checkpointing_expert` | `false` | 重算 Expert 的 QKV 和 MLP 中间量 |
| `lora_target` | `expert` | PEFT 启用后选择 `expert`、`qwen` 或 `all` |
| `training.peft` | `null` | 非空时由 LeRobot 原生 PEFT 创建 LoRA adapter |

冻结视觉编码器以 BF16 常驻：

```yaml
policy:
  parameters:
    train_vision_encoder: false
    frozen_vision_dtype: bfloat16
```

如果 `train_vision_encoder: true`，必须使用 `frozen_vision_dtype: float32`，避免
这个仅面向冻结权重的开关无意中改变视觉微调精度。

分别或同时启用双流 gradient checkpointing：

```yaml
policy:
  parameters:
    gradient_checkpointing_qwen: true
    gradient_checkpointing_expert: true
```

两条流拥有独立的 QKV 和 MLP checkpoint；联合注意力是共享计算，只要任一开关
启用就会重算。该功能仅作用于需要梯度的训练前向，不改变评估、部署和 KV cache。

使用 LeRobot 原生 PEFT 启用 LoRA：

```yaml
policy:
  parameters:
    lora_target: qwen  # expert、qwen 或 all

training:
  peft:
    method_type: LORA
    r: 16
    lora_alpha: 16
```

新建的状态/动作/时间投影保持完整训练。选择 `qwen` 且 `train_expert: true` 时，
Expert 也保持完整训练；选择 `expert` 或 `all` 时，Expert 基础权重被冻结，只训练
其 LoRA adapter。由于第一轮训练的 Expert 是随机初始化的，`expert` / `all` 更适合
从已经训练过的 TrajVLA-Qwen checkpoint 继续微调，而不适合作为首次训练默认值。
仅设置 `lora_target` 不会启用 PEFT，必须同时提供非空的 `training.peft`。

## 焊接参数 Prompt

TrajVLA-Qwen 不维护专用的焊接 prompt 逻辑。项目公共 `WeldingPromptBuilder` 在 Qwen chat
template 之前读取 `task.direction` 和 `task.parameters`，与 SmolVLA、Trajectory-SmolVLM、
π0 和 π0.5 共用同一实现。字段级消融配置位于模型参数之外：

```yaml
policy:
  welding_prompt_fields:
    - direction
    - welding_speed
    - work_angle
    - travel_angle
    - tool_roll
  parameters:
    tokenizer_max_length: 160
```

将列表设为 `[]` 即只保留原始任务文本。builder 会随 preprocessor 写入 checkpoint，部署时不应
另外手工拼接指令。

## 运行

首次训练会下载约 2.6 GB 的 Prismatic checkpoint：

```bash
pixi run train-policy --config_path=configs/traj_vla_qwen.yaml
```

三项 XS-VLA 增强在主配置中默认关闭。两阶段训练使用独立配置：

```bash
# Stage 1：10k steps，仅训练 Resampler 与 grounding heads
pixi run train-policy-2gpu \
  --config_path=configs/traj_vla_qwen_grounding_stage1_a100.yaml

# Stage 2：加载 Stage 1，联合 FM、低权重 grounding 与 motion KL
pixi run train-policy-2gpu \
  --config_path=configs/traj_vla_qwen_grounding_stage2_a100.yaml
```

Stage 1 使用 `L_seam + 0.5 L_tangent + 0.5 L_orientation`，且不运行 Action Expert；
Stage 2 使用 `L_FM + 0.05 L_seam + 0.02 L_tangent + 0.02 L_orientation + 1e-3 L_KL`。
启动 `policy_joint` 时会检查 checkpoint 确实包含 Stage 1 的 Resampler 与 grounding
heads。部署运行时在加载权重后删除三个辅助 head 和 motion posterior，仅保留 prior。

离线评估与仿真部署沿用项目公共入口：

```bash
pixi run policy-evaluate \
  --config_path=configs/traj_vla_qwen.yaml \
  --policy.checkpoint=outputs/train/traj_vla_qwen_weldpath_relative_v1/checkpoints/last/pretrained_model

pixi run policy-sim-deploy \
  --config_path=configs/traj_vla_qwen.yaml \
  --policy.checkpoint=outputs/train/traj_vla_qwen_weldpath_relative_v1/checkpoints/last/pretrained_model
```

## 腕部局部高分辨率分支

`configs/traj_vla_qwen_wrist_roi_a100.yaml` 保留双相机全图、512 个全图几何 patch
和原 Qwen Context，另从腕部原始 RGB 裁剪尖端附近区域，缩放为 224×224，
仅通过共享 DINO（含已有视觉 LoRA）生成 256 个局部 patch。不重复运行 SigLIP，
不把局部 patch 加入 Qwen，不使用焊缝坐标或阶段标注。

```yaml
policy:
  parameters:
    use_wrist_roi: true
    wrist_roi_camera_key: observation.images.wrist
    # 原图归一化 left/top/right/bottom；640×480 对应 256×256。
    wrist_roi_box: [0.35, 0.25, 0.75, 0.7833333333]
```

局部编码器保留二维位置，每个几何 CA 层使用独立局部 K/V 和零初始化的
`tanh(gate)` 输出残差。零门控初始化保持原模型预测，第一步梯度更新 gate，
随后动作损失更新局部编码器、K/V 和共享 DINO。局部 attention 与全图 attention
分别归一化，推理时按观测缓存局部 K/V，全部 Flow 去噪步复用。
局部编码器服从 `train_geometry_encoder`，局部 K/V 与 gate 服从 `train_expert`。

开关默认关闭，关闭时不创建局部参数、不改变旧模型输入。开启要求
`geometry_attention_mode: direct`。实机必须依据腕部相机和工具安装位置校准裁剪框；
不得用仅在仿真中可得的焊缝位置动态选择裁剪区域。保留全图可避免接近阶段或焊缝
离开局部视野时丢失全局信息，但局部分支不保证能从单帧 RGB 精确恢复深度。

从已有四层视觉 LoRA 模型热启动时，先创建包含新模块的初始化 checkpoint：

```bash
# 在已经激活的 micromamba welding_vla 环境中执行。
python scripts/initialize_traj_vla_qwen_wrist_roi.py \
  --source outputs/train_v2/traj_vla_qwen_direct_geometry_vision_lora_curve_plate/checkpoints/200000/pretrained_model \
  --output outputs/train_v2/traj_vla_qwen_wrist_roi_initial/pretrained_model

accelerate launch --num_processes=2 scripts/train_policy.py \
  --config_path=configs/traj_vla_qwen_wrist_roi_a100.yaml
```

初始化工具拒绝覆盖已有目录，逐张量验证旧 adapter/Expert/投影器权重完全保留，
只允许新增 `wrist_roi_*` 参数，并复制原 relative-action 处理器和归一化统计。
新增局部编码器和各层 K/V 从已学全图投影初始化，但参数独立，避免局部模块从随机
特征空间起步；所有局部门控仍为零，因此初始动作保持不变。
初始化工具仅负责权重扩展；训练学习率等由 YAML 指定，不恢复旧优化器。
新实验为单阶段训练，新增步数从零计数。当前配置从旧 200k 权重再训练 100k，
每卡 batch 16、学习率 2e-5、warmup 1000，每 10k 保存 checkpoint。
新增一次 DINO 前向和局部注意力会增加计算量与显存，应以实际双卡测试为准。

部署仍使用同一个配置，并显式选择新训练的 checkpoint：

```bash
python scripts/deploy_simulation_policy.py \
  --config_path=configs/traj_vla_qwen_wrist_roi_a100.yaml \
  --policy.checkpoint=outputs/train_v2/traj_vla_qwen_wrist_roi_curve_plate/checkpoints/last/pretrained_model \
  --deployment.include_tasks='["curve_plate"]'
```

## 短时机器人运动状态

`configs/traj_vla_qwen_state_history_a100.yaml` 从 Prismatic 开始单阶段训练，保留
**四层视觉 attention LoRA、不 merge、直接几何注意力和任务条件注意力**，新增一个
短时运动 token。它用于区分“当前位姿相近，但正在前进、停滞或回退”的观测；是否能
改善跟踪需要用 rollout 验证，不能由训练 loss 或短训练通过直接推断。

```yaml
policy:
  parameters:
    use_state_history: true
    state_history_offsets_s: [-0.26666666666666666, -0.13333333333333333, 0.0]
    state_history_hidden_dim: 256
    state_history_velocity_scales: [0.1, 0.01, 0.1]
    use_task_condition_attention: true
```

30 Hz 数据对应 `t−8、t−4、t` 三个状态。对相邻两段分别计算关节速度（6 维）、世界系
TCP 速度（3 维）、相对旋转矩阵前两行相对单位旋转的变化率（6 维）、实际间隔和有效位
（各 1 维），共 34 维。三种速度分别除以 `0.1 rad/s、0.01 m/s、0.1 /s`，只调整量级，
不截断输入。6D 旋转变化率不是欧拉角速度，四元数 `q/-q` 表示同一姿态，不会产生
伪运动。34 维特征经 `Linear → SiLU → Linear → LayerNorm` 编成一枚 Qwen 宽度 token，
追加在当前状态 token 后，所有已启用的条件 CA 均可读取它；去噪仍复用条件 K/V 缓存。
运动编码器服从 `train_state_proj`，没有零初始化残差门控。

历史仅查询 `observation.state`，两路图像仍只解码和编码当前帧。训练数据须遵守 LeRobot
固定帧率的采集契约，采样秒数须对齐数据集帧率，时间间隔由配置决定；不规则采集的实机
日志应先按时间戳重采样为固定频率的 LeRobot 数据。部署缓冲使用真实观测时间计算间隔，
执行缓存的 8 个动作期间也记录状态，不增加图像编码。每个采样点只取其之前的最近观测，
episode 起始不足的历史和超过预期间隔两倍的时间断层标为无效；`reset()` 清空历史。
无需分阶段标记、精确焊缝坐标、未来目标或额外传感器。

处理器在归一化前计算历史运动，然后把 `observation.state` 恢复为当前帧 13 维状态。
相对动作的 TCP 锚点、状态统计和动作统计保持当前帧契约。历史配置随 processor 和模型
checkpoint 保存，新增编码器纳入 PEFT 保存；训练、恢复、离线评估和部署共用这一契约。
`use_state_history` 默认关闭，关闭时不创建新参数，已有配置和 checkpoint 使用原路径。

启用历史后可设置 `state_history_dropout`（默认 0，范围 0 到 1）。训练前向时按样本
随机将整个运动向量置零，不缩放保留值。启用记忆时，每个窗口的预热和监督段共享
一次采样。当前位姿、动作锚点及原始 batch 不变。评测和部署关闭随机屏蔽。
20 Hz 的 E0 对照和 T3 接管测试见 [MS-VLA 训练说明](../../../../docs/ms-vla.md)。

本配置新增参数为 241,024 个，标准双相机 prefix 从 673 增至 674 token；视觉前向次数不变。
这是低计算增量的状态分支，不能保证改善视觉定位误差，也不能单凭它检测焊缝偏离。

```bash
# 已激活 micromamba welding_vla 环境；每卡 batch 16，共训练 200k 步。
accelerate launch --num_processes=2 scripts/train_policy.py \
  --config_path=configs/traj_vla_qwen_state_history_a100.yaml

python scripts/deploy_simulation_policy.py \
  --config_path=configs/traj_vla_qwen_state_history_a100.yaml \
  --policy.checkpoint=outputs/train_v2/traj_vla_qwen_state_history_curve_plate/checkpoints/last/pretrained_model \
  --deployment.include_tasks='["curve_plate"]'
```

每 10k 保存 checkpoint。优先在相同 scene 上验证 160k、180k、200k，按正反方向分别比较
跟踪误差、覆盖率、成功率和碰撞；查看原先停滞、回退的场景是否改善。训练中的 eval loss
不作为此实验的模型效果依据。

## 完整 24 层单阶段训练

`configs/traj_vla_qwen_full_depth_a100.yaml` 基于原四层视觉 LoRA 配置，从
Prismatic 初始化完整 24 层 Qwen，并训练与之逐层配对的 24 层动作 Expert。
Expert 宽度比例保持 `0.75`；Qwen 权重冻结，参与动作预测的上下文路径仍向视觉适配器、
Projector 传播梯度。保留不合并 patch 的直接几何注意力，关闭状态历史、独立任务
条件注意力和腕部局部分支。已有 16 层配置和 checkpoint 的加载方式不变。

```bash
# 已激活 micromamba welding_vla 环境，使用两张 GPU。
accelerate launch --num_processes=2 --num_cpu_threads_per_process=4 scripts/train_policy.py \
  --config_path=configs/traj_vla_qwen_full_depth_a100.yaml

python scripts/deploy_simulation_policy.py \
  --config_path=configs/traj_vla_qwen_full_depth_a100.yaml \
  --policy.checkpoint=outputs/train_v2/traj_vla_qwen_full_depth_curve_plate/checkpoints/last/pretrained_model \
  --deployment.include_tasks='["curve_plate"]'
```

完整训练为 200k 步，每 10k 保存一次。层数增加不等于整网耗时按同比例增加，应以
实际显存峰值和样本吞吐选择 batch。中期即可用保存的 checkpoint 检查正反向覆盖率、
沿缝误差和停滞场景，训练 eval loss 不作为部署效果依据。

## PAIR：动作教师预训练与策略训练

PAIR 配置提供独立的动作教师预训练和 VLA 训练。主策略从 Prismatic 初始化，
不接续已有焊接策略。实现借鉴 [PAIR](https://arxiv.org/abs/2610.09016) 的动作
自编码器监督、逐时间步 Bridge 对齐和动作输入门控注入；接入 Flow Matching、
保留 direct geometry/full-context 路径是本项目的迁移设计。

### 阶段一：轻量动作自编码器

入口 `scripts/train_pair_action_ae.py`，配置
`configs/traj_vla_qwen_pair_stage1_a100.yaml`。复用任务 ID 过滤、按 episode 的
train/eval 划分及训练集 relative action 统计，只读取 Arrow 中的状态、动作列，
不解码视频、不构造 Prismatic/Qwen。它使用相对于当前 TCP 共同锚点的 30×9 动作，
不是逐帧累积 delta；有效维度不含策略补齐到 32 维的零值。

默认 AE 宽度 256、4 heads、2 层 encoder、1 层 decoder；随机遮蔽 50% 有效动作步，
加入标准差 0.05 的归一化空间噪声，使用有效步 L1 重建。padding 同时从注意力和
损失中排除。默认 FP32、batch 256、AdamW 学习率 3e-4、50k 步，每 5k 保存。
这些是待运行的初始参数，尚未完成训练或显存预检。

```bash
# 在项目根目录，激活服务器环境；这些命令应在设备空闲后执行。
eval "$(micromamba shell hook --shell zsh)"
micromamba activate welding_vla

CUDA_VISIBLE_DEVICES=0 python scripts/train_pair_action_ae.py \
  --config_path=configs/traj_vla_qwen_pair_stage1_a100.yaml
```

每 1k 步在留出 episode 上记录 `clean_l1`、`corrupt_l1`、`position_mm`、
`orientation_deg`。物理误差由干净输入的重建结果计算；它用于检查教师是否丢失
精细动作，不能代表 VLA rollout 质量。位置/姿态误差为有效时间步均值再按样本平均。
需关注误差相对于任务跟踪容差是否足够小，而非仅看标准化 L1 下降。

教师输出目录：

```text
outputs/train_v2/traj_vla_qwen_pair_action_ae_curve_plate/checkpoints/050000/
  config.json           # AE 架构、episode 划分、动作步长和归一化统计
  model.safetensors     # 完整 AE，供恢复/检查重建
  encoder.safetensors   # 阶段二只加载这部分
  progress.json         # step、数据迭代位置、最近一次重建评估
  training_state/       # Accelerator 模型、优化器和随机数恢复状态
```

`checkpoints/last` 指向最近一次完整保存的目录；教师默认使用 last，不自动宣称它
达到部署精度要求。阶段一恢复使用同一命令加 `--training.resume=true`；网络、
数据、batch 和进程数应保持一致，`training.steps` 是恢复后的总目标步数。

### 阶段二：冻结教师，从 Prismatic 训练 VLA

入口仍为 `scripts/train_policy.py`，配置
`configs/traj_vla_qwen_pair_stage2_a100.yaml`。默认保留完整 24 层、四层视觉
attention LoRA、不合并视觉 token 和 direct geometry；关闭 full-context attention。
新 Bridge 是附加路径，不替代稠密 patch。

| 配置项 | 默认/本实验取值 | 含义 |
| --- | --- | --- |
| `use_pair_bridge` | 模型默认 false；阶段二 true | 关闭时无新模块、无辅助损失 |
| `pair_teacher_checkpoint` | 阶段一 `checkpoints/last` | 新训练的冻结 encoder 来源 |
| `pair_bridge_dim` / `pair_bridge_heads` | 256 / 8 | 小型 Bridge 宽度与 head 数 |
| `pair_alignment_weight` | 0.1 | Flow Matching 之外的对齐损失权重；0 可做消融 |
| `pair_load_teacher_weights` | 新训练 true | 恢复策略时自动关闭，使用策略内嵌教师 |
| `pair_teacher_metadata` | 自动填充 | 随策略保存的教师结构及数据契约，无需手写 |

Bridge 从进入 Qwen **之前**的投影视觉、语言 embedding、状态 token 中读取信息，
经过一次 Cross-Attention 与一次 Self-Attention，产生 30 个未来时间位置的表示。
并非读取第 24 层 Qwen 后再重复运行主干。预测 horizon 是 30，部署每次执行 8 步，
所以 Query 数量跟随 `chunk_size=30`，不跟随 `n_action_steps=8`。

两层 MLP 将 Bridge 投影到教师 latent 空间，以逐有效时间步余弦距离对齐固定教师；
另一组 MLP 与零初始化的逐 token tanh 门控将原 Bridge 注入动作/Flow time 融合后
的隐藏特征。零门控初期由对齐损失训练 Bridge，之后动作梯度也参与学习。
不改变原始带噪轨迹、Flow Matching 速度目标或采样积分方向。

```bash
accelerate launch --multi_gpu --num_processes=2 --mixed_precision=bf16 \
  --num_cpu_threads_per_process=4 scripts/train_policy.py \
  --config_path=configs/traj_vla_qwen_pair_stage2_a100.yaml
```

默认每卡 batch 12、全局 24，训练 200k 步，每 10k 保存。batch 12 是为新增模块
预留显存的初始设置，尚未实测稳定性。阶段一的 AE 路径只填写在
`policy.parameters.pair_teacher_checkpoint`，不要放在 `policy.checkpoint`。

阶段二在加载大模型前核对两阶段的 episode 划分、动作时间索引、数据集 repo ID
及 mean/std。若改变任务过滤、划分或动作 horizon，应为对应数据重新训练教师。
教师只接收干净的归一化动作作为监督目标，FP32 编码且无梯度，真实动作不进入
Bridge 或动作专家条件。日志增加 `pair_alignment_loss` 和 `pair_gate_abs`。

### 恢复、部署与旧模型兼容

`use_pair_bridge=false` 时，不构造 PAIR 参数或消耗其初始化随机数，原训练与推理
路径保持不变；缺少新字段的已有配置默认关闭。阶段二同时保存 Bridge、冻结教师
及教师元数据，包括 PEFT 权重。恢复时无需访问阶段一目录，且重新冻结 PEFT
可能默认解冻的教师。恢复阶段二使用原有 `--training.resume=true` 流程。

```bash
python scripts/deploy_simulation_policy.py \
  --config_path=configs/traj_vla_qwen_pair_stage2_a100.yaml \
  --policy.checkpoint=outputs/train_v2/traj_vla_qwen_pair_curve_plate/checkpoints/last/pretrained_model \
  --deployment.include_tasks='["curve_plate"]'
```

部署消融可添加 `--deployment.zero_pair_residual=true`；默认 false。此开关在加载 PAIR checkpoint 后仅将注入动作流的残差置零，保留 Bridge 的计算和上下文缓存。

部署加载权重后删除动作教师，跳过对齐投影。Bridge 每次观测计算一次，缓存/非缓存
两种动作采样路径都复用同一注入残差；不需要未来动作、焊缝坐标或阶段标签。
关闭 PAIR 的旧模型仍按原配置加载；不能把已经训练的 PAIR 策略仅关闭开关就当作
同一个模型，移除分支的性能需要单独做消融。

本次仅实现并做静态检查，没有运行测试、模型前向、显存预检或后台训练。

## 每层读取更新后的完整 Qwen Context

`configs/traj_vla_qwen_full_context_a100.yaml` 基于完整 24 层配置，启用
`policy.parameters.use_full_context_attention: true`。它保留四层视觉 LoRA 和直接
DINO 几何注意力，并让每个几何 CA 层额外读取当前 Qwen 层完成注意力、残差和 MLP
之后的完整视觉、文本及状态 token。最后一层 Qwen 的输出因此也直接参与动作预测。
Qwen 权重仍冻结，但不截断向视觉适配器和 Projector 传播的梯度。

完整 Context 使用独立 LayerNorm、K/V 投影及 softmax；与原几何结果相加后进入
Expert 的输出投影和残差。每层的可学习门控初始化为 `tanh(0.1)`，约 0.10，既限制
初始残差幅度，又让第一步的动作梯度就能到达新投影和末端 Qwen 输出。推理缓存
完整 Context 的 K/V 及有效 token mask，多步去噪不会重复运行 Qwen 或新 K/V 投影。
门控在 V 上应用一次，与缩放 attention 输出等价。

该开关默认关闭，关闭时不新增参数或改变原路径；已有 checkpoint 缺少该字段时
也使用关闭状态。新分支只支持 `geometry_attention_mode: direct`，与只读取文本/状态
的 `use_task_condition_attention` 互斥，避免重复注入条件。它不增加视觉编码器前向
次数或 Qwen 输入 token，不使用精确焊缝坐标、阶段标签、历史状态或 ActionQuery。

```bash
# 已激活 micromamba welding_vla；从 Prismatic 单阶段训练，不接续旧焊接 checkpoint。
accelerate launch --multi_gpu --num_processes=2 --mixed_precision=bf16 --num_cpu_threads_per_process=4 scripts/train_policy.py \
  --config_path=configs/traj_vla_qwen_full_context_a100.yaml

python scripts/deploy_simulation_policy.py \
  --config_path=configs/traj_vla_qwen_full_context_a100.yaml \
  --policy.checkpoint=outputs/train_v2/traj_vla_qwen_full_context_curve_plate/checkpoints/last/pretrained_model \
  --deployment.include_tasks='["curve_plate"]'
```

训练总计 200k 步，每 10k 保存。双 A100 40GB 的 60 步预检使用每卡 batch 16、
全局 batch 32，稳定更新约 0.77–0.80 秒，PyTorch 分配峰值约 36.0 GiB，
`nvidia-smi` 观测占用约 37.7 GiB；短程预检不能替代全程稳定性和部署验证。
先核实末端层的动作影响与梯度、训练/缓存推理一致性、
PEFT 重载，再以固定场景的覆盖率、共同区间跟踪误差和碰撞判断效果；增加连接本身
不保证 rollout 改善。新增计算和显存需按实际硬件预检后选择 batch。

## 解冻主干

默认只训练 Token Merger、Prismatic Projector、Seam Query Resampler、状态/动作投影
与动作专家。
所有训练边界均为 YAML 参数：

```yaml
policy:
  parameters:
    train_vision_encoder: false
    train_token_merger: true
    train_projector: true
    train_geometry_resampler: true
    train_language_model: false
    train_language_last_n_layers: 0
    train_expert: true
    train_state_proj: true
```

- 微调 Qwen 最后四层：设置 `train_language_last_n_layers: 4`；
- 解冻全部 Qwen：设置 `train_language_model: true`；
- 解冻 DINOv2 与 SigLIP：设置 `train_vision_encoder: true`。
- Token Merger、Projector、Geometry Resampler、动作专家和状态投影也可用各自的
  `train_*` 开关独立冻结；
- 动作输入、时间条件和速度输出投影始终随动作专家训练，不额外制造一组细碎开关。

`DecoderAdapter` 是 Qwen 版本边界。Qwen3/Qwen3.5 应新增 adapter 处理各自的
Q/K Norm、RoPE 或混合层，不修改视觉编码、动作专家输入和 Flow Matching。
