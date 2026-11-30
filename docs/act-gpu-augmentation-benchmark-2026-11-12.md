# ACT 的 CPU / GPU 图像增强实测

测试日期：2026-11-12。本机 pixi 环境，未更新依赖、未调用真机。

**当前 ACT 配置下，GPU 增强的主要收益是释放 CPU，训练吞吐基本不变。**
batch=2、4 workers 时，三个种子的 GPU 编译模式平均仅比 CPU 增强快 0.85%，
配对差异为 -0.12%～+1.88%，不足以认定有稳定的端到端加速。
训练进程及其 worker 的 CPU 时间消耗下降约 34.5%，约节省 0.69 个逻辑核等效。
workers=0 时，GPU 编译模式的三次平均吞吐提升 19.6%。

这支持保留现有 CPU 默认设置。在 CPU 资源紧张、worker 数量受限时，GPU 后端更有价值；
batch=8 增测同样未获得吞吐提升。batch=16/32 在本机发生 OOM，需大显存设备继续验证。
更快的服务器 GPU、更多增强仍需另外测试。

## 测试范围与可复现条件

| 项目 | 设置 |
| --- | --- |
| GPU | RTX 4060 Laptop GPU，8 GB；桌面应用共用，开始时约占 3.2 GB |
| CPU | Intel Core i9-13980HX，24 核 / 32 线程 |
| 依赖 | LeRobot 0.6.0，PyTorch 2.11.0，torchvision 0.26.0；PyTorch CUDA 13.0 |
| 驱动 | NVIDIA 615.78.08 |
| 模型 | 原有 ACT：ResNet18、dim_model=512、4 encoder layers、1 decoder layer、VAE；51,571,593 个可训练参数 |
| 初始化 | 本地缓存的 ResNet18 ImageNet 权重；其余参数按种子初始化 |
| 精度与动作 | BF16 autocast；action horizon=30、action steps=8；原有 relative-action processor |
| 数据 | `datasets/weldpath_lerobot_relative_small`，6 个任务、30 个 episode、27,445 帧 |
| 图像 | 两路 RGB 640×480，TorchCodec 解码现有数据集的 AV1 视频；保持原始尺寸 |
| 训练 / 留出 | 官方按每任务 episode 尾部分割：24 / 6 episode，21,856 / 5,589 帧 |
| 增强 | 相同范围与顺序的 brightness、contrast、saturation、hue；不增加其他增强 |
| 主实验 | 4 种模式 × 3 种子；每次 10 step 预热 + 200 step 稳态测量 |
| 种子与顺序 | 20260724、20260725、20260726；各次交错执行模式，原始顺序见 matrix.json |
| 敏感性测试 | batch=1/4、workers=8 各一对；workers=0 做三个种子的配对比较 |
| CPU 线程 | 主进程固定 4 个 PyTorch 线程；DataLoader worker 使用 PyTorch 的单线程设置 |
| 写盘 / 评估 | 关闭 checkpoint 写盘和训练期日志指标输出；主实验结束时做相同的留出评估 |

首轮共 24 次训练、3,120 次 optimizer update；另外测量了 15 组独立算子配置。
全部训练完成，没有 OOM，所有记录的 loss 与梯度范数均有限。
下述大 batch 增测另计，其中包含明确记录的 OOM 尝试。

## 主实验：batch=2、4 workers

表中为三个种子的均值 ± 样本标准差。显存为训练进程的 PyTorch allocated 峰值，
不包含桌面程序、CUDA context 或 allocator 保留但未使用的内存。
CPU 核等效 = 主进程与存活 worker 的 CPU 秒数之和 / 测量窗口秒数，
例如 2.01 表示平均使用约 2.01 个逻辑核，不是整台机器 CPU 使用率 2.01%。

| 模式 | 样本/秒 | 相对 CPU 增强 | step 均值 ms | CPU 核等效 | 显存峰值 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 不增强 | 26.123 ± 0.170 | +2.30% | 76.563 | 1.319 ± 0.009 | 1.426 |
| CPU 增强 | 25.536 ± 0.272 | 基准 | 78.328 | 2.011 ± 0.107 | 1.426 |
| GPU eager | 25.456 ± 0.105 | -0.31% | 78.567 | 1.321 ± 0.012 | 1.425 |
| GPU compile | 25.753 ± 0.141 | +0.85% | 77.662 | 1.317 ± 0.015 | 1.425 |

训练显存峰值基本相同，不说明增强没有临时显存开销：本实验最高峰来自模型更新，
增强临时张量的生命周期没有抬高总峰值。GPU eager 的 reserved 峰值平均为 1.563 GiB，
CPU 为 1.551 GiB，GPU compile 为 1.553 GiB。

| 模式 | 等待 loader 均值 ms | 准备阶段均值 ms | 模型更新均值 ms | 各次 step P95 的均值 ms |
| --- | ---: | ---: | ---: | ---: |
| 不增强 | 0.267 | 1.261 | 75.302 | 77.644 |
| CPU 增强 | 0.304 | 1.436 | 76.892 | 82.323 |
| GPU eager | 0.262 | 3.095 | 75.472 | 79.706 |
| GPU compile | 0.255 | 1.855 | 75.807 | 78.537 |

准备阶段包含 loader 等待、H2D、增强及原有 processor，不是纯增强耗时。
CPU 增强主要在 worker 中发生，和上一批模型更新重叠，不会全部显示在主进程准备时间中。
GPU eager 比编译模式多出一些准备耗时，但相对约 76 ms 的模型更新仍很小。
关闭增强的吞吐也只有约 26.1 样本/秒，这组设置中增强并非主要瓶颈。

## worker 与 batch 敏感性

workers=0 一行是三个种子的均值 ± 样本标准差，其余敏感性配置为单次结果，
不能把约 1% 的变化解读为稳定差异。

| batch | workers | CPU 样本/秒 | GPU compile 样本/秒 | 相对变化 |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 18.036 ± 0.508 | 21.568 ± 0.825 | +19.58% |
| 2 | 4 | 25.536 ± 0.272 | 25.753 ± 0.141 | +0.85% |
| 2 | 8 | 25.651 | 25.689 | +0.15% |
| 1 | 4 | 18.687 | 18.603 | -0.45% |
| 4 | 4 | 31.417 | 31.102 | -1.00% |

workers=0 时，CPU 准备阶段平均 34.03 ms，GPU compile 为 14.45 ms。
这时视频读取和 CPU 增强都位于主进程，迁移增强能减少串行耗时。
反过来，这台机器从 4 workers 增到 8 workers 没有带来明显收益。
batch=4 两种后端的显存峰值约 2.10 / 2.11 GiB，均未 OOM。

## 大 batch 增测：8、10、12、16、32

保持相同 ACT、BF16、两路 640×480 和 4 workers，实际尝试这些 batch。
不缩小图像或模型，不使用梯度累积、activation offload 或 checkpointing 来替代真实 batch。
桌面程序继续运行，开始各实验时约占 3.1～3.3 GiB 显存；这些是本机当前显存条件下的结果。

| batch | CPU 增强 | GPU compile | 说明 |
| ---: | --- | --- | --- |
| 8 | 成功 | 成功 | 三种后端各做三个种子，GPU eager 也成功 |
| 10 | OOM | OOM | 两条路径均完成 1 次更新后，在第二步 OOM，无法稳定运行 |
| 12 | OOM | OOM | 首次更新未完成 |
| 16 | OOM | OOM | 首次更新未完成 |
| 32 | OOM | OOM | 首次更新未完成 |

batch=8 使用 10 step 预热 + 60 step 计时，三个种子与前文相同，后端交错运行。
本轮关闭留出评估，只测性能；9 次正式运行均成功，loss 和梯度范数均有限。
加上 9 次容量探测，本轮共 18 次训练尝试、643 次完成的 optimizer update，8 次尝试以 OOM 结束。
增强 chunk_size 保持默认 32，因此 batch=8 的增强不分块；本轮没有调优 chunk_size。
以下为均值 ± 样本标准差，allocated 显存仍只统计当前训练进程的 PyTorch 分配。

| 后端 | 样本/秒 | 相对 CPU | CPU 核等效 | allocated 峰值 GiB |
| --- | ---: | ---: | ---: | ---: |
| CPU | 32.835 ± 0.377 | 基准 | 2.335 ± 0.022 | 3.483 |
| GPU eager | 30.521 ± 0.584 | -7.05% | 1.317 ± 0.008 | 3.501 |
| GPU compile | 32.372 ± 0.174 | -1.41% | 1.340 ± 0.008 | 3.499 |

CPU 的 loader 等待仍只有 0.329 ms，模型更新约 239.77 ms，准备阶段 3.90 ms。
GPU compile 的准备阶段约 9.04 ms，GPU eager 约 22.07 ms；CPU worker 已经隐藏的增强工作，
迁移后需要占用训练 GPU 的时间。GPU compile 没有带来吞吐收益，CPU 核等效则下降约 42.6%。
约 1.4% 的差异仍需考虑共享 GPU 和温度波动，不能外推为所有大 batch 都会变慢。

这些结果只支持“本机已测的 batch=8 没有明显收益”，不能据 OOM 推断 batch=16/32 的速度。
后两档需要在大显存卡上测试真实训练，不能用 batch=8 的梯度累积结果代替。

增测结果目录：`outputs/benchmarks/act_gpu_augmentation_large_batch_20261112/`。
`probe_matrix.json`、`probe_summary.json` 记录容量探测，OOM 的 `benchmark.json` 保留错误详情；
`matrix.json`、`summary.csv`、`aggregate.json` 记录 batch=8 的三种后端及三个种子。
每次正式实验另存 `*.gpu_state.json`，记录运行前后的显存、温度、时钟与功率。

## 独立增强算子延迟

固定数据集中的焊接图像，每个样本两路 RGB；5 次预热后，运行 5 个窗口，每个窗口处理 20 个 batch，
表中取窗口平均延迟的中位数。不含视频解码、ACT 前后向和优化器。
CPU 是单进程串行逐样本增强，最后 stack；这里的“4 线程”不是“四个 DataLoader workers”。
GPU resident 输入已在 GPU，“含 H2D”从预先固定在主存的输入开始，并保留输出在 GPU。

| batch | CPU 1 线程 ms | CPU 4 线程 ms | GPU eager resident ms | GPU compile resident ms | GPU compile 含 H2D ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 33.455 | 12.763 | 1.089 | 0.317 | 0.475 |
| 2 | 68.340 | 25.669 | 2.388 | 0.683 | 0.982 |
| 4 | 132.103 | 49.702 | 5.408 | 1.855 | 2.503 |

batch=2 的 GPU 编译模式即使计入 H2D，也比单进程 4 线程 CPU 的这个局部操作约快 26 倍。
它不能直接换算为训练加速倍数：4 workers 的并行和预取已经隐藏了大部分 CPU 增强耗时。
两条路径的 uint8 中间量化方式不同，GPU 使用 float32 完成全部增强后取整。

大 batch 增测还独立运行了增强算子的 batch=16/32，确认输入张量实际包含对应数量的样本。
该轮用 3 次预热、3 个窗口、每窗口 5 个 batch；不加载 ACT，不与训练并行执行。
同样取窗口平均延迟的中位数，单位为 ms：

| batch | CPU 1 线程 | CPU 4 线程 | GPU eager resident | GPU compile resident | GPU compile 含 H2D |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 398.500 | 130.332 | 44.668 | 14.756 | 16.821 |
| 32 | 788.490 | 266.001 | 99.802 | 32.599 | 37.508 |

增强模块单独可以处理这两个 batch，不能据此认为完整 ACT 也能容纳，或把算子速度当作训练速度。
此处 CPU 是单进程串行增强，不能直接和 4 workers 的 ACT 数据准备吞吐作比较。
本轮使用默认 chunk_size=32；不同分块可能改变性能，未在本轮继续调优。
这 10 组算子结果及实际执行代码保存在大 batch 结果目录的 `operator_results.json`、
`operator_summary.csv` 和 `operator_benchmark.py`。

## 预热、编译与短训数值

主实验 10 step 预热的平均耗时：CPU 3.53 s，GPU eager 3.40 s，GPU compile 5.03 s。
本次首个编译运行的首 step 为 5.63 s，随后相同形状运行约 3.58 / 3.71 s，使用了持久缓存；
这些数字混合了数据启动、CUDA 预热和编译，不能当作独立的编译器耗时。
没有清空全局编译缓存来反复制造冷启动。

包含初始化、预热及最终评估的训练函数调用平均耗时为 CPU 21.84 s、GPU eager 21.79 s、
GPU compile 23.72 s；不含外部 Python import 和子进程启动。
因此本次短实验中，编译模式的整体耗时反而更长，编译成本需要在长训练中摊销。

| 模式 | seed 20260724 的 eval loss | seed 20260725 | seed 20260726 | 均值 ± 标准差 |
| --- | ---: | ---: | ---: | ---: |
| 不增强 | 1.3326 | 1.3122 | 1.3094 | 1.3181 ± 0.0127 |
| CPU 增强 | 1.3331 | 1.3197 | 1.3024 | 1.3184 ± 0.0154 |
| GPU eager | 1.3299 | 1.3134 | 1.3125 | 1.3186 ± 0.0098 |
| GPU compile | 1.3300 | 1.3149 | 1.3126 | 1.3192 ± 0.0095 |

这是官方 ACT 返回的归一化动作空间验证 loss，不是毫米级焊缝定位或轨迹误差。
留出 episode 固定，官方 max_eval_samples=128 会从每任务取前 21 帧，实际共 126 帧；
采样集中在 episode 开头，代表性有限。每组只训练 210 step，约 0.019 个 epoch，远未收敛。
这些结果只能说明短训没有明显数值异常，不能证明精度等价、增强有效或闭环效果改善。

## 计时协议与限制

- 沿用官方 LeRobot 0.6 训练循环与项目 GPU 适配器，没有另写一个缩小的 ACT 模拟训练循环。
- 单个计时 step 从读取训练 batch 前开始，到优化器更新完成并同步 CUDA 后结束。
  准备 / 更新边界也同步 CUDA，以避免把异步提交时间误认为执行耗时；这可能改变原生执行的重叠，
  所有模式使用同一协议。稳态吞吐不含预热、评估与 checkpoint 写盘。
- 官方 update_policy 会重置显存峰值，测试脚本在重置前后分别采集，取两者最大值，包含增强临时峰值。
- CPU 时间在预热结束和最后一次更新结束时采集，计入存活 worker；不包含预热和编译阶段。
- GPU 由桌面应用共享，未锁频、未清系统页缓存、未关闭其他应用；磁盘和编译缓存可以跨运行复用。
  GPU 遥测从主实验中途开始，单独保存在原始结果目录，不能作为全程受控温度实验。
- 未测 A100、多 GPU、其他增强、正式收敛、闭环成功率、焊缝定位精度或轨迹质量。

## 复现与原始结果

单组测试命令；使用新的输出目录，分别运行四种 mode：

```bash
pixi run --as-is python scripts/benchmark_act_augmentation.py \
  --mode cpu \
  --dataset-root datasets/weldpath_lerobot_relative_small \
  --batch-size 2 --workers 4 --threads 4 \
  --warmup 10 --steps 200 --seed 20260724 --eval-samples 128 \
  --output-dir outputs/benchmarks/reproduce_act_cpu
```

`--mode` 可选 `none`、`cpu`、`gpu`、`gpu_compile`。`--steps` 为预热后的计时步数。
脚本自身不创建或更改数据集、不更新依赖；主实验使用本地缓存的预训练权重。
如要严格离线运行，可设置 `HF_HUB_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`；仍需确保权重已缓存。

原始结果位于 `outputs/benchmarks/act_gpu_augmentation_20261112/`（该目录由 git 忽略）：

- `matrix.json`：24 组参数及实际运行顺序。
- `summary.csv`、`aggregate.json`：逐实验汇总及跨种子统计。
- 每个实验的 `benchmark.json`：每 step 时间、loss、梯度范数、显存峰值与配置；同目录有 `train.log`。
- `operator_benchmark.py`、`operator_results.json`：独立算子测试的代码和原始计时窗口。
- `metadata.json`：环境、git HEAD、参与测试源码和数据元信息的 SHA256。
- `gpu_telemetry.csv`：GPU 利用率、总显存、功率、温度和时钟抽样。

参与测试的增强源码尚未提交，依赖版本未变。复现时应保留本报告对应的增强实现；
SHA256 可用于核对版本。
