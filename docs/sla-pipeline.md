# SLA 原生 JAX 后训练

SLA 使用项目数据访问、任务筛选、TCP 几何、安全门及仿真评价；网络、Flow Matching、优化器和 checkpoint 由 JAX/Flax/Optax/Orbax 实现。首次使用以 `configs/sla_smoke.yaml` 为入口，数据固定为 v6 的 curve_plate，预测30步、执行8步。

## 环境和基础权重

所有命令都在项目根目录的 `zsh` 中执行：

```zsh
eval "$(micromamba shell hook --shell zsh)"
micromamba activate welding_vla
python -m pip install -r requirements-sla.txt
HF_ENDPOINT=https://huggingface.co hf download haofuly/SLA_base \
  --revision 5bbdf3012ab643554aa2eb83ddeae9ace3dce476 \
  --local-dir checkpoints/SLA_base
```

tokenizer 使用 `https://storage.googleapis.com/big_vision/paligemma_tokenizer.model`，本地保存为 `checkpoints/paligemma_tokenizer.model`。预训练参数约12.5GB，可以将 `checkpoints/SLA_base` 链接到其他磁盘缓存。源码来源与许可证见策略核心目录的 `UPSTREAM.md` 和 `LICENSE`。

依赖文件只增加 CPU/JAX 核心，不自动安装 GPU 插件或 NVIDIA 库。Python GPU 依赖先检查环境 CUDA11.8；CUDA C++ 工具链先检查 `/usr/local/cuda-12.1`。JAX 自 jaxlib 0.4.26 起已取消 CUDA11.8 支持，因此本项目固定的 JAX0.5.3 GPU 路径需要另行检查系统 CUDA12.1 及兼容的 cuDNN/NCCL，仅补齐确认缺失的组件。不要使用 `jax[cuda12]` 自动拉取整套 NVIDIA 库。

执行前后应核对 Torch、Transformers、NumPy 和 LeRobot 版本。SLA 双卡训练用单个 Python 进程启动，不能使用 `accelerate launch`。

本机已验证的 GPU 路径：系统 CUDA12.1 + 环境现有 cuDNN9.1/NCCL2.21，仅增加 JAX CUDA12 插件和 PJRT。用 `python -m pip install --no-deps -r requirements-sla-gpu.txt` 安装这两个插件；不安装 `jax[cuda12]` extras。启动时通过独立子进程设置库路径：

```zsh
zsh scripts/sla_env.zsh scripts/train_policy.py --config_path=configs/sla_smoke.yaml
zsh scripts/sla_env.zsh scripts/evaluate_policy.py --config_path=configs/sla_smoke.yaml \
  --policy.checkpoint=outputs/train/sla_curve_plate_smoke
zsh scripts/sla_env.zsh scripts/deploy_simulation_policy.py --config_path=configs/deploy/sla_curve_plate.yaml
```

该启动器激活 welding_vla，并优先使用系统 CUDA12.1 工具链；现有 cuDNN/NCCL 从环境中加载。路径仅作用于启动的进程，不修改全局环境。双卡矩阵运算、cuDNN卷积、NCCL all-reduce 已实际通过，探针日志为 `outputs/validation/sla_local_cuda_probe.log`。

## 检查、训练与恢复

```zsh
python scripts/check_policy_data.py --config_path=configs/sla.yaml
python scripts/train_policy.py --config_path=configs/sla_smoke.yaml --dry_run=true
python scripts/train_policy.py --config_path=configs/sla_smoke.yaml
python scripts/train_policy.py --config_path=configs/sla_smoke.yaml --training.resume=true
```

首次训练直接读取官方 Orbax 参数。仅忽略 `align_projector`，只允许新增 LoRA；任何其他参数缺失或形状不匹配都会终止。语言 LoRA rank/alpha=16，B零初始化；冻结 SigLIP 和语言基础参数，动作专家及动作/时间投影全训。`weight_import.json`、`parameter_audit.json` 和 `metrics.jsonl` 分别记录加载、冻结范围和训练/验证损失。

短训默认 1000 步。正式入口 `configs/sla.yaml` 为 60000 步，全局 micro-batch 为 4，梯度累积 8 次，有效 batch 为 32。`configs/sla_a100.yaml` 继承 60000 步，使用两卡数据并行、全局 batch 32 和一次梯度累积。`fsdp_devices=1` 表示 FSDP 轴长度为 1，两张 GPU 沿 batch 轴计算。该预设的输出目录为 `/root/.cache/welding_path_vla/outputs/sla_curve_plate_a100_2`。改变 batch 或并行布局时使用新实验目录。

```zsh
zsh scripts/sla_env.zsh scripts/train_policy.py --config_path=configs/sla_a100.yaml
```

性能对照见 [2026-11-17基准](validation/sla-performance-2026-11-17.md)。数据读取沿用LeRobot Dataset/collate，CPU抗锯齿双线性缩放放入DataLoader worker，避免原图送GPU缩放后再拷回CPU；persistent workers和prefetch复用同一DataLoader。梯度缩放和累积进入JIT图，每个优化步仅统一回读loss，保持有效动作mask的加权归约。

按任务episode尾部10%留出：curve_plate训练1772条、验证197条。训练集独立计算13D状态及9D相对动作的q01/q99。磁盘仍存绝对目标；在组装batch时转换为TCP局部共享锚点相对动作。真实13D状态先离散编码进入语言，再补齐内部状态数组；动作补到32D，但损失只计算有效时间步的前9D。

每隔 `training.save_freq` 个优化步及训练结束时，SLA 会在 `training.output_dir/<step>` 保存并保留 checkpoint。每份包含 `params`、`train_state` 和 `assets`，资产包含统计、数据划分、配置和 tokenizer，可离线加载。续训选择最新的完整 checkpoint 并恢复优化器和数据游标，仿真和离线评价可指定任意已保存的步数目录。完整产物以 `assets/sla.json` 为完成标记。

### 训练日志与时间估计

SLA 使用独立JAX更新内核，日志直接复用LeRobot的init_logging、MetricsTracker和AverageMeter，同时输出到控制台与实验目录的train.log；恢复时追加。输出为英文，使用进程默认时区、K/M/B计数缩写和原生字段顺序，窗口内逐步累计平均值。参数数量按LeRobot格式同时显示原始值与缩写。metrics.jsonl保留原始数值；memory_gb/gpu_mem_gb为JAX峰值已分配显存（GiB），与nvidia-smi显示的预留显存不同。

第1、2步立即打印，之后按log_freq打印；验证、保存及最终步也输出。启动配置和各阶段用英语报告，长阶段每30秒报告耗时。进度使用LeRobot原生step/smpl/ep/epch/loss/grdn/lr/updt_s/data_s/smp/s/mem_gb，附加elapsed与ETA。计时等待GPU完成，首次编译不进入后续步速估算。使用梯度累积时，data_s/updt_s是整个优化步的累计时间，不能直接与一次小batch的更新相比较。ETA按最近20个稳定优化步估算，已实测的验证/保存成本计入剩余次数；未实测时标注validation/checkpoint overhead pending。estimated_finish_at使用进程默认本地时区，不强制更改时区。

```zsh
tail -F outputs/train/sla_curve_plate/train.log
tail -F outputs/train/sla_curve_plate/metrics.jsonl
```

这项日志改动对后续启动和恢复生效；早期1000步实验没有记录逐步时间，无法补造其历史ETA。

服务器项目目录所在NFS盘不提供Orbax所需的文件锁（实测ENOLCK）。正式训练配置默认直接写入 `/root/.cache/welding_path_vla/outputs/sla_curve_plate`，不依赖可能被删除的项目目录符号链接；项目中的 `outputs/train/sla_curve_plate` 链接保留作为查看与部署的便捷路径。自定义 `training.output_dir` 时也必须选择支持文件锁的本机目录。训练入口会提前检查文件锁；完整模型验收使用 `outputs/train/sla_curve_plate_validation` 链接至本机缓存。`scripts/sla_env.zsh` 同时将JAX编译缓存放到本机磁盘，减少恢复训练时的重复编译。

## 离线评价与仿真

```zsh
python scripts/evaluate_policy.py --config_path=configs/sla_smoke.yaml \
  --policy.checkpoint=outputs/train/sla_curve_plate_smoke
python scripts/deploy_simulation_policy.py --config_path=configs/deploy/sla_curve_plate.yaml
```

离线评价沿用公共留出采样和报告schema。仿真复用固定场景、安全门、动作限幅与指标。整块预测先解码为世界系目标，再按8步入队；限幅时清空旧锚点队列。短训验收证明可以学习、保存、恢复及闭环，不承诺任务成功率；正式25场景评价由后续实验开展。

SLA 部署由 `policy.device` 选择 JAX 设备，并按 `camera.render_gpu_device_id` 设置 EGL 设备；不要为单卡推理把整个进程限制为 `CUDA_VISIBLE_DEVICES=0`。robosuite 会让该变量覆盖渲染设备选择，本机实测 JAX 与 EGL 共用 GPU0 会污染阴影和策略输入。默认部署使用 GPU0 推理、GPU1 渲染，保留已有阴影和编码参数；显式设置的 `MUJOCO_EGL_DEVICE_ID` 仍由调用方控制。诊断与验收见 [2026-11-18 渲染修复](validation/sla-rendering-2026-11-18.md)。

已有固定场景 rollout 可以从保存的关节轨迹离线还原双相机预览视频（统一使用 `scripts/visualize_rollouts.py`）：

```zsh
python scripts/visualize_rollouts.py \
  --root=outputs/deploy/sla_curve_plate_a100/2026-11-18-00-40/curve_plate/episode_000000 \
  --output_dir=outputs/validation/sla_video_rerender \
  --layout=split --stride=1
```

重建只恢复画面，不重新预测动作或计算评价结果；受污染观测影响的策略效果必须重新运行部署评价。

首期通过项目仿真入口调用 JAX runtime。真机性能及轨迹验证、原生 `lerobot-rollout` 的 PyTorch加载接口不属于本期验收。

## 自动验收进度

`scripts/validate_sla_migration.py` 串行执行短训、恢复加载、离线评价和三个固定场景。权重与GPU依赖已经就绪时可直接运行；下载期间传入 `--wait-manifest=outputs/validation/sla_weight_manifest.json`，会核对文件大小并等待双卡JAX探针通过。等待最多12小时，任何阶段失败都会停止后续步骤。

实时状态见 `outputs/validation/sla_execution.json`，各阶段日志为同目录的 `sla_training.log`、`sla_resume.log`、`sla_offline_evaluation.log` 和 `sla_simulation.log`。已有训练目录需通过明确的resume命令继续，自动验收不会覆盖已有产物。

2026-11-16 已停止整套 CUDA 下载，改为复用本机库；GPU探针通过后，以 `zsh scripts/sla_env.zsh scripts/validate_sla_migration.py --wait-manifest=outputs/validation/sla_weight_manifest.json` 恢复自动验收。以状态文件为当前进度依据。
