# SLA 迁移验收记录（2026-11-16）

已完成代码接入和CPU验收，完整SLA权重加载、GPU短训及仿真仍等待资产下载。该记录不代表完整迁移验收通过。

- 新增原生JAX模型核心、数据适配、训练/恢复、Orbax产物、离线评价与仿真runtime，公共入口以 `family: sla` 分派。
- 项目相关与新增测试合并运行43项通过，Ruff通过，`pip check`通过。后续补充的真实模型shape核对也通过：51个共同主干叶形状全部匹配，仅新增10个LoRA叶并排除6个对齐投影叶；未加载完整权重值。
- 真实v6 curve_plate：1772条训练、197条验证；状态/动作分位数13D/9D均有限；真实双相机batch处理、动作padding和episode尾帧mask通过。
- 微型NNX网络使用真实JIT、Optax和Orbax，验证了中断后恢复与连续训练参数完全一致，以及冻结参数保持不变。
- 最小CPU依赖已装入welding_vla；Torch2.7.0+cu118、Transformers5.5.4、NumPy2.2.6、LeRobot0.6.0保持不变。CUDA插件和官方约12.5GB权重仍在下载，网络曾中断，已启用独立后台重试。
- 自动验收已启动，实时状态与数据证据位于 `outputs/validation/sla_execution.json`、`sla_data_acceptance.json`。资产完整且双GPU探针通过后执行1000步短训、恢复加载、离线评价及3场景闭环；结果以状态文件和阶段日志为准。
- basedpyright在当前环境未安装，因此未执行类型检查。真实真机验证不属于本期。

## GPU 依赖策略修订

用户要求优先复用环境CUDA11.8和本机CUDA12.1。已停止整套CUDA下载/安装进程及等待它的自动验收进程，权重下载继续；requirements-sla.txt现仅包含CPU/JAX核心依赖。官方JAX变更记录明确jaxlib0.4.26起取消CUDA11.8支持，本项目JAX0.5.3不能直接使用既有CUDA11.8 GPU后端；下一步应检查系统CUDA12.1、现有cuDNN/NCCL的可复用性，仅补齐证实缺失的必要组件。状态已更新为waiting_for_dependency_review。

随后实测复用成功：只从缓存增加jax-cuda12-plugin/PJRT0.5.3，以系统CUDA12.1工具链和现有环境cuDNN9.1/NCCL2.21运行。两张A100识别、JIT矩阵乘法、cuDNN卷积及双卡NCCL all-reduce均成功，未增加NVIDIA运行库。通过scripts/sla_env.zsh独立进程设置库路径，后台自动验收恢复为等待完整模型权重。

## 完整权重 GPU 短测

201个文件及清单提供的SHA256全部通过，51个主干参数实际加载成功。使用真实v6 curve_plate完成两步更新，中间终止进程并从第1步checkpoint恢复：

| step | 训练 loss | 梯度范数 | 验证 loss |
|---|---|---|---|
| 1 | 0.493676 | 4.427203 | 0.213069 |
| 2（恢复后） | 0.168011 | 2.178318 | 0.200431 |

两步使用不同批次，这些数值仅说明训练与恢复链路可执行，不构成收敛或泛化结论。实际核对动作输出投影及5组LoRA B已更新，抽检的3个视觉/语言归一化参数保持原值。

修复了两个实际问题：项目NFS不支持Orbax文件锁，将本次产物保存至本机缓存并保留项目路径链接，同时增加训练前文件锁检查；双卡恢复时优化器标量错误绑定GPU0，改为显式初始化整个优化器状态的mesh布局，并添加双虚拟CPU设备的真实Orbax恢复回归测试。修复后SLA回归测试16项通过，Ruff与diff检查通过。

保存的checkpoint在两条留出episode完成预测，loss=0.139466、normalized_action_mae=0.554562。固定25场景各32步，共800步，动作形状[32,9]且动作/状态均有限，零碰撞，5步触发位移限幅。全部在设定步数停止，任务成功数为0；32步接口测试不作为焊缝任务效果验收。

完整短测报告为 `outputs/validation/sla_full_model_acceptance.json`；checkpoint为 `outputs/train/sla_curve_plate_validation/2`。原计划1000步短训是独立阶段，以 `sla_execution.json` 的实时状态与 `sla_training.log` 为准。自动流程现在显式选取3个固定曲板场景，不再依赖仅对随机模式生效的episodes字段。
