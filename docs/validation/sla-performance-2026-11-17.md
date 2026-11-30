# SLA 双 A100 训练性能定位（2026-11-17）

完整模型、真实v6 curve_plate的episode 0/1、同一预训练权重与seed、horizon30、有效batch32。每组执行5个优化步，取最后3步的中位数；排除首次编译、验证和checkpoint I/O。设备为2×A100-PCIE-40GB，拓扑为NODE/PCIe，没有NVLink。原始版本保存在outputs/validation/sla_perf下供诊断回放。

| 方案 | global micro-batch × 累积 | 参数布局 | data_s | updt_s | 总步时 | samples/s |
|---|---|---|---:|---:|---:|---:|
| 原实现 | 4×8 | FSDP2 | 0.879 | 5.363 | 6.249 | 5.12 |
| 只改CPU数据路径 | 4×8 | FSDP2 | 0.301 | 5.352 | 5.653 | 5.66 |
| 数据路径与JIT梯度累积 | 4×8 | FSDP2 | 0.321 | 4.824 | 5.144 | 6.22 |
| 放大micro-batch | 16×2 | FSDP2 | 0.111 | 3.233 | 3.344 | 9.57 |
| 双卡数据并行 | 16×2 | DP2 | 0.108 | 1.792 | 1.891 | 16.92 |
| 双卡数据并行，无累积 | 32×1 | DP2 | 0.086 | 1.652 | 1.737 | 18.42 |

DP2对应mesh的batch轴2、fsdp轴1，两张卡均计算。最终配置JAX峰值已分配显存约22.2GiB/卡；nvidia-smi观测的预留量约31GiB/卡，两者口径不同。新配置见configs/sla_a100.yaml，使用独立本机输出目录，不修改旧实验的batch与恢复条件。

## 定位结论

原SLA的data_s/updt_s累计8个micro-batch；参考LeRobot VLA-Adapter日志是每卡batch8、双卡全局16的一次更新，不能直接比较单个update数字。参数量也不同：SLA总参数约3.38B、可训练约458M；参考VLA-Adapter分别约1.73B和297M。

实现层面，原CPU batch的图像被送到默认JAX设备缩放，再通过np.asarray拷回CPU，随后训练再次送GPU。现使用抗锯齿双线性CPU缩放，移至DataLoader worker；与上游JAX缩放的本次数值对照最大绝对误差为1.61e-6，回归容差2e-5。复用LeRobot collate，并启用persistent workers与prefetch；同一DataLoader按确定性sampler跨epoch复用。

原梯度树在Python循环逐叶缩放、相加，且每个micro-batch的float(loss)导致同步。现把累积和归约放进JIT，每个优化步统一回读loss。固定4×8条件下，数据优化版本与进一步融合版本的本次最后3步loss完全一致；不同batch形状与并行布局会改变随机数和浮点归约顺序，不声称逐位一致。

配置层面，FSDP2在PCIe互联上重复收集冻结主干参数。保持16×2不变，只把FSDP2切到DP2，步时3.344s降至1.891s，是本次主要收益。放大batch并减少累积在维持有效batch32的同时减少通信与小批次开销。

## 日志与验证

撤回中文运行日志与强制Asia/Shanghai formatter，直接调用LeRobot init_logging、MetricsTracker、AverageMeter、format_big_number。恢复原生英文、默认时区、K/M/B缩写和窗口平均；ETA作为附加信息保留。代码注释仍为中文。

24项SLA回归测试通过，覆盖mask加权梯度、连续/恢复训练一致、双设备优化器恢复、跨epoch含persistent worker恢复、CPU图像算法对照、无JAX图像往返和原生日志格式。所有短基准任务已结束，未启动新的30000步训练。

原始报告与日志：outputs/validation/sla_perf/comparison.json，以及同目录的baseline.log、data_only.log、optimized_b4_a8.log、optimized_b16_a2.log、dp_b16_a2.log、dp_b32_a1.log。基准只使用两个episode控制I/O变量，不能保证全量随机数据、验证和保存阶段有相同吞吐量；完整训练ETA仍需在线实测。
