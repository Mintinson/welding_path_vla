# Welding Path VLA 文档

本文档目录描述当前代码和配置。命令示例默认从仓库根目录执行，并优先使用 Pixi 任务；
`src/welding_path_vla/` 中的包代码不作为命令行入口。

## 推荐阅读顺序

1. [脚本入口与配置规则](script-entrypoints.md)：环境、Pixi 任务、模块化 YAML 和命令行覆盖。
2. [仿真数据采集原理与格式](data-collection.md)：几何专家、时间对齐、raw schema 和 LeRobot 结构。
3. [数据采集与训练工作流](data-training-workflow.md)：从仿真采集到 LeRobot 导出、训练和上传。
4. [工件与焊缝任务](simulation/workpieces.md)：五类现有任务及新增任务的边界。
5. [仿真策略部署](simulation-deployment.md)：checkpoint 加载、闭环控制、安全门、输出和排错。
6. [v3 固定场景与分层 Sim2Real 评测](fixed-scene-evaluation.md)：`T0–T3` + `real_anchor` 五层套件、Sim-RTC 与 50 ms 伺服滞后、精焊主标准及全部 CLI 参数说明。
7. [评估规范](evaluation.md)：ESR、ICR、PCR、CTE、姿态、速度、平滑性与真机日志。

## 按主题查找

| 主题 | 文档 | 内容 |
|---|---|---|
| 快速入口 | [脚本入口与配置规则](script-entrypoints.md) | 单一 Pixi 默认环境、脚本映射、配置组合和覆盖优先级 |
| 采集原理 | [仿真数据采集原理与格式](data-collection.md) | 几何专家、执行时序、raw 字段、质量门和 LeRobot 目录结构 |
| 真机采集 | [被动采集流程](real-data-collection.md) | Pixi 安装、原生录制、方向与自定义标签、只读边界、离线降频重采样、数据整理与同步备忘 |
| 虚拟控制器验收 | [采集与 VLA 训练验收](validation/vm-capture-2026-10-19.md) | 实际 SDK 读取、双黑帧相机、采集时序及 Trajectory-VLA 参数更新证据 |
| 真机格式对照 | [服务器训练子集对照](validation/real-schema-2026-10-20.md) | 字段类型、动作契约、完整标签要求与可选阶段索引 |
| 数据全流程 | [数据采集与训练工作流](data-training-workflow.md) | 采集、验证、回放、导出、Hub 上传、训练和恢复 |
| 训练规模 | [Batch、Step 与训练时间](training-scale-guide.md) | DDP 全局 batch、epoch、step 和 wall time 计算 |
| 仿真任务 | [工件与焊缝任务](simulation/workpieces.md) | L 型、管底、管口、曲线平板和三面角工件 |
| 场景布局 | [真实照片对齐布局](simulation/photo-layout.md) | 桌面、机器人、相机和坐标近似 |
| 仿真部署 | [闭环 Rollout](simulation-deployment.md) | checkpoint、动作处理、安全门、终止、输出与排错 |
| Sim2Real 评测 | [v3 分层固定场景评测](fixed-scene-evaluation.md) | 48 条 v3 分层场景库、`T0–T3` + `real_anchor` 五层套件、因果预热 `track_handoff`、Sim-RTC 延迟与精焊分解指标 |
| Elfin 策略控制 | [ServoP 本地与远程部署](elfin-policy-deployment.md) | `test_elfin_control`、`lerobot-rollout` 本地/RTC 部署、GPU 服务端远程分离部署与控制频率调整清单 |
| 真机强化学习 V1 | [pipe_top 真机 FlexRLT 定稿](flexrlt-real-v1.md) | 当前首版的范围、统一推理、回放归属与真机验收条件 |
| 真机强化学习扩展 | [多任务 FlexRLT 扩展设计](flexrlt-real-implementation.md) | 结构化动作、多任务联合训练与后续扩展 |
| ACT | [ACT 基线](act-pipeline.md) | 数据契约、训练、离线评估和仿真部署 |
| SmolVLA | [SmolVLA 基线](smolvla-pipeline.md) | 官方模型接入、恢复训练和多任务部署 |
| π0 / π0.5 | [π0 系列](pi-pipeline.md) | LoRA、A100 配置、训练和部署 |
| Trajectory-VLA | [Trajectory-VLA](trajectory-vla.md) | 本地 SmolVLA 重写及可修改接口 |
| 新策略 | [策略扩展方式](policy-extension.md) | 公共 pipeline 与最小注册接口 |
| 评估 | [焊接短时轨迹评估](evaluation.md) | 仿真和真机统一指标 |
| 标定 | [基座外参](calibration/base-frame.md) / [焊枪 TCP](calibration/elfin5-tool.md) | 坐标约定与当前工具近似 |
| 架构记录 | [ADR](adr/README.md) | 已接受、已完成和被替代的工程决策 |

Trajectory-VLA Qwen 的模型结构、显存估算和解冻接口与源码放在
[`src/welding_path_vla/policies/traj_vla_qwen/README.md`](../src/welding_path_vla/policies/traj_vla_qwen/README.md)，
避免在两处维护同一份模型细节。

## 信息来源与维护规则

- 参数默认值以 `configs/base.yaml` 和 `configs/policies/*.yaml` 为准。
- 可执行任务以 `pyproject.toml` 的 `[tool.pixi.tasks]` 为准。
- 数据字段以 `src/welding_path_vla/dataset/` 和实际 LeRobot `meta/info.json` 为准。
- 论文指标以 `src/welding_path_vla/evaluation/` 为准。
- 文档中的数据规模是带日期的快照，不应替代 `policy-data-check` 的实时输出。
- 新增入口、任务或策略时，应同时更新本索引和对应专题文档；历史决策只在 ADR 中更新状态，
  不删除原始背景。

## SLA

原生 JAX 后端的安装、权重导入、训练恢复及仿真入口见 [SLA pipeline](sla-pipeline.md)。
