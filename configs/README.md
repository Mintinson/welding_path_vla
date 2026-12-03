# 配置模块

配置按职责拆分，部署入口只负责组合：

```text
base.yaml                         机器人、相机、场景、安全和公共默认值
tasks/*.yaml                      工件、焊缝、指令和采集目录
policies/{model}.yaml             本机策略、训练和离线评估参数
policies/{model}_a100.yaml        2×A100 正式训练覆盖项
deploy/{model}.yaml               部署共用 checkpoint 和 episode 数量
deploy/{model}_{task}.yaml        可以直接运行的完整任务入口
```

入口文件使用 `includes` 按顺序加载模块。后面的模块覆盖前面的同名字段，入口文件自身
优先级最高。例如：

```yaml
includes:
  - smolvla.yaml
  - ../tasks/pipe_top.yaml
```

部署配置统一使用 `deployment.output_root: outputs/deploy`；程序从 checkpoint 路径提取训练实验目录名，
输出为 `{deployment.output_root}/{checkpoint_experiment}/{YYYY-MM-DD-HH-MM}/{task_id}`。默认运行全部任务，只运行曲线平板任务时：

```bash
pixi run policy-sim-deploy \
  --config_path=configs/deploy/smolvla.yaml \
  --deployment.include_tasks='["curve_plate"]'
```

## 焊接参数 Prompt

所有语言策略共用项目级 `WeldingPromptBuilder`。配置写在 `policy` 下，不属于任何 VLM 的模型
参数：

```yaml
policy:
  welding_prompt_fields:
    - direction
    - welding_speed
    - work_angle
    - travel_angle
    - tool_roll
```

可以删除任意字段做消融；`welding_prompt_fields: []` 表示只使用 LeRobot 原始 `task`。
SmolVLA、Trajectory-VLA、TrajVLA-Qwen、VLA-Adapter、π0 和 π0.5 的主配置默认全部启用。长 prompt 需要为
SmolVLM、Qwen 和 π0 保留至少 160 个 token；π0.5 还会拼接离散状态，默认保留 200 个 token。
新训练 checkpoint 会保存 builder 及字段列表，评估和部署从 checkpoint 恢复同一处理链。

策略和任务是两个正交模块。例如 π0.5 训练、双 A100 训练和三个任务部署分别为：

```bash
pixi run train-policy --config_path=configs/pi0_5.yaml
pixi run train-policy-2gpu --config_path=configs/pi0_5_a100.yaml
pixi run policy-sim-deploy --config_path=configs/deploy/pi0_5_l_joint.yaml
pixi run policy-sim-deploy --config_path=configs/deploy/pi0_5_pipe_bottom.yaml
pixi run policy-sim-deploy --config_path=configs/deploy/pi0_5_pipe_top.yaml
```

所有训练策略都有对应的双 A100 入口：

```text
act_a100.yaml
smolvla_a100.yaml
trajectory_vla_a100.yaml
traj_vla_qwen_a100.yaml
vla_adapter_a100.yaml
pi0_a100.yaml
pi0_5_a100.yaml
```

TrajVLA-Qwen 的可选几何接地与 motion latent 使用两个显式阶段入口，主配置仍默认关闭：

```text
traj_vla_qwen_grounding_stage1_a100.yaml   10k-step geometry warm-up
traj_vla_qwen_grounding_stage2_a100.yaml   加载 Stage 1 后联合策略训练
```

A100 profile 使用较大的每卡 batch，双卡全局 batch 为其两倍，再按当前 3,674,023 个训练帧
重新计算约一轮数据所需 step。部分 VLA 可选用 `torch.compile`，VLA-Adapter 不启用；
π0 / π0.5 默认保留梯度检查点，确保 40 GiB 型号也有合理的显存余量。需要固定 optimizer update 数量的实验，
可以单独覆盖 `--training.steps`，但这时增大 batch 会增加总训练样本和计算量。
详细计算公式和硬件调优流程见
[多 GPU Batch、Step 与训练时间计算](../docs/training-scale-guide.md)。

`{model}` 当前可取 `smolvla`、`trajectory_vla`、`traj_vla_qwen`、`vla_adapter`、`pi0` 和 `pi0_5`；`{task}` 可取 `l_joint`、
`pipe_bottom`、`pipe_top`、`curve_plate`、`trihedral_horizontal` 和 `trihedral_vertical`。更换 checkpoint 只修改对应的 `deploy/{model}.yaml`，
调整工件或焊缝只修改 `tasks/*.yaml`。临时参数仍可通过 Draccus 覆盖，例如
`--deployment.episodes=10`，无需复制整份配置。

已有 checkpoint 的动作块复用数和 Flow Matching 去噪步数可只在部署时覆盖，不修改训练配置
或 checkpoint 文件：

```bash
pixi run policy-sim-deploy \
  --config_path=configs/deploy/smolvla.yaml \
  --deployment.action_steps=16 \
  --deployment.inference_steps=5
```

两个字段默认为 `null`，此时严格保留 checkpoint 内的 `n_action_steps` 和 `num_steps`。

## 训练期 RTC 与 Elfin 真机部署

VLA-Adapter 的 `flow_matching` 动作头、Trajectory-VLA、Traj-VLA-Qwen、SmolVLA、xVLA 和 SLA 的动作训练阶段使用同一个开关。训练配置示例

```yaml
policy:
  parameters:
    rtc_training_max_delay: 6
```

单位为动作步数，默认 `0`。基础 checkpoint 可用于微调，训练上限随新 checkpoint 保存。恢复训练时沿用 checkpoint 的值。

SmolVLA 和 xVLA 保持原有 `policy.family`。训练启用 TT-RTC 后，项目入口会将官方配置和权重载入 `smolvla_rtc` 或 `xvla_rtc` 策略类型，部署从 checkpoint 自动识别。SLA 使用 JAX 训练，也可在微调配置中用 `policy.checkpoint` 指定已有项目 checkpoint。

把以下字段加入 `--robot.scene_config` 指定的部署 YAML，并通过 `--policy.path` 加载完成 TT-RTC 微调的 checkpoint。使用远端推理时，控制端按相同配置发起请求，服务器从其实际加载的 checkpoint 校验训练上限。

```yaml
deployment:
  rtc:
    mode: trained
    execution_horizon: 10
    queue_threshold: 12
```

`execution_horizon` 是可提供的前缀容量，需在 `[训练最大延迟, chunk_size - 训练最大延迟]` 内。`queue_threshold` 是启动后台推理的队列余量，至少等于训练最大延迟。设 `mode: off` 使用同步推理，设 `mode: guided` 选择支持 IT-RTC 的策略。省略 `deployment.rtc` 时沿用原有 rollout CLI 配置。仿真部署使用同步动作复用。

SLA 真机 TT-RTC 通过 `scripts/serve_policy.py` 提供。服务端使用 SLA 部署 YAML 加载模型，Elfin 控制端在场景 YAML 中设置 `deployment.remote_url` 和 `deployment.rtc.mode: trained`。
