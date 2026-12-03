# Elfin 动作块测试与部署

在仓库根目录使用 `welding_vla` 环境。默认生成一圈立体八字，控制器地址、安装外参、相机和任务文本取自 `configs/real_record.yaml`。

```bash
python scripts/test_elfin_control.py
python scripts/test_elfin_control.py --host=192.168.56.101
```

两条命令均为只读。现场确认后，加 `--execute=true` 启动运动。录制配置中的相机逐路连接，失败的通道使用黑帧。

同一入口通过 `--checkpoint` 切换到已训练的 LeRobot 策略。也可以在项目配置中设置 `policy.checkpoint`。

```bash
python scripts/test_elfin_control.py \
  --app_config=configs/real_training_vm_smoke.yaml \
  --checkpoint=outputs/train/vm_black_smoke_20261019/checkpoints/last/pretrained_model \
  --duration_s=0.2
```

`--app_config` 默认取录制配置的 `robot.scene_config`。显式指定时从所选项目配置读取策略和任务参数，机器人仍采用录制配置里的安装外参。八字用 `policy.action_horizon` 构造动作块，checkpoint 由模型自身结构决定块长。两者每块均执行 `policy.action_steps` 个点，动作频率为录制的 `robot.fps` 除以 `policy.action_stride`。可用 `--task` 覆盖任务文本。

两种策略都输出世界系绝对 TCP 动作块。checkpoint 由现有 postprocessor 解码相对动作。默认同步模式下，测试入口执行完当前前缀后才读取新观测并预测下一块，按动作点频率提交目标，不做未经时间对齐的提前预测。

对于支持 RTC 的 Flow Matching checkpoint（如 SmolVLA、VLA-Adapter Flow、π0、π0.5），可在同一入口中加 `--rtc=true`，在后台异步推理并重锚定 SE(3) 前缀。PEFT LoRA checkpoint 在运行时会自动于 CPU 上执行 `merge_and_unload()` 释放冗余副本；8 GB 显卡部署 `vla_adapter` 可在配置中设置 `deployment.inference_dtype: bfloat16`（如 `configs/real_deploy_vla_adapter_pipe_top.yaml`）。将 `APP_CONFIG` 设为本次任务的项目 YAML，`CHECKPOINT` 设为对应的 checkpoint，`TASK` 设为本次任务文本。先用 `--execute=false` 做只读自检。

```bash
# 1. 只读自检（机械臂不运动，确认相机为 device 且 RTC 推理链路正常）
python scripts/test_elfin_control.py \
  --record_config=configs/real_record.yaml \
  --app_config="$APP_CONFIG" --checkpoint="$CHECKPOINT" --task="$TASK" \
  --rtc=true --execution_horizon=12 \
  --duration_s=1 --execute=false

# 2. 真机执行（如需 torch.compile 加速可追加 --use_torch_compile=true --compile_mode=default）
python scripts/test_elfin_control.py \
  --record_config=configs/real_record.yaml \
  --app_config="$APP_CONFIG" --checkpoint="$CHECKPOINT" --task="$TASK" \
  --rtc=true --execution_horizon=12 \
  --duration_s=30 --execute=true
```

测试和官方 rollout 共用机器人的执行线程，以 100 Hz 插值位置和姿态，推理期间保持上一块末点。测试结束前等待最后一个目标下发完成。主动控制只在发送前检查示教器 Base 系目标，X 为 −400～200 mm，Y 为 200～450 mm，Z 不低于 −15 mm。越界时拒发该目标并停止 ServoP。

原有 LeRobot 采集默认使用被动模式。

## 官方 `lerobot-rollout`

在当前锁定的 LeRobot 0.6.0 环境中，Elfin 插件支持 `base` 策略，推理后端支持 `sync` 与 `rtc`（Real-Time Chunking）。把 `ELFIN_HOST` 和
`CHECKPOINT` 设为本次使用的控制器地址和模型路径（需指向包含 `config.json` 的 `pretrained_model` 目录）。以下命令会在收到第一个动作后启动 ServoP。

```bash
cameras=$(python -c 'import json, yaml; from pathlib import Path; print(json.dumps(yaml.safe_load(Path("configs/real_record.yaml").read_text())["robot"]["cameras"]))')
lerobot-rollout \
  --strategy.type=base --inference.type=sync \
  --robot.type=elfin_welding --robot.active=true \
  --robot.host="$ELFIN_HOST" --robot.cameras="$cameras" \
  --policy.path="$CHECKPOINT" \
  --task="Weld along the straight butt seam between the two flat plates." \
  --fps=30 --duration=10 --play_sounds=false
```

若使用支持 RTC 的 Flow Matching 模型（如 SmolVLA、VLA-Adapter Flow、π0、π0.5），可切换到 `--inference.type=rtc` 在后台异步推理，并在换块前自动将上一块剩余的世界系目标重锚定到当前 TCP 坐标系。对于 PEFT LoRA 模型（如 `vla_adapter`），插件会自动在 CPU 上执行 `merge_and_unload()`，并按 `--robot.scene_config` 中的 `deployment.inference_dtype`（如 `configs/real_deploy_vla_adapter_pipe_top.yaml` 中的 `bfloat16`）转换推理精度：

```bash
lerobot-rollout \
  --strategy.type=base --inference.type=rtc \
  --inference.rtc.execution_horizon=12 \
  --inference.rtc.max_guidance_weight=10.0 \
  --inference.rtc.prefix_attention_schedule=EXP \
  --robot.type=elfin_welding --robot.active=true \
  --robot.host="$ELFIN_HOST" --robot.port=10003 \
  --robot.scene_config="$APP_CONFIG" \
  --robot.cameras="$cameras" \
  --policy.path="$CHECKPOINT" \
  --task="$TASK" \
  --device=cuda --fps=30 --duration=80 \
  --return_to_initial_position=false --play_sounds=false
```

`--fps` 按训练数据的动作点频率设置。`--interpolation_multiplier` 使用默认值 1，Elfin 在机器人侧独立以
100 Hz 插值和下发。`sync` 模式下焊接 checkpoint 按 `n_action_steps` 执行前缀；`rtc` 模式下后台线程按 `queue_threshold` 异步更新动作队列，避免换块停顿。
退出时停止 ServoP 并断开连接。可先用上文的 `test_elfin_control.py` 做只读检查。

### 启用 `torch.compile` 加速（可选）

对于 SmolVLA + RTC，未编译时本机 RTX 4060 Laptop 实测单次推理约 `128 ms`（30 Hz 下 `4~5 步` 延迟）；开启 `torch.compile` 后稳态推理可降至约 `67 ms`（稳定 `3 步` 延迟）。

开启编译时建议：

1. **持久化 Inductor 缓存**：Linux 的 `/tmp` 重启后会清空，建议先导出持久化缓存目录，避免每次重启重新冷编译：
   ```bash
   export TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor"
   ```
2. **显式指定 `--policy.compile_mode=default`**：checkpoint 默认的 `max-autotune` 在 RTX 4060 Laptop 上 SM 数量不足且 CUDA Graphs 易与 RTC 引导梯度冲突。启动时若看到 LeRobot 上游 `context.py` 打印 `Failed to apply torch.compile: Either mode or options can be specified...` 警告可忽略，SmolVLA 内部的 `sample_actions` 编译已正常生效。
3. **预热与相机防超时机制**：Elfin 插件会在启动 ServoP 和进入 30 Hz 控制循环**之前**同步执行 `warmup_compile`（对 RTC 至少执行 2 次推理，分别编译无前缀首帧图和带 SE(3) 前缀引导图），编译完成后自动调用 `camera.async_read()` 刷新各路相机帧时间戳再进入控制循环。这样既避免了编译期间 GIL/CPU 满载导致 `OpenCVCamera` 触发 500 ms 陈旧帧超时崩溃，也不会让编译时间挤占 `--duration` 的有效运动时长。
4. **RTC 参数微调**：编译后延迟降至 3 步，`--inference.rtc.execution_horizon` 可保持 `12` 或收紧至 `8~10`；若希望降低 GPU 持续满载频率，可把 `--inference.queue_threshold` 调至 `22~24`。

```bash
export TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor"

lerobot-rollout \
  --strategy.type=base --inference.type=rtc \
  --inference.rtc.execution_horizon=10 \
  --inference.rtc.max_guidance_weight=10.0 \
  --inference.rtc.prefix_attention_schedule=EXP \
  --inference.queue_threshold=24 \
  --use_torch_compile=true \
  --policy.compile_mode=default \
  --compile_warmup_inferences=3 \
  --robot.type=elfin_welding --robot.active=true \
  --robot.host="$ELFIN_HOST" --robot.port=10003 \
  --robot.scene_config="$APP_CONFIG" \
  --robot.cameras="$cameras" \
  --policy.path="$CHECKPOINT" \
  --task="$TASK" \
  --device=cuda --fps=30 --duration=80 \
  --return_to_initial_position=false --play_sounds=false
```
