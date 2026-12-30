# Elfin 真机策略部署指南（本地与远程）

本文档说明如何在华沿 Elfin5-Pro 真机（或虚拟控制器）上部署焊接 VLA 策略，覆盖三种常用方式：

1. [使用 `scripts/test_elfin_control.py` 本地部署](#一使用-scriptstest_elfin_controlpy-本地部署)
2. [使用官方 `lerobot-rollout` 本地部署及二者对比](#二使用官方-lerobot-rollout-本地部署)
3. [使用远程推理部署（GPU 服务端与机器人控制端分离）](#三远程模型部署gpu-服务端与机器人控制端分离)

---

## 前置约定与安全边界

- **执行环境**：
  - 本地笔记本/控制机（Pixi 环境）：在仓库根目录使用 `pixi run --no-install --frozen ...`（下文省略前缀处可按需补上）。
  - 独立 GPU 服务器（如 `lent22_04`）：使用 `micromamba run -n welding_vla python ...`；JAX `sla` 策略使用 `zsh scripts/sla_env.zsh ...`。
- **公共底层执行链路**：
  - `test_elfin_control.py`、`lerobot-rollout` 与远程模式共用同一套机器人执行线程 `RolloutServo`，底层以 **100 Hz** 插值世界系 TCP 位置与姿态（`xyz + rot6d`），推理等待期间保持上一块末点。
  - 主动控制下发前会校验示教器 **Base 系安全围栏**：
    - `X`：`[-400, 200] mm`
    - `Y`：`[200, 450] mm`
    - `Z`：`>= -15 mm`
    - 越界时拒发目标并立即停止 `ServoP`。
  - **启动 TCP 校验守卫（防旧焊枪坐标系错配）**：`configs/real_record.yaml` 中已配置 v3 探针标称工具坐标系：
    ```yaml
    robot:
      expected_tcp_mm_deg: [1.242, 0.833, 113.804, 0.0, 0.0, -158.159]
      tcp_position_tolerance_mm: 2.0
      tcp_angle_tolerance_deg: 2.0
    ```
    连接控制器读取首帧状态时，`CPSStateReader.verify_expected_tcp()` 会校验控制器当前激活 TCP 与配置预期的位置误差（≤ 2 mm）及 SO(3) 测地旋转角误差（≤ 2°）。若示教器仍激活旧焊枪 TCP，会在 `record-real`、`preview-real`、`test_elfin_control.py` 或 `lerobot-rollout` 启动首帧直接抛出 `RuntimeError` 拦截，避免无声输出异常位姿。
  - 原有 LeRobot 数据采集默认使用被动模式；真机每次切换模型、任务或方向后，建议先用 `--execute=false` 只读自检，确认相机均为 `device` 且推理链路正常后再上机运动。

---

## 一、使用 `scripts/test_elfin_control.py` 本地部署

`scripts/test_elfin_control.py` 是项目自带的 Elfin 主动控制与策略部署统一入口，支持立体八字联调、全家族本地模型推理（PyTorch 全家桶 + JAX `sla`）、RTC 异步推理与远程推理。

### 1.1 默认八字联调（不加载模型）

不传 `--checkpoint` 与 `--remote_url` 时，默认生成一圈世界系立体八字用于校验机械臂通信与相机连接；默认 `--execute=false`（只读不运动）：

```bash
pixi run --no-install --frozen python scripts/test_elfin_control.py
pixi run --no-install --frozen python scripts/test_elfin_control.py --host=192.168.10.10 --execute=true
```

### 1.2 本地部署模型（同步模式）

同步模式下，机械臂执行完当前动作块前缀（长度 `policy.action_steps`）后再采样新观测并预测下一块，不做未经时间对齐的提前预测。

```bash
# 1. 只读自检（机械臂不动，检查相机、显存与动作块输出）
pixi run --no-install --frozen python scripts/test_elfin_control.py \
  --record_config=configs/real_record_pipe_top.yaml \
  --app_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
  --duration_s=2 --execute=false

# 2. 真机执行
pixi run --no-install --frozen python scripts/test_elfin_control.py \
  --record_config=configs/real_record_pipe_top.yaml \
  --app_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
  --duration_s=30 --execute=true
```

### 1.3 如何切换模型

模型类型由 `--app_config` 中的 `policy.family` 决定，权重目录由 `--checkpoint`（优先）或 `--app_config` 中的 `policy.checkpoint` 决定：

1. **切换不同策略家族**：切换 `--app_config` 到对应家族的部署配置，例如：
   - SmolVLA：`--app_config=configs/real_deploy_pipe_top.yaml`（`policy.family: smolvla`）
   - VLA-Adapter：`--app_config=configs/real_deploy_vla_adapter_pipe_top.yaml`（`policy.family: vla_adapter`）
   - 其他家族（`pi0`、`pi0_5`、`xvla`、`traj_vla_qwen`、`trajectory_vla`、`act`、`sla`）：指向 `configs/deploy/<family>_<task>.yaml` 或自定义部署 YAML。
2. **同一家族切换不同权重**：无需改 YAML，直接通过命令行 `--checkpoint` 覆盖：
   ```bash
   pixi run --no-install --frozen python scripts/test_elfin_control.py \
     --record_config=configs/real_record_pipe_top.yaml \
     --app_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
     --checkpoint=outputs/train/vla_adapter_flow_real_pipe_top_full/025000/pretrained_model \
     --duration_s=30 --execute=true
   ```
3. **8 GB 显卡部署大模型（如 VLA-Adapter）关键配置**：
   - PEFT LoRA checkpoint 会在 CPU 自动执行 `merge_and_unload()`；
   - 非 PEFT 全量权重（如 5.4 GB FP32 `vla_adapter`）需在 `--app_config` 的 `deployment:` 中开启：
     ```yaml
     deployment:
       inference_dtype: bfloat16   # CPU 先降精度再搬运到 GPU，峰值显存约 2.9 GB
       # 可选：若低步数 Flow 策略存在微抖，可调小初始噪声或增加多样本平均
       # flow_noise_scale: 0.0
       # flow_num_samples: 1
       # inference_steps: 10
     ```

### 1.4 如何切换任务与焊接方向

任务信息拆为两部分，**务必注意来源不同**：

1. **自然语言任务文本**：
   - 默认读取 `--record_config` 中的 `dataset.single_task`（如 `configs/real_record_pipe_top.yaml`、`configs/real_record_vertical.yaml`、`configs/real_record.yaml`）；
   - 也可以通过命令行 `--task="..."` 直接覆盖。
2. **结构化任务方向（`forward` / `reverse`）与工艺参数**：
   - **始终读取 `--app_config` 中的 `task:` 字段**（不会读取 `--record_config` 的 `task_conditions.direction`）。
   - 切换正反向时，直接修改对应部署 YAML（例如 `configs/real_deploy_vla_adapter_pipe_top.yaml`）：
     ```yaml
     task:
       direction: forward   # 或 reverse
     ```

### 1.5 如何打开 RTC（IT-RTC `guided` 与 TT-RTC `trained`）

项目统一支持三种 RTC 模式，由 `resolve_rtc_plan` 统一解析，适用于全部支持对应能力的 Flow-Matching 策略，优先级为 **命令行显式参数 > `--app_config` 中的 `deployment.rtc` > 默认值**：

| RTC 模式 | 机制 | 支持的策略家族 | 关键参数与硬校验约束 |
| :--- | :--- | :--- | :--- |
| **`off`**（同步） | 执行完前缀后再采样预测 | 全部策略 | 无需额外参数 |
| **`guided`**（IT-RTC，推理期伪逆引导） | 推理时在 Flow 去噪中对未执行前缀执行 VJP 伪逆引导（PyTorch `guided_flow_velocity` / JAX `jax.vjp`），无需重新训练 | **全部 Flow-Matching 策略**：`vla_adapter` Flow、`smolvla`（含 `smolvla_rtc`）、`trajectory_vla`、`traj_vla_qwen`、`xvla`（含 `xvla_rtc`）、`pi0`、`pi0_5`、JAX `sla` | 需满足实测延迟 $d < \text{execution\_horizon} < \text{chunk\_size}$；使用 `max_guidance_weight` 与 `prefix_attention_schedule` |
| **`trained`**（TT-RTC，训练期硬前缀） | 训练时带 `rtc_training_max_delay > 0`；推理时直接固定干净前缀，不做梯度引导 | **`vla_adapter` Flow、`smolvla`（`smolvla_rtc`）、`trajectory_vla`、`traj_vla_qwen`、`xvla`（`xvla_rtc`）、JAX `sla`** | 1. 要求 checkpoint 的 `rtc_training_max_delay > 0`；<br>2. 硬校验：`max_delay <= execution_horizon <= chunk_size - max_delay`；<br>3. 硬校验：`queue_threshold >= max_delay`；<br>4. 运行时实际延迟须满足 `0 <= delay <= max_delay`（超时则自动丢弃新块保留旧队列）；<br>5. `max_guidance_weight` / `prefix_attention_schedule` 不参与计算 |

**方式一：在部署 YAML 中统一配置 `deployment.rtc`（推荐，`test_elfin_control`、`lerobot-rollout` 与 `serve_policy` 共用）**

```yaml
deployment:
  rtc:
    mode: trained            # 可选 off / guided / trained
    execution_horizon: 10    # trained 须在 [rtc_training_max_delay, chunk_size - rtc_training_max_delay] 内
    queue_threshold: 12      # trained 须 >= rtc_training_max_delay
    # 以下两项仅 mode: guided 生效
    max_guidance_weight: 10.0
    prefix_attention_schedule: EXP
```

配置后直接运行 `test_elfin_control.py` 即可自动启用对应模式（无需再手传 RTC 开关）：

```bash
pixi run --no-install --frozen python scripts/test_elfin_control.py \
  --record_config=configs/real_record_pipe_top.yaml \
  --app_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
  --duration_s=30 --execute=true
```

**方式二：命令行直接指定 `--rtc_mode`（临时覆盖 YAML；旧版 `--rtc=true` 仍兼容并等价于 `guided`，但会输出废弃警告提示改用 `--rtc_mode`）**

```bash
# 示例 A：TT-RTC（trained 硬前缀，适用于所有带 rtc_training_max_delay > 0 的 6 类策略）
# 假设 chunk_size=30, rtc_training_max_delay=6 -> execution_horizon 取 10，queue_threshold 取 12
pixi run --no-install --frozen python scripts/test_elfin_control.py \
  --record_config=configs/real_record_pipe_top.yaml \
  --app_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
  --rtc_mode=trained \
  --execution_horizon=10 \
  --queue_threshold=12 \
  --duration_s=30 --execute=true

# 示例 B：IT-RTC（guided 梯度引导，VLA-Adapter Flow on RTX 4060 bf16 约 196 ms / 6 步延迟）
pixi run --no-install --frozen python scripts/test_elfin_control.py \
  --record_config=configs/real_record_pipe_top.yaml \
  --app_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
  --rtc_mode=guided \
  --execution_horizon=15 \
  --max_guidance_weight=10.0 \
  --prefix_attention_schedule=EXP \
  --queue_threshold=24 \
  --duration_s=30 --execute=true

# 示例 C：SmolVLA + IT-RTC + torch.compile 加速（RTX 4060 编译后约 67 ms / 3 步延迟）
export TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor"
pixi run --no-install --frozen python scripts/test_elfin_control.py \
  --record_config=configs/real_record_pipe_top.yaml \
  --app_config=configs/real_deploy_pipe_top.yaml \
  --rtc_mode=guided \
  --execution_horizon=10 \
  --max_guidance_weight=10.0 \
  --prefix_attention_schedule=EXP \
  --queue_threshold=24 \
  --use_torch_compile=true --compile_mode=default --compile_warmup_inferences=3 \
  --duration_s=30 --execute=true
```

> **注意**：`vla_adapter` 不需要也不启用策略内 `torch.compile`，不要对 `vla_adapter` 传 `--use_torch_compile=true`。

### 1.6 `test_elfin_control.py` 参数速查表

| 参数 | 默认值 | 意义与使用建议 |
| :--- | :--- | :--- |
| `--record_config` | `configs/real_record.yaml` | 真机录制配置，提供控制器地址 `host/port`、相机配置、帧率 `fps`、机器人基座安装外参与默认任务文本。 |
| `--app_config` | `None`（回退 `record_config` 的 `robot.scene_config`） | 项目部署 YAML，提供 `policy.family`、默认 `checkpoint`、`action_steps`、`deployment.*`（含 `deployment.rtc`）与 `task.direction`。 |
| `--checkpoint` | `None`（回退 `app_config`） | 显式覆盖模型目录；不传且无 `remote_url` 时运行立体八字。 |
| `--remote_url` | `None`（回退 `deployment.remote_url`） | 远端推理服务地址（如 `http://127.0.0.1:8765`）；设置后跳过本地加载模型。 |
| `--host` | `None`（回退 `record_config`） | 临时覆盖华沿控制器 IP（例如虚拟控制器 `192.168.56.101`）。 |
| `--task` | `None`（回退 `dataset.single_task`） | 显式覆盖自然语言任务文本。 |
| `--execute` | `false` | `false` 为只读自检（机械臂不动）；`true` 启动 `ServoP` 真机运动。 |
| `--duration_s` | `26.0` | 计划执行的总运动时长（秒），总步数 `steps = round(duration_s * fps / action_stride)`。 |
| `--rtc_mode` | `None`（沿用 `deployment.rtc`） | 统一 RTC 模式开关：`off`（同步）、`guided`（IT-RTC 引导）、`trained`（TT-RTC 硬前缀）；显式传入时覆盖 YAML。 |
| `--rtc` | `false` | 兼容旧版布尔开关（已废弃，显式传 `--rtc=true` 会向 stderr 输出告警并提示改用 `--rtc_mode`）；未传 `--rtc_mode` 且 YAML 为 `off`/留空时默认落到 `guided`（IT-RTC）。 |
| `--execution_horizon` | `None`（沿用 YAML 或 `12`） | RTC 前缀窗口步数 $H$。`guided` 需满足 $d < H < \text{chunk\_size}$；**`trained` 硬校验 `max_delay <= H <= chunk_size - max_delay`**。 |
| `--queue_threshold` | `None`（沿用 YAML 或 `30`） | 动作队列剩余步数 $\le$ 该值时触发下一次异步推理。**`trained` 硬校验 `queue_threshold >= max_delay`**；`guided` 本地推荐 `20~24` 降低满载发热。 |
| `--max_guidance_weight` | `None`（沿用 YAML 或 `10.0`） | 仅 `guided` 生效的引导梯度权重上限，通常保持 `10.0`；`trained` 模式不使用。 |
| `--prefix_attention_schedule` | `None`（沿用 YAML 或 `EXP`） | 仅 `guided` 生效的前缀衰减策略（`EXP`/`LINEAR`/`ZEROS`/`ONES`）；`trained` 模式不使用。 |
| `--use_torch_compile` | `false` | 是否启用 `torch.compile` 加速并在进循环前同步预热（推荐仅用于 SmolVLA）。 |
| `--compile_mode` | `default` | 编译模式；RTX 4060 Laptop 建议固定用 `default`（避免 `max-autotune` 与 RTC 梯度冲突）。 |
| `--compile_warmup_inferences` | `3` | RTC 编译预热推理次数（至少 2 次，分别覆盖无前缀首帧图与带前缀引导图）。 |

---

## 二、使用官方 `lerobot-rollout` 本地部署

在当前锁定的 LeRobot 0.6.0 环境中，`lerobot_robot_welding` 插件已将 Elfin 接入原生 `lerobot-rollout` CLI，支持 `--strategy.type=base` 与 `--inference.type=sync|rtc`。

### 2.1 同步模式启动命令

先从录制配置导出双目相机 JSON，再运行 `lerobot-rollout`（注意：`lerobot-rollout` 没有只读模式，收到首块动作后即启动 `ServoP` 运动）：

```bash
cameras=$(pixi run --no-install --frozen python -c 'import json, yaml; from pathlib import Path; print(json.dumps(yaml.safe_load(Path("configs/real_record.yaml").read_text())["robot"]["cameras"]))')
checkpoint="outputs/train/vla_adapter_flow_real_pipe_top_full/025000/pretrained_model"
task="Weld along the circular seam around the top rim of the pipe."

pixi run --no-install --frozen lerobot-rollout \
  --strategy.type=base --inference.type=sync \
  --robot.type=elfin_welding --robot.active=true \
  --robot.host=192.168.10.10 --robot.port=10003 \
  --robot.scene_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
  --robot.cameras="$cameras" \
  --policy.path="$checkpoint" \
  --task="$task" \
  --device=cuda --fps=30 --duration=30 \
  --return_to_initial_position=false --play_sounds=false
```

### 2.2 如何切换模型、任务与方向

1. **切换模型**：
   - 修改 `--policy.path` 指向目标模型的 `pretrained_model` 目录（必须包含 `config.json` 与 processor JSON）；
   - 同步修改 `--robot.scene_config` 指向对应部署 YAML，插件会从中读取 `deployment.inference_dtype`（8 GB 显卡部署 `vla_adapter` 必须配置 `bfloat16`）、`inference_steps`、`flow_noise_scale`、`flow_num_samples`。
2. **切换任务文本**：修改 `--task="..."`。
3. **切换焊接方向**：修改 `--robot.scene_config` 指向 YAML 中的 `task.direction`（`forward` 或 `reverse`）。

### 2.3 如何打开 RTC（IT-RTC `guided` 与 TT-RTC `trained`）

- **IT-RTC（`guided`）**：在 CLI 上将 `--inference.type=sync` 改为 `--inference.type=rtc`，并设置 `--inference.rtc.*` 与 `--inference.queue_threshold`（或在 `--robot.scene_config` 中配置 `deployment.rtc.mode: guided`）。
- **TT-RTC（`trained`）**：在 `--robot.scene_config` 指向的 YAML 中配置 `deployment.rtc`（见 1.5 节），插件会自动接管为硬前缀 TT-RTC 引擎并校验 `rtc_training_max_delay`（CLI 上 `--inference.type=sync` 或 `rtc` 均可，YAML 中的 `deployment.rtc` 优先级高于 CLI）：
  ```yaml
  deployment:
    rtc:
      mode: trained
      execution_horizon: 10
      queue_threshold: 12
  ```

```bash
cameras=$(pixi run --no-install --frozen python -c 'import json, yaml; from pathlib import Path; print(json.dumps(yaml.safe_load(Path("configs/real_record.yaml").read_text())["robot"]["cameras"]))')
checkpoint="outputs/train/vla_adapter_flow_real_pipe_top_full/025000/pretrained_model"
task="Weld along the circular seam around the top rim of the pipe."

# 示例 A：VLA-Adapter Flow + RTC（bfloat16 写在 scene_config 中）
pixi run --no-install --frozen lerobot-rollout \
  --strategy.type=base --inference.type=rtc \
  --inference.rtc.execution_horizon=15 \
  --inference.rtc.max_guidance_weight=10.0 \
  --inference.rtc.prefix_attention_schedule=EXP \
  --inference.queue_threshold=24 \
  --robot.type=elfin_welding --robot.active=true \
  --robot.host=192.168.10.10 --robot.port=10003 \
  --robot.scene_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
  --robot.cameras="$cameras" \
  --policy.path="$checkpoint" \
  --task="$task" \
  --device=cuda --fps=30 --duration=30 \
  --return_to_initial_position=false --play_sounds=false
```

对于 **SmolVLA + RTC**，可追加 `torch.compile` 加速（RTX 4060 Laptop 可将单次延迟从 `128 ms / 4~5 步` 降至 `67 ms / 3 步`）：

```bash
export TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor"
cameras=$(pixi run --no-install --frozen python -c 'import json, yaml; from pathlib import Path; print(json.dumps(yaml.safe_load(Path("configs/real_record.yaml").read_text())["robot"]["cameras"]))')
checkpoint="outputs/train/smolvla_real_pipe_top_laptop/checkpoints/080000/pretrained_model"
task="Weld along the circular seam around the top rim of the pipe."

pixi run --no-install --frozen lerobot-rollout \
  --strategy.type=base --inference.type=rtc \
  --inference.rtc.execution_horizon=10 \
  --inference.rtc.max_guidance_weight=10.0 \
  --inference.rtc.prefix_attention_schedule=EXP \
  --inference.queue_threshold=24 \
  --use_torch_compile=true \
  --policy.compile_mode=default \
  --compile_warmup_inferences=3 \
  --robot.type=elfin_welding --robot.active=true \
  --robot.host=192.168.10.10 --robot.port=10003 \
  --robot.scene_config=configs/real_deploy_pipe_top.yaml \
  --robot.cameras="$cameras" \
  --policy.path="$checkpoint" \
  --task="$task" \
  --device=cuda --fps=30 --duration=30 \
  --return_to_initial_position=false --play_sounds=false
```

> **编译注意事项**：
> 1. 建议设置 `TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor"`，避免重启清空 `/tmp` 后反复冷编译；
> 2. 务必传 `--policy.compile_mode=default`；启动时若上游 `context.py` 打印 `Failed to apply torch.compile: Either mode or options can be specified...` 警告可忽略，SmolVLA 内部 `sample_actions` 编译已正常生效；
> 3. Elfin 插件会在启动 `ServoP` 之前同步执行 `warmup_compile` 并调用 `camera.async_read()` 刷新各路相机时间戳，避免编译期间触发 `OpenCVCamera` 500 ms 陈旧帧超时崩溃。

### 2.4 `lerobot-rollout` 参数速查表

| 参数 | 推荐值 / 示例 | 意义 |
| :--- | :--- | :--- |
| `--strategy.type` | `base` | 控制策略循环类型；Elfin 插件固定使用 `base`。 |
| `--inference.type` | `sync` / `rtc` | 推理后端：`sync` 同步逐块执行；`rtc` 后台异步重锚定推理。 |
| `--inference.rtc.execution_horizon` | `10~15`（本地） | RTC 前缀引导窗口步数，语义与 `test_elfin_control.py` 一致。 |
| `--inference.rtc.max_guidance_weight` | `10.0` | RTC 引导梯度权重上限。 |
| `--inference.rtc.prefix_attention_schedule` | `EXP` | RTC 前缀衰减策略（`EXP`/`LINEAR`/`ZEROS`/`ONES`）。 |
| `--inference.queue_threshold` | `24`（或 `30`） | 队列剩余步数不大于该阈值时触发下一次后台预测。 |
| `--robot.type` | `elfin_welding` | 启用本项目的 Elfin 焊接机器人插件。 |
| `--robot.active` | `true` | 必须为 `true` 才会开启主动 `ServoP` 控制（采集时默认为 `false` 被动模式）。 |
| `--robot.host` / `--robot.port` | `192.168.10.10` / `10003` | 华沿控制器 IP 与端口。 |
| `--robot.scene_config` | 部署 YAML 路径 | 提供基座外参、`task.direction`、`deployment.inference_dtype`、`flow_noise_scale`、`remote_url` 等项目级配置。 |
| `--robot.cameras` | JSON 字符串 | 相机硬件配置（从 `configs/real_record.yaml` 导出）。 |
| `--policy.path` | `.../pretrained_model` | 含 `config.json` 的 LeRobot checkpoint 目录。 |
| `--task` | 任务文本 | 自然语言任务指令。 |
| `--device` | `cuda`（远端可用 `cpu`） | 本地推理设备。 |
| `--fps` | `30` | 主控循环动作频率，须与训练数据集 `fps` 一致。 |
| `--interpolation_multiplier` | `1`（默认） | 必须保持 `1`，Elfin 侧 `RolloutServo` 已独立做 100 Hz 插值。 |
| `--duration` | `30` | 运行总时长（秒）。 |
| `--return_to_initial_position` | `false` | 必须为 `false`，Elfin 的观测与 TCP 动作键不同，不支持上游按关节键自动回初位。 |
| `--play_sounds` | `false` | 关闭语音提示避免阻塞或报错。 |

### 2.5 `lerobot-rollout` 与 `test_elfin_control.py` 对比

| 对比维度 | `scripts/test_elfin_control.py` | 官方 `lerobot-rollout` |
| :--- | :--- | :--- |
| **底层控制与 RTC 质量** | 完全相同（共用 `WeldingRTCInferenceEngine` + `RolloutServo` + 安全围栏）。 | 完全相同。 |
| **只读自检（`--execute=false`）** | **支持**，上真机前可安全验相机、显存、方向和延时。 | **不支持**，启动后收到首块即驱动真机运动。 |
| **命令简洁度** | **更简洁**：自动从 `--record_config` 读 IP、相机、任务文本，自动从 `--app_config` 读 checkpoint。 | 较繁琐：需手动拼 `--robot.cameras` JSON、显式传 `--policy.path`、`--task`、`--return_to_initial_position=false` 等。 |
| **模型家族覆盖** | **全覆盖**：支持 PyTorch 全家族 + **JAX `sla`**（本地与远端均支持，远端无需本地权重）。 | 仅原生支持带 `config.json` 的 LeRobot PyTorch checkpoint（不支持 JAX `sla` Orbax 格式；远端模式仍需传入本地 `--policy.path` 占位）。 |
| **官方生态集成** | 项目自定义脚本，输出简洁 JSON 报告。 | LeRobot 0.6.0 官方标准 CLI，可直接复用上游 rollout 录制数据集（`--dataset.*`）、日志和后续上游能力演进。 |
| **推荐场景** | **日常真机调参、快速切换模型/任务、只读自检、远程部署（尤其含 JAX `sla`）优先用它**。 | 需要使用 LeRobot 官方 CLI 规范或顺带录制 rollout 数据集时使用。 |

---

## 三、远程模型部署（GPU 服务端与机器人控制端分离）

远程部署将**重算力模型推理**放到独立 GPU 服务器（如 `lent22_04`），机器人控制机**零本地显存占用**，仍完整保留本地的 100 Hz `RolloutServo`、安全围栏与 SE(3) RTC 闭环。

- **通信机制**：标准库 HTTP/1.1 Keep-Alive + `TCP_NODELAY` + 零拷贝二进制帧（无额外 `grpcio`/`fastapi` 依赖，无 `pickle`）。客户端发送前自动按服务端模型长边（如 VLA-Adapter=`224`、SmolVLA=`256`、`pi0`/`pi0_5`=`224`、SLA=`224`）**等比缩放 + JPEG 编码**，将单帧双目流量从 `1.84 MB` 压到 **`20–40 KB`**，跨 SSH 隧道实测网络+编解码净开销仅 **`11~13 ms`**。
- **全模型泛化**：通过 `PolicyPipeline.load_runtime` 与 `runtime_info()` 统一解耦，**PyTorch 全家族（`vla_adapter`、`smolvla`、`pi0`、`pi0_5`、`xvla`、`traj_vla_qwen`、`trajectory_vla`、`act`）与 JAX `sla` 共用同一套服务端/客户端命令**；支持短时状态历史透传（供启用 `use_state_history` 的 `traj_vla_qwen`）。

### 3.1 第一步：在 GPU 服务器启动推理服务（`scripts/serve_policy.py`）

以下以服务器 `lent22_04`（`/opt/data/private/wwf_projects/welding_path_vla`，`micromamba welding_vla` 环境）为例：

```bash
cd /opt/data/private/wwf_projects/welding_path_vla

# 示例 1：启动 VLA-Adapter Flow（全量微调，建议开启 bfloat16；在 lent22_04 老 CPU 上建议 --inference_steps=5）
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 micromamba run -n welding_vla python scripts/serve_policy.py \
  --app_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
  --checkpoint=outputs/train_v2/vla_adapter_flow_real_pipe_top_full/checkpoints/025000/pretrained_model \
  --device=cuda:0 --inference_dtype=bfloat16 --inference_steps=5 \
  --host=127.0.0.1 --port=8765 --rtc=true --warmup=true

# 示例 2：启动 SmolVLA 80k
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 micromamba run -n welding_vla python scripts/serve_policy.py \
  --app_config=configs/real_deploy_pipe_top.yaml \
  --checkpoint=outputs/train_v2/smolvla_real_pipe_top_laptop/checkpoints/080000/pretrained_model \
  --device=cuda:0 \
  --host=127.0.0.1 --port=8765 --rtc=true --warmup=true

# 示例 3：启动 JAX SLA（支持同步与 TT-RTC 硬前缀；仅改用 scripts/sla_env.zsh，参数完全一致）
zsh scripts/sla_env.zsh scripts/serve_policy.py \
  --app_config=configs/deploy/sla_curve_plate.yaml \
  --checkpoint=<SLA_ORBAX_CHECKPOINT_DIR> \
  --device=cuda:0 --rtc_mode=trained --execution_horizon=10 \
  --host=127.0.0.1 --port=8765 --warmup=true
```

> 若服务器与控制机在**同一局域网且端口直通**，可将 `--host=127.0.0.1` 改为 `--host=0.0.0.0`，跳过下文的 SSH 隧道步骤，客户端直接连接 `http://<服务器IP>:8765`。

**`serve_policy.py` 常用参数**：

| 参数 | 默认值 | 意义 |
| :--- | :--- | :--- |
| `--app_config` | `configs/real_deploy_vla_adapter_pipe_top.yaml` | 部署配置，提供 `policy.family`、默认 `checkpoint` 与 `deployment.*`（含 `deployment.rtc`）。 |
| `--checkpoint` | `None` | 显式覆盖服务端要加载的权重目录（PyTorch `pretrained_model` 或 SLA Orbax 目录）。 |
| `--device` | `cuda` | 服务端推理卡（多卡服务器可填 `cuda:0` / `cuda:1`）。 |
| `--host` / `--port` | `0.0.0.0` / `8765` | 监听地址与端口（走 SSH 隧道时用 `127.0.0.1` 更安全）。 |
| `--inference_dtype` | `None`（回退 YAML） | 精度覆盖（如 `bfloat16` / `float32`）。 |
| `--inference_steps` | `None`（回退 YAML） | Flow 去噪步数覆盖（如从 `10` 降到 `5` 以压低延迟）。 |
| `--flow_noise_scale` / `--flow_num_samples` | `None` | Flow 采样噪声缩放与多样本平均份数覆盖。 |
| `--rtc_mode` | `None`（沿用 YAML） | 启动预初始化与预热的 RTC 模式（`off`/`guided`/`trained`）；客户端请求时也会按请求中的 `mode` 自动同步。 |
| `--rtc` | `None`（默认尝试 `guided`） | 兼容旧版开关（留空时静默尝试预热 `guided`，策略不支持时自动降级同步；显式传 `--rtc=true` 会输出废弃告警并建议改用 `--rtc_mode`）。 |
| `--warmup` | `true` | 启动时执行虚拟前向（RTC 模式同时预热无前缀与带前缀图），提前完成 CUDA / XLA 算子预热。 |

### 3.2 第二步：在控制机建立 SSH 端口转发并验证健康状态

在笔记本/控制机另开一个终端（若局域网直连可跳过）：

```bash
ssh -N -L 8765:127.0.0.1:8765 lent22_04
```

验证连通性与服务端模型元数据：

```bash
curl -s http://127.0.0.1:8765/health
```

正常会返回类似 JSON（含 `policy_type`、`chunk_size`、`rtc_supported`、`image_max_side`）：
`{"status":"ok","policy_type":"smolvla","device":"cuda:0","chunk_size":30,"n_action_steps":10,"rtc_supported":true,"image_max_side":256,...}`

### 3.3 第三步：在机器人控制端启动客户端

#### 方式 A：`test_elfin_control.py`（推荐，零本地权重，适用全部 PyTorch 与 JAX 模型）

```bash
# 1. 同步模式（适用全部策略，含 sla / xvla / traj_vla_qwen / act）
# 先 --execute=false 只读自检，查看输出 JSON 中的 last_rtt_ms / last_server_ms 后再改 --execute=true
pixi run --no-install --frozen python scripts/test_elfin_control.py \
  --record_config=configs/real_record_pipe_top.yaml \
  --app_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
  --remote_url=http://127.0.0.1:8765 \
  --duration_s=2 --execute=false

# 2. 远程 TT-RTC（trained 硬前缀，适用全部 6 类 TT-RTC 策略，含远程 JAX SLA！）
# 客户端会自动从服务端 /health 获取 rtc_training_max_delay 并完成硬校验
pixi run --no-install --frozen python scripts/test_elfin_control.py \
  --record_config=configs/real_record_pipe_top.yaml \
  --app_config=configs/real_deploy_pipe_top.yaml \
  --remote_url=http://127.0.0.1:8765 \
  --rtc_mode=trained \
  --execution_horizon=10 \
  --queue_threshold=12 \
  --duration_s=30 --execute=true

# 3. 远程 IT-RTC（guided 伪逆引导，适用全部 Flow-Matching 策略，含 trajectory_vla / traj_vla_qwen / xvla / JAX sla）
# 示例：连 lent22_04 远程 SmolVLA 80k（10 步，端到端延迟约 14 步，取 execution_horizon=20）
pixi run --no-install --frozen python scripts/test_elfin_control.py \
  --record_config=configs/real_record_pipe_top.yaml \
  --app_config=configs/real_deploy_pipe_top.yaml \
  --remote_url=http://127.0.0.1:8765 \
  --rtc_mode=guided \
  --execution_horizon=20 \
  --max_guidance_weight=10.0 \
  --prefix_attention_schedule=EXP \
  --queue_threshold=28 \
  --duration_s=30 --execute=true
```

#### 方式 B：`lerobot-rollout` 远端模式（仅适用带本地 `config.json` 的 LeRobot 策略）

在部署 YAML（如 `configs/real_deploy_pipe_top.yaml`）中临时添加 `deployment.remote_url`：

```yaml
deployment:
  remote_url: http://127.0.0.1:8765
  remote_timeout_s: 5.0
  remote_jpeg_quality: 80
  # remote_image_size: null   # 默认 null 自动采用服务端模型长边尺寸
```

随后运行 `lerobot-rollout`（控制端 `--device=cpu` 即可，插件会自动通过 `RemoteStubPolicy` 跳过本地权重加载）：

```bash
cameras=$(pixi run --no-install --frozen python -c 'import json, yaml; from pathlib import Path; print(json.dumps(yaml.safe_load(Path("configs/real_record.yaml").read_text())["robot"]["cameras"]))')
checkpoint="outputs/train/smolvla_real_pipe_top_laptop/checkpoints/080000/pretrained_model"
task="Weld along the circular seam around the top rim of the pipe."

pixi run --no-install --frozen lerobot-rollout \
  --strategy.type=base --inference.type=rtc \
  --inference.rtc.execution_horizon=20 \
  --inference.rtc.max_guidance_weight=10.0 \
  --inference.rtc.prefix_attention_schedule=EXP \
  --inference.queue_threshold=28 \
  --robot.type=elfin_welding --robot.active=true \
  --robot.host=192.168.10.10 --robot.port=10003 \
  --robot.scene_config=configs/real_deploy_pipe_top.yaml \
  --robot.cameras="$cameras" \
  --policy.path="$checkpoint" \
  --task="$task" \
  --device=cpu --fps=30 --duration=30 \
  --return_to_initial_position=false --play_sounds=false
```

### 3.4 远端配置项与实测 RTC 调参参考

**`deployment:` 中可用的远端配置项**：

| YAML 字段 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `deployment.remote_url` | `null` | 远端推理地址（如 `http://127.0.0.1:8765`）；设值即切换远端模式。 |
| `deployment.remote_timeout_s` | `5.0` | 单次 HTTP 推理请求超时时间（秒）。 |
| `deployment.remote_jpeg_quality` | `92` | 相机 JPEG 压缩质量（`1~100`）；远程推荐 `80~92`（`q=80` 约 `21~25 KB`，画质几乎无损）。 |
| `deployment.remote_image_size` | `null` | 显式覆盖客户端缩放长边像素；`null` 时自动从服务端 `/health` 读取模型分辨率。 |

**实测端到端延时与推荐参数对照（30 Hz，`chunk_size=30`）**：

| 部署方案 | 端到端中位耗时（含网络） | 30 Hz 延迟步数 $d$ | 推荐 `execution_horizon` | 推荐 `queue_threshold` | 适用建议 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 本机 RTX 4060 — SmolVLA（编译 RTC） | `67 ms` | `3 步` | `10` | `24` | 日常 SmolVLA 最佳方案 |
| 本机 RTX 4060 — SmolVLA（未编译 RTC） | `128 ms` | `4~5 步` | `12` | `24` | 免编译快速调试 |
| 本机 RTX 4060 — VLA-Adapter（`bf16` RTC） | `196 ms` | `6 步` | `15` | `24` | 日常 VLA-Adapter 最佳方案 |
| 远程 `lent22_04` — SmolVLA（10 步 RTC） | `434 ms`（网络 13 ms） | `14 步`（P90 17 步） | `20` | `28` | 稳定可跑；加 `--inference_steps=5` 可收紧到 `15 / 24` |
| 远程 `lent22_04` — VLA-Adapter（5 步 RTC） | `~515 ms`（网络 11 ms） | `~16 步` | `22` | `28` | 10 步约 27 步会触及 `chunk_size=30` 上限，需用 5 步或同步模式 |
| 远程高主频 GPU 服务器 / 大模型（如 π0 / π0.5） | 视模型而定（网络约 11~13 ms） | $d = \lceil T_{\text{e2e}} \cdot 30 \rceil$ | $\min(24, d + 6)$ | $\max(24, d + 10)$ | 8 GB 显卡放不下的大模型的首选部署方式 |

> **选型提示**：实测跨 SSH 隧道的纯网络与 JPEG 开销仅 `11~13 ms`（不到 1 步），远端延时瓶颈取决于服务端 CPU 单核派发速度（`lent22_04` 的 Xeon Silver 4110 为 2.10 GHz，小 batch 深层模型 eager 派发偏慢）。因此 **SmolVLA / VLA-Adapter 0.5B 日常真机优先本机 RTX 4060 直跑；本机显存装不下的大模型（如 `π0`/`π0_5`/JAX `sla`）或高主频 GPU 主机优先走远程部署**。

---

## 四、推理延迟基准测量与 RTC 超参调优（`scripts/benchmark_inference.py`）

部署新模型、切换远程服务器或调节 IT-RTC（`max_guidance_weight` / `prefix_attention_schedule`）前，推荐先用 [benchmark_inference.py](../scripts/benchmark_inference.py) 量化端到端延迟、远程分阶段耗时与换块平滑度：

```bash
# 1. 本地模型测速 + 自动推导推荐 execution_horizon / queue_threshold（无需数据集）
pixi run --no-install --frozen python scripts/benchmark_inference.py \
  --app_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
  --rtc_mode=guided --execution_horizon=15 --num_iters=20

# 2. 远程服务分阶段耗时分解（客户端编码 / 网络传输 / 服务端解码 / 模型推理 / 载荷体积 / 空载 RTT）
pixi run --no-install --frozen python scripts/benchmark_inference.py \
  --app_config=configs/real_deploy_pipe_top.yaml \
  --remote_url=http://127.0.0.1:8765 \
  --rtc_mode=guided --execution_horizon=20 --num_iters=20

# 3. 结合真实数据集一键扫描 max_guidance_weight 与 prefix_attention_schedule（参考 LeRobot eval_dataset.py）
pixi run --no-install --frozen python scripts/benchmark_inference.py \
  --app_config=configs/real_deploy_vla_adapter_pipe_top.yaml \
  --dataset_root=datasets/real/elfin_welding_pipe_top_fix --episode=0 \
  --rtc_mode=guided --execution_horizon=15 \
  --sweep_weights="1.0,5.0,10.0,20.0" \
  --sweep_schedules="EXP,LINEAR,ONES,ZEROS" \
  --num_iters=15 --json_out=outputs/bench_rtc_sweep.json
```

报告包含四个区块：
1. **延迟统计与阶段分解**：本地输出 `Mean/Std/Min/P50/P90/P95/P99/Max` 与峰值显存；远程按 `Client Encode`、`Network Transfer (Up+Down)`、`Server Decode`、`Server Lock Wait`、`Server Inference`、`Server Pack`、`Client Decode` 逐项拆分占比，并附上下行载荷 KB 与 `/health` 空载 RTT。
2. **目标频率延迟步数与 RTC 推荐参数**：自动换算 `P50/P90/P95/Max` 对应步数并给出 `execution_horizon` / `queue_threshold` 建议与 TT-RTC `max_delay` 可行性检查。
3. **轨迹连续性与引导诊断**：输出换块位置/姿态跳变（及与块内单步步长的比值 `Ratio`）、前缀对齐误差、轨迹平滑度（二阶差分）、数据集真值误差（`Pos MAE / Rot MAE / Action MSE`），本地 `guided` 模式额外采集 `Weight Clip%` 与修正/速度比 `Corr/Vel`。
4. **多组参数 Sweep 横向对比表**：同一随机种子下并排对比不同 `weight` 与 `schedule` 的平滑度、前缀对齐与真值精度。

> **联动仿真 `T2` 延迟保真验证**：将上述 `--json_out` 导出的延迟档案直接传入 `scripts/evaluate_sim2real_suite.py --t2_delay_mode=profile --t2_latency_profile=<bench.json> [--t2_simulate_remote_jpeg=true]`，即可在离线仿真中精准复现当前部署方案的真实推理/网络延迟分布，详见[v3 固定场景与分层 Sim2Real 评测指南](fixed-scene-evaluation.md#24-将实测远端推理延迟档案与-jpeg-压缩注入-t2)。

---

## 五、调整上层 VLA 控制频率（如 30 Hz → 20 Hz）

项目动作监督为按步索引的 `relative_action`（每步对应相邻一帧的 TCP 位姿增量），因此**采集、数据准备、模型训练与部署四端频率必须一致**。不能直接拿 30 Hz 训好的 checkpoint 按 20 Hz 跑（否则实际运动速度会降为 2/3 且存在时序偏移）；已有 30 Hz 真机数据可通过 [离线降频重采样](real-data-collection.md#离线降频重采样如-30-hz--20-hz) 转为 20 Hz 后重训。

### 5.1 必须修改项

| 模块 | 修改位置 | 说明 |
| :--- | :--- | :--- |
| 真机采集配置 | `configs/real_record.yaml`（或具体任务录制 YAML） | 同时将 `robot.fps` 和 `dataset.fps` 改为 `20`，并使用新的 `dataset.root`（`adapter.py` 强校验 `info["fps"] == robot.fps`）。 |
| 数据整理与训练 | `scripts/prepare_real_dataset.py`、`train_policy.py` | 20 Hz 数据需重新整理 `relative_action` 统计并在 20 Hz 数据上重训模型（如用 `--reference_dataset` 对照，参考集也须为 20 Hz）。 |
| 真机部署入口 | `scripts/test_elfin_control.py` / `lerobot-rollout` | `test_elfin_control.py` 自动按 `--record_config` 的 `robot.fps / policy.action_stride` 计算 `action_hz`；官方 `lerobot-rollout` 须显式传 `--fps=20`。 |
| 仿真配置（如使用） | `configs/base.yaml` | 将 `timing.policy_hz` 改为 `20`（`600 -> 120 -> 20` 满足 `TimingConfig.validate()` 整除要求，`scripts/validate_pipe_top.py` 校验 `dataset fps == policy_hz`）。 |
| FlexRLT 真机 RL（如使用） | `src/welding_path_vla/rl/real_env.py` | 将硬编码常量 `PASSIVE_HZ = 30` 改为 `20`（或复用 `self.action_hz`）；因 `base_digest` 包含 `action_hz`，改频后不能 `--resume` 旧 30 Hz RL 快照。 |

### 5.2 建议按比例调优项

- **动作块长度与执行步数**：`configs/base.yaml`、`configs/policies/*.yaml` 与部署 YAML 中的 `action_horizon`（原 30 对应 1.0 s）可按需改为 `20` 以维持 1.0 s 预测视野（保持 `30` 则对应 1.5 s，注意 `prepare_real_dataset`、训练与部署三处一致）；同步模式 `action_steps` 可从 `8~10` 调为 `5~7` 以保持约 `0.25~0.35 s` 重规划周期。
- **RTC 延迟步数与熔断阈值**：同耗时下 20 Hz 延迟步数 $d = \lceil T_{\text{infer}} \cdot 20 \rceil$ 比 30 Hz 少 1/3；运行 `scripts/benchmark_inference.py` 时传 `--fps=20` 重新测算 `execution_horizon`、`queue_threshold` 与 TT-RTC 的 `rtc_training_max_delay`。同时留意 `packages/lerobot_robot_welding/lerobot_robot_welding/rollout.py` 中的 `RTC_MAX_SEAM_POS_JUMP_MM = 5.0` / `RTC_MAX_SEAM_ROT_JUMP_DEG = 1.5`（20 Hz 单步时长变为 50 ms，`1.5 deg/step` 对应 `30 deg/s`，若接近或急弯触发误熔断可按约 1.5× 放宽）。
- **状态历史偏移（仅 `traj_vla_qwen` 启用 `use_state_history` 时）**：`state_history_offsets_s` 默认为 `(-8/30, -4/30, 0.0)`，20 Hz 下建议改为 `1/20` 的整数倍（如 `(-0.30, -0.15, 0.0)` 或 `(-0.25, -0.10, 0.0)`）。
- **仿真标定速度波动模型**：`src/welding_path_vla/simulation/expert_generator.py` 中 `pipe_top_calibrated` 的 7 点 FIR 波动系数按 30 Hz 拟合；不改可正常运行，仅模拟扰动频谱略微变慢。

### 5.3 无需修改项（不改不影响）

- **双相机硬件帧率（不要改成 20）**：`configs/real_record.yaml` 中 `robot.cameras.global.fps`（`30`）和 `robot.cameras.wrist.fps`（`60`）保持不变。相机后台独立拉流，主循环取最新帧，高于控制频率反而能降低图像陈旧延迟，且 V4L2 驱动通常不支持 20 FPS。
- **底层 100 Hz ServoP 插值线程**：`src/welding_path_vla/robot/cps_servo.py` 中的 `SERVO_HZ = 100`、`SERVO_LOOKAHEAD_S = 0.05` 与 `RolloutServo` 无需修改，会按传入的 `action_hz` 自动插值（且 `100 / 20 = 5` 精确整除）。
- **仿真底层物理与内环频率**：`configs/base.yaml` 的 `timing.physics_hz: 600`、`timing.control_hz: 120` 无需修改，`WeldingEnv` 自动按配置比例步进。
- **远端推理服务与协议**：`scripts/serve_policy.py` 与 `RemoteLeRobotRuntime` 与控制频率无关，服务端加载 20 Hz checkpoint 即可。
- **动作表示、安全围栏与物理单位指标**：`relative_action`、`is_within_base_fence`、`task.speed_mps`、`safety.tcp_speed_limit_m_s`、`evaluation.coverage_tolerance_m`、`deployment.max_target_increment_m`、`COLLISION_FRAME_HOLD_S` 以及与频率无关的 `video_quality: 30` / `crf: 30` / `encoder_queue_maxsize: 30` / `LatencyTracker(maxlen=30)` 均无需改动。
