"""FlexRLT 在线强化学习原型的统一配置数据类。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class FlexRLTRewardConfig:
    """焊接轨迹单步几何稠密奖励权重配置。

    Attributes:
        progress_weight: 沿焊缝单调进度增量权重。
        cte_weight: TCP 到焊缝距离误差惩罚权重。
        cte_clip_m: 距离误差截断上限（米），防止极端偏离主导梯度。
        orientation_weight: 跟踪带内焊枪姿态 SO(3) 测地误差惩罚权重。
        orientation_clip_rad: 姿态误差截断上限（弧度）。
        speed_weight: 跟踪带内焊速偏差惩罚权重。
        smoothness_weight: 位置二阶差分（抖动/加速度）惩罚权重。
        clip_penalty: 触发单步位移限幅时的即时惩罚。
        completion_bonus: 正常完成整条焊缝并离缝的终态奖励。
        failure_penalty: 触发碰撞、IK 失败或关节越界的终态惩罚（正数，扣减）。
    """

    progress_weight: float = 20.0
    cte_weight: float = 50.0
    cte_clip_m: float = 0.05
    orientation_weight: float = 2.0
    orientation_clip_rad: float = 0.5
    speed_weight: float = 5.0
    smoothness_weight: float = 2.0
    clip_penalty: float = 0.2
    completion_bonus: float = 10.0
    failure_penalty: float = 10.0


@dataclass(slots=True)
class FlexRLTConfig:
    """FlexRLT 仿真与真机共享的算法和训练配置。

    Attributes:
        app_config: 指向任务与基座部署配置（如 ``configs/deploy/vla_adapter_pipe_top.yaml``）。
        base_checkpoint: 冻结基座 VLA-Adapter 权重路径，显式传入时覆盖 ``app_config``。
        output_dir: FlexRLT 日志、评测结果与权重输出目录。
        device: RL 头部与基座推理设备。
        inference_dtype: 基座推理精度（如 ``bfloat16`` 降显存，RL 头始终保持 FP32）。
        inference_steps: 冻结基座 Flow 去噪步数覆盖；``None`` 沿用 checkpoint 值。
        flow_noise_scale: 冻结基座推理初始噪声缩放，默认 ``0.0`` 保证参考块确定性平滑。
        feature_mode: 基座特征池化方式（``query_mean`` 或 ``query_and_raw``）。
        chunk_len: RL 动作块长度 ``C``（步数）。
        subsample_stride: 回合末 SE(3) 重锚定子采样步长。
        feature_batch_size: 回合末批量提取冻结基座特征的 batch 大小。
        critical_phase_only: 是否只在进入焊缝跟踪带后启用 RL 接管与数据入库。
        hidden_dims: Actor/Critic MLP 隐藏层宽度列表。
        z_proj_dim: 将冻结 VLM 表征投影后的紧凑维度，避免高维视觉淹没本体状态。
        gamma: 单步折扣因子（chunk 级自动按有效步数 ``L`` 计算 ``gamma ** L``）。
        tau: FP32 目标网络 Polyak 软更新系数。
        bc_weight: 参考动作锚定正则系数 ``beta``（配合 Q 尺度归一化自动平衡量纲）。
        ref_dropout: 训练 Actor 时随机将参考动作置零的概率（防止恒等退化）。
        explore_sigma: 在线探索阶段加在归一化动作块上的高斯噪声标准差。
        target_policy_noise: TD3 目标策略平滑噪声标准差。
        target_noise_clip: TD3 目标策略平滑噪声截断范围。
        max_delta_std: 执行期允许偏离基座参考动作的最大标准差，保障安全探索。
        action_clip_std: 归一化相对动作绝对值软上限，防止数值爆炸。
        actor_lr: Actor AdamW 学习率。
        critic_lr: Critic AdamW 学习率。
        weight_decay: 优化器权重衰减。
        grad_clip_norm: 梯度范数裁剪阈值。
        critic_actor_ratio: 每更新多少次 Critic 才更新一次 Actor（TD3 延迟更新）。
        utd_ratio: 每条新入库 transition 触发的梯度更新次数。
        batch_size: 每次梯度更新从 Replay Buffer 采样的批量大小。
        buffer_capacity: Replay Buffer 最大容量（chunk transitions 条数）。
        warmup_episodes: 使用冻结基座纯在线采集的预热回合数。
        warmup_critic_steps: 预热结束后仅训练 Critic 的梯度步数。
        total_episodes: 总在线 RL 训练回合数（不含预热回合）。
        max_steps_per_episode: 可选单回合最大步数上限；``None`` 沿用任务配置。
        eval_interval: 每隔多少训练回合执行一次确定性评测。
        eval_episodes: 每次评测运行的回合数。
        eval_scene_bank: 可选固定场景库路径；设置后评测固定回放该场景库。
        save_interval: 每隔多少训练回合保存一次定期权重。
        seed: 全局随机种子。
        reward: 单步几何稠密奖励配置。
    """

    app_config: str = "configs/deploy/vla_adapter_pipe_top.yaml"
    base_checkpoint: str = (
        "outputs/train/vla_adapter_flow_real_pipe_top_full/040000/pretrained_model"
    )
    output_dir: str = "outputs/flexrlt/vla_adapter_pipe_top_sim"
    device: str = "cuda"
    render_gpu_device_id: int | None = None
    inference_dtype: str | None = "bfloat16"
    inference_steps: int | None = 10
    flow_noise_scale: float = 0.0
    feature_mode: str = "query_mean"
    chunk_len: int = 10
    subsample_stride: int = 2
    feature_batch_size: int = 32
    critical_phase_only: bool = False
    hidden_dims: tuple[int, ...] = (256, 256)
    z_proj_dim: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    bc_weight: float = 1.0
    ref_dropout: float = 0.5
    explore_sigma: float = 0.08
    target_policy_noise: float = 0.05
    target_noise_clip: float = 0.15
    max_delta_std: float = 0.5
    action_clip_std: float = 8.0
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 10.0
    critic_actor_ratio: int = 2
    utd_ratio: int = 4
    batch_size: int = 256
    buffer_capacity: int = 100_000
    warmup_episodes: int = 20
    warmup_critic_steps: int = 500
    total_episodes: int = 200
    max_steps_per_episode: int | None = None
    eval_interval: int = 25
    eval_episodes: int = 5
    eval_scene_bank: str | None = None
    save_interval: int = 25
    seed: int = 20260921
    reward: FlexRLTRewardConfig = field(default_factory=FlexRLTRewardConfig)

    def __post_init__(self) -> None:
        self.hidden_dims = tuple(int(dim) for dim in self.hidden_dims)
        if self.chunk_len < 1 or self.subsample_stride < 1:
            raise ValueError("chunk_len 与 subsample_stride 必须为正整数")
        if self.feature_mode not in {
            "auto",
            "prefix_state",
            "control",
            "action_chunk",
            "query_mean",
            "query_and_raw",
        }:
            raise ValueError(f"不支持的 feature_mode: {self.feature_mode}")
        if not 0.0 <= self.ref_dropout < 1.0:
            raise ValueError("ref_dropout 必须位于 [0, 1) 内")
        if self.max_delta_std <= 0.0:
            raise ValueError("max_delta_std 必须为正数")

    @classmethod
    def from_yaml(cls, path: str | Path) -> FlexRLTConfig:
        """从 YAML 文件加载 FlexRLT 配置，缺省项沿用字段默认值。"""
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        reward_raw = raw.pop("reward", None) or {}
        reward_cfg = FlexRLTRewardConfig(**reward_raw)
        if "hidden_dims" in raw and isinstance(raw["hidden_dims"], list):
            raw["hidden_dims"] = tuple(raw["hidden_dims"])
        return cls(**raw, reward=reward_cfg)

    def as_dict(self) -> dict[str, Any]:
        """转换为可 JSON 序列化的嵌套字典。"""
        data = asdict(self)
        data["hidden_dims"] = list(self.hidden_dims)
        return data


@dataclass(slots=True)
class FlexRLTRealConfig(FlexRLTConfig):
    """固定工装真机训练与示教器闭环配置。

    Attributes:
        record_config: 双相机与控制器地址来源；任务文本由 app_config 提供。
        host: 可选的 CPS 主机地址覆盖。
        execute: 显式允许自主运动与回合末自动复位。
        confirm_before_episode: 每个回合在初始位姿等待操作员确认启动。
        reference_seam_path: 参考焊缝文件，留空时使用输出目录下的 reference_seam.npz。
        hil_dataset_dir: HIL 轨迹目录，留空时使用输出目录下的 hil_episodes。
        resume: 从输出目录的一组 Agent 和 Buffer 快照续训。
        rtc_mode: guided 使用异步前缀引导，off 在每块末尾同步重锚定。
        rtc_execution_horizon: RTC 引导窗口内的动作点数。
        rtc_max_guidance_weight: Flow 去噪的引导权重上限。
        rtc_prefix_attention_schedule: RTC 前缀权重衰减方式。
        rtc_queue_threshold: 动作队列余量不超过该点数时开始后台推理。
        do_box_id: 独立 DO 监听 Box 编号，主控固定使用 0。
        do_bit: 示教器沿缝标志位，1 代表纯沿缝段。
        do_poll_hz: DO 后台轮询频率（Hz）。
        approach_bonus: 对准转跟踪时按实测位姿是否合格给予正负奖励。
        rl_phases: 启用共享残差头的公开阶段，接近段始终使用冻结基座。
        base_digest: 权重、预处理、任务与节拍的内容摘要，首次加载时生成。
        duration_s: 可选动作时长上限，按实际动作频率折算成步数。
        workcell_path: 独立的工位关节与标定记录，不包含焊缝轨迹。
        bc_steps: 初始人工示范训练步数，纯 BC 模式也用于回合末更新。
        td_enabled: 关闭后仅训练行为克隆，无 TD 更新与执行探索。
        max_updates_per_episode: 在线双 Q 单回合最大更新步数。
        recovery_radius_mm: 恢复示范到对准起点的最大距离，单位毫米。
        orientation_tolerance_deg: 对准、跟踪结束及质量标注的姿态容差，单位度。
        min_played_fraction: 有效执行点占候选窗口的最低比例，过低时暂停 TD。
        max_step_deg: 相邻目标 SO(3) 角差上限，单位度。
        max_follow_mm: 目标相对实测 TCP 的最大平移，单位毫米。
        intervention_penalty: 从介入前最后一步自主奖励扣减的数值。
        motion_gate_mm: 相邻实测 TCP 平移超过该阈值时保留该示教帧（毫米）。
        motion_gate_deg: 相邻实测 TCP 旋转超过该阈值时保留该示教帧（度）。
        projection_window_mm: 沿参考弧长向前搜索的局部窗口（毫米）。
        seam_mode: 仅用于离线标注。开缝固定起点，闭缝可选固定或局部入缝。
        completion_tolerance_mm: 剩余弧长和 TCP 到参考终点的完成容差（毫米）。
        max_step_mm: 单步最大 TCP 平移（毫米），超过时软停止。
        lift_mm: 回合末 MoveL 沿 Base +Z 的抬枪距离（毫米）。
        lift_speed_mm_s: 复位抬枪速度（毫米/秒）。
        reset_speed_deg_s: 复位关节运动速度（度/秒）。
        reset_timeout_s: 等待每段复位运动完成的最长秒数。
    """

    app_config: str = "configs/real_deploy_pipe_top.yaml"
    base_checkpoint: str = ""
    base_digest: str = ""
    output_dir: str = "outputs/flexrlt/smolvla_pipe_top_real"
    feature_mode: str = "auto"
    actor_mode: str = "residual_9d"
    rl_phases: tuple[str, ...] = ("alignment", "tracking")
    ref_dropout: float = 0.0
    td_enabled: bool = True
    bc_steps: int = 100
    utd_ratio: int = 1
    max_updates_per_episode: int = 150
    workcell_path: str = ""
    duration_s: float | None = None
    # 只取参考起点附近且在残差界内的恢复示范。
    recovery_radius_mm: float = 10.0
    orientation_tolerance_deg: float = 5.0
    min_played_fraction: float = 0.5
    max_step_deg: float = 5.0
    max_follow_mm: float = 15.0
    record_config: str = "configs/real_record_pipe_top.yaml"
    host: str | None = None
    execute: bool = False
    confirm_before_episode: bool = True
    reference_seam_path: str | None = None
    hil_dataset_dir: str | None = None
    resume: bool = False
    rtc_mode: str = "guided"
    rtc_execution_horizon: int = 16
    rtc_max_guidance_weight: float = 10.0
    rtc_prefix_attention_schedule: str = "EXP"
    rtc_queue_threshold: int = 24
    flow_noise_scale: float = 1.0
    critical_phase_only: bool = True
    max_delta_std: float = 0.35
    explore_sigma: float = 0.05
    feature_batch_size: int = 8
    do_box_id: int = 1
    do_bit: int = 0
    do_poll_hz: float = 100.0
    approach_bonus: float = 1.0
    intervention_penalty: float = 2.0
    motion_gate_mm: float = 0.15
    motion_gate_deg: float = 0.2
    projection_window_mm: float = 30.0
    seam_mode: str = "auto"
    completion_tolerance_mm: float = 2.0
    max_step_mm: float = 5.0
    lift_mm: float = 60.0
    lift_speed_mm_s: float = 15.0
    reset_speed_deg_s: float = 10.0
    reset_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        FlexRLTConfig.__post_init__(self)
        if self.seam_mode not in {"auto", "open", "closed_fixed", "closed_local"}:
            raise ValueError("Invalid seam_mode")
        self.rl_phases = tuple(name.lower() for name in self.rl_phases)
        if (
            not self.critical_phase_only
            or not self.rl_phases
            or set(self.rl_phases) - {"alignment", "tracking"}
        ):
            raise ValueError("Real RL is limited to alignment and tracking")
        if not 0 < self.min_played_fraction <= 1:
            raise ValueError("min_played_fraction must be in (0, 1]")
        if self.actor_mode != "residual_9d" or self.ref_dropout != 0:
            raise ValueError("Real FlexRLT requires residual_9d without reference dropout")
        if (
            min(
                self.bc_steps,
                self.max_updates_per_episode,
                self.recovery_radius_mm,
                self.orientation_tolerance_deg,
            )
            <= 0
        ):
            raise ValueError("Invalid training budget or recovery radius")
        # Draccus 通过 YAML 读取 CLI，未加内层引号的 off 会被解析为 False。
        self.rtc_mode = self.rtc_mode.lower()
        if self.rtc_mode == "false":
            self.rtc_mode = "off"
        if self.rtc_mode not in {"off", "guided"}:
            raise ValueError("Real FlexRLT rtc_mode must be off or guided")
        if min(self.rtc_execution_horizon, self.rtc_queue_threshold) < 1:
            raise ValueError("RTC horizon and queue threshold must be positive")
        positive = (
            self.rtc_max_guidance_weight,
            self.do_poll_hz,
            self.projection_window_mm,
            self.completion_tolerance_mm,
            self.max_step_mm,
            self.max_step_deg,
            self.max_follow_mm,
            self.lift_mm,
            self.lift_speed_mm_s,
            self.reset_speed_deg_s,
            self.reset_timeout_s,
        )
        if self.do_box_id == 0 or self.do_bit < 0:
            raise ValueError("DO monitoring requires a separate box and a nonnegative bit")
        if not all(0 < value < float("inf") for value in positive):
            raise ValueError("Real robot motion limits, speeds, and timeouts must be positive")
        if min(self.motion_gate_mm, self.motion_gate_deg, self.intervention_penalty) < 0:
            raise ValueError("Motion gates and intervention penalty must be nonnegative")


__all__ = ["FlexRLTConfig", "FlexRLTRealConfig", "FlexRLTRewardConfig"]
