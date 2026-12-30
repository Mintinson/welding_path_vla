"""项目各运行环境共享的类型化配置。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from draccus.argparsing import parse
from draccus.parsers.decoding import decode

from welding_path_vla.core.config_files import materialized_config


@dataclass(slots=True)
class TimingConfig:
    physics_hz: int = 600
    control_hz: int = 120
    policy_hz: int = 20

    def validate(self) -> None:
        if self.physics_hz % self.control_hz or self.control_hz % self.policy_hz:
            raise ValueError("frequencies must divide exactly from physics to control to policy")

    @property
    def physics_steps_per_control(self) -> int:
        return self.physics_hz // self.control_hz

    @property
    def controls_per_policy(self) -> int:
        return self.control_hz // self.policy_hz


@dataclass(slots=True)
class CameraConfig:
    """双相机几何、离屏渲染、时序延迟与光学成像参数。

    Attributes:
        width: 渲染图像宽度（像素）。
        height: 渲染图像高度（像素）。
        global_name: 全局相机名称。
        wrist_name: 腕部相机名称。
        global_fovy_deg: 全局相机垂直视场角（度）。
        wrist_fovy_deg: 腕部相机垂直视场角（度）。
        offscreen_backend: MuJoCo 离屏渲染后端。
        render_gpu_device_id: 离屏渲染 GPU 编号。
        wrist_position_link6_m: 腕部相机光心在 link6 下的位置（米）。
        wrist_target_link6_m: 腕部相机注视点在 link6 下的位置（米）。
        wrist_up_link6: 腕部相机上方向向量（link6 系）。
        global_fps: 实机全局相机硬件采集帧率，用于异步帧龄相位建模。
        wrist_fps: 实机腕部相机硬件采集帧率，用于异步帧龄相位建模。
        global_delay_ms_range: 全局相机相对机器人状态的端到端延迟区间 [min, max]（毫秒）。
        wrist_delay_ms_range: 腕部相机相对机器人状态的端到端延迟区间 [min, max]（毫秒）。
        effects_enabled: 是否启用双相机光学成像与色温/模糊/噪声后处理。
        color_saturation: 原始色彩保留比例，其余与灰度混合以减弱仿真过饱和。
        global_blur_sigma: 全局相机高斯模糊标准差（小于 0.48 时使用 3×3 核）。
        wrist_blur_sigma: 腕部相机高斯模糊标准差（小于 0.48 时使用 3×3 核）。
        noise_std: 相机传感器读出高斯噪声标准差（0–255 标度）。
        global_exposure: 全局相机基准曝光增益。
        wrist_exposure: 腕部相机基准曝光增益。
        global_white_balance: 全局相机 RGB 基准白平衡增益。
        wrist_white_balance: 腕部相机 RGB 基准白平衡增益。
        led_bloom_strength: 全局视角下腕部绿色 LED 环的泛光强度系数。
    """

    width: int = 640
    height: int = 480
    global_name: str = "global"
    wrist_name: str = "wrist"
    global_fovy_deg: float = 44.855
    wrist_fovy_deg: float = 65.756
    offscreen_backend: str = "egl"
    render_gpu_device_id: int = 0
    wrist_position_link6_m: list[float] = field(
        default_factory=lambda: [-0.066661, -0.016060, 0.209615]
    )
    wrist_target_link6_m: list[float] = field(
        default_factory=lambda: [0.051804, 0.030772, 0.363800]
    )
    wrist_up_link6: list[float] = field(default_factory=lambda: [-0.718776, -0.278731, 0.636922])
    global_fps: float = 30.0
    wrist_fps: float = 60.0
    global_delay_ms_range: list[float] = field(default_factory=lambda: [30.0, 62.0])
    wrist_delay_ms_range: list[float] = field(default_factory=lambda: [10.0, 30.0])
    effects_enabled: bool = True
    color_saturation: float = 0.48
    global_blur_sigma: float = 0.36
    wrist_blur_sigma: float = 0.38
    noise_std: float = 1.15
    global_exposure: float = 0.99
    wrist_exposure: float = 1.04
    global_white_balance: list[float] = field(default_factory=lambda: [0.99, 1.00, 1.01])
    wrist_white_balance: list[float] = field(default_factory=lambda: [1.00, 1.00, 1.02])
    led_bloom_strength: float = 1.0


@dataclass(slots=True)
class SceneConfig:
    """v3 实拍工位布局与桌面全局相机外参（默认对齐 800 × 1200 mm 光学平台）。"""

    table_center_m: list[float] = field(default_factory=lambda: [0.26, -0.04, 0.25])
    table_half_size_m: list[float] = field(default_factory=lambda: [0.40, 0.60, 0.02])
    robot_base_position_m: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.29])
    robot_base_yaw_deg: float = -90.0
    workpiece_position_m: list[float] = field(default_factory=lambda: [0.36, 0.0, 0.2725])
    global_camera_position_table_m: list[float] = field(
        default_factory=lambda: [0.638631, -0.024276, 0.827865]
    )
    global_camera_target_table_m: list[float] = field(
        default_factory=lambda: [0.509153, -0.028979, 0.675506]
    )
    global_camera_up_table: list[float] = field(
        default_factory=lambda: [-0.762115, 0.009322, 0.647375]
    )


@dataclass(slots=True)
class RobotConfig:
    """机器人模型、IK 及仿真执行参数。

    Attributes:
        tcp_angular_speed_limit_rad_s: 仿真每次 IK 参考姿态相对实测姿态的角速度上限，
            单位 rad/s；约束参考增量，不替代实际 TCP 速度监测或关节限幅。
    """

    model_id: str = "elfin5pro_stylus_v3"
    model_asset: str = "elfin5/elfin5pro_robot.xml"
    initial_joint_deg: list[float] = field(
        default_factory=lambda: [90.0, 0.0, 90.0, 0.0, 90.0, 25.0]
    )
    joint_velocity_limit: float = 1.57
    tcp_angular_speed_limit_rad_s: float = 1.57
    ik_damping: float = 0.01
    ik_max_step: float = 0.08
    ik_tolerance: float = 0.00001
    ik_iterations: int = 80


@dataclass(slots=True)
class WorkpieceConfig:
    """v3 四类真实标定工件的几何参数。

    Attributes:
        kind: 工件类型，支持 ``pipe_on_plate``、``flat_butt_plate``、
            ``t_gusset_corner`` 和 ``square_tube_channel``。
        pipe_plate_size_m: 圆管底板的长、宽、厚（米）。
        pipe_outer_radius_m: 圆管外半径（米）。
        pipe_wall_thickness_m: 圆管壁厚（米）。
        pipe_height_m: 圆管相对底板上表面的高度（米）。
        pipe_segments: 空心圆管环向分段数。
        flat_plate_size_m: 对接平板短边 X、长边 Y 与厚度 Z（米）。
        flat_plate_bead_height_m: 平板焊道余高（米）。
        t_gusset_floor_size_m: T 形三角加强筋底板 [深 X, 宽 Y, 厚 Z]（米）。
        t_gusset_wall_height_m: T 形立板相对底板顶面的高度（米）。
        t_gusset_corner_margin_m: 竖焊起止点避开角根死角的边距（米）。
        square_tube_size_m: 上方圆角方管 [宽 X, 深 Y, 高 Z]（米）。
        square_tube_wall_thickness_m: 方管壁厚（米）。
        square_tube_corner_radius_m: 方管外圆角半径（米）。
        square_base_size_m: 下方倒扣槽钢 [长 X, 宽 Y, 高 Z]（米）。
        square_base_top_thickness_m: 槽钢顶板厚度（米）。
        square_base_wall_thickness_m: 槽钢两侧腹板厚度（米）。
        square_weld_size_m: 梯形角焊道尺寸（米）。
        square_turn_radius_m: 方管前拐角圆弧过渡半径（米）。
    """

    kind: str = "pipe_on_plate"
    pipe_plate_size_m: list[float] = field(default_factory=lambda: [0.12, 0.12, 0.005])
    pipe_outer_radius_m: float = 0.02825
    pipe_wall_thickness_m: float = 0.00275
    pipe_height_m: float = 0.0803
    pipe_segments: int = 64
    flat_plate_size_m: list[float] = field(default_factory=lambda: [0.101, 0.130, 0.0042])
    flat_plate_bead_height_m: float = 0.0014
    t_gusset_floor_size_m: list[float] = field(default_factory=lambda: [0.064, 0.100, 0.005])
    t_gusset_wall_height_m: float = 0.070
    t_gusset_corner_margin_m: float = 0.0095
    square_tube_size_m: list[float] = field(default_factory=lambda: [0.060, 0.060, 0.147])
    square_tube_wall_thickness_m: float = 0.005
    square_tube_corner_radius_m: float = 0.0075
    square_base_size_m: list[float] = field(default_factory=lambda: [0.115, 0.118, 0.050])
    square_base_top_thickness_m: float = 0.004
    square_base_wall_thickness_m: float = 0.006
    square_weld_size_m: float = 0.005
    square_turn_radius_m: float = 0.011


def maximum_seam_length(workpiece: WorkpieceConfig, seam_id: str) -> float | None:
    """返回当前工件上指定焊缝的最大有效长度；圆弧任务返回 ``None``。"""
    del seam_id
    if workpiece.kind == "flat_butt_plate":
        return workpiece.flat_plate_size_m[1]
    if workpiece.kind == "t_gusset_corner":
        return workpiece.t_gusset_wall_height_m - workpiece.t_gusset_corner_margin_m
    if workpiece.kind == "square_tube_channel":
        return min(workpiece.square_tube_size_m[:2]) + workpiece.square_weld_size_m
    return None


@dataclass(slots=True)
class TaskConfig:
    """焊缝任务、分阶段速度与探针姿态参数。

    Attributes:
        task_id: 用于实验目录和跨任务聚合的稳定任务标识。
        instruction: 当前任务的自然语言描述。
        seam_id: 工件提供的焊缝标识。
        direction: 沿焊缝正向或反向执行。
        arc_start_deg: 圆弧起始角；非圆弧任务忽略该字段。
        arc_sweep_deg: 圆弧扫描角（度）。
        fixed_tcp_rpy_deg: 世界系固定 TCP 外旋 XYZ 角；留空时由工件规格计算姿态。
        approach_speed_mps: 接近阶段 TCP 参考速度（米/秒）。
        speed_mps: 焊缝跟踪阶段的目标速度（米/秒）。
        retreat_speed_mps: 退出阶段 TCP 参考速度（米/秒）。
        work_angle_deg: 相对焊缝法向的工作角（度）。
        travel_angle_deg: 相对标称前倾角/行走角的微调量（度）。
        tool_roll_deg: 绕探针轴或相机朝向的滚转微调角（度）。
        approach_distance_m: 焊缝起点外的预接近距离（米）。
        staging_clearance_m: 空中预置点高于焊缝的最小间隙（米）。
        retreat_distance_m: 焊缝终点外的退出距离（米）。
        seam_length_m: 直线或拐角单边焊缝长度（米）。
        tcp_clearance_m: TCP 相对理论焊缝表面的安全净空（米）。
    """

    task_id: str = "pipe_top"
    instruction: str = "Weld along the circular seam around the top rim of the pipe."
    seam_id: str = "pipe_top"
    direction: str = "forward"
    arc_start_deg: float = 90.0
    arc_sweep_deg: float = 360.0
    fixed_tcp_rpy_deg: list[float] | None = field(default_factory=lambda: [180.0, 0.0, -5.47])
    approach_speed_mps: float = 0.04
    speed_mps: float = 0.01003
    retreat_speed_mps: float = 0.04
    work_angle_deg: float = 0.0
    travel_angle_deg: float = 0.0
    tool_roll_deg: float = 0.0
    approach_distance_m: float = 0.032
    staging_clearance_m: float = 0.047
    retreat_distance_m: float = 0.027
    seam_length_m: float = 0.114
    tcp_clearance_m: float = 0.002


@dataclass(slots=True)
class RandomizationConfig:
    """场景、机器人初态、外观与相机光学参数的随机化范围。"""

    # 可选的世界系 X 采样区间（米）；Y 仍按 xy_m 围绕标称坐标采样。
    x_range_m: list[float] | None = None
    xy_m: float = 0.24
    z_m: float = 0.0012
    yaw_deg: float = 45.0
    joint_degs: list[float] = field(default_factory=lambda: [10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
    initial_joint1_range_deg: list[float] = field(default_factory=lambda: [80.0, 100.0])
    max_sampling_attempts: int = 30
    initial_tcp_m: float = 0.0
    recovery_probability: float = 0.0
    recovery_position_m: float = 0.004
    recovery_rotation_deg: float = 3.0
    recovery_approach_lateral_m: float = 0.016
    recovery_approach_height_m: float = 0.014
    recovery_entry_probability: float = 0.40
    work_angle_range_deg: float = 0.0
    travel_angle_range_deg: float = 0.0
    tool_roll_range_deg: float = 0.0
    arc_start_range_deg: float = 8.0
    arc_sweep_range_deg: float = 0.0
    approach_speed_range_mps: float = 0.0
    speed_range_mps: float = 0.0
    retreat_speed_range_mps: float = 0.0
    seam_length_range_m: float = 0.0
    reverse_probability: float = 0.5
    task_group_size: int = 1
    workpiece_color_jitter: float = 0.03
    workpiece_finish_jitter: float = 0.015
    lighting_intensity_range: list[float] = field(default_factory=lambda: [0.90, 1.10])
    lighting_count_range: list[int] = field(default_factory=lambda: [2, 2])
    lighting_azimuth_range_deg: float = 10.0
    lighting_elevation_range_deg: float = 5.0
    background_color_jitter: float = 0.04
    # 相机光学成像参数按回合固定随机化（单回合内稳定，跨回合提供鲁棒性）。
    camera_exposure_jitter: float = 0.04
    camera_white_balance_jitter: float = 0.02
    camera_saturation_jitter: float = 0.04
    camera_blur_jitter: float = 0.03
    camera_noise_jitter: float = 0.15


@dataclass(slots=True)
class CollectionConfig:
    dataset_root: str = "datasets/weldpath_raw_v2"
    episodes: int = 50
    max_attempt_multiplier: int = 3
    seed: int = 20260721
    headless: bool = True
    workers: int = 4


@dataclass(slots=True)
class QualityConfig:
    minimum_progress: float = 0.98
    cross_track_mean_m: float = 0.001
    cross_track_p95_m: float = 0.002
    cross_track_max_m: float = 0.01
    orientation_p95_deg: float = 2.0
    orientation_max_deg: float = 5.0


@dataclass(slots=True)
class EvaluationConfig:
    # 闭环主表报告任务成功率 (success) 与精焊进阶率 (precision_success) 及核心跟踪误差。
    coverage_tolerance_m: float = 0.005
    coverage_ratio_min: float = 0.85
    coverage_bins: int = 100
    coverage_max_step_m: float = 0.025
    report_detailed_metrics: bool = False
    # 靠近阶段放宽起焊到达窗口（10 mm），仅要求安全入缝不惩罚靠近细节。
    start_arrival_tolerance_m: float = 0.010
    # 纯净核心跟踪窗参数：剔除进退刀垂直过渡段，避免污染跟踪误差统计。
    core_track_trim_ratio: float = 0.05
    # 精焊进阶档（precision_success）放宽至 20 Hz 相机/伺服延迟下的工程可达标准。
    precision_coverage_tolerance_m: float = 0.003
    precision_coverage_min: float = 0.85
    precision_cte_p95_m: float = 0.0025
    precision_cte_max_m: float = 0.0050
    precision_orientation_p95_deg: float = 3.0
    pcr_min: float = 0.95
    direction_ratio_min: float = 0.80
    tracking_band_m: float = 0.01
    cte_rmse_m: float = 0.0015
    cte_p95_m: float = 0.002
    cte_max_m: float = 0.005
    orientation_p95_deg: float = 2.0
    speed_mape_max: float = 0.20
    jerk_ratio_max: float = 2.0
    jerk_min_sample_rate_hz: float = 80.0
    jerk_reference_floor_m_s3: float = 0.001
    joint_acceleration_limit_rad_s2: float = 10.0
    require_smoothness_for_success: bool = False


@dataclass(slots=True)
class RealRobotConfig:
    enabled: bool = False
    host: str | None = None
    port: int = 10003
    connect_timeout_s: float = 3.0
    command_timeout_s: float = 0.1
    control_mode: str = "servo_j"


@dataclass(slots=True)
class SafetyConfig:
    """机器人运行与焊接接触安全参数。

    Attributes:
        enabled: 是否启用实机安全监控。
        joint_position_margin_rad: 关节位置相对软限位的安全余量。
        joint_velocity_limit_rad_s: 允许的最大关节速度。
        tcp_speed_limit_m_s: 允许的最大 TCP 平移速度。
        command_timeout_s: 实机控制命令的超时时间。
        tip_contact_penetration_limit_m: 焊丝尖端与目标工件之间允许的瞬时
            数值穿透深度；位置伺服产生的接触力不用于判断这种浅接触。
        tip_contact_force_limit_n: 焊丝尖端接触工件时允许的合力上限；超过
            该值仍按碰撞处理，其他几何体之间的接触不使用此容差。
    """

    enabled: bool = True
    joint_position_margin_rad: float = 0.02
    joint_velocity_limit_rad_s: float = 1.57
    tcp_speed_limit_m_s: float = 0.20
    command_timeout_s: float = 0.10
    tip_contact_penetration_limit_m: float = 0.0001
    tip_contact_force_limit_n: float = 0.5


@dataclass(slots=True)
class PolicyConfig:
    """策略结构与动作轨迹配置。

    Attributes:
        action_representation: 统一动作定义；当前仅支持 `relative_action`。
        action_horizon: 每次预测的 future target 数量。
        action_steps: 一次预测后实际执行的动作数量。
        action_stride: chunk 中相邻 target 的数据帧间隔。
        action_source: 原始数据中用于监督的绝对目标来源。
        welding_prompt_fields: 运行时追加到 task 的焊接参数字段，用于消融实验。
    """

    family: str = "smolvla"
    checkpoint: str | None = None
    device: str = "cuda"
    action_horizon: int = 30
    action_steps: int = 8
    action_stride: int = 1
    action_representation: str = "relative_action"
    action_source: str = "safe_command"
    welding_prompt_fields: tuple[str, ...] = ()
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PhaseSamplingConfig:
    """训练帧的 approach/track/retreat 重采样配置。"""

    enabled: bool = False
    index_path: str | None = None
    approach_ratio: float = 0.40
    track_ratio: float = 0.50
    retreat_ratio: float = 0.10
    track_threshold: float = 0.50


@dataclass(slots=True)
class TrainingConfig:
    """策略训练、日志和实验跟踪配置。

    Attributes:
        wandb: 是否记录 W&B 实验。
        wandb_mode: W&B 运行模式；默认离线，之后可使用 ``wandb sync`` 上传。
        wandb_project: W&B 项目名称。
        wandb_disable_artifact: 是否禁止 W&B 复制大型 checkpoint，只保留指标。
        image_aug: 是否启用四种颜色增强，不改变图像几何关系。
        image_aug_backend: dataloader 在 CPU worker 增强；gpu 在训练设备批量增强。
        image_aug_gpu_compile: 是否编译 GPU 增强计算；首次调用会触发编译。
        image_aug_gpu_chunk_size: GPU 增强每块的样本数；None 表示整批计算。
    """

    dataset_repo_id: str | None = None
    dataset_root: str | None = "datasets/weldpath_lerobot_relative_v1"
    output_dir: str = "outputs/train"
    batch_size: int = 16
    lr: float | None = None
    steps: int = 100_000
    num_workers: int = 4
    video_backend: str = "torchcodec"
    include_tasks: list[str] = field(default_factory=list)
    exclude_tasks: list[str] = field(default_factory=list)
    eval_split: float = 0.1
    eval_steps: int = 2_000
    max_eval_samples: int = 1_000
    log_freq: int = 100
    save_freq: int = 10_000
    seed: int = 20260724
    wandb: bool = True
    wandb_mode: str = "offline"
    wandb_project: str = "welding_path_vla"
    wandb_disable_artifact: bool = True
    amp_dtype: str = "bfloat16"
    image_aug: bool = False
    image_aug_backend: str = "dataloader"
    image_aug_gpu_compile: bool = False
    image_aug_gpu_chunk_size: int | None = 32
    resume: bool = False
    peft: dict[str, Any] | None = None
    phase_sampling: PhaseSamplingConfig = field(default_factory=PhaseSamplingConfig)


@dataclass(slots=True)
class PolicyEvaluationConfig:
    """策略离线测试参数。"""

    batch_size: int = 4
    num_workers: int = 2
    max_batches: int = 50
    held_out_episodes: int = 9
    output_dir: str = "outputs/evaluation/policies"


@dataclass(slots=True)
class LeRobotExportConfig:
    """LeRobot 转换、增量写入与视频编码参数。

    Attributes:
        video_passthrough: 是否直接把 raw H.264 packet 重封装进 LeRobot，跳过
            视频解码和重编码。仅适用于项目采集的 H.264、无 B 帧 raw 视频。
        streaming_encoding: 是否边解码边编码。默认直接写入视频，避免 PNG
            落盘和二次读取；每路编码器由有界队列限制内存。
        parallel_video_encoding: 是否由 LeRobot 并行编码同一 episode 的多路相机。
        video_codec: 新数据集默认使用更注重视频质量的 AV1 编码。
        hub_upload_attempts: Hub 网络连接失败时的总尝试次数。
        hub_retry_wait_s: Hub 网络连接失败后的重试等待时间。
        trim_leading_idle_frames: 开头连续静止段最多保留的帧数；``None`` 表示不裁剪。
        trim_trailing_idle_frames: 末尾连续静止段最多保留的帧数；``None`` 表示不裁剪。
        idle_translation_threshold_m: 判定单步静止的 TCP 平移阈值（米）。
        idle_rotation_threshold_deg: 判定单步静止的 TCP 旋转角阈值（度）。
    """

    incremental: bool = False
    start_episode: int | None = None
    end_episode: int | None = None
    push_to_hub: bool = False
    hub_private: bool = True
    hub_upload_attempts: int = 5
    hub_retry_wait_s: float = 30.0
    save_images: bool = False
    video_passthrough: bool = False
    streaming_encoding: bool = True
    parallel_video_encoding: bool = True
    image_writer_processes: int = 0
    image_writer_threads: int = 8
    encoder_queue_maxsize: int = 30
    encoder_threads: int | None = 4
    video_codec: str = "libsvtav1"
    video_quality: int = 30
    video_preset: str | int | None = "12"
    trim_leading_idle_frames: int | None = None
    trim_trailing_idle_frames: int | None = None
    idle_translation_threshold_m: float = 0.0001
    idle_rotation_threshold_deg: float = 0.1

    def __post_init__(self) -> None:
        """校验首尾静止帧裁剪参数均为非负数。"""
        if self.trim_leading_idle_frames is not None and self.trim_leading_idle_frames < 0:
            raise ValueError("trim_leading_idle_frames must be nonnegative")
        if self.trim_trailing_idle_frames is not None and self.trim_trailing_idle_frames < 0:
            raise ValueError("trim_trailing_idle_frames must be nonnegative")
        if self.idle_translation_threshold_m < 0 or self.idle_rotation_threshold_deg < 0:
            raise ValueError("idle trim thresholds must be nonnegative")


@dataclass(slots=True)
class RTCDeploymentConfig:
    """Elfin 异步部署的 RTC 模式、前缀容量和队列触发阈值。"""

    mode: str = "off"
    execution_horizon: int = 10
    queue_threshold: int = 12
    max_guidance_weight: float = 10.0
    prefix_attention_schedule: str = "LINEAR"

    def __post_init__(self) -> None:
        """检查共用字段，依赖 checkpoint 的限制在加载部署模型时校验。"""
        if self.mode not in {"off", "guided", "trained"}:
            raise ValueError("deployment.rtc.mode must be off, guided, or trained")
        if min(self.execution_horizon, self.queue_threshold) < 1:
            raise ValueError("RTC execution_horizon and queue_threshold must be positive")
        self.prefix_attention_schedule = self.prefix_attention_schedule.upper()
        if self.prefix_attention_schedule not in {"LINEAR", "EXP", "ONES", "ZEROS"}:
            raise ValueError("Unknown RTC prefix_attention_schedule")


@dataclass(slots=True)
class DeploymentConfig:
    """仿真策略部署与输出组织参数。

    Attributes:
        mode: ``scene`` 按固定场景清单执行，``random`` 随机生成场景。
        output_root: checkpoint 实验目录所在的公共根目录，默认 ``outputs/deploy``。
        scene_bank_path: 固定场景清单路径；随机模式不读取它。
        include_tasks: 要执行的任务 ID；空列表表示全部任务。
        episodes: 每个任务执行的 episode 数量。
        max_steps: 每条 episode 允许的最大策略步数。
        seed: 第 0 条 episode 的环境采样种子。
        inference_seed: 推理种子的基值；未指定时使用 seed。
        task_group_size: 连续多少个 rollout episode 共享一组任务参数。
        balance_directions: 是否让相邻参数组交替使用 forward/reverse。
        record_video: 是否记录全局与腕部相机视频。
        action_steps: 每次动作块预测后连续执行的动作数；``None`` 保留 checkpoint 配置。
        inference_steps: Flow Matching 去噪步数；``None`` 保留 checkpoint 配置。
        inference_dtype: 推理精度；``None`` 保留模型默认精度，``bfloat16`` 启用低显存混合精度。
        flow_noise_scale: Flow 推理初始噪声缩放系数（``1.0`` 为标准高斯，``0.0`` 为零噪声）。
        flow_num_samples: Flow Matching 复用同一次 VLM 条件并行去噪并求平均的样本数。
        rtc: Elfin 真机异步推理覆盖；留空时使用原有 rollout CLI 配置。
        remote_url: 可选远端推理服务地址（如 ``http://127.0.0.1:8765``）；设置后跳过本地加载模型。
        remote_timeout_s: 远端单次推理 HTTP 请求超时时间（秒）。
        remote_jpeg_quality: 远端传输相机图像使用的 JPEG 压缩质量（1-100）。
        remote_image_size: 远端传输前按长边等比缩放的目标像素；``None`` 时自动沿用服务端模型尺寸。
        profile: 记录每条 rollout 的阶段耗时和实际动作块复用率。
        scene_limit: scene 模式每任务最多运行前 N 个固定场景；None 保留完整场景库。
    """

    mode: str = "scene"
    output_root: str = "outputs/deploy"
    scene_bank_path: str | None = None
    include_tasks: list[str] = field(default_factory=list)
    episodes: int = 5
    max_steps: int = 1_000
    seed: int = 20260724
    inference_seed: int | None = None
    task_group_size: int = 2
    balance_directions: bool = True
    record_video: bool = True
    # 录制画面布局：split（global.mp4 + wrist.mp4）或 side_by_side（双画面+HUD preview.mp4）。
    video_layout: str = "split"
    # 视频抽帧步长（1 表示全帧率 20 Hz；2 表示 10 Hz，编码耗时与体积减半）。
    video_stride: int = 1
    # 仅保留未达到精焊主标准（success=false）的回合视频，通过的回合在完成后自动删除。
    video_keep_only_failed: bool = False
    action_steps: int | None = None
    inference_steps: int | None = None
    inference_dtype: str | None = None
    flow_noise_scale: float = 1.0
    flow_num_samples: int = 1
    rtc: RTCDeploymentConfig | None = None
    remote_url: str | None = None
    remote_timeout_s: float = 5.0
    remote_jpeg_quality: int = 92
    remote_image_size: int | None = None
    profile: bool = False
    scene_limit: int | None = None
    # PAIR 部署消融：保留已训练的 Bridge，只将注入动作流的残差置零。
    zero_pair_residual: bool = False
    max_ik_residual: float | None = None
    max_target_increment_m: float | None = None
    # 评测协议：full_cycle（全流程主榜单）或 track_handoff（专家因果预热接管跟踪专项）。
    protocol: str = "full_cycle"
    # track_handoff 接管点叠加的受控初始位置/姿态偏差，模拟靠近不准后的纠偏场景。
    handoff_position_offset_m: float = 0.0
    handoff_rotation_offset_deg: float = 0.0
    # 成功施加瞬时偏置后只清空短时运动历史，保留预热的任务记忆。
    handoff_clear_state_history: bool = True
    # 场景库分层筛选：空列表跑全部；可指定 ["T0"] 或 ["T1"]。
    include_tiers: list[str] = field(default_factory=list)
    # Sim-RTC 异步推理延迟模式：off（同步）/ fixed（固定步数）/ profile（按实测分布采样）。
    sim_delay_mode: str = "off"
    sim_delay_steps: int = 0
    sim_latency_profile: str | None = None
    # 模拟真机 ServoP 前瞻滞后（秒；0.0 关闭，0.05 对齐真机 50 ms lookahead）。
    sim_servo_lookahead_s: float = 0.0
    # 仿真送入模型前可选叠加远端 serve_policy 的长边缩放 + JPEG 压缩伪影。
    simulate_remote_jpeg: bool = False
    # 是否按真机 Base 软围栏做越界诊断。
    check_real_base_fence: bool = False


@dataclass(slots=True)
class AppConfig:
    timing: TimingConfig = field(default_factory=TimingConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    workpiece: WorkpieceConfig = field(default_factory=WorkpieceConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    collection: CollectionConfig = field(default_factory=CollectionConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    real_robot: RealRobotConfig = field(default_factory=RealRobotConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    policy_evaluation: PolicyEvaluationConfig = field(default_factory=PolicyEvaluationConfig)
    lerobot_export: LeRobotExportConfig = field(default_factory=LeRobotExportConfig)
    deployment: DeploymentConfig = field(default_factory=DeploymentConfig)
    # 仅记录用户指定的入口 YAML；不参与配置合并、序列化或模型行为。
    source_config_path: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """构造后立即检查跨模块配置约束。"""
        self.validate()

    @classmethod
    def load(cls, path: str | Path) -> AppConfig:
        """组合 YAML 模块后通过 Draccus 完成类型解析。"""
        with materialized_config(path) as config_path:
            config = parse(cls, config_path=config_path, args=[])
        config.source_config_path = str(path)
        return config

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> AppConfig:
        """从已经组合的字典恢复强类型配置。"""
        return decode(cls, values)

    def validate(self) -> None:
        self.timing.validate()
        if len(self.robot.initial_joint_deg) != 6:
            raise ValueError("robot.initial_joint_deg must contain six values")
        angular_speed = self.robot.tcp_angular_speed_limit_rad_s
        if not math.isfinite(angular_speed) or angular_speed <= 0:
            raise ValueError("robot.tcp_angular_speed_limit_rad_s must be finite and positive")
        allowed_seams = {
            "pipe_on_plate": {"pipe_top"},
            "flat_butt_plate": {"butt_seam"},
            "t_gusset_corner": {"vertical_corner"},
            "square_tube_channel": {"square_front_corner"},
        }
        if self.workpiece.kind not in allowed_seams:
            raise ValueError("unsupported workpiece.kind")
        if len(self.workpiece.pipe_plate_size_m) != 3:
            raise ValueError("workpiece.pipe_plate_size_m must contain three values")
        if len(self.workpiece.flat_plate_size_m) != 3 or min(self.workpiece.flat_plate_size_m) <= 0:
            raise ValueError("workpiece.flat_plate_size_m must contain three positive values")
        if (
            len(self.workpiece.t_gusset_floor_size_m) != 3
            or min(self.workpiece.t_gusset_floor_size_m) <= 0
            or self.workpiece.t_gusset_wall_height_m <= 0
            or self.workpiece.t_gusset_corner_margin_m < 0
        ):
            raise ValueError("t_gusset dimensions must be positive")
        if (
            len(self.workpiece.square_tube_size_m) != 3
            or min(self.workpiece.square_tube_size_m) <= 0
            or len(self.workpiece.square_base_size_m) != 3
            or min(self.workpiece.square_base_size_m) <= 0
            or self.workpiece.square_turn_radius_m <= 0
        ):
            raise ValueError("square_tube_channel dimensions must be positive")
        if self.workpiece.pipe_segments < 12:
            raise ValueError("workpiece.pipe_segments must be at least 12")
        if not 0 < self.workpiece.pipe_wall_thickness_m < self.workpiece.pipe_outer_radius_m:
            raise ValueError("pipe wall thickness must be smaller than the outer radius")
        if self.task.seam_id not in allowed_seams[self.workpiece.kind]:
            raise ValueError(
                f"task.seam_id={self.task.seam_id!r} is invalid for {self.workpiece.kind}"
            )
        seam_limit = maximum_seam_length(self.workpiece, self.task.seam_id)
        if seam_limit is not None and not 0 < self.task.seam_length_m <= seam_limit:
            raise ValueError(
                f"task.seam_length_m must be in (0, {seam_limit:.4f}] for {self.task.seam_id}"
            )
        if self.task.direction not in {"forward", "reverse"}:
            raise ValueError("task.direction must be forward or reverse")
        if not 0 < abs(self.task.arc_sweep_deg) <= 360:
            raise ValueError("task.arc_sweep_deg must be in [-360, 360] and non-zero")
        if min(self.task.approach_speed_mps, self.task.speed_mps, self.task.retreat_speed_mps) <= 0:
            raise ValueError("task phase speeds must be positive")
        if not 0 < self.camera.global_fovy_deg < 180 or not 0 < self.camera.wrist_fovy_deg < 180:
            raise ValueError("camera field of view must be in (0, 180)")
        if self.camera.offscreen_backend not in {"egl", "glfw", "osmesa"}:
            raise ValueError("camera.offscreen_backend must be egl, glfw, or osmesa")
        if self.camera.render_gpu_device_id < -1:
            raise ValueError("camera.render_gpu_device_id must be -1 or a non-negative GPU index")
        if self.deployment.protocol not in {"full_cycle", "track_handoff"}:
            raise ValueError("deployment.protocol must be full_cycle or track_handoff")
        if self.deployment.sim_delay_mode not in {"off", "fixed", "profile"}:
            raise ValueError("deployment.sim_delay_mode must be off, fixed, or profile")
        if (
            self.deployment.sim_delay_steps < 0
            or self.deployment.sim_servo_lookahead_s < 0
            or self.deployment.handoff_position_offset_m < 0
            or self.deployment.handoff_rotation_offset_deg < 0
        ):
            raise ValueError("deployment delay, lookahead, and handoff offsets must be nonnegative")
        if any(len(value) != 3 for value in asdict(self.scene).values() if isinstance(value, list)):
            raise ValueError("scene vectors must contain three values")
        if not 0 <= self.randomization.recovery_probability <= 1:
            raise ValueError("recovery_probability must be in [0, 1]")
        if not 0 <= self.randomization.recovery_entry_probability <= 1:
            raise ValueError("recovery_entry_probability must be in [0, 1]")
        if (
            self.randomization.recovery_position_m < 0
            or self.randomization.recovery_rotation_deg < 0
            or self.randomization.recovery_approach_lateral_m < 0
            or self.randomization.recovery_approach_height_m < 0
        ):
            raise ValueError("recovery randomization magnitudes must be nonnegative")
        if not 0 <= self.randomization.reverse_probability <= 1:
            raise ValueError("reverse_probability must be in [0, 1]")
        task_randomization_ranges = (
            self.randomization.work_angle_range_deg,
            self.randomization.travel_angle_range_deg,
            self.randomization.tool_roll_range_deg,
            self.randomization.arc_start_range_deg,
            self.randomization.arc_sweep_range_deg,
            self.randomization.approach_speed_range_mps,
            self.randomization.speed_range_mps,
            self.randomization.retreat_speed_range_mps,
            self.randomization.seam_length_range_m,
        )
        if any(value < 0 for value in task_randomization_ranges):
            raise ValueError("task randomization ranges must be non-negative")
        appearance_ranges = (
            self.randomization.workpiece_color_jitter,
            self.randomization.workpiece_finish_jitter,
            self.randomization.background_color_jitter,
        )
        if any(not 0 <= value <= 0.25 for value in appearance_ranges):
            raise ValueError("appearance color jitter must be in [0, 0.25]")
        lighting = self.randomization.lighting_intensity_range
        if len(lighting) != 2 or lighting[0] <= 0 or lighting[0] > lighting[1]:
            raise ValueError("lighting_intensity_range must contain two increasing positive values")
        light_count = self.randomization.lighting_count_range
        if len(light_count) != 2 or light_count[0] < 1 or light_count[0] > light_count[1]:
            raise ValueError("lighting_count_range must contain two increasing positive values")
        if not 0 <= self.randomization.lighting_azimuth_range_deg <= 180:
            raise ValueError("lighting_azimuth_range_deg must be in [0, 180]")
        if not 0 <= self.randomization.lighting_elevation_range_deg <= 89:
            raise ValueError("lighting_elevation_range_deg must be in [0, 89]")
        for name, delay_range in (
            ("global_delay_ms_range", self.camera.global_delay_ms_range),
            ("wrist_delay_ms_range", self.camera.wrist_delay_ms_range),
        ):
            if len(delay_range) != 2 or delay_range[0] < 0 or delay_range[0] > delay_range[1]:
                raise ValueError(f"camera.{name} must contain two non-negative increasing values")
        if self.camera.global_fps <= 0 or self.camera.wrist_fps <= 0:
            raise ValueError("camera hardware fps must be positive")
        if not 0.0 <= self.camera.color_saturation <= 1.0:
            raise ValueError("camera.color_saturation must be in [0, 1]")
        if (
            min(self.camera.global_blur_sigma, self.camera.wrist_blur_sigma, self.camera.noise_std)
            < 0
        ):
            raise ValueError("camera blur sigma and noise_std must be non-negative")
        if len(self.camera.global_white_balance) != 3 or len(self.camera.wrist_white_balance) != 3:
            raise ValueError("camera white_balance must contain three RGB gains")
        if len(self.randomization.joint_degs) != 6 or any(
            value < 0 for value in self.randomization.joint_degs
        ):
            raise ValueError("randomization.joint_degs must contain six non-negative values")
        joint1_range = self.randomization.initial_joint1_range_deg
        if len(joint1_range) != 2 or joint1_range[0] >= joint1_range[1]:
            raise ValueError("randomization.initial_joint1_range_deg must be increasing")
        if self.randomization.max_sampling_attempts < 1 or self.randomization.task_group_size < 1:
            raise ValueError("randomization sampling counts must be positive")
        if (
            self.collection.episodes < 1
            or self.collection.max_attempt_multiplier < 1
            or self.collection.workers < 1
        ):
            raise ValueError("collection counts must be positive")
        if not 0 <= self.evaluation.pcr_min <= 1:
            raise ValueError("evaluation.pcr_min must be in [0, 1]")
        if (
            self.evaluation.coverage_tolerance_m <= 0
            or self.evaluation.coverage_bins < 2
            or self.evaluation.coverage_max_step_m <= 0
        ):
            raise ValueError("evaluation coverage tolerance/bins/max step must be positive")
        if not 0 <= self.evaluation.coverage_ratio_min <= 1:
            raise ValueError("evaluation.coverage_ratio_min must be in [0, 1]")
        if not 0 <= self.evaluation.direction_ratio_min <= 1:
            raise ValueError("evaluation.direction_ratio_min must be in [0, 1]")
        if self.evaluation.tracking_band_m <= 0:
            raise ValueError("evaluation.tracking_band_m must be positive")
        if (
            self.evaluation.jerk_min_sample_rate_hz <= 0
            or self.evaluation.jerk_reference_floor_m_s3 < 0
        ):
            raise ValueError("evaluation jerk sampling rate/floor is invalid")
        if self.real_robot.enabled and not self.real_robot.host:
            raise ValueError("real_robot.host is required when real_robot.enabled is true")
        if (
            min(
                self.safety.tip_contact_penetration_limit_m,
                self.safety.tip_contact_force_limit_n,
            )
            < 0
        ):
            raise ValueError("tip contact tolerances must be non-negative")
        if (
            self.policy.action_horizon < 1
            or self.policy.action_steps < 1
            or self.policy.action_stride < 1
            or self.policy.action_steps > self.policy.action_horizon
        ):
            raise ValueError("policy action horizon and stride must be positive")
        if self.policy.action_source not in {"safe_command", "reference", "executed"}:
            raise ValueError("policy.action_source is not supported")
        if self.policy.action_representation != "relative_action":
            raise ValueError("policy.action_representation currently only supports relative_action")
        if (
            self.training.steps < 1
            or self.training.batch_size < 1
            or self.training.num_workers < 0
            or not 0 <= self.training.eval_split < 1
        ):
            raise ValueError("policy horizon and training steps must be positive")
        if self.training.amp_dtype not in {"float16", "bfloat16"}:
            raise ValueError("training.amp_dtype must be float16 or bfloat16")
        if self.training.image_aug_backend not in {"dataloader", "gpu"}:
            raise ValueError("training.image_aug_backend must be dataloader or gpu")
        if (
            self.training.image_aug_gpu_chunk_size is not None
            and self.training.image_aug_gpu_chunk_size < 1
        ):
            raise ValueError("training.image_aug_gpu_chunk_size must be positive or null")
        if self.training.wandb_mode not in {"online", "offline", "disabled"}:
            raise ValueError("training.wandb_mode must be online, offline, or disabled")
        phase_ratios = (
            self.training.phase_sampling.approach_ratio,
            self.training.phase_sampling.track_ratio,
            self.training.phase_sampling.retreat_ratio,
        )
        if any(value <= 0 for value in phase_ratios) or not math.isclose(sum(phase_ratios), 1.0):
            raise ValueError("training phase sampling ratios must be positive and sum to 1")
        if not 0 < self.training.phase_sampling.track_threshold <= 1:
            raise ValueError("training phase sampling track_threshold must be in (0, 1]")
        overlap = set(self.training.include_tasks) & set(self.training.exclude_tasks)
        if overlap:
            raise ValueError(f"training task filters overlap: {sorted(overlap)}")
        if (
            self.policy_evaluation.batch_size < 1
            or self.policy_evaluation.num_workers < 0
            or self.policy_evaluation.max_batches < 1
            or self.policy_evaluation.held_out_episodes < 1
        ):
            raise ValueError("policy evaluation counts must be positive")
        if (
            self.deployment.episodes < 1
            or self.deployment.max_steps < 1
            or self.deployment.task_group_size < 1
        ):
            raise ValueError("deployment counts must be positive")
        if self.deployment.mode not in {"scene", "random"}:
            raise ValueError("deployment.mode must be scene or random")
        if self.deployment.video_layout not in {"split", "side_by_side"}:
            raise ValueError("deployment.video_layout must be split or side_by_side")
        if self.deployment.video_stride < 1:
            raise ValueError("deployment.video_stride must be at least 1")
        if self.deployment.scene_limit is not None and self.deployment.scene_limit < 1:
            raise ValueError("deployment.scene_limit must be positive or null")
        if self.deployment.inference_seed is not None and self.deployment.inference_seed < 0:
            raise ValueError("deployment.inference_seed must be non-negative")
        if any(
            value is not None and value < 1
            for value in (
                self.deployment.action_steps,
                self.deployment.inference_steps,
            )
        ):
            raise ValueError("deployment inference counts must be positive")
        if self.deployment.inference_dtype not in {None, "float32", "bfloat16"}:
            raise ValueError("deployment.inference_dtype must be null, float32, or bfloat16")
        if self.deployment.flow_noise_scale < 0:
            raise ValueError("deployment.flow_noise_scale must be non-negative")
        if self.deployment.flow_num_samples < 1:
            raise ValueError("deployment.flow_num_samples must be positive")
        if self.deployment.remote_timeout_s <= 0:
            raise ValueError("deployment.remote_timeout_s must be positive")
        if not 1 <= self.deployment.remote_jpeg_quality <= 100:
            raise ValueError("deployment.remote_jpeg_quality must be in [1, 100]")
        if self.deployment.remote_image_size is not None and self.deployment.remote_image_size < 16:
            raise ValueError("deployment.remote_image_size must be at least 16 or null")
        if any(
            value is not None and value <= 0
            for value in (
                self.deployment.max_ik_residual,
                self.deployment.max_target_increment_m,
            )
        ):
            raise ValueError("deployment IK residual and target increment limits must be positive")
        export = self.lerobot_export
        if (
            export.start_episode is not None
            and export.end_episode is not None
            and export.start_episode > export.end_episode
        ):
            raise ValueError("lerobot_export episode range is invalid")
        if (
            min(
                export.image_writer_processes,
                export.image_writer_threads,
                export.encoder_queue_maxsize,
            )
            < 0
        ):
            raise ValueError("lerobot_export worker counts must be non-negative")
        if export.encoder_threads is not None and export.encoder_threads < 1:
            raise ValueError("lerobot_export.encoder_threads must be positive")
        if export.hub_upload_attempts < 1 or export.hub_retry_wait_s < 0:
            raise ValueError("lerobot_export Hub retry settings are invalid")
        minimum_clearance = 0.00025 + self.robot.ik_tolerance
        if self.task.tcp_clearance_m < minimum_clearance:
            raise ValueError("task.tcp_clearance_m must cover the wire radius and IK tolerance")
        if self.task.staging_clearance_m <= self.task.approach_distance_m:
            raise ValueError("task.staging_clearance_m must exceed approach_distance_m")

    def as_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("source_config_path")
        return values
