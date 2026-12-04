"""LeRobot 原生 xVLA 的项目 TT-RTC 配置。"""

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.xvla.configuration_xvla import XVLAConfig

from welding_path_vla.policies.rtc import validate_rtc_training_delay


@PreTrainedConfig.register_subclass("xvla_rtc")
@dataclass
class XVLARTCConfig(XVLAConfig):
    """沿用原生参数布局，额外记录训练覆盖的延迟步数与可选 IT-RTC 引导配置。"""

    rtc_training_max_delay: int = 0
    rtc_config: RTCConfig | None = None

    def __post_init__(self):
        super().__post_init__()
        validate_rtc_training_delay(self.rtc_training_max_delay, self.chunk_size)
