"""LeRobot 原生 SmolVLA 的项目 TT-RTC 配置。"""

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

from welding_path_vla.policies.rtc import validate_rtc_training_delay


@PreTrainedConfig.register_subclass("smolvla_rtc")
@dataclass
class SmolVLARTCConfig(SmolVLAConfig):
    """沿用原生参数布局，额外记录训练覆盖的延迟步数。"""

    rtc_training_max_delay: int = 0

    def __post_init__(self):
        super().__post_init__()
        validate_rtc_training_delay(self.rtc_training_max_delay, self.chunk_size)
