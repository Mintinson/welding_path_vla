"""v3 四类真实标定工件规格注册表。"""

from welding_path_vla.simulation.models.workpieces.base import (
    WorkpieceSpec,
    global_camera_direction_xy,
    motion_progress,
)
from welding_path_vla.simulation.models.workpieces.flat_butt_plate import FlatButtPlateSpec
from welding_path_vla.simulation.models.workpieces.pipe_on_plate import PipeOnPlateSpec
from welding_path_vla.simulation.models.workpieces.square_tube_channel import (
    SquareTubeChannelSpec,
)
from welding_path_vla.simulation.models.workpieces.t_gusset_corner import TGussetCornerSpec

# 全局唯一工件注册表：新增工件只需新建一个规格文件并在此登记。
WORKPIECE_SPECS: dict[str, WorkpieceSpec] = {
    spec.kind: spec
    for spec in (
        PipeOnPlateSpec(),
        FlatButtPlateSpec(),
        TGussetCornerSpec(),
        SquareTubeChannelSpec(),
    )
}


def get_workpiece_spec(kind: str) -> WorkpieceSpec:
    """按工件类型名称返回对应规格实例。"""
    spec = WORKPIECE_SPECS.get(kind)
    if spec is None:
        raise ValueError(f"unsupported workpiece.kind: {kind}")
    return spec


__all__ = [
    "WORKPIECE_SPECS",
    "FlatButtPlateSpec",
    "PipeOnPlateSpec",
    "SquareTubeChannelSpec",
    "TGussetCornerSpec",
    "WorkpieceSpec",
    "get_workpiece_spec",
    "global_camera_direction_xy",
    "motion_progress",
]
