"""robosuite 使用的机器人、工位、光学工作台与统一工件规格。"""

from welding_path_vla.simulation.models.arena import WeldingArena
from welding_path_vla.simulation.models.mesh_builders import (
    WORKPIECE_MATERIAL,
    WORKPIECE_TEXTURE,
)
from welding_path_vla.simulation.models.metal_textures import init_all_metal_textures
from welding_path_vla.simulation.models.robot import (
    FLANGE,
    PAYLOAD_MASS,
    PAYLOAD_POS,
    TCP,
    TCP_ROTATION,
    WRIST_CABLE_SEGMENTS,
    Elfin5ProRobotModel,
    calibrate_robot,
    update_wrist_cable,
)
from welding_path_vla.simulation.models.station import calibrate_station
from welding_path_vla.simulation.models.steel_table import SteelTable
from welding_path_vla.simulation.models.workpiece import WorkpieceObject
from welding_path_vla.simulation.models.workpieces import (
    WORKPIECE_SPECS,
    WorkpieceSpec,
    get_workpiece_spec,
)

__all__ = [
    "FLANGE",
    "PAYLOAD_MASS",
    "PAYLOAD_POS",
    "TCP",
    "TCP_ROTATION",
    "WORKPIECE_MATERIAL",
    "WORKPIECE_SPECS",
    "WORKPIECE_TEXTURE",
    "WRIST_CABLE_SEGMENTS",
    "Elfin5ProRobotModel",
    "SteelTable",
    "WeldingArena",
    "WorkpieceObject",
    "WorkpieceSpec",
    "calibrate_robot",
    "calibrate_station",
    "get_workpiece_spec",
    "init_all_metal_textures",
    "update_wrist_cable",
]
