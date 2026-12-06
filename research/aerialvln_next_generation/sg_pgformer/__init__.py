"""SG-PGFormer：面向无人机长程视觉语言导航的阶段门控空间几何 Transformer 包。"""
from .baselines import MODEL_BUILDERS
from .geometry import (
    MOTION_ACTION_IDS,
    MOTION_NAMES,
    OFFICIAL_ACTION_NAMES,
    build_PatchRayGrid,
    imu_roll_pitch_from_poses,
    pure_pursuit_teacher_action,
    supervision_targets,
)
from .model import PolicyOutput, SGPGConfig, SGPGFormer

__all__ = [
    "MODEL_BUILDERS",
    "MOTION_ACTION_IDS",
    "MOTION_NAMES",
    "OFFICIAL_ACTION_NAMES",
    "PolicyOutput",
    "SGPGConfig",
    "SGPGFormer",
    "build_PatchRayGrid",
    "imu_roll_pitch_from_poses",
    "pure_pursuit_teacher_action",
    "supervision_targets",
]
