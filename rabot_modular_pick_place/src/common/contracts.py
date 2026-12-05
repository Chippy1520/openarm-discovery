"""Dataclasses and failure codes shared by every plugin.

Phase 4's VLM planner consumes ``Subtask`` and ``ExecutionReport`` unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class FailureCode(str, Enum):
    NONE = "NONE"
    PERCEPTION_NO_TARGET = "PERCEPTION_NO_TARGET"
    GRASP_OPT_NO_CONVERGENCE = "GRASP_OPT_NO_CONVERGENCE"
    PLANNING_IK_FAILED = "PLANNING_IK_FAILED"
    PLANNING_COLLISION = "PLANNING_COLLISION"
    GRASP_FALSE_POSITIVE_FSR = "GRASP_FALSE_POSITIVE_FSR"
    GRASP_LIFT_SLIP = "GRASP_LIFT_SLIP"
    PLACE_UNREACHABLE = "PLACE_UNREACHABLE"
    TRANSPORT_IN_HAND_SLIP = "TRANSPORT_IN_HAND_SLIP"
    GRASP_THIN_OBJECT_FAIL = "GRASP_THIN_OBJECT_FAIL"
    ENV_DISTURBED_CARTON = "ENV_DISTURBED_CARTON"
    PERCEPTION_MASK_INVALID = "PERCEPTION_MASK_INVALID"
    PERCEPTION_COMPLETION_ANOMALY = "PERCEPTION_COMPLETION_ANOMALY"
    PLANNING_START_IN_COLLISION = "PLANNING_START_IN_COLLISION"
    BIMANUAL_MIDLINE_CONFLICT = "BIMANUAL_MIDLINE_CONFLICT"
    DESK_MOVE_DISTURBED_OBJECT = "DESK_MOVE_DISTURBED_OBJECT"
    POLICY_STALL_OR_OSCILLATION = "POLICY_STALL_OR_OSCILLATION"
    BID_STALE_CHUNK_DRIFT = "BID_STALE_CHUNK_DRIFT"
    RUNTIME_GPU_OOM_OR_TIMEOUT = "RUNTIME_GPU_OOM_OR_TIMEOUT"
    # Names used by the first local build. Same values as the updated taxonomy.
    PERCEPTION_EMPTY_MASK = "PERCEPTION_NO_TARGET"
    PERCEPTION_BAD_MESH = "PERCEPTION_COMPLETION_ANOMALY"
    GRASP_NO_CANDIDATES = "PLANNING_IK_FAILED"
    GRASP_NO_FSR_CONTACT = "GRASP_FALSE_POSITIVE_FSR"
    LIFT_OBJECT_SLIPPED = "GRASP_LIFT_SLIP"
    DESK_ADJUST_FAILED = "DESK_MOVE_DISTURBED_OBJECT"
    TIMEOUT = "RUNTIME_GPU_OOM_OR_TIMEOUT"


@dataclass
class RGBDFrame:
    rgb: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    T_world_cam: np.ndarray
    desk_z: float
    pan: float = 0.0
    tilt: float = 0.0


@dataclass
class PerceptionOutput:
    points_world: np.ndarray
    centroid: np.ndarray
    obb_extents: np.ndarray
    obb_R: np.ndarray
    obb_center: np.ndarray
    prompt: str = ""
    confidence: float = 0.0
    mesh_vertices: Optional[np.ndarray] = None
    mesh_faces: Optional[np.ndarray] = None
    is_watertight: bool = False
    colors: Optional[np.ndarray] = None

    @property
    def has_mesh(self) -> bool:
        return (
            self.mesh_vertices is not None
            and self.mesh_faces is not None
            and len(self.mesh_vertices) > 0
            and len(self.mesh_faces) > 0
        )


@dataclass
class GraspCandidate:
    T_world_wrist: np.ndarray
    q_hand_pregrasp: np.ndarray
    q_hand_grasp: np.ndarray
    score: float
    arm_side: str
    grasp_type: str = "pinch"
    q_arm: Optional[np.ndarray] = None
    contact_points_world: Optional[np.ndarray] = None
    wrist_pose_world: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.T_world_wrist = np.asarray(self.T_world_wrist, dtype=np.float64).reshape(4, 4)
        self.q_hand_pregrasp = np.asarray(self.q_hand_pregrasp, dtype=np.float64).reshape(6)
        self.q_hand_grasp = np.asarray(self.q_hand_grasp, dtype=np.float64).reshape(6)
        if self.q_arm is not None:
            self.q_arm = np.asarray(self.q_arm, dtype=np.float64).reshape(7)
        if self.contact_points_world is not None:
            self.contact_points_world = np.asarray(self.contact_points_world, dtype=np.float64).reshape(-1, 3)
        if self.wrist_pose_world is None:
            R = self.T_world_wrist[:3, :3]
            xyz = self.T_world_wrist[:3, 3]
            qw = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
            self.wrist_pose_world = np.array([xyz[0], xyz[1], xyz[2], qw, 0.0, 0.0, 0.0])

    @property
    def q_pregrasp_hand(self) -> np.ndarray:
        return self.q_hand_pregrasp

    @property
    def q_contact_hand(self) -> np.ndarray:
        return self.q_hand_grasp

    @property
    def quality_score(self) -> float:
        return self.score


@dataclass
class MotionPlan:
    arm_side: str
    q_traj: np.ndarray
    success: bool = True
    failure_code: FailureCode = FailureCode.NONE
    ee_traj: Optional[np.ndarray] = None
    kind: str = "joint"

    def __post_init__(self) -> None:
        self.q_traj = np.asarray(self.q_traj, dtype=np.float64)


@dataclass
class BoxObstacle:
    name: str
    center: np.ndarray
    half_extents: np.ndarray
    rotation: Optional[np.ndarray] = None


@dataclass
class Subtask:
    id: str
    object_prompt: str
    destination_prompt: str
    preferred_arm: str = "auto"


@dataclass
class ExecutionReport:
    subtask_id: str
    success: bool
    failure_code: FailureCode
    object_prompt: str
    destination_prompt: str
    arm_side: str = ""
    notes: str = ""


@dataclass
class Observation29DOF:
    state: np.ndarray
    tactile: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray

    def __post_init__(self) -> None:
        self.state = np.asarray(self.state, dtype=np.float32).reshape(29)
        self.tactile = np.asarray(self.tactile, dtype=np.float32).reshape(10)


@dataclass
class PipelineConfig:
    perception: str
    grasp: str
    planner: str
    extra: dict = field(default_factory=dict)
