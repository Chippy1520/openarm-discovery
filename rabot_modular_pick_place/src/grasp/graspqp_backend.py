"""Offline GraspQP backend.

GraspQP ships a PSYONIC Ability Hand config. Outputs are object-frame grasps
and must be multiplied by ``T_world_obj`` before planning. This module does
that conversion and refuses to emit independent mimic ``q2`` joints.

The optimizer itself is not bundled. Without the GraspQP install, ``generate``
raises ``GraspBackendUnavailable`` rather than inventing optimized grasps.
``pack_object_grasp`` is the tested conversion used once GraspQP returns poses.
"""

from __future__ import annotations

import numpy as np

from src.common.contracts import GraspCandidate, PerceptionOutput
from src.common.interfaces import BaseGraspBackend
from src.common.registry import register_plugin

from .hand import clamp_hand, valid_hand, valid_se3


class GraspBackendUnavailable(RuntimeError):
    pass


def object_to_world(T_obj_wrist: np.ndarray, T_world_obj: np.ndarray) -> np.ndarray:
    return T_world_obj @ T_obj_wrist


def pack_object_grasp(
    T_obj_wrist: np.ndarray,
    q_pre: np.ndarray,
    q_grasp: np.ndarray,
    score: float,
    arm_side: str,
    T_world_obj: np.ndarray,
    grasp_type: str = "graspqp",
) -> GraspCandidate:
    q_pre = clamp_hand(q_pre)
    q_grasp = clamp_hand(q_grasp)
    if not valid_hand(q_pre) or not valid_hand(q_grasp):
        raise ValueError("Ability Hand command left the 6-DOF limits")
    T = object_to_world(T_obj_wrist, T_world_obj)
    if not valid_se3(T):
        raise ValueError("GraspQP wrist pose is not SE(3)")
    return GraspCandidate(T, q_pre, q_grasp, float(score), arm_side, grasp_type)


@register_plugin("grasp", "graspqp")
class GraspQPBackend(BaseGraspBackend):
    name = "graspqp"
    requires_mesh = True

    def __init__(self, mirror_left: bool = True):
        # left_base and right_base in the MJCF are mirrored. GraspQP's bundled
        # Ability Hand is a right hand unless mirror_left is set.
        self.mirror_left = mirror_left

    def generate(self, perception: PerceptionOutput, arm_side: str, num_candidates: int = 32):
        if not perception.has_mesh:
            raise GraspBackendUnavailable("graspqp requires a watertight mesh from perception")
        try:
            import graspqp  # noqa: F401
        except ImportError as exc:
            raise GraspBackendUnavailable(
                "GraspQP is not installed. Use it in Colab with the bundled Ability Hand config. "
                "Object-frame grasps must pass through pack_object_grasp before cuRobo."
            ) from exc
        raise GraspBackendUnavailable("GraspQP import succeeded but the solver hook is not bound in this runtime.")
