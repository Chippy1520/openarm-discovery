"""Learned D(R,O) Grasp. Cross-embodiment checkpoint, 6 active DOFs only."""

from __future__ import annotations

import numpy as np

from src.common.interfaces import BaseGraspBackend
from src.common.registry import register_plugin

from .graspqp_backend import GraspBackendUnavailable, pack_object_grasp
from .hand import clamp_hand


def enforce_active_dofs(q_full: np.ndarray) -> np.ndarray:
    """Drop mimic joints if a checkpoint emits them. q2 is never commanded."""
    q = np.asarray(q_full, dtype=np.float64).reshape(-1)
    if q.size == 6:
        return clamp_hand(q)
    if q.size >= 10:
        # index, middle, ring, pinky, thumb_q1, thumb_q2 — skip the four mimic q2s
        active = np.array([q[0], q[2], q[4], q[6], q[8], q[9]])
        return clamp_hand(active)
    raise ValueError(f"unexpected hand vector length {q.size}")


@register_plugin("grasp", "dro_grasp")
class DROGraspBackend(BaseGraspBackend):
    name = "dro_grasp"
    requires_mesh = False

    def generate(self, perception, arm_side: str, num_candidates: int = 32):
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise GraspBackendUnavailable(
                "DRO-Grasp needs its official cross-embodiment checkpoint and torch. "
                "Do not pass independent q2. Use enforce_active_dofs."
            ) from exc
        raise GraspBackendUnavailable("DRO-Grasp checkpoint is not loaded in this runtime.")
