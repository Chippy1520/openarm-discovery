"""Learned GraspGraphNet. Point-cloud grasp generator, no mesh required."""

from __future__ import annotations

from src.common.interfaces import BaseGraspBackend
from src.common.registry import register_plugin

from .graspqp_backend import GraspBackendUnavailable


@register_plugin("grasp", "graspgraphnet")
class GraspGraphNetBackend(BaseGraspBackend):
    name = "graspgraphnet"
    requires_mesh = False

    def generate(self, perception, arm_side: str, num_candidates: int = 32):
        if len(perception.points_world) == 0:
            return []
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise GraspBackendUnavailable(
                "GraspGraphNet needs the official pretrained cross-embodiment checkpoint. "
                "Flat objects (height < 2.5 cm) should be routed here instead of Poisson."
            ) from exc
        raise GraspBackendUnavailable("GraspGraphNet checkpoint is not loaded in this runtime.")
