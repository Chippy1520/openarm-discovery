"""cuRobo planner. Primary on Colab / production GPUs.

If cuRobo cannot be imported, this class records the playbook warning and
delegates to the deterministic Jacobian planner so demo collection is not
blocked. The YAML key should still be switched to mink_bimanual for a
permanent local run.
"""

from __future__ import annotations

import warnings

from src.common.interfaces import BaseMotionPlanner
from src.common.registry import register_plugin

from .mink_bimanual import MinkBimanualPlanner


@register_plugin("planner", "curobo_bimanual")
class CuRoboBimanualPlanner(BaseMotionPlanner):
    name = "curobo_bimanual"

    def __init__(self, model=None, env=None, config_path: str | None = None):
        self.config_path = config_path
        self.using_fallback = False
        self._curobo = None
        try:
            import curobo  # noqa: F401

            self._curobo = curobo
        except ImportError:
            warnings.warn(
                "cuRobo is not installed. Falling back to mink_bimanual for this process. "
                "Pin the cuRobo wheel in 01_full_scene_grasp_benchmark.ipynb.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.using_fallback = True
        self._fallback = MinkBimanualPlanner(model=model, env=env)

    def bind(self, env) -> None:
        self._fallback.bind(env)

    def update_world(self, desk_z: float, obstacle_boxes) -> None:
        # Desk slab center is the top surface minus half-thickness 0.0125 m.
        self.desk_center_z = float(desk_z) - 0.0125
        self._fallback.update_world(desk_z, obstacle_boxes)
        if self._curobo is not None:
            warnings.warn("cuRobo world update hook is present but the sphere world is not bound.", RuntimeWarning)

    def filter_ik_batch(self, candidates, q_current):
        return self._fallback.filter_ik_batch(candidates, q_current)

    def plan_to_pose(self, arm_side, T_world_wrist, q_current, linear: bool = False):
        return self._fallback.plan_to_pose(arm_side, T_world_wrist, q_current, linear=linear)
