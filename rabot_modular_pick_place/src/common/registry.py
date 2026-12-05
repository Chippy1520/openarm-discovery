"""Plugin registry and YAML pipeline factory."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import yaml

from .contracts import PipelineConfig
from .interfaces import BaseGraspBackend, BaseMotionPlanner, BasePerceptionBackend

_REGISTRY: Dict[Tuple[str, str], Callable[..., Any]] = {}


class ConfigMismatchError(RuntimeError):
    pass


def register_plugin(category: str, name: str):
    def deco(cls):
        cls.category = category
        cls.name = name
        _REGISTRY[(category, name)] = cls
        return cls

    return deco


def get_plugin(category: str, name: str):
    key = (category, name)
    if key not in _REGISTRY:
        known = sorted(k for k in _REGISTRY if k[0] == category)
        raise KeyError(f"no {category} plugin named {name!r}; known={known}")
    return _REGISTRY[key]


def registered() -> Dict[Tuple[str, str], Callable[..., Any]]:
    return dict(_REGISTRY)


def assert_mesh_compatible(perception: BasePerceptionBackend, grasp: BaseGraspBackend) -> None:
    if grasp.requires_mesh and not perception.outputs_mesh:
        raise ConfigMismatchError(
            f"{grasp.name} requires a watertight mesh, "
            f"but {perception.name} only outputs a point cloud."
        )


def build_pipeline(yaml_path: str | Path, **ctor_kwargs) -> dict:
    """Load a variant YAML and construct perception, grasp, and planner.

    Heavy GPU classes are imported by the caller (or by ``load_plugins``) before
    this factory runs, so a local CPU process does not import torch.
    """
    path = Path(yaml_path)
    spec = yaml.safe_load(path.read_text())
    perception_name = spec["perception"]
    grasp_name = spec["grasp"]
    planner_name = spec["planner"]
    perception_cls = get_plugin("perception", perception_name)
    grasp_cls = get_plugin("grasp", grasp_name)
    planner_cls = get_plugin("planner", planner_name)
    perception = perception_cls(**ctor_kwargs.get("perception", {}))
    grasp = grasp_cls(**ctor_kwargs.get("grasp", {}))
    planner = planner_cls(**ctor_kwargs.get("planner", {}))
    assert_mesh_compatible(perception, grasp)
    if not isinstance(perception, BasePerceptionBackend):
        raise TypeError(perception)
    if not isinstance(grasp, BaseGraspBackend):
        raise TypeError(grasp)
    if not isinstance(planner, BaseMotionPlanner):
        raise TypeError(planner)
    return {
        "perception": perception,
        "grasp": grasp,
        "planner": planner,
        "config": PipelineConfig(perception_name, grasp_name, planner_name, spec),
        "spec": spec,
    }


def load_builtin_plugins(include_gpu: bool = False) -> None:
    """Import side-effect registrations. GPU plugins stay optional."""
    from src.perception import open3d_cluster as _open3d  # noqa: F401
    from src.grasp import obb_presets as _obb  # noqa: F401
    from src.planning import mink_bimanual as _mink  # noqa: F401
    from src.planning import curobo_bimanual as _curobo  # noqa: F401
    if include_gpu:
        from src.perception import sam2_adapointr as _a  # noqa: F401
        from src.perception import sam2_adapointr_poisson as _b  # noqa: F401
        from src.perception import sam2_triposr_icp as _c  # noqa: F401
        from src.grasp import graspqp_backend as _d  # noqa: F401
        from src.grasp import dro_grasp_backend as _e  # noqa: F401
        from src.grasp import graspgraphnet_backend as _f  # noqa: F401
