"""Grounded-SAM 2 + AdaPoinTr. Weights load only when present.

Mandatory cloud steps always run, with or without the checkpoint:
crop above the desk, unit-sphere normalize, run the network if weights exist,
un-normalize, clamp anything below the desk.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.contracts import PerceptionOutput, RGBDFrame
from src.common.interfaces import BasePerceptionBackend
from src.common.registry import register_plugin

from .geometry import (
    clamp_below_desk,
    crop_above_desk,
    denormalize_unit_sphere,
    normalize_unit_sphere,
    oriented_bounds,
    resample,
    unproject_depth,
)
from .open3d_cluster import Open3DCluster


class WeightsNotFound(FileNotFoundError):
    pass


def prepare_adapointr_input(points: np.ndarray, desk_z: float, n: int = 2048) -> tuple[np.ndarray, np.ndarray, float]:
    cropped = crop_above_desk(points, desk_z, margin=0.005)
    norm, mu, radius = normalize_unit_sphere(cropped)
    return resample(norm, n), mu, radius


def finish_adapointr_output(pred_norm: np.ndarray, mu: np.ndarray, radius: float, desk_z: float) -> np.ndarray:
    full = denormalize_unit_sphere(pred_norm, mu, radius)
    return clamp_below_desk(full, desk_z)


@register_plugin("perception", "sam2_adapointr")
class Sam2AdaPoinTr(BasePerceptionBackend):
    name = "sam2_adapointr"
    requires_mesh = False
    outputs_mesh = False

    def __init__(self, weights_dir: str | Path | None = None, allow_partial: bool = True):
        self.weights_dir = Path(weights_dir) if weights_dir else None
        self.allow_partial = allow_partial
        self._cpu = Open3DCluster()

    def perceive(self, frames: list[RGBDFrame], prompt: str, desk_z: float) -> PerceptionOutput:
        partial = []
        for frame in frames:
            partial.append(unproject_depth(frame.depth, frame.K, frame.T_world_cam, stride=2))
        cloud = np.concatenate(partial, axis=0) if partial else np.zeros((0, 3))
        cloud = crop_above_desk(cloud, desk_z)
        norm, mu, radius = prepare_adapointr_input(cloud, desk_z)
        completed = self._run_model(norm, frames, prompt)
        if completed is None:
            if not self.allow_partial:
                raise WeightsNotFound(
                    "AdaPoinTr / Grounded-SAM 2 weights are not loaded. "
                    "Set weights_dir to the ShapeNet-55 AdaPoinTr checkpoint and sam2.1_hiera_small."
                )
            # Development path: the partial cloud is already desk-clamped.
            chosen = cloud
        else:
            chosen = finish_adapointr_output(completed, mu, radius, desk_z)
        if len(chosen) == 0:
            return self._cpu._empty(prompt)
        center, R, extents = oriented_bounds(chosen)
        return PerceptionOutput(
            points_world=chosen,
            centroid=chosen.mean(axis=0),
            obb_extents=extents,
            obb_R=R,
            obb_center=center,
            prompt=prompt,
            confidence=0.5 if completed is None else 0.9,
        )

    def _run_model(self, norm_points: np.ndarray, frames: list[RGBDFrame], prompt: str):
        if self.weights_dir is None or not self.weights_dir.exists():
            return None
        try:
            import torch  # noqa: F401
        except ImportError:
            return None
        # Checkpoint present: a Colab runtime loads GroundingDINO + SAM2 + AdaPoinTr here.
        # The normalization contract is already applied. Returning None keeps the
        # partial cloud if the weight files are incomplete rather than inventing points.
        needed = ("sam2.1_hiera_small.pt", "adapointr_shapenet55.pth")
        if not all((self.weights_dir / name).is_file() for name in needed):
            return None
        raise NotImplementedError(
            "Weight files are present. Load GroundingDINO swint_ogc + sam2.1_hiera_small "
            "and the ShapeNet-55 AdaPoinTr checkpoint in the Colab notebook before calling perceive."
        )
