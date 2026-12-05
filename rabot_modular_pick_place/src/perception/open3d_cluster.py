"""Local CPU perception: desk crop + color mask + clustering + OBB."""

from __future__ import annotations

import numpy as np

from src.common.contracts import PerceptionOutput, RGBDFrame
from src.common.interfaces import BasePerceptionBackend
from src.common.registry import register_plugin

from .geometry import cluster_points, crop_above_desk, oriented_bounds, prompt_color_mask, unproject_depth


@register_plugin("perception", "open3d_cluster")
class Open3DCluster(BasePerceptionBackend):
    name = "open3d_cluster"
    requires_mesh = False
    outputs_mesh = False

    def __init__(self, stride: int = 2, min_points: int = 20):
        self.stride = stride
        self.min_points = min_points

    def perceive(self, frames: list[RGBDFrame], prompt: str, desk_z: float) -> PerceptionOutput:
        chunks = []
        for frame in frames:
            pts = unproject_depth(frame.depth, frame.K, frame.T_world_cam, stride=self.stride)
            pts = crop_above_desk(pts, desk_z, margin=0.005, xy=((-0.20, 0.70), (-0.75, 0.75)))
            if len(pts) == 0:
                continue
            mask = self._color_mask(frame, prompt)
            if mask is not None and mask.any():
                colored = self._points_for_mask(frame, mask, desk_z)
                if len(colored) >= self.min_points:
                    chunks.append(colored)
                    continue
            chunks.append(pts)
        if not chunks:
            return self._empty(prompt)
        cloud = np.concatenate(chunks, axis=0)
        cloud = cloud[cloud[:, 2] >= desk_z]
        clusters = cluster_points(cloud, eps=0.025, min_points=self.min_points)
        if not clusters:
            if len(cloud) < self.min_points:
                return self._empty(prompt)
            chosen = cloud
        else:
            chosen = max(clusters, key=len)
        center, R, extents = oriented_bounds(chosen)
        return PerceptionOutput(
            points_world=chosen,
            centroid=chosen.mean(axis=0),
            obb_extents=extents,
            obb_R=R,
            obb_center=center,
            prompt=prompt,
            confidence=min(1.0, len(chosen) / 200.0),
        )

    def _color_mask(self, frame: RGBDFrame, prompt: str):
        if frame.rgb is None or frame.rgb.size == 0:
            return None
        return prompt_color_mask(frame.rgb, prompt)

    def _points_for_mask(self, frame: RGBDFrame, mask: np.ndarray, desk_z: float) -> np.ndarray:
        depth = frame.depth[..., 0] if frame.depth.ndim == 3 else frame.depth
        if mask.shape != depth.shape:
            return np.zeros((0, 3))
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return np.zeros((0, 3))
        step = max(1, len(xs) // 2500)
        xs, ys = xs[::step], ys[::step]
        z = depth[ys, xs].astype(np.float64)
        valid = np.isfinite(z) & (z > 0.05) & (z < 3.0)
        xs, ys, z = xs[valid], ys[valid], z[valid]
        if len(z) == 0:
            return np.zeros((0, 3))
        K = frame.K
        p_cv = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], axis=1)
        from src.common.config import R_MJ_TO_CV

        p_mj = p_cv @ R_MJ_TO_CV
        R = frame.T_world_cam[:3, :3]
        t = frame.T_world_cam[:3, 3]
        world = p_mj @ R.T + t
        return crop_above_desk(world, desk_z, margin=0.005)

    @staticmethod
    def _empty(prompt: str) -> PerceptionOutput:
        return PerceptionOutput(
            points_world=np.zeros((0, 3)),
            centroid=np.zeros(3),
            obb_extents=np.ones(3) * 0.01,
            obb_R=np.eye(3),
            obb_center=np.zeros(3),
            prompt=prompt,
            confidence=0.0,
        )
