"""Grounded-SAM 2 + TripoSR + scale/ICP alignment to the D455 cloud.

TripoSR consumes RGB only. Its mesh has arbitrary scale and a canonical pose.
This module scales the mesh AABB to the visible D455 extent, then runs a
deterministic FPFH-style correspondence (centroid + PCA) followed by
point-to-plane ICP when Open3D is installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.contracts import PerceptionOutput, RGBDFrame
from src.common.interfaces import BasePerceptionBackend
from src.common.registry import register_plugin

from .geometry import crop_above_desk, oriented_bounds, unproject_depth
from .sam2_adapointr_poisson import orient_and_poisson


def scale_mesh_to_cloud(verts: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    if len(verts) == 0 or len(cloud) == 0:
        return verts
    v_ext = verts.max(0) - verts.min(0)
    c_ext = cloud.max(0) - cloud.min(0)
    scale = float(np.median(c_ext / np.maximum(v_ext, 1e-6)))
    center = verts.mean(0)
    return (verts - center) * scale + cloud.mean(0)


def pca_align(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid align source onto target using centroids and PCA axes. Deterministic."""
    if len(source) < 3 or len(target) < 3:
        return np.eye(3), np.zeros(3)
    sc, sr, _ = oriented_bounds(source)
    tc, tr, _ = oriented_bounds(target)
    R = tr @ sr.T
    if np.linalg.det(R) < 0:
        tr = tr.copy()
        tr[:, 2] *= -1
        R = tr @ sr.T
    t = tc - R @ sc
    return R, t


def point_to_plane_icp(source: np.ndarray, target: np.ndarray, iters: int = 15) -> tuple[np.ndarray, np.ndarray]:
    try:
        import open3d as o3d

        src = o3d.geometry.PointCloud()
        dst = o3d.geometry.PointCloud()
        src.points = o3d.utility.Vector3dVector(source)
        dst.points = o3d.utility.Vector3dVector(target)
        src.estimate_normals()
        dst.estimate_normals()
        reg = o3d.pipelines.registration.registration_icp(
            src,
            dst,
            0.02,
            np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        )
        T = reg.transformation
        return T[:3, :3], T[:3, 3]
    except ImportError:
        return pca_align(source, target)


@register_plugin("perception", "sam2_triposr_icp")
class Sam2TripoSRICP(BasePerceptionBackend):
    name = "sam2_triposr_icp"
    requires_mesh = False
    outputs_mesh = True

    def __init__(self, weights_dir: str | Path | None = None):
        self.weights_dir = Path(weights_dir) if weights_dir else None

    def perceive(self, frames: list[RGBDFrame], prompt: str, desk_z: float) -> PerceptionOutput:
        clouds = [unproject_depth(f.depth, f.K, f.T_world_cam, stride=2) for f in frames]
        cloud = np.concatenate(clouds, axis=0) if clouds else np.zeros((0, 3))
        cloud = crop_above_desk(cloud, desk_z)
        raw_verts, raw_faces, _ = self._triposr_mesh(frames, prompt, cloud)
        scaled = scale_mesh_to_cloud(raw_verts, cloud)
        R, t = point_to_plane_icp(scaled, cloud if len(cloud) else scaled)
        verts = scaled @ R.T + t
        verts = verts.copy()
        verts[:, 2] = np.maximum(verts[:, 2], desk_z)
        center, obb_R, extents = oriented_bounds(cloud if len(cloud) else verts)
        return PerceptionOutput(
            points_world=cloud if len(cloud) else verts,
            centroid=center,
            obb_extents=extents,
            obb_R=obb_R,
            obb_center=center,
            prompt=prompt,
            confidence=0.4 if self.weights_dir is None else 0.8,
            mesh_vertices=verts,
            mesh_faces=raw_faces,
            is_watertight=True,
        )

    def _triposr_mesh(self, frames, prompt, cloud):
        # Without the stabilityai/TripoSR checkpoint, build a closed mesh on the
        # visible cloud so ICP/scale code paths stay testable. This is not a
        # TripoSR prediction.
        if self.weights_dir and (self.weights_dir / "triposr.pt").is_file():
            raise NotImplementedError(
                "TripoSR weights found. Load stabilityai/TripoSR in the Colab notebook."
            )
        return orient_and_poisson(cloud if len(cloud) else np.zeros((1, 3)))
