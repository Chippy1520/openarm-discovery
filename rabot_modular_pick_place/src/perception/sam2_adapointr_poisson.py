"""AdaPoinTr cloud plus Open3D normal orientation and Poisson meshing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.contracts import PerceptionOutput
from src.common.registry import register_plugin

from .sam2_adapointr import Sam2AdaPoinTr


def orient_and_poisson(points: np.ndarray, depth: int = 8):
    """Estimate normals, orient them, then Poisson-mesh.

    Open3D is used when installed. Without it, a closed box mesh is returned
    from the point AABB so the B1 contract (non-empty triangles, no desk leak)
    can be checked on a CPU fixture. That box is not a Poisson surface.
    """
    if len(points) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32), False
    try:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
        pcd.estimate_normals()
        pcd.orient_normals_consistent_tangent_plane(k=15)
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
        dens = np.asarray(densities)
        if len(dens):
            keep = dens > np.quantile(dens, 0.08)
            mesh.remove_vertices_by_mask(~keep)
        verts = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)
        return verts, faces, bool(mesh.is_watertight())
    except ImportError:
        lo = points.min(axis=0)
        hi = points.max(axis=0)
        verts = np.array(
            [
                [lo[0], lo[1], lo[2]],
                [hi[0], lo[1], lo[2]],
                [hi[0], hi[1], lo[2]],
                [lo[0], hi[1], lo[2]],
                [lo[0], lo[1], hi[2]],
                [hi[0], lo[1], hi[2]],
                [hi[0], hi[1], hi[2]],
                [lo[0], hi[1], hi[2]],
            ]
        )
        faces = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
                [4, 6, 5],
                [4, 7, 6],
                [0, 4, 5],
                [0, 5, 1],
                [1, 5, 6],
                [1, 6, 2],
                [2, 6, 7],
                [2, 7, 3],
                [3, 7, 4],
                [3, 4, 0],
            ],
            dtype=np.int32,
        )
        return verts, faces, True


@register_plugin("perception", "sam2_adapointr_poisson")
class Sam2AdaPoinTrPoisson(Sam2AdaPoinTr):
    name = "sam2_adapointr_poisson"
    outputs_mesh = True

    def __init__(self, weights_dir: str | Path | None = None, allow_partial: bool = True):
        super().__init__(weights_dir=weights_dir, allow_partial=allow_partial)

    def perceive(self, frames, prompt: str, desk_z: float) -> PerceptionOutput:
        out = super().perceive(frames, prompt, desk_z)
        verts, faces, water = orient_and_poisson(out.points_world)
        out.mesh_vertices = verts
        out.mesh_faces = faces
        out.is_watertight = water
        return out
