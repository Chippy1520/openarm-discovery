"""Point-cloud helpers shared by perception plugins. No GPU imports."""

from __future__ import annotations

import numpy as np

from src.common.config import R_MJ_TO_CV


def unproject_depth(depth: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray, stride: int = 4) -> np.ndarray:
    """Unproject MuJoCo metric depth to world points.

    MuJoCo looks down -Z. ``R_MJ_TO_CV = diag(1, -1, -1)`` converts a MuJoCo
    camera point into the OpenCV camera frame. World points use the live
    camera rotation in ``T_world_cam``.
    """
    if depth.ndim == 3:
        depth = depth[..., 0]
    h, w = depth.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[vs, us].astype(np.float64)
    valid = np.isfinite(z) & (z > 0.05) & (z < 3.0)
    if not np.any(valid):
        return np.zeros((0, 3))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = us[valid].astype(np.float64)
    v = vs[valid].astype(np.float64)
    z = z[valid]
    p_cv = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], axis=1)
    p_mj = p_cv @ R_MJ_TO_CV  # R is symmetric
    R = T_world_cam[:3, :3]
    t = T_world_cam[:3, 3]
    return p_mj @ R.T + t


def crop_above_desk(points: np.ndarray, desk_z: float, margin: float = 0.005, xy=None) -> np.ndarray:
    if len(points) == 0:
        return points
    keep = points[:, 2] >= desk_z + margin
    if xy is not None:
        (x0, x1), (y0, y1) = xy
        keep &= (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    return points[keep]


def clamp_below_desk(points: np.ndarray, desk_z: float) -> np.ndarray:
    """Drop hallucinated points that would penetrate the desk."""
    if len(points) == 0:
        return points
    return points[points[:, 2] >= desk_z]


def normalize_unit_sphere(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """AdaPoinTr centering: P_norm = (P - mu) / r, r = max radius."""
    if len(points) == 0:
        return points, np.zeros(3), 1.0
    mu = points.mean(axis=0)
    centered = points - mu
    r = float(np.linalg.norm(centered, axis=1).max())
    r = max(r, 1e-6)
    return centered / r, mu, r


def denormalize_unit_sphere(points: np.ndarray, mu: np.ndarray, radius: float) -> np.ndarray:
    return np.asarray(points) * radius + mu


def resample(points: np.ndarray, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0, 3))
    rng = rng or np.random.default_rng(0)
    if len(points) >= n:
        idx = rng.choice(len(points), size=n, replace=False)
    else:
        idx = rng.choice(len(points), size=n, replace=True)
    return points[idx]


def cluster_points(points: np.ndarray, eps: float = 0.03, min_points: int = 25) -> list[np.ndarray]:
    """Deterministic grid clustering. Not a random sampler."""
    if len(points) == 0:
        return []
    keys = np.floor(points / eps).astype(np.int32)
    # pack keys
    mins = keys.min(axis=0)
    span = keys.max(axis=0) - mins + 1
    flat = (keys[:, 0] - mins[0]) + span[0] * ((keys[:, 1] - mins[1]) + span[1] * (keys[:, 2] - mins[2]))
    order = np.argsort(flat)
    flat = flat[order]
    points = points[order]
    clusters = []
    start = 0
    for i in range(1, len(flat) + 1):
        if i == len(flat) or flat[i] != flat[start]:
            if i - start >= 1:
                clusters.append(points[start:i])
            start = i
    # merge occupied cells that touch, by union-find on cell centers
    if not clusters:
        return []
    centers = np.array([c.mean(axis=0) for c in clusters])
    parent = list(range(len(clusters)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            if np.linalg.norm(centers[i] - centers[j]) <= eps * 1.8:
                parent[find(i)] = find(j)
    groups: dict[int, list[np.ndarray]] = {}
    for i, c in enumerate(clusters):
        groups.setdefault(find(i), []).append(c)
    merged = [np.concatenate(v, axis=0) for v in groups.values() if sum(len(x) for x in v) >= min_points]
    merged.sort(key=len, reverse=True)
    return merged


def oriented_bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(points) < 3:
        center = points.mean(axis=0) if len(points) else np.zeros(3)
        return center, np.eye(3), np.ones(3) * 0.01
    center = points.mean(axis=0)
    cov = np.cov((points - center).T)
    eigval, eigvec = np.linalg.eigh(cov)
    order = np.argsort(eigval)[::-1]
    R = eigvec[:, order]
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    local = (points - center) @ R
    extents = local.max(axis=0) - local.min(axis=0)
    extents = np.maximum(extents, 1e-3)
    return center, R, extents


def prompt_color_mask(rgb: np.ndarray, prompt: str) -> np.ndarray:
    """Boolean HxW mask from a language prompt. rgb is uint8 or float."""
    img = rgb.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    text = prompt.lower()
    if any(k in text for k in ("red", "bottle", "cylinder")):
        return (r > 0.55) & (g < 0.42) & (b < 0.40) & (r > g + 0.25) & (r > b + 0.25)
    if any(k in text for k in ("blue", "cube", "box")) and "carton" not in text:
        return (b > 0.35) & (b > r + 0.08)
    if any(k in text for k in ("yellow",)):
        return (r > 0.6) & (g > 0.6) & (b < 0.4)
    if any(k in text for k in ("carton", "cardboard", "brown")):
        return (r > 0.45) & (g > 0.30) & (g < r) & (b < 0.40)
    if any(k in text for k in ("pouch", "bag", "gray", "grey")):
        mx = np.maximum(np.maximum(r, g), b)
        mn = np.minimum(np.minimum(r, g), b)
        return (mx - mn < 0.18) & (mx > 0.45)
    return np.ones(r.shape, dtype=bool)
