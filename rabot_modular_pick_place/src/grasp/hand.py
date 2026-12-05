"""Ability Hand joint limits. Only the 6 active DOFs are commanded."""

from __future__ import annotations

import numpy as np

from src.common.config import FINGER_Q1_LIMIT, PALM_LOCAL, THUMB_Q1_LIMIT, THUMB_Q2_LIMIT


def clamp_hand(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(6).copy()
    q[:4] = np.clip(q[:4], *FINGER_Q1_LIMIT)
    q[4] = np.clip(q[4], *THUMB_Q1_LIMIT)
    q[5] = np.clip(q[5], *THUMB_Q2_LIMIT)
    return q


def valid_hand(q: np.ndarray) -> bool:
    q = np.asarray(q, dtype=np.float64).reshape(6)
    if q.shape != (6,):
        return False
    if np.any(q[:4] < FINGER_Q1_LIMIT[0] - 1e-6) or np.any(q[:4] > FINGER_Q1_LIMIT[1] + 1e-6):
        return False
    if q[4] < THUMB_Q1_LIMIT[0] - 1e-6 or q[4] > THUMB_Q1_LIMIT[1] + 1e-6:
        return False
    if q[5] < THUMB_Q2_LIMIT[0] - 1e-6 or q[5] > THUMB_Q2_LIMIT[1] + 1e-6:
        return False
    return True


def valid_se3(T: np.ndarray, tol: float = 1e-4) -> bool:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        return False
    R = T[:3, :3]
    if abs(np.linalg.det(R) - 1.0) > 1e-2:
        return False
    if np.linalg.norm(R.T @ R - np.eye(3)) > tol * 50:
        return False
    return bool(np.allclose(T[3], [0, 0, 0, 1]))


def wrist_from_palm(palm_world: np.ndarray, palm_normal: np.ndarray, finger_dir: np.ndarray) -> np.ndarray:
    """Hand-base pose whose palm site lands at ``palm_world``.

    Hand +Y is the palm normal. Hand +Z is the finger direction.
    """
    y = np.asarray(palm_normal, dtype=np.float64)
    y = y / max(np.linalg.norm(y), 1e-9)
    z = np.asarray(finger_dir, dtype=np.float64)
    z = z - y * np.dot(z, y)
    if np.linalg.norm(z) < 1e-6:
        z = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        z = z - y * np.dot(z, y)
    z = z / np.linalg.norm(z)
    x = np.cross(y, z)
    R = np.column_stack([x, y, z])
    wrist = np.asarray(palm_world, dtype=np.float64) - R @ PALM_LOCAL
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = wrist
    return T


# Thumb q1 is opposed before q2 or the fingers close. Fingers stay open.
PINCH_PRE = clamp_hand([0.15, 0.15, 0.10, 0.05, -1.25, 0.20])
PINCH_CLOSE = clamp_hand([1.40, 1.40, 1.15, 0.70, -1.25, 1.40])
TRIPOD_PRE = clamp_hand([0.30, 0.30, 0.80, 0.80, -0.40, 0.40])
TRIPOD_CLOSE = clamp_hand([1.20, 1.20, 1.20, 1.10, -1.00, 1.15])
POWER_PRE = clamp_hand([0.35, 0.35, 0.35, 0.30, -0.50, 0.45])
POWER_CLOSE = clamp_hand([1.35, 1.35, 1.30, 1.20, -1.10, 1.25])
