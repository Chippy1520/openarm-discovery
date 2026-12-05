"""Opposing-digit FSR cage. A single fingertip touch is not a grasp."""

from __future__ import annotations

import numpy as np

from src.common.config import FSR_CONTACT_N, SQUEEZE_RAD
from src.grasp.hand import clamp_hand


def opposing_contact(fsr5: np.ndarray, contact_n: float = FSR_CONTACT_N) -> bool:
    fsr = np.asarray(fsr5, dtype=np.float64).reshape(5)
    thumb = fsr[4] > contact_n
    finger = np.any(fsr[:3] > contact_n)
    return bool(thumb and finger)


def squeeze(hand: np.ndarray, offset: float = SQUEEZE_RAD) -> np.ndarray:
    q = np.asarray(hand, dtype=np.float64).reshape(6).copy()
    q[:4] = q[:4] + offset
    q[4] = q[4] - offset
    q[5] = q[5] + offset
    return clamp_hand(q)
