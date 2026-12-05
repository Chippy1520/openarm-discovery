"""Automated takeover triggers for intervention DAgger."""

from __future__ import annotations

from collections import deque

import numpy as np


class DaggerMonitor:
    def __init__(
        self,
        collision_m: float = 0.015,
        stall_m: float = 0.010,
        stall_s: float = 2.0,
        hz: float = 20.0,
        uncertainty: float = 0.05,
    ):
        self.collision_m = collision_m
        self.stall_m = stall_m
        self.stall_steps = int(stall_s * hz)
        self.uncertainty = uncertainty
        self._palm = deque(maxlen=self.stall_steps)
        self._stage = None

    def reset(self) -> None:
        self._palm.clear()
        self._stage = None

    def update(
        self,
        palm: np.ndarray,
        min_distance_m: float,
        stage: str,
        fsr_max: float,
        fsr_required: bool,
        chunk_variance: float = 0.0,
    ) -> str | None:
        self._palm.append(np.asarray(palm, dtype=np.float64).reshape(3))
        if min_distance_m < self.collision_m:
            return "collision_risk"
        if fsr_required and fsr_max <= 0.0:
            return "grasp_miss"
        if chunk_variance > self.uncertainty:
            return "uncertainty"
        if self._stage == stage and len(self._palm) == self._palm.maxlen:
            moved = np.linalg.norm(self._palm[-1] - self._palm[0])
            if moved < self.stall_m:
                return "stall"
        self._stage = stage
        return None
