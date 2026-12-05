"""Left/right arm selection. y > 0 left, y < 0 right, dual IK near the midline."""

from __future__ import annotations

import numpy as np

from src.common.contracts import GraspCandidate


class ArmRouter:
    def __init__(self, midline_eps: float = 0.03):
        self.midline_eps = midline_eps

    def select(self, centroid: np.ndarray, preferred: str = "auto") -> str:
        if preferred in ("left", "right"):
            return preferred
        y = float(centroid[1])
        if y > self.midline_eps:
            return "left"
        if y < -self.midline_eps:
            return "right"
        return "auto"

    def assign(
        self,
        candidates_by_side: dict[str, list[GraspCandidate]],
        feasible_by_side: dict[str, list],
        centroid: np.ndarray,
        preferred: str = "auto",
    ) -> str:
        choice = self.select(centroid, preferred)
        if choice in ("left", "right"):
            if feasible_by_side.get(choice):
                return choice
            other = "left" if choice == "right" else "right"
            if feasible_by_side.get(other):
                return other
            return choice
        # Midline: keep the side with more feasible IK hits, then higher score.
        def rank(side: str):
            feas = feasible_by_side.get(side) or []
            if not feas:
                return (0, -1e9)
            return (len(feas), max(c.score for c, _ in feas))

        left, right = rank("left"), rank("right")
        if left == right:
            return "left" if centroid[1] >= 0 else "right"
        return "left" if left > right else "right"
