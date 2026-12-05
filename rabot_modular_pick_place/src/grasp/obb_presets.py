"""CPU grasp presets from an oriented bounding box. Pinch, tripod, power."""

from __future__ import annotations

import numpy as np

from src.common.contracts import GraspCandidate, PerceptionOutput
from src.common.interfaces import BaseGraspBackend
from src.common.registry import register_plugin

from .hand import (
    PINCH_CLOSE,
    PINCH_PRE,
    POWER_CLOSE,
    POWER_PRE,
    TRIPOD_CLOSE,
    TRIPOD_PRE,
    clamp_hand,
    wrist_from_palm,
)


@register_plugin("grasp", "obb_presets")
class OBBPresets(BaseGraspBackend):
    name = "obb_presets"
    requires_mesh = False

    def generate(
        self,
        perception: PerceptionOutput,
        arm_side: str,
        num_candidates: int = 32,
    ) -> list[GraspCandidate]:
        if len(perception.points_world) == 0 and np.linalg.norm(perception.obb_extents) < 1e-6:
            return []
        center = np.asarray(perception.obb_center, dtype=np.float64)
        extents = np.asarray(perception.obb_extents, dtype=np.float64)
        R = np.asarray(perception.obb_R, dtype=np.float64)
        axes = [R[:, i] for i in range(3)]
        approaches = [np.array([0.0, 0.0, -1.0])]
        for axis in axes:
            approaches.append(axis / max(np.linalg.norm(axis), 1e-9))
            approaches.append(-axis / max(np.linalg.norm(axis), 1e-9))
        # Prefer approaches that come from the arm's side of the table.
        side_sign = 1.0 if arm_side == "left" else -1.0
        approaches.append(np.array([0.0, side_sign, -0.15]))
        presets = (
            ("pinch", PINCH_PRE, PINCH_CLOSE, 1.0),
            ("tripod", TRIPOD_PRE, TRIPOD_CLOSE, 0.85),
            ("power", POWER_PRE, POWER_CLOSE, 0.7),
        )
        out: list[GraspCandidate] = []
        for approach in approaches:
            approach = approach / max(np.linalg.norm(approach), 1e-9)
            if approach[2] > 0.2:
                continue  # do not grasp from under the desk
            finger = np.array([1.0, 0.0, 0.0]) if abs(approach[2]) > 0.8 else np.array([0.0, 0.0, -1.0])
            # Sit the palm just off the near face. The old half-extent standoff
            # left the fingers above the box, so the close never caged it.
            face = 0.5 * float(abs(np.dot(extents, np.abs(approach))))
            standoff = max(0.02, min(0.04, 0.5 * face))
            palm_grasp = center - approach * standoff
            palm_pre = center - approach * (standoff + 0.06)
            for name, pre, close, prior in presets:
                T = wrist_from_palm(palm_grasp, approach, finger)
                # Stash the pregrasp palm by shifting translation along -approach in the wrist frame.
                score = prior
                if abs(approach[2]) < 0.4 and name == "pinch":
                    score += 0.6
                if approach[2] < -0.5 and name == "pinch":
                    score += 0.05
                if extents[2] > 0.08 and name == "power":
                    score += 0.25
                out.append(
                    GraspCandidate(
                        T_world_wrist=T,
                        q_hand_pregrasp=clamp_hand(pre),
                        q_hand_grasp=clamp_hand(close),
                        score=float(score),
                        arm_side=arm_side,
                        grasp_type=name,
                    )
                )
                # Keep the pregrasp offset available as a second candidate with lower score.
                T_pre = wrist_from_palm(palm_pre, approach, finger)
                out.append(
                    GraspCandidate(
                        T_world_wrist=T_pre,
                        q_hand_pregrasp=clamp_hand(pre),
                        q_hand_grasp=clamp_hand(close),
                        score=float(score - 0.15),
                        arm_side=arm_side,
                        grasp_type=name + "_pre",
                    )
                )
                if len(out) >= num_candidates:
                    out.sort(key=lambda c: c.score, reverse=True)
                    return out[:num_candidates]
        out.sort(key=lambda c: c.score, reverse=True)
        return out[:num_candidates]


def straddle_palm(center: np.ndarray, half_extents: np.ndarray, arm_side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Palm-site target, 1.5 cm off the minor horizontal face, pinch along that axis.

    The returned point is where ``right_palm`` / ``left_palm`` should be, not the wrist.
    """
    center = np.asarray(center, dtype=np.float64).reshape(3)
    half = np.asarray(half_extents, dtype=np.float64).reshape(3)
    axis = int(np.argmin(half[:2]))
    outward = np.zeros(3)
    # Right arm comes from -Y or -X. Left arm comes from +Y or +X.
    sign = -1.0 if arm_side == "right" else 1.0
    outward[axis] = sign
    palm = center + outward * (float(half[axis]) + 0.015)
    palm[2] = max(center[2], 1.08)
    inward = -outward
    tangent = np.array([0.0, 0.0, -0.15])
    tangent[1 - axis] = 1.0
    return palm, inward, tangent


def multi_yaw_side_candidates(center: np.ndarray, arm_side: str, num: int = 8) -> list[GraspCandidate]:
    """Eight yaw angles around Z, palm vertical, approach from outside the object."""
    center = np.asarray(center, dtype=np.float64).reshape(3)
    out = []
    for k in range(num):
        yaw = k * (2.0 * np.pi / num)
        outward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        inward = -outward
        palm = center + outward * 0.07
        palm[2] = max(center[2] + 0.06, 1.12)
        tangent = np.array([-outward[1], outward[0], -0.25])
        T = wrist_from_palm(palm, inward, tangent)
        # Right arm prefers approaches from -Y and -X (outward y or x negative).
        score = 1.0
        if arm_side == "right" and outward[1] < -0.2:
            score += 0.4
        if arm_side == "right" and outward[0] < -0.2:
            score += 0.3
        if arm_side == "left" and outward[1] > 0.2:
            score += 0.4
        out.append(
            GraspCandidate(
                T_world_wrist=T,
                q_hand_pregrasp=PINCH_PRE,
                q_hand_grasp=PINCH_CLOSE,
                score=score,
                arm_side=arm_side,
                grasp_type=f"side_yaw_{k}",
            )
        )
    out.sort(key=lambda c: c.score, reverse=True)
    return out

from src.common.registry import register_plugin

@register_plugin("grasp", "obb_multi_grasp")
class OBBMultiGrasp(OBBPresets):
    name = "obb_multi_grasp"

    def generate(self, perception, arm_side: str, num_candidates: int = 32):
        center = np.asarray(perception.obb_center, dtype=np.float64)
        yaw = multi_yaw_side_candidates(center, arm_side, num=8)
        base = super().generate(perception, arm_side, num_candidates=num_candidates)
        out = yaw + base
        out.sort(key=lambda c: c.score, reverse=True)
        return out[:num_candidates]
