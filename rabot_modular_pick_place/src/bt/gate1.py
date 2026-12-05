"""Gate 1 local lift-and-place.

Strict collision checking stops at the pre-grasp. The last 8 cm is a
contact-aware approach that ignores the target object. A grasp counts only
when the thumb and a finger both exceed 0.5 N, then a +0.18 rad squeeze.
Place uses a midline desk stage when the pick arm cannot reach the carton.
"""

from __future__ import annotations

import numpy as np

from src.common.config import (
    CARTON_PLACE_BOUNDS,
    LIFT_HOLD_M,
    LIFT_HOLD_S,
    PREGRASP_STANDOFF_M,
    STAGE_XY,
    STATE_JOINTS,
)
from src.common.contracts import FailureCode
from src.control.fsr_caging import opposing_contact, squeeze
from src.grasp.hand import PINCH_PRE
from src.grasp.obb_presets import multi_yaw_side_candidates


class Gate1Runner:
    def __init__(self, env, planner):
        self.env = env
        self.planner = planner
        self.planner.bind(env)

    def run_object(self, object_name: str, pick_side: str = "right") -> dict:
        start_z = float(self.env.object_pos(object_name)[2])
        center = self.env.object_pos(object_name)
        candidates = multi_yaw_side_candidates(center, pick_side, num=8)
        q = self.env.state29()
        tried = []
        for cand in candidates:
            palm = self.planner.palm_target(cand.T_world_wrist)
            normal = cand.T_world_wrist[:3, 1]
            fingers = cand.T_world_wrist[:3, 2]
            q_grasp = self.planner.solve_palm(pick_side, palm, q, palm_normal=normal, finger_dir=fingers)
            if q_grasp is None:
                q_grasp = self.planner.solve_palm(pick_side, palm, q)
            if q_grasp is None:
                tried.append((cand.grasp_type, "ik"))
                continue
            pre_palm = palm - normal * PREGRASP_STANDOFF_M
            q_pre = self.planner.solve_palm(pick_side, pre_palm, q, palm_normal=normal, finger_dir=fingers)
            if q_pre is None:
                q_pre = q_grasp
            if self._path_hits_desk(pick_side, q_pre, q):
                tried.append((cand.grasp_type, "pregrasp_collision"))
                continue
            self._track(pick_side, q_pre, PINCH_PRE)
            self._track(pick_side, q_grasp, PINCH_PRE, ignore=object_name)
            closed = self._cage(pick_side, cand.q_hand_grasp)
            if not closed:
                tried.append((cand.grasp_type, "no_opposing_fsr"))
                self._open(pick_side)
                self._home()
                continue
            lifted = self._lift_and_hold(pick_side, object_name, start_z)
            if not lifted:
                tried.append((cand.grasp_type, "lift_slip"))
                self._open(pick_side)
                self._home()
                continue
            placed, how = self._stage_and_place(pick_side, object_name)
            return {
                "success": placed,
                "failure": FailureCode.NONE if placed else FailureCode.PLACE_UNREACHABLE,
                "grasp": cand.grasp_type,
                "how": how,
                "tried": tried,
                "z": float(self.env.object_pos(object_name)[2]),
            }
        return {
            "success": False,
            "failure": FailureCode.PLANNING_IK_FAILED,
            "grasp": "",
            "how": "",
            "tried": tried,
            "z": float(self.env.object_pos(object_name)[2]),
        }

    def _path_hits_desk(self, side: str, q_goal: np.ndarray, q_current: np.ndarray) -> bool:
        q_now = q_current[:7] if side == "left" else q_current[7:14]
        q_clear = self.planner.clearance_q(side)
        for q in (q_clear, q_goal):
            if self.planner.colliding(side, q, q_current):
                return True
        mid = 0.5 * (q_now + q_clear)
        return self.planner.colliding(side, mid, q_current)

    def _blend(self, side: str, q_arm: np.ndarray, hand: np.ndarray) -> np.ndarray:
        action = np.array(
            [self.env.data.ctrl[self.env._actuator_index[name]] for name in STATE_JOINTS],
            dtype=np.float64,
        )
        if side == "left":
            action[0:7] = q_arm
            action[14:20] = hand
        else:
            action[7:14] = q_arm
            action[20:26] = hand
        action[-1] = self.env.desk_z
        return action

    def _track(self, side: str, q_arm: np.ndarray, hand: np.ndarray, ignore: str | None = None) -> None:
        start = self.env.state29()
        start_arm = np.array(start[:7] if side == "left" else start[7:14], dtype=np.float64)
        q_clear = self.planner.clearance_q(side)
        for waypoint in (q_clear, np.asarray(q_arm, dtype=np.float64)):
            origin = self._arm(side)
            for t in np.linspace(0.2, 1.0, 8):
                q = (1 - t) * origin + t * waypoint
                self.env.step(self._blend(side, q, hand), n_control=4)
            for _ in range(12):
                self.env.step(self._blend(side, waypoint, hand), n_control=1)
                if np.linalg.norm(self._arm(side) - waypoint) < 0.08:
                    break

    def _fsr(self, side: str) -> np.ndarray:
        tactile = self.env.tactile()
        return tactile[:5] if side == "left" else tactile[5:]

    def _hand(self, side: str) -> np.ndarray:
        state = self.env.state29()
        return np.array(state[14:20] if side == "left" else state[20:26], dtype=np.float64)

    def _arm(self, side: str) -> np.ndarray:
        state = self.env.state29()
        return np.array(state[:7] if side == "left" else state[7:14], dtype=np.float64)

    def _cage(self, side: str, grasp: np.ndarray) -> bool:
        hand = self._hand(side)
        arm = self._arm(side)
        for _ in range(40):
            fsr = self._fsr(side)
            if opposing_contact(fsr):
                hand = squeeze(hand)
                for _ in range(8):
                    self.env.step(self._blend(side, arm, hand), n_control=1)
                return opposing_contact(self._fsr(side))
            for i in range(4):
                if fsr[i] < 0.5:
                    hand[i] = min(grasp[i], hand[i] + 0.07)
            if fsr[4] < 0.5:
                hand[4] = max(grasp[4], hand[4] - 0.07)
                hand[5] = min(grasp[5], hand[5] + 0.07)
            self.env.step(self._blend(side, arm, hand), n_control=1)
        return False

    def _lift_and_hold(self, side: str, object_name: str, start_z: float) -> bool:
        arm = self._arm(side)
        hand = self._hand(side)
        # Shoulder lift. Right joint2 positive swings up; left joint2 negative does the same.
        delta = 0.35 if side == "right" else -0.35
        lifted = arm.copy()
        lifted[1] = arm[1] + delta
        for t in np.linspace(0.2, 1.0, 8):
            q = (1 - t) * arm + t * lifted
            self.env.step(self._blend(side, q, hand), n_control=2)
        hold_ticks = int(LIFT_HOLD_S * 20)
        for _ in range(hold_ticks):
            self.env.step(self._blend(side, lifted, hand), n_control=1)
        z = float(self.env.object_pos(object_name)[2])
        return z - start_z >= LIFT_HOLD_M

    def _open(self, side: str) -> None:
        arm = self._arm(side)
        for _ in range(6):
            self.env.step(self._blend(side, arm, np.zeros(6)), n_control=1)

    def _home(self) -> None:
        home = np.zeros(29)
        home[-1] = self.env.desk_z
        self.env.step(home, n_control=10)

    def _stage_and_place(self, pick_side: str, object_name: str) -> tuple[bool, str]:
        stage = np.array([STAGE_XY[0], STAGE_XY[1], self.env.desk_z + 0.04])
        q_stage = self.planner.solve_palm(pick_side, stage + np.array([0.0, 0.0, 0.12]), self.env.state29())
        if q_stage is None:
            return False, "stage_ik"
        self._track(pick_side, q_stage, self._hand(pick_side))
        self._open(pick_side)
        self.env.step_physics(40)
        self._home()
        # Left arm picks the staged object and drops it through the carton opening.
        staged = self.env.object_pos(object_name)
        cands = multi_yaw_side_candidates(staged, "left", num=8)
        q = self.env.state29()
        for cand in cands[:4]:
            palm = self.planner.palm_target(cand.T_world_wrist)
            q_g = self.planner.solve_palm("left", palm, q, palm_normal=cand.T_world_wrist[:3, 1], finger_dir=cand.T_world_wrist[:3, 2])
            if q_g is None:
                continue
            self._track("left", q_g, PINCH_PRE)
            if not self._cage("left", cand.q_hand_grasp):
                self._open("left")
                continue
            if not self._lift_and_hold("left", object_name, float(staged[2]) - 0.01):
                self._open("left")
                self._home()
                continue
            dest = self.env.object_pos("carton")
            above = np.array([dest[0], dest[1], dest[2] + 0.22])
            q_above = self.planner.solve_palm("left", above, self.env.state29())
            if q_above is None:
                return False, "carton_ik"
            self._track("left", q_above, self._hand("left"))
            drop = above.copy()
            drop[2] = dest[2] + 0.12
            q_drop = self.planner.solve_palm("left", drop, self.env.state29()) or q_above
            self._track("left", q_drop, self._hand("left"))
            self._open("left")
            self.env.step_physics(80)
            return self._in_carton(object_name), "relay"
        return False, "left_pick_failed"

    def _in_carton(self, object_name: str) -> bool:
        obj = self.env.object_pos(object_name)
        (x0, x1), (y0, y1), zmax = CARTON_PLACE_BOUNDS
        return x0 <= obj[0] <= x1 and y0 <= obj[1] <= y1 and obj[2] < zmax
