"""Adaptive expert. Replans on milestones and on the three mid-subtask events.

Recording starts only when the arm, head, or desk begins the executed motion,
and stops immediately after release. Perception and grasp generation are not recorded.
"""

from __future__ import annotations

import numpy as np

from src.common.config import (
    CARTON_BODY,
    DESK_ADJUST_STEP,
    DESK_RANGE,
    DESK_RETRACT_MARGIN,
    FSR_CONTACT_N,
    FSR_HOLD_N,
    HANDOFF_XY,
    HANDOFF_Z_ABOVE,
    OBJECT_BODIES,
    RETRY_BUDGET,
)
from src.common.contracts import ExecutionReport, FailureCode, GraspCandidate, Subtask
from src.grasp.hand import clamp_hand
from src.planning.arm_router import ArmRouter
from src.sim.active_camera import ActiveCamera


def prompt_to_body(prompt: str) -> str:
    text = prompt.lower()
    if any(k in text for k in ("carton", "cardboard")):
        return CARTON_BODY
    if any(k in text for k in ("bottle", "cylinder", "red")):
        return "item_bottle"
    if any(k in text for k in ("pouch", "bag", "grey", "gray")):
        return "item_pouch"
    if any(k in text for k in ("box", "cube", "blue")):
        return "item_box"
    return "item_box"


class BehaviorTree:
    def __init__(self, env, perception, grasp, planner, recorder=None):
        self.env = env
        self.perception = perception
        self.grasp = grasp
        self.planner = planner
        self.recorder = recorder
        self.camera = ActiveCamera(env)
        self.router = ArmRouter()
        self.planner.bind(env)
        self.retries = {code: 0 for code in RETRY_BUDGET}

    def run(self, subtask: Subtask) -> ExecutionReport:
        self.retries = {code: 0 for code in RETRY_BUDGET}
        try:
            return self._run(subtask)
        except Exception as exc:  # execution bug, not a silent success
            return self._report(subtask, False, FailureCode.TIMEOUT, notes=f"{type(exc).__name__}: {exc}")

    def _run(self, subtask: Subtask) -> ExecutionReport:
        obj_name = prompt_to_body(subtask.object_prompt)
        dest_name = prompt_to_body(subtask.destination_prompt)
        self._park()
        frames = self.camera.scan_desk()
        perceived = self.perception.perceive(frames, subtask.object_prompt, self.env.desk_z)
        if len(perceived.points_world) == 0:
            return self._recover_perception(subtask, frames)
        centroid = perceived.centroid.copy()
        if np.linalg.norm(centroid - self.env.object_pos(obj_name)) > 0.08:
            # Active look-at and one more capture before giving up on the mask.
            self.camera.look_at(centroid)
            frames = [self.env.capture_frame()]
            perceived = self.perception.perceive(frames, subtask.object_prompt, self.env.desk_z)
            if len(perceived.points_world) == 0:
                return self._report(subtask, False, FailureCode.PERCEPTION_EMPTY_MASK, notes="empty after look-at")
            centroid = perceived.centroid.copy()
        side = self.router.select(centroid, subtask.preferred_arm)
        if side == "auto":
            side = "left" if centroid[1] >= 0 else "right"
        candidates = self.grasp.generate(perceived, side, num_candidates=16)
        if not candidates:
            return self._report(subtask, False, FailureCode.GRASP_NO_CANDIDATES)
        self.planner.update_world(self.env.desk_z, [])
        feasible = self.planner.filter_ik_batch(candidates, self.env.state29())
        if not feasible:
            other = "left" if side == "right" else "right"
            other_cands = self.grasp.generate(perceived, other, num_candidates=12)
            feasible = self.planner.filter_ik_batch(other_cands, self.env.state29())
            if feasible:
                side = other
            else:
                adjusted = self._desk_adjust(subtask,  DESK_ADJUST_STEP)
                if not adjusted:
                    return self._report(subtask, False, FailureCode.PLANNING_IK_FAILED, arm_side=side)
                return self._run(subtask)
        cand, q_goal = feasible[0]
        dest = self.env.object_pos(dest_name)
        place_palm = np.array([dest[0], dest[1], self.env.desk_z + 0.22])
        place_side = side
        place_q = self.planner.solve_palm(side, place_palm, self._command_state(side, q_goal, cand.q_hand_grasp))
        if place_q is None:
            place_side = "left" if side == "right" else "right"
            place_q = self.planner.solve_palm(place_side, place_palm, self.env.state29())
        if place_q is None:
            if not self._desk_adjust(subtask, DESK_ADJUST_STEP):
                return self._report(subtask, False, FailureCode.PLANNING_IK_FAILED, arm_side=side, notes="place unreachable")
            return self._run(subtask)
        last = (False, FailureCode.GRASP_NO_CANDIDATES, "no candidate ran")
        for cand, q_goal in feasible[:3]:
            self._start_recording(subtask)
            ok, code, notes = self._execute(obj_name, dest_name, side, place_side, cand, q_goal, place_palm, place_q)
            self._stop_recording(ok, code)
            last = (ok, code, notes)
            if ok or code not in (FailureCode.GRASP_NO_FSR_CONTACT, FailureCode.LIFT_OBJECT_SLIPPED, FailureCode.PLANNING_COLLISION):
                break
            self._park()
        return self._report(subtask, last[0], last[1], arm_side=side if place_side == side else f"{side}->{place_side}", notes=last[2])

    def _execute(self, obj_name, dest_name, pick_side, place_side, cand: GraspCandidate, q_goal, place_palm, place_q):
        pre = clamp_hand(cand.q_hand_pregrasp)
        close = clamp_hand(cand.q_hand_grasp)
        approach = self.planner.plan_to_pose(pick_side, cand.T_world_wrist, self.env.state29(), linear=True)
        if not approach.success:
            return False, approach.failure_code, "approach plan rejected"
        if not self._track_traj(pick_side, approach.q_traj, pre):
            return False, FailureCode.PLANNING_COLLISION, "pregrasp track failed"
        if not self._close_until_fsr(pick_side, close):
            return False, FailureCode.GRASP_NO_FSR_CONTACT, "no FSR at close"
        before = self.env.object_pos(obj_name).copy()
        if not self._lift(pick_side, 0.10):
            return False, FailureCode.LIFT_OBJECT_SLIPPED, "lift track failed"
        after = self.env.object_pos(obj_name)
        held = float(np.max(self._fsr(pick_side))) >= FSR_HOLD_N and after[2] > before[2] + 0.02
        if not held:
            return False, FailureCode.LIFT_OBJECT_SLIPPED, f"object z {before[2]:.3f}->{after[2]:.3f}"
        if place_side != pick_side:
            if not self._handoff(pick_side, place_side, obj_name):
                return False, FailureCode.LIFT_OBJECT_SLIPPED, "handoff failed"
            carry_side = place_side
        else:
            carry_side = pick_side
        if not self._track_arm(carry_side, place_q, self._hand_hold(carry_side)):
            return False, FailureCode.PLANNING_COLLISION, "transport failed"
        self._open_hand(carry_side)
        self.env.step_physics(80)
        if self._in_carton(obj_name, dest_name):
            return True, FailureCode.NONE, "placed"
        return False, FailureCode.TIMEOUT, "released outside carton"

    def _track_traj(self, side: str, q_traj: np.ndarray, hand: np.ndarray) -> bool:
        if len(q_traj) == 0:
            return False
        step = max(1, len(q_traj) // 10)
        for q in q_traj[::step]:
            action = self._blend(side, q, hand)
            self._record(action)
            self.env.step(action, n_control=2)
        action = self._blend(side, q_traj[-1], hand)
        self._record(action)
        self.env.step(action, n_control=4)
        return True

    def _handoff(self, hold_side: str, take_side: str, obj_name: str) -> bool:
        palm = np.array([HANDOFF_XY[0], HANDOFF_XY[1], self.env.desk_z + HANDOFF_Z_ABOVE])
        q_hold = self.planner.solve_palm(hold_side, palm, self.env.state29())
        q_take = self.planner.solve_palm(take_side, palm + np.array([0.0, 0.04 if take_side == "left" else -0.04, 0.0]), self.env.state29())
        if q_hold is None or q_take is None:
            return False
        if not self._track_arm(hold_side, q_hold, self._hand_hold(hold_side)):
            return False
        if not self._track_arm(take_side, q_take, clamp_hand([0.2, 0.2, 0.2, 0.15, -0.3, 0.3])):
            return False
        if not self._close_until_fsr(take_side, clamp_hand([1.2, 1.2, 1.0, 0.8, -0.9, 1.1])):
            return False
        self._open_hand(hold_side)
        return float(np.max(self._fsr(take_side))) >= FSR_HOLD_N

    def _track_arm(self, side: str, q_arm: np.ndarray, hand: np.ndarray, ticks_per: int = 3) -> bool:
        start = self._arm_q(side)
        for t in np.linspace(0.15, 1.0, 8):
            q = (1 - t) * start + t * q_arm
            action = self._blend(side, q, hand)
            self._record(action)
            self.env.step(action, n_control=ticks_per)
        return True

    def _lift(self, side: str, height: float) -> bool:
        palm = self.env.site_pos(f"{side}_palm")
        target = palm + np.array([0.0, 0.0, height])
        q = self.planner.solve_palm(side, target, self.env.state29())
        if q is None:
            q = self._arm_q(side).copy()
            q[1] = np.clip(q[1] + (0.25 if side == "right" else -0.25), *self._j2_limit(side))
        return self._track_arm(side, q, self._hand_hold(side))

    def _close_until_fsr(self, side: str, grasp: np.ndarray, ticks: int = 30) -> bool:
        hand = self._hand_of(side)
        for _ in range(ticks):
            fsr = self._fsr(side)
            for i in range(4):
                if fsr[i] < FSR_CONTACT_N:
                    hand[i] = min(grasp[i], hand[i] + 0.06)
            if fsr[4] < FSR_CONTACT_N:
                hand[4] = max(grasp[4], hand[4] - 0.06)
                hand[5] = min(grasp[5], hand[5] + 0.06)
            hand = clamp_hand(hand)
            action = self._blend(side, self._arm_q(side), hand)
            self._record(action)
            self.env.step(action, n_control=1)
            if float(np.max(self._fsr(side))) >= FSR_CONTACT_N:
                return True
        return float(np.max(self._fsr(side))) >= FSR_CONTACT_N

    def _open_hand(self, side: str) -> None:
        hand = np.zeros(6)
        action = self._blend(side, self._arm_q(side), hand)
        for _ in range(8):
            self._record(action)
            self.env.step(action, n_control=1)

    def _desk_adjust(self, subtask: Subtask, delta: float) -> bool:
        key = "PLANNING_IK_FAILED"
        if self.retries[key] >= RETRY_BUDGET[key]:
            return False
        self.retries[key] += 1
        target = float(np.clip(self.env.desk_z + delta, *DESK_RANGE))
        if abs(target - self.env.desk_z) < 1e-3:
            return False
        self._park()
        hold = self.env.state29().astype(np.float64)
        # Arms are at the park pose, above the desk sweep, before the ramp.
        if self.env.site_pos("left_palm")[2] < max(self.env.desk_z, target) + DESK_RETRACT_MARGIN:
            return False
        self.env.ramp_desk(target, hold_arms=hold)
        self.planner.update_world(self.env.desk_z, [])
        return True

    def _park(self) -> None:
        home = np.zeros(29)
        home[-1] = self.env.desk_z
        action = home
        self.env.step(action, n_control=8)

    def _recover_perception(self, subtask, frames) -> ExecutionReport:
        if self.retries["PERCEPTION_EMPTY_MASK"] >= RETRY_BUDGET["PERCEPTION_EMPTY_MASK"]:
            return self._report(subtask, False, FailureCode.PERCEPTION_EMPTY_MASK)
        self.retries["PERCEPTION_EMPTY_MASK"] += 1
        pan = float(self.env.state29()[-3])
        self.camera.set_pan_tilt(pan + 0.25, self.env.state29()[-2])
        return self._run(subtask)

    def _in_carton(self, obj_name: str, dest_name: str) -> bool:
        obj = self.env.object_pos(obj_name)
        dest = self.env.object_pos(dest_name)
        return abs(obj[0] - dest[0]) < 0.13 and abs(obj[1] - dest[1]) < 0.09 and obj[2] < dest[2] + 0.16

    def _fsr(self, side: str) -> np.ndarray:
        tactile = self.env.tactile()
        return tactile[:5] if side == "left" else tactile[5:]

    def _arm_q(self, side: str) -> np.ndarray:
        state = self.env.state29()
        return np.array(state[:7] if side == "left" else state[7:14], dtype=np.float64)

    def _hand_of(self, side: str) -> np.ndarray:
        state = self.env.state29()
        return np.array(state[14:20] if side == "left" else state[20:26], dtype=np.float64)

    def _hand_hold(self, side: str) -> np.ndarray:
        return self._hand_of(side)

    def _command_state(self, side: str, q_arm: np.ndarray, hand: np.ndarray) -> np.ndarray:
        return self._blend(side, q_arm, hand)

    def _blend(self, side: str, q_arm: np.ndarray, hand: np.ndarray) -> np.ndarray:
        action = np.array([self.env.data.ctrl[self.env._actuator_index[name]] for name in __import__("src.common.config", fromlist=["STATE_JOINTS"]).STATE_JOINTS], dtype=np.float64)
        # ctrl was initialized from qpos; keep the inactive arm and desk where they are commanded.
        if side == "left":
            action[0:7] = q_arm
            action[14:20] = hand
        else:
            action[7:14] = q_arm
            action[20:26] = hand
        action[-1] = self.env.desk_z
        return action

    def _j2_limit(self, side: str):
        from src.common.config import ARM_LIMITS
        return ARM_LIMITS[side][1]

    def _start_recording(self, subtask: Subtask) -> None:
        if self.recorder is None:
            return
        self.recorder.start_episode(
            f"pack the {subtask.object_prompt} into the {subtask.destination_prompt}",
            {"subtask_id": subtask.id, "is_dagger_recovery": False},
        )

    def _record(self, action: np.ndarray) -> None:
        if self.recorder is None or not getattr(self.recorder, "_recording", False):
            return
        if getattr(self.recorder, "_paused", False):
            return
        obs = self.env.get_observation(render=False)
        self.recorder.record_step(obs, action)

    def _stop_recording(self, success: bool, code: FailureCode) -> None:
        if self.recorder is None or not getattr(self.recorder, "_recording", False):
            return
        self.recorder.finish_episode(success, code)

    def _report(self, subtask: Subtask, success: bool, code: FailureCode, arm_side: str = "", notes: str = "") -> ExecutionReport:
        return ExecutionReport(
            subtask_id=subtask.id,
            success=success,
            failure_code=code,
            object_prompt=subtask.object_prompt,
            destination_prompt=subtask.destination_prompt,
            arm_side=arm_side,
            notes=notes,
        )
