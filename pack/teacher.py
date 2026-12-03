"""Scripted IK teacher. Plans on scratch data and sends only actuator targets."""

import mujoco
import numpy as np

from pack.interfaces import ActionPolicy, action_from_arms
from pack.scene import load_ik, measured_arm

CLOSE = 1.0
OPEN = 0.0
BRACE = 0.25


class ScriptedIkPolicy(ActionPolicy):
    name = "scripted-ik"
    uses_privileged = True

    def __init__(self, model):
        self.model = model
        self.ik = load_ik()
        self.segments = []
        self.tick = 0
        self.index = 0
        self.error = ""

    def reset(self, task, selection):
        self.tick = 0
        self.index = 0
        self.error = ""
        self.segments = []
        if selection.target_id not in ("cube", "cylinder"):
            self.error = "no selected target"
            self.segments = [_hold(self.model, task["home"], "no-target", 0.2)]
            return
        self.segments = plan(self.model, self.ik, task, selection.target_id)
        self.ik_error_m = task.get("ik_error_m", {})

    def act(self, obs, selection):
        if self.index >= len(self.segments):
            last = self.segments[-1]
            return action_from_arms(last["left"], last["right"], last["lg"], last["rg"], "done")
        segment = self.segments[self.index]
        self.tick += 1
        if self.tick >= segment["ticks"]:
            self.index += 1
            self.tick = 0
        return action_from_arms(segment["left"], segment["right"], segment["lg"], segment["rg"], segment["phase"])

    def done(self):
        return self.index >= len(self.segments)


def plan(model, ik, task, target_id):
    home_l, home_r = task["home"]
    del home_l, home_r
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = task["qpos"]
    mujoco.mj_forward(model, scratch)
    offset = _finger_offset(model, scratch, ik, "right")
    item = scratch.body("geo_cube" if target_id == "cube" else "geo_cylinder").xpos.copy()
    carton = scratch.body("carton").xpos.copy()
    brace_q, brace_err = _best_brace(model, scratch, ik, carton)
    grasp_palm = item + np.array([0, 0, 0.02]) - offset
    above = grasp_palm + np.array([0, 0, 0.08])
    carry = np.array([carton[0], carton[1], carton[2] + 0.22]) - offset
    place = np.array([carton[0], carton[1], carton[2] + 0.07]) - offset
    retreat = above + np.array([-0.05, -0.04, 0.04])

    right_above, above_err = _solve(model, scratch, ik, "right", above)
    right_grasp, grasp_err = _solve(model, scratch, ik, "right", grasp_palm)
    right_carry, carry_err = _solve(model, scratch, ik, "right", carry)
    right_place, place_err = _solve(model, scratch, ik, "right", place)
    right_retreat, _ = _solve(model, scratch, ik, "right", retreat)
    lift_l, _ = _solve(model, scratch, ik, "left", carton + np.array([-0.08, 0.02, 0.18]))
    task["ik_error_m"] = {
        "brace": brace_err, "above": above_err, "grasp": grasp_err,
        "carry": carry_err, "place": place_err,
    }
    return [
        _seg(lift_l, right_above, OPEN, OPEN, "lift", 1.2),
        _seg(brace_q, right_above, BRACE, OPEN, "brace", 1.2),
        _seg(brace_q, right_grasp, BRACE, OPEN, "descend", 1.0),
        _seg(brace_q, right_grasp, BRACE, CLOSE, "close", 0.7),
        _seg(brace_q, right_carry, BRACE, CLOSE, "carry", 1.4),
        _seg(brace_q, right_place, BRACE, CLOSE, "lower", 1.0),
        _seg(brace_q, right_place, BRACE, OPEN, "release", 0.6),
        _seg(lift_l, right_retreat, OPEN, OPEN, "retreat", 1.2),
        _seg(lift_l, right_retreat, OPEN, OPEN, "settle", 1.2),
    ]


def home_arms(model, data):
    return measured_arm(model, data, "left"), measured_arm(model, data, "right")


def _hold(model, home, phase, seconds):
    left, right = home
    return _seg(left, right, OPEN, OPEN, phase, seconds)


def _seg(left, right, left_grasp, right_grasp, phase, seconds, rate=25):
    return {
        "left": np.asarray(left, dtype=float),
        "right": np.asarray(right, dtype=float),
        "lg": left_grasp,
        "rg": right_grasp,
        "phase": phase,
        "ticks": max(1, int(seconds * rate)),
    }


def _solve(model, scratch, ik, side, target):
    q, err, _ang = ik(model, scratch, side, np.asarray(target, dtype=float), starts=4, iters=180, seed=1)
    return q, float(err)


def _best_brace(model, scratch, ik, carton):
    candidates = [
        carton + np.array([-0.17, 0.00, 0.08]),
        carton + np.array([-0.14, 0.06, 0.09]),
        carton + np.array([-0.08, 0.12, 0.10]),
        carton + np.array([0.00, 0.15, 0.10]),
    ]
    best = None
    for target in candidates:
        q, err = _solve(model, scratch, ik, "left", target)
        if best is None or err < best[0]:
            best = (err, q)
    return best[1], best[0]


def _finger_offset(model, scratch, ik, side):
    target = scratch.site(f"{side}_palm").xpos + np.array([0.05, -0.05, 0.08])
    _solve(model, scratch, ik, side, target)
    palm = scratch.site(f"{side}_palm").xpos.copy()
    tips = []
    for i in range(model.ngeom):
        name = model.geom(i).name
        if name.startswith(f"{side}_") and name.endswith(("coll_2", "hull_mesh_2")):
            tips.append(scratch.geom(i).xpos.copy())
    if not tips:
        return np.array([0.07, 0.02, -0.01])
    return np.mean(tips, axis=0) - palm


def home_arms(model, data):
    return measured_arm(model, data, "left"), measured_arm(model, data, "right")
