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
    grasp_palm = item + np.array([0, 0, 0.01]) - 0.5 * offset
    side_palm = item + np.array([0, -0.10, 0.16]) - 0.5 * offset
    up_palm = item + np.array([0, -0.02, 0.16]) - 0.5 * offset
    # The old cube sat 2 cm outside the carton wall. The hand hit that wall
    # before the fingers could close. The carry also cannot jump to a new IK
    # branch: that twist drops the cube. Continue from the grasp solution.
    clear_r = np.array([-0.22, item[1], 1.30])
    clear_l = np.array([-0.22, 0.22, 1.30])
    over = np.array([carton[0], carton[1], 1.32])

    right_clear, clear_err = _solve(model, scratch, ik, "right", clear_r)
    left_clear, left_clear_err = _solve(model, scratch, ik, "left", clear_l)
    brace_q, brace_err = _solve(model, scratch, ik, "left", carton + np.array([0.0, 0.13, 0.06]))
    right_side, side_err = _solve(model, scratch, ik, "right", side_palm)
    right_grasp, grasp_err = _solve(model, scratch, ik, "right", grasp_palm)
    right_up, up_err = _solve(model, scratch, ik, "right", up_palm)
    hops = []
    q = right_up
    start = item + np.array([0, -0.02, 0.20])
    hop_err = 0.0
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        q, err = _continue(model, scratch, "right", (1 - frac) * start + frac * over, q)
        hops.append(q)
        hop_err = max(hop_err, err)
    task["ik_error_m"] = {
        "clear": clear_err, "left_clear": left_clear_err, "brace": brace_err,
        "side": side_err, "grasp": grasp_err, "up": up_err, "hop": hop_err,
    }
    segments = [
        _seg(left_clear, right_clear, OPEN, OPEN, "clear", 1.4),
        _seg(left_clear, right_side, OPEN, OPEN, "approach", 1.4),
        _seg(left_clear, right_grasp, OPEN, OPEN, "descend", 1.2),
        _seg(left_clear, right_grasp, OPEN, CLOSE, "close", 1.0),
        _seg(left_clear, right_up, OPEN, CLOSE, "lift", 1.4),
    ]
    for hop in hops:
        segments.append(_seg(left_clear, hop, OPEN, CLOSE, "carry", 0.9))
    segments.extend([
        _seg(left_clear, hops[-1], OPEN, OPEN, "release", 0.8),
        _seg(left_clear, hops[-1], OPEN, OPEN, "settle", 1.0),
        _seg(brace_q, hops[-1], BRACE, OPEN, "brace", 1.2),
        _seg(brace_q, right_clear, OPEN, OPEN, "retreat", 1.6),
    ])
    return segments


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


def _continue(model, scratch, side, target, q0, iters=50):
    """Move the palm toward target without jumping to a new arm configuration."""
    joints = [model.joint(f"openarm_{side}_joint{k}").id for k in range(1, 8)]
    qadr = [model.jnt_qposadr[j] for j in joints]
    dadr = [model.jnt_dofadr[j] for j in joints]
    lo, hi = model.jnt_range[joints, 0], model.jnt_range[joints, 1]
    sid = model.site(f"{side}_palm").id
    q = np.clip(np.asarray(q0, dtype=float), lo, hi)
    jp = np.zeros((3, model.nv))
    jr = np.zeros((3, model.nv))
    for _ in range(iters):
        scratch.qpos[qadr] = q
        mujoco.mj_kinematics(model, scratch)
        err = np.asarray(target, dtype=float) - scratch.site_xpos[sid]
        if np.linalg.norm(err) < 0.006:
            break
        mujoco.mj_jacSite(model, scratch, jp, jr, sid)
        jac = jp[:, dadr]
        step = jac.T @ np.linalg.solve(jac @ jac.T + 2e-2 * np.eye(3), err)
        q = np.clip(q + np.clip(step, -0.06, 0.06), lo, hi)
    scratch.qpos[qadr] = q
    mujoco.mj_kinematics(model, scratch)
    return q, float(np.linalg.norm(np.asarray(target, dtype=float) - scratch.site_xpos[sid]))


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
