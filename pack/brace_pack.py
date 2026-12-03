"""Carry the cube into the carton. One carton, one cube. Arms start above the desk."""

import json

import mujoco
import numpy as np

from pack.interfaces import action_from_arms
from pack.scene import apply_action, arm_ids, hand_ids, load_geometry, load_ik, measured_arm
from pack.teacher import _continue, home_arms, plan

DESK = 1.051
CLOSED = np.array([1.15, 1.15, 1.15, 1.15, -1.05, 0.85])


def load_clean(seed):
    rng = np.random.default_rng(seed)
    model, data = load_geometry()
    for name in ("geo_cylinder_free", "item_box_free", "item_bottle_free", "item_pouch_free"):
        _park(model, data, name)
    cube = np.array([0.0, -0.35, 1.081])
    carton = np.array([0.05, -0.005, 1.052])
    cube[0] += rng.uniform(-0.01, 0.01)
    cube[1] += rng.uniform(-0.01, 0.0)
    carton[0] += rng.uniform(-0.01, 0.01)
    carton[1] += rng.uniform(0.0, 0.01)
    _move(model, data, "geo_cube_free", cube)
    _move(model, data, "carton_free", carton)
    return model, data


def trial(seed):
    model, data = load_clean(seed)
    ik = load_ik()
    task = {"home": home_arms(model, data), "qpos": data.qpos.copy()}
    segs = plan(model, ik, task, "cube")
    return run_motion(model, data, ik, segs)


def run_motion(model, data, ik, segs, on_step=None):
    """Brace first, then carry the cube down into the carton. Motion is blended, not jumped."""
    _snap_clear(model, data, segs[0])
    clear, low = _hand_clear(model, data)
    gap = float(np.linalg.norm(data.body("geo_cube").xpos[:2] - data.body("carton").xpos[:2]))
    outside = gap >= 0.18 and not _inside(model, data)
    carton0 = data.body("carton").xpos.copy()
    z0 = float(data.body("geo_cube").xpos[2])
    hold, braced = _brace_hold(model, data, ik, carton0, on_step)
    for seg in segs[1:]:
        if seg["phase"] in ("release", "settle", "brace", "retreat"):
            break
        _glide(model, data, "right", seg["right"], max(seg["ticks"] * 0.04, 1.2), hold, on_step)
        if seg["phase"] == "close":
            _fingers_glide(model, data, 0.0, 1.0, 1.2, hold, on_step)
        elif seg["rg"] > 0.5:
            _set_fingers(model, data, CLOSED)
    lifted = data.body("geo_cube").xpos[2] > z0 + 0.03 and _touching(model, data, "right_", "geo_cube")
    drop = _set_down(model, data, hold, on_step) if lifted else 9.0
    rel = data.body("geo_cube").xpos - data.body("carton").xpos
    inside = abs(rel[0]) < 0.10 and abs(rel[1]) < 0.08 and 0.0 < rel[2] < 0.09
    shift = float(np.linalg.norm(data.body("carton").xpos[:2] - carton0[:2]))
    return {
        "hands_clear": bool(clear),
        "lowest_hand_z": low,
        "gap_m": round(gap, 3),
        "started_outside": bool(outside),
        "lifted": bool(lifted),
        "braced": bool(braced),
        "inside": bool(inside),
        "drop_cm": round(drop * 100, 1),
        "carton_shift_cm": round(shift * 100, 1),
        "pass": bool(clear and outside and lifted and braced and inside and shift < 0.03 and abs(drop) < 0.02),
    }


def _smooth(s):
    return s * s * (3.0 - 2.0 * s)


def _glide(model, data, side, target, seconds, hold, on_step):
    start = measured_arm(model, data, side)
    target = np.asarray(target, float)
    n = max(1, int(seconds / model.opt.timestep))
    for i in range(n):
        q = (1.0 - _smooth((i + 1) / n)) * start + _smooth((i + 1) / n) * target
        _set_arm(model, data, side, q)
        if hold is not None:
            _set_arm(model, data, "left", hold)
        mujoco.mj_step(model, data)
        if on_step:
            on_step()


def _fingers_glide(model, data, a, b, seconds, hold, on_step):
    n = max(1, int(seconds / model.opt.timestep))
    for i in range(n):
        pose = (1.0 - _smooth((i + 1) / n)) * (a * CLOSED) + _smooth((i + 1) / n) * (b * CLOSED)
        _set_fingers(model, data, pose)
        if hold is not None:
            _set_arm(model, data, "left", hold)
        mujoco.mj_step(model, data)
        if on_step:
            on_step()


def _brace_hold(model, data, ik, carton, on_step):
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    mujoco.mj_forward(model, scratch)
    aim = (np.array([0.0, -0.7, -0.7]), np.array([1.0, 0.0, 0.0]))
    q, err, _ = ik(model, scratch, "left", carton + np.array([0.0, 0.14, 0.08]), aim=aim, starts=4, iters=60, seed=1)
    if err > 0.03:
        return measured_arm(model, data, "left"), False
    start = measured_arm(model, data, "left")
    target = np.asarray(q, float)
    n = max(1, int(2.8 / model.opt.timestep))
    hit = False
    for i in range(n):
        blend = _smooth((i + 1) / n)
        _set_arm(model, data, "left", (1.0 - blend) * start + blend * target)
        mujoco.mj_step(model, data)
        if on_step:
            on_step()
        if _touching(model, data, "left_", "carton"):
            hit = True
            break
        if np.linalg.norm(data.body("carton").xpos[:2] - carton[:2]) > 0.012:
            break
    hold = measured_arm(model, data, "left")
    for _ in range(int(0.6 / model.opt.timestep)):
        _set_arm(model, data, "left", hold)
        mujoco.mj_step(model, data)
        if on_step:
            on_step()
    return hold, hit and _touching(model, data, "left_", "carton")


def _set_down(model, data, hold, on_step):
    """Lower while the fingers stay closed. Open only after the cube is low inside."""
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    mujoco.mj_forward(model, scratch)
    q = measured_arm(model, data, "right")
    carton = data.body("carton").xpos.copy()
    for height in (0.18, 0.15, 0.12, 0.10, 0.08, 0.06):
        nxt, err = _continue(model, scratch, "right", carton + np.array([0.0, 0.0, height]), q)
        if err > 0.025:
            break
        _glide(model, data, "right", nxt, 0.7, hold, on_step)
        _set_fingers(model, data, CLOSED)
        q = nxt
        rel = data.body("geo_cube").xpos - data.body("carton").xpos
        floor = data.geom("carton_floor").xpos[2] + model.geom_size[model.geom("carton_floor").id][2]
        resting = floor + 0.04
        if abs(rel[0]) < 0.08 and abs(rel[1]) < 0.07 and data.body("geo_cube").xpos[2] <= resting and _touching(model, data, "right_", "geo_cube"):
            break
    _glide(model, data, "right", q, 0.4, hold, on_step)
    before = float(data.body("geo_cube").xpos[2])
    _fingers_glide(model, data, 1.0, 0.45, 1.4, hold, on_step)
    mid = float(data.body("geo_cube").xpos[2])
    still = _touching(model, data, "right_", "geo_cube")
    _fingers_glide(model, data, 0.45, 0.0, 0.8, hold, on_step)
    for _ in range(int(0.4 / model.opt.timestep)):
        if hold is not None:
            _set_arm(model, data, "left", hold)
        mujoco.mj_step(model, data)
        if on_step:
            on_step()
    return float(data.body("geo_cube").xpos[2]) - before


def _snap_clear(model, data, seg):
    for side in ("left", "right"):
        for act, val in zip(arm_ids(model, side), seg[side]):
            joint = model.actuator_trnid[act, 0]
            data.qpos[model.jnt_qposadr[joint]] = val
            data.ctrl[act] = val
    mujoco.mj_forward(model, data)


def _set_arm(model, data, side, q):
    for act, val in zip(arm_ids(model, side), q):
        lo, hi = model.actuator_ctrlrange[act]
        data.ctrl[act] = float(np.clip(val, lo, hi))


def _set_fingers(model, data, pose):
    for act, val in zip(hand_ids(model, "right"), pose):
        lo, hi = model.actuator_ctrlrange[act]
        data.ctrl[act] = float(np.clip(val, lo, hi))


def _play(model, data, seg):
    action = action_from_arms(seg["left"], seg["right"], seg["lg"], seg["rg"], seg["phase"])
    for _ in range(seg["ticks"]):
        apply_action(model, data, action)
        for _s in range(20):
            mujoco.mj_step(model, data)


def _lower(model, data, carton):
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    mujoco.mj_forward(model, scratch)
    q = measured_arm(model, data, "right")
    for height in (0.16, 0.12, 0.10):
        q, _ = _continue(model, scratch, "right", carton + np.array([0.0, 0.0, height]), q)
        for _ in range(50):
            for act, val in zip(arm_ids(model, "right"), q):
                lo, hi = model.actuator_ctrlrange[act]
                data.ctrl[act] = float(np.clip(val, lo, hi))
            for act, val in zip(hand_ids(model, "right"), CLOSED):
                lo, hi = model.actuator_ctrlrange[act]
                data.ctrl[act] = float(np.clip(val, lo, hi))
            mujoco.mj_step(model, data)
    for _ in range(40):
        for act in hand_ids(model, "right"):
            data.ctrl[act] = 0.0
        mujoco.mj_step(model, data)


def _brace(model, data, ik, carton):
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    mujoco.mj_forward(model, scratch)
    q0 = measured_arm(model, data, "left")
    q, err, _ = ik(model, scratch, "left", carton + np.array([0.0, 0.13, 0.08]), starts=4, iters=60, seed=1)
    if err > 0.03:
        return False
    q = np.asarray(q, float)
    before = data.body("carton").xpos.copy()
    for s in range(100):
        blend = (s + 1) / 100
        qq = (1 - blend) * q0 + blend * q
        for act, val in zip(arm_ids(model, "left"), qq):
            lo, hi = model.actuator_ctrlrange[act]
            data.ctrl[act] = float(np.clip(val, lo, hi))
        for _ in range(4):
            mujoco.mj_step(model, data)
        if _touching(model, data, "left_", "carton"):
            break
        if np.linalg.norm(data.body("carton").xpos[:2] - before[:2]) > 0.015:
            break
    return _touching(model, data, "left_", "carton")


def _inside(model, data):
    rel = data.body("geo_cube").xpos - data.body("carton").xpos
    return abs(rel[0]) < 0.12 and abs(rel[1]) < 0.08 and rel[2] < 0.12


def _hand_clear(model, data):
    low = min(
        float(data.geom_xpos[i][2] - model.geom_rbound[i])
        for i in range(model.ngeom)
        if model.geom(i).name.startswith(("left_", "right_"))
    )
    hit = _touching(model, data, "left_", "desk") or _touching(model, data, "right_", "desk")
    return low > DESK and not hit, round(low, 3)


def _touching(model, data, prefix, other):
    for i in range(data.ncon):
        names = {model.geom(data.contact[i].geom1).name, model.geom(data.contact[i].geom2).name}
        if any(n.startswith(prefix) for n in names) and any(other in n for n in names):
            return True
    return False


def _park(model, data, name):
    adr = int(model.joint(name).qposadr[0])
    data.qpos[adr:adr + 3] = [0.0, 8.0, -3.0]
    data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)


def _move(model, data, name, pos):
    adr = int(model.joint(name).qposadr[0])
    data.qpos[adr:adr + 3] = pos
    data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)


if __name__ == "__main__":
    rows = [trial(seed) for seed in range(4)]
    print(json.dumps(rows, indent=2))
    print("passed", sum(row["pass"] for row in rows), "/", len(rows))
