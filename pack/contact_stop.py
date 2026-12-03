"""Contact-stop place. Fingers close together and each one stops when it touches."""

import json

import mujoco
import numpy as np

from pack.brace_pack import _park
from pack.interfaces import action_from_arms
from pack.joint_pid import JointPID
from pack.scene import apply_action, load_geometry, load_ik, measured_arm
from pack.teacher import _continue, home_arms, plan

PREFIXES = ("right_index", "right_middle", "right_ring", "right_pinky", "right_thumb", "right_thumb")
STEP = np.array([0.08, 0.08, 0.08, 0.08, -0.08, 0.08])
LIMIT = np.array([1.40, 1.40, 1.40, 1.40, -1.20, 1.40])


def sample_cube(seed):
    rng = np.random.default_rng(seed)
    return np.array([rng.uniform(0.0, 0.02), rng.uniform(-0.36, -0.34), 1.081])


def prepare(seed):
    model, data = load_geometry(carton_floor_z=0.082)
    for name in ("geo_cylinder_free", "item_box_free", "item_bottle_free", "item_pouch_free"):
        _park(model, data, name)
    cube = sample_cube(seed)
    adr = int(model.joint("geo_cube_free").qposadr[0])
    data.qpos[adr:adr + 7] = [cube[0], cube[1], cube[2], 1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    return model, data, cube


def on_floor(model, data):
    for i in range(data.ncon):
        names = {model.geom(data.contact[i].geom1).name, model.geom(data.contact[i].geom2).name}
        if "geo_cube" in "".join(names) and "carton_floor" in names:
            return True
    return False


def touching(model, data, prefix):
    for i in range(data.ncon):
        names = {model.geom(data.contact[i].geom1).name, model.geom(data.contact[i].geom2).name}
        if any(name.startswith(prefix) for name in names) and any("geo_cube" in name for name in names):
            return True
    return False


def set_fingers(model, data, pose, pid, arm_q):
    pid.track(model, data, _targets(arm_q, pose))
    mujoco.mj_step(model, data)


def _targets(arm_q, pose, left=None):
    names = ("index_q1", "middle_q1", "ring_q1", "pinky_q1", "thumb_q1", "thumb_q2")
    out = {f"openarm_right_joint{i + 1}": float(arm_q[i]) for i in range(7)}
    if left is not None:
        for i in range(7):
            out[f"openarm_left_joint{i + 1}"] = float(left[i])
    for name, val in zip(names, pose):
        out[f"right_{name}"] = float(val)
    return out


def contact_stop(model, data, pid, arm_q, left):
    pose = np.zeros(6)
    done = set()
    for _ in range(28):
        for joint, prefix in enumerate(PREFIXES):
            if joint in done:
                continue
            nxt = pose[joint] + STEP[joint]
            reached = (STEP[joint] > 0 and nxt >= LIMIT[joint]) or (STEP[joint] < 0 and nxt <= LIMIT[joint])
            pose[joint] = LIMIT[joint] if reached else nxt
            if reached:
                done.add(joint)
        for _ in range(4):
            pid.track(model, data, _targets(arm_q, pose, left))
            mujoco.mj_step(model, data)
        for joint, prefix in enumerate(PREFIXES):
            if joint not in done and touching(model, data, prefix) and abs(pose[joint]) > 0.7:
                done.add(joint)
        if len(done) == 6:
            break
    # A small press past first contact, still capped. Stops the cube slipping out.
    for joint in range(6):
        pose[joint] = float(np.clip(pose[joint] + 1.5 * STEP[joint], min(0, LIMIT[joint]), max(0, LIMIT[joint])))
    for _ in range(12):
        pid.track(model, data, _targets(arm_q, pose, left))
        mujoco.mj_step(model, data)
    return pose, len(done)


def play_until(model, data, pid, segs, stop, left):
    for seg in segs:
        if seg["phase"] == stop:
            return
        _glide_pid(model, data, pid, seg["right"], np.zeros(6), left, seg["ticks"] * 8)


def play_phase(model, data, pid, seg, pose, left):
    _glide_pid(model, data, pid, seg["right"], pose, left, seg["ticks"] * 8)


def _glide_pid(model, data, pid, target, pose, left, n):
    start = measured_arm(model, data, "right")
    target = np.asarray(target, float)
    n = max(1, int(n))
    for i in range(n):
        s = (i + 1) / n
        s = s * s * (3.0 - 2.0 * s)
        q = (1.0 - s) * start + s * target
        pid.track(model, data, _targets(q, pose, left))
        mujoco.mj_step(model, data)


def trial(seed):
    model, data, cube = prepare(seed)
    pid = JointPID(model)
    left = measured_arm(model, data, "left")
    ik = load_ik()
    task = {"home": home_arms(model, data), "qpos": data.qpos.copy()}
    segs = plan(model, ik, task, "cube")
    carton0 = data.body("carton").xpos.copy()
    gap = float(np.linalg.norm(data.body("geo_cube").xpos[:2] - carton0[:2]))
    play_until(model, data, pid, segs, "close", left)
    cube_now = data.body("geo_cube").xpos.copy()
    palm = data.site("right_palm").xpos.copy()
    corrected = palm[1] > cube_now[1] - 0.02
    if corrected:
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        mujoco.mj_forward(model, scratch)
        goal = cube_now + np.array([-0.02, -0.03, 0.03])
        behind, err = _continue(model, scratch, "right", goal, measured_arm(model, data, "right"))
        if err < 0.05:
            _glide_pid(model, data, pid, behind, np.zeros(6), left, 250)
    pose, nstop = contact_stop(model, data, pid, measured_arm(model, data, "right"), left)
    z0 = float(data.body("geo_cube").xpos[2])
    if corrected:
        q = measured_arm(model, data, "right")
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        mujoco.mj_forward(model, scratch)
        for _ in range(5):
            up, err = _continue(model, scratch, "right", data.site("right_palm").xpos + np.array([0.0, 0.0, 0.02]), q)
            if err > 0.05:
                break
            _glide_pid(model, data, pid, up, pose, left, 120)
            q = measured_arm(model, data, "right")
            if not touching(model, data, "right_"):
                break
    else:
        for seg in segs:
            if seg["phase"] == "lift":
                play_phase(model, data, pid, seg, pose, left)
                break
    rise = float(data.body("geo_cube").xpos[2] - z0)
    held = rise > 0.03 and touching(model, data, "right_")
    before = float(data.body("geo_cube").xpos[2])
    if held and not corrected:
        for seg in segs:
            if seg["phase"] == "carry":
                play_phase(model, data, pid, seg, pose, left)
                if not touching(model, data, "right_"):
                    break
    if held and touching(model, data, "right_"):
            q = measured_arm(model, data, "right")
            scratch = mujoco.MjData(model)
            scratch.qpos[:] = data.qpos
            mujoco.mj_forward(model, scratch)
            if corrected:
                start = data.body("geo_cube").xpos + np.array([0.0, -0.02, 0.08])
                over = np.array([carton0[0], carton0[1], 1.30])
                for frac in (0.25, 0.5, 0.75, 1.0):
                    nxt, err = _continue(model, scratch, "right", (1 - frac) * start + frac * over, q)
                    if err > 0.05:
                        break
                    _glide_pid(model, data, pid, nxt, pose, left, 200)
                    q = nxt
                    if not touching(model, data, "right_"):
                        break
            palm = data.site("right_palm").xpos.copy()
            held = data.body("geo_cube").xpos.copy()
            delta = palm - held
            for z in (held[2] - 0.04, held[2] - 0.08, held[2] - 0.12):
                goal = np.array([carton0[0], carton0[1], z]) + delta
                nxt, err = _continue(model, scratch, "right", goal, q)
                if err > 0.05:
                    break
                _glide_pid(model, data, pid, nxt, pose, left, 300)
                q = measured_arm(model, data, "right")
                here = data.body("geo_cube").xpos
                if not touching(model, data, "right_") or np.linalg.norm(here[:2] - carton0[:2]) > 0.05 or on_floor(model, data):
                    break
            here = data.body("geo_cube").xpos
            centered = np.linalg.norm(here[:2] - carton0[:2]) < 0.04
            if touching(model, data, "right_") and centered:
                for _ in range(4):
                    if on_floor(model, data) and data.body("geo_cube").xpos[2] < 1.180:
                        break
                    nxt, err = _continue(model, scratch, "right", data.site("right_palm").xpos + np.array([0.0, 0.0, -0.015]), q)
                    if err > 0.05:
                        break
                    _glide_pid(model, data, pid, nxt, pose, left, 120)
                    q = measured_arm(model, data, "right")
                    if not touching(model, data, "right_"):
                        break
            here = data.body("geo_cube").xpos
            centered = np.linalg.norm(here[:2] - carton0[:2]) < 0.05
            if touching(model, data, "right_") and centered and on_floor(model, data):
                before = float(here[2])
                for _ in range(40):
                    pid.track(model, data, _targets(q, np.zeros(6), left))
                    mujoco.mj_step(model, data)
    for _ in range(30):
        mujoco.mj_step(model, data)
    rel = data.body("geo_cube").xpos - data.body("carton").xpos
    inside = bool(abs(rel[0]) < 0.08 and abs(rel[1]) < 0.06 and on_floor(model, data))
    shift = float(np.linalg.norm(data.body("carton").xpos[:2] - carton0[:2]))
    drop = float(data.body("geo_cube").xpos[2] - before)
    return {
        "seed": int(seed),
        "gap_m": round(gap, 3),
        "stopped": int(nstop),
        "rise_cm": round(rise * 100, 1),
        "drop_cm": round(drop * 100, 1),
        "inside": inside,
        "shift_cm": round(shift * 100, 1),
        "floor": on_floor(model, data),
        "cube": [round(float(v), 3) for v in data.body("geo_cube").xpos],
        "carton": [round(float(v), 3) for v in data.body("carton").xpos],
        "contacts": sorted({model.geom(data.contact[i].geom1).name + "|" + model.geom(data.contact[i].geom2).name for i in range(data.ncon) if "cube" in model.geom(data.contact[i].geom1).name + model.geom(data.contact[i].geom2).name}),
        "pass": bool(gap >= 0.18 and nstop >= 2 and rise > 0.03 and inside and shift < 0.03 and drop > -0.02 and on_floor(model, data)),
    }


def run(n=50):
    rows = [trial(seed) for seed in range(n)]
    passed = sum(row["pass"] for row in rows)
    return rows, passed


if __name__ == "__main__":
    rows, passed = run(5)
    print(json.dumps(rows, indent=2))
    print("passed", passed, "/", len(rows))
