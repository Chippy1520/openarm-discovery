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
    return np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.36, -0.32), 1.081])


def prepare(seed):
    model, data = load_geometry()
    for name in ("geo_cylinder_free", "item_box_free", "item_bottle_free", "item_pouch_free"):
        _park(model, data, name)
    cube = sample_cube(seed)
    adr = int(model.joint("geo_cube_free").qposadr[0])
    data.qpos[adr:adr + 7] = [cube[0], cube[1], cube[2], 1, 0, 0, 0]
    # Short walls so the hand can set the cube on the floor instead of knocking it out.
    for name in ("carton_wall_x0", "carton_wall_x1", "carton_wall_y0", "carton_wall_y1"):
        gid = model.geom(name).id
        model.geom_size[gid][2] = 0.03
        model.geom_pos[gid][2] = 0.10
    floor = model.geom("carton_floor").id
    model.geom_pos[floor][2] = 0.055
    model.geom_size[floor][2] = 0.008
    mujoco.mj_forward(model, data)
    return model, data, cube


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
            if joint not in done and touching(model, data, prefix):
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
    pose, nstop = contact_stop(model, data, pid, measured_arm(model, data, "right"), left)
    z0 = float(data.body("geo_cube").xpos[2])
    for seg in segs:
        if seg["phase"] == "lift":
            play_phase(model, data, pid, seg, pose, left)
            break
    rise = float(data.body("geo_cube").xpos[2] - z0)
    held = rise > 0.03 and touching(model, data, "right_")
    before = float(data.body("geo_cube").xpos[2])
    if held:
        for seg in segs:
            if seg["phase"] == "carry":
                play_phase(model, data, pid, seg, pose, left)
                if not touching(model, data, "right_"):
                    break
        if touching(model, data, "right_"):
            q = measured_arm(model, data, "right")
            scratch = mujoco.MjData(model)
            scratch.qpos[:] = data.qpos
            mujoco.mj_forward(model, scratch)
            for height in (0.18, 0.12, 0.08):
                nxt, err = _continue(model, scratch, "right", carton0 + np.array([0.0, 0.0, height]), q)
                if err > 0.04:
                    break
                for _ in range(80):
                    pid.track(model, data, _targets(nxt, pose, left))
                    mujoco.mj_step(model, data)
                q = nxt
                if not touching(model, data, "right_"):
                    break
            if touching(model, data, "right_"):
                before = float(data.body("geo_cube").xpos[2])
                for _ in range(40):
                    pid.track(model, data, _targets(q, np.zeros(6), left))
                    mujoco.mj_step(model, data)
    for _ in range(30):
        mujoco.mj_step(model, data)
    rel = data.body("geo_cube").xpos - data.body("carton").xpos
    inside = bool(abs(rel[0]) < 0.12 and abs(rel[1]) < 0.08 and 0.0 < rel[2] < 0.12)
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
        "pass": bool(gap >= 0.18 and nstop >= 2 and rise > 3 and inside and shift < 3 and drop > -0.02),
    }


def run(n=50):
    rows = [trial(seed) for seed in range(n)]
    passed = sum(row["pass"] for row in rows)
    return rows, passed


if __name__ == "__main__":
    rows, passed = run(5)
    print(json.dumps(rows, indent=2))
    print("passed", passed, "/", len(rows))
