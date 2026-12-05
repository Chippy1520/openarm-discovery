"""Place-near on the desk carton.

Palm comes down flat. The green right_palm site goes into the cube while the
hand is open. Fingers then stop on MuJoCo contact. The other arm braces first.
The carton stays on the desk. If the wrist cannot reach the floor, the cube is
dropped into the opening. A raised floor is not used.
"""

import json

import mujoco
import numpy as np

from pack.brace_pack import _park
from pack.scene import HOME, load_geometry, measured_arm

# Desk home is 1.05 m. An 8 cm raise opens the reach. The start sits forward
# of the head, in the D455 view, still outside the carton.
DESK_HOME = 1.05
TABLE_RAISE = 0.08
CARTON_XY = np.array([0.12, -0.02])
# Measured on a closed grasp, relative to the cube center. The forearm is the long side.
HAND_FROM_CUBE = np.array([[-0.196, 0.048], [-0.030, 0.052]])
OPEN_HALF = np.array([0.146, 0.106])
WALL_MARGIN = 0.02
PATCH_X = (0.04, 0.12)
PATCH_Y = (-0.38, -0.32)
CUBE_HALF = 0.03
FINGERS_OUT = np.array([1.0, 0.0, 0.0])
PALM_DOWN = np.array([0.0, 0.0, -1.0])
FINGER_SPEC = (
    ("right_index_q1", "right_index", 1.0, 1.40),
    ("right_middle_q1", "right_middle", 1.0, 1.40),
    ("right_ring_q1", "right_ring", 1.0, 1.40),
    ("right_pinky_q1", "right_pinky", 1.0, 1.40),
    ("right_thumb_q1", "right_thumb", -1.0, -1.20),
    ("right_thumb_q2", "right_thumb", 1.0, 1.20),
)


def sample_cube(seed):
    rng = np.random.default_rng(seed)
    yaw = rng.uniform(-np.pi, np.pi)
    pos = np.array([
        rng.uniform(*PATCH_X),
        rng.uniform(*PATCH_Y),
        1.081 + TABLE_RAISE,
    ])
    return pos, yaw


def _raise_table(model, data):
    """Lift the desk. The carton stays on it. Hands rise the same amount so they clear the walls."""
    adr = int(model.jnt_qposadr[model.joint("desk_height").id])
    height = DESK_HOME + TABLE_RAISE
    data.qpos[adr] = height
    data.ctrl[model.actuator("desk_height").id] = height
    cadr = int(model.joint("carton_free").qposadr[0])
    data.qpos[cadr + 2] += TABLE_RAISE
    mujoco.mj_forward(model, data)
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    for side in ("right", "left"):
        bid = model.body(f"{side}_base").id
        rot = data.xmat[bid].reshape(3, 3).copy()
        target = data.site(f"{side}_palm").xpos.copy()
        target[2] += TABLE_RAISE
        q, err, _ang = solve(
            model, scratch, side, measured_arm(model, data, side), target, rot[:, 2], rot[:, 1], iters=80,
        )
        if err > 0.015:
            raise RuntimeError(f"{side} hand cannot clear the raised table")
        for i, val in enumerate(q):
            joint = model.joint(f"openarm_{side}_joint{i + 1}").id
            data.qpos[int(model.jnt_qposadr[joint])] = float(val)
            act = model.actuator(f"openarm_{side}_joint{i + 1}").id
            lo, hi = model.actuator_ctrlrange[act]
            data.ctrl[act] = float(np.clip(val, lo, hi))
    mujoco.mj_forward(model, data)


def prepare(seed):
    model, data = load_geometry()
    for name in ("geo_cylinder_free", "item_box_free", "item_bottle_free", "item_pouch_free"):
        _park(model, data, name)
    _raise_table(model, data)
    cadr = int(model.joint("carton_free").qposadr[0])
    data.qpos[cadr:cadr + 2] = CARTON_XY
    pos, yaw = sample_cube(seed)
    adr = int(model.joint("geo_cube_free").qposadr[0])
    half = 0.5 * yaw
    data.qpos[adr:adr + 7] = [pos[0], pos[1], pos[2], np.cos(half), 0, 0, np.sin(half)]
    _hold_arms(model, data)
    data.ctrl[model.actuator("desk_height").id] = DESK_HOME + TABLE_RAISE
    for side in ("right", "left"):
        for i in range(1, 8):
            joint = model.joint(f"openarm_{side}_joint{i}").id
            act = model.actuator(f"openarm_{side}_joint{i}").id
            data.ctrl[act] = float(data.qpos[model.jnt_qposadr[joint]])
    # The named head pan looks left of the work. Aim at the carton and the cube.
    for name, value in (("head_pan", -0.20), ("head_tilt", -0.85)):
        joint = model.joint(name).id
        data.qpos[int(model.jnt_qposadr[joint])] = value
        data.ctrl[model.actuator(name).id] = value
    mujoco.mj_forward(model, data)
    for _ in range(int(0.4 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return model, data


def _hold_arms(model, data):
    for i in range(model.nu):
        joint = model.actuator_trnid[i, 0]
        name = model.joint(joint).name
        if name in HOME:
            data.ctrl[i] = HOME[name]
        else:
            data.ctrl[i] = data.qpos[model.jnt_qposadr[joint]]


def _smooth(s):
    return s * s * (3.0 - 2.0 * s)


def _arm_addrs(model, side):
    joints = [model.joint(f"openarm_{side}_joint{k}").id for k in range(1, 8)]
    return (
        joints,
        [model.jnt_qposadr[j] for j in joints],
        [model.jnt_dofadr[j] for j in joints],
        model.jnt_range[joints, 0],
        model.jnt_range[joints, 1],
    )


def solve(model, scratch, side, q0, target, f_des, n_des, iters=50):
    """Continue the palm site toward target with the palm normal held."""
    joints, qadr, dadr, lo, hi = _arm_addrs(model, side)
    sid = model.site(f"{side}_palm").id
    bid = model.body(f"{side}_base").id
    q = np.clip(np.asarray(q0, float), lo, hi)
    jp = np.zeros((3, model.nv))
    jr = np.zeros((3, model.nv))
    f_des = np.asarray(f_des, float)
    n_des = np.asarray(n_des, float)
    for _ in range(iters):
        scratch.qpos[qadr] = q
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        rot = scratch.xmat[bid].reshape(3, 3)
        ep = np.asarray(target, float) - scratch.site_xpos[sid]
        er = 0.5 * (np.cross(rot[:, 2], f_des) + np.cross(rot[:, 1], n_des))
        if np.linalg.norm(ep) < 0.004 and np.linalg.norm(er) < 0.04:
            break
        mujoco.mj_jacSite(model, scratch, jp, jr, sid)
        jac = np.r_[jp[:, dadr], 0.35 * jr[:, dadr]]
        err = np.r_[ep, 0.35 * er]
        step = jac.T @ np.linalg.solve(jac @ jac.T + 6e-3 * np.eye(6), err)
        q = np.clip(q + np.clip(step, -0.06, 0.06), lo, hi)
    scratch.qpos[qadr] = q
    mujoco.mj_kinematics(model, scratch)
    mujoco.mj_comPos(model, scratch)
    rot = scratch.xmat[bid].reshape(3, 3)
    ep = np.asarray(target, float) - scratch.site_xpos[sid]
    ang = float(np.degrees(np.arccos(np.clip(np.dot(rot[:, 1], n_des), -1, 1))))
    return q, float(np.linalg.norm(ep)), ang


def _set_arm(model, data, side, q):
    for i, val in enumerate(q):
        act = model.actuator(f"openarm_{side}_joint{i + 1}").id
        lo, hi = model.actuator_ctrlrange[act]
        data.ctrl[act] = float(np.clip(val, lo, hi))


def _set_fingers(model, data, pose):
    for (name, _prefix, _sign, _limit), val in zip(FINGER_SPEC, pose):
        act = model.actuator(name).id
        lo, hi = model.actuator_ctrlrange[act]
        data.ctrl[act] = float(np.clip(val, lo, hi))


def glide(model, data, side, target, seconds, finger_pose, other, other_q):
    start = measured_arm(model, data, side)
    target = np.asarray(target, float)
    n = max(1, int(seconds / model.opt.timestep))
    for i in range(n):
        blend = _smooth((i + 1) / n)
        _set_arm(model, data, side, (1.0 - blend) * start + blend * target)
        _set_arm(model, data, other, other_q)
        _set_fingers(model, data, finger_pose)
        mujoco.mj_step(model, data)


def touching(model, data, prefix, other):
    for i in range(data.ncon):
        names = {model.geom(data.contact[i].geom1).name, model.geom(data.contact[i].geom2).name}
        if any(name.startswith(prefix) for name in names) and any(other in name for name in names):
            return True
    return False


def fingers_on(model, data):
    return any(touching(model, data, prefix, "geo_cube") for prefix in (
        "right_index", "right_middle", "right_ring", "right_pinky", "right_thumb",
    ))


def palm_on(model, data):
    return touching(model, data, "right_palm", "geo_cube")


def still_held(model, data):
    """A drop is no finger and no palm. A ball that is only partly out is still a hold."""
    return fingers_on(model, data) or palm_on(model, data)


def ball_inside(model, data):
    site = data.site("right_palm").xpos
    center = data.body("geo_cube").xpos
    return bool(np.all(np.abs(site - center) < CUBE_HALF - 0.002))


def palm_down_deg(model, data):
    rot = data.body("right_base").xmat.reshape(3, 3)
    return float(np.degrees(np.arccos(np.clip(np.dot(rot[:, 1], PALM_DOWN), -1, 1))))


def cube_inside(model, data):
    rel = data.body("geo_cube").xpos - data.body("carton").xpos
    return bool(
        abs(rel[0]) + CUBE_HALF < 0.146
        and abs(rel[1]) + CUBE_HALF < 0.106
        and -0.01 < rel[2] < 0.14
    )


def wall_contact(model, data):
    return any(touching(model, data, "geo_cube", name) for name in (
        "carton_wall_x0", "carton_wall_x1", "carton_wall_y0", "carton_wall_y1",
    ))


def carton_on_desk(data):
    desk = float(data.body("desk_top").xpos[2])
    carton = float(data.body("carton").xpos[2])
    return abs(carton - desk - 0.0021) < 0.012


def contact_stop(model, data, arm_q, left_q):
    pose = np.zeros(6)
    done = set()
    for _ in range(26):
        for i, (_name, _prefix, sign, limit) in enumerate(FINGER_SPEC):
            if i in done:
                continue
            nxt = pose[i] + sign * 0.07
            pose[i] = limit if (sign > 0 and nxt >= limit) or (sign < 0 and nxt <= limit) else nxt
            if pose[i] == limit:
                done.add(i)
        for _ in range(6):
            _set_arm(model, data, "right", arm_q)
            _set_arm(model, data, "left", left_q)
            _set_fingers(model, data, pose)
            mujoco.mj_step(model, data)
        for i, (_name, prefix, _sign, _limit) in enumerate(FINGER_SPEC):
            if i not in done and touching(model, data, prefix, "geo_cube") and abs(pose[i]) > 0.35:
                done.add(i)
        if len(done) == 6:
            break
    return pose, len(done)


def _open(model, data, right_q, left_q):
    pose = np.zeros(6)
    for _ in range(int(0.35 / model.opt.timestep)):
        _set_arm(model, data, "right", right_q)
        _set_arm(model, data, "left", left_q)
        _set_fingers(model, data, pose)
        mujoco.mj_step(model, data)
    return pose


def brace(model, data, scratch):
    """Left hand onto the outer +y wall. Stop at first contact. Do not shove."""
    carton = data.body("carton").xpos.copy()
    q = measured_arm(model, data, "left")
    fingers = np.array([1.0, 0.0, 0.0])
    normal = np.array([0.0, -1.0, 0.0])
    hover = carton + np.array([0.0, 0.20, 0.14])
    q, err, _ang = solve(model, scratch, "left", q, hover, fingers, normal, iters=70)
    if err > 0.04:
        q, err, _ang = solve(
            model, scratch, "left", measured_arm(model, data, "left"),
            carton + np.array([0.0, 0.16, 0.10]), fingers, PALM_DOWN, iters=70,
        )
    if err > 0.04:
        return measured_arm(model, data, "left"), False
    right = measured_arm(model, data, "right")
    glide(model, data, "left", q, 1.1, np.zeros(6), "right", right)
    hit = False
    origin = data.body("carton").xpos.copy()
    for extra in (0.16, 0.14, 0.125, 0.112):
        nxt, err, _ang = solve(
            model, scratch, "left", measured_arm(model, data, "left"),
            origin + np.array([0.0, extra, 0.08]), fingers, normal, iters=30,
        )
        if err > 0.03:
            break
        before = data.body("carton").xpos.copy()
        glide(model, data, "left", nxt, 0.35, np.zeros(6), "right", right)
        q = measured_arm(model, data, "left")
        if np.linalg.norm(data.body("carton").xpos[:2] - before[:2]) > 0.004:
            break
        if touching(model, data, "left_", "carton"):
            hit = True
            break
    return q, hit and touching(model, data, "left_", "carton")


def _descend(model, data, scratch, left_q):
    """Open high, then come down flat until the green ball is inside the cube."""
    cube = data.body("geo_cube").xpos.copy()
    q = measured_arm(model, data, "right")
    hover = np.array([cube[0], cube[1], cube[2] + 0.22])
    nxt, err, ang = solve(model, scratch, "right", q, hover, FINGERS_OUT, PALM_DOWN, iters=60)
    worst = ang
    if err > 0.02 or ang > 12.0:
        return q, False, worst
    glide(model, data, "right", nxt, 0.8, np.zeros(6), "left", left_q)
    q = measured_arm(model, data, "right")
    worst = max(worst, palm_down_deg(model, data))
    entered = False
    z = float(data.site("right_palm").xpos[2])
    while z > cube[2] + 0.005:
        cube = data.body("geo_cube").xpos.copy()
        z = max(cube[2] + 0.01, z - 0.015)
        scratch.qpos[:] = data.qpos
        nxt, err, ang = solve(
            model, scratch, "right", q, np.array([cube[0], cube[1], z]), FINGERS_OUT, PALM_DOWN, iters=30,
        )
        worst = max(worst, ang)
        if err > 0.02 or ang > 12.0:
            break
        before = data.body("geo_cube").xpos.copy()
        glide(model, data, "right", nxt, 0.22, np.zeros(6), "left", left_q)
        q = measured_arm(model, data, "right")
        worst = max(worst, palm_down_deg(model, data))
        if np.linalg.norm(data.body("geo_cube").xpos[:2] - before[:2]) > 0.012:
            break
        if ball_inside(model, data):
            entered = True
            break
    return q, entered, worst


def _lift_clear(model, data, scratch, q, pose, left_q, wall_top):
    """Raise the cube. Keep the ball close. A partial exit is fine if a finger or the palm still touches."""
    z0 = float(data.body("geo_cube").xpos[2])
    best = 0.0
    for _ in range(40):
        if not still_held(model, data):
            return q, pose, False, best, True
        cube = data.body("geo_cube").xpos.copy()
        site = data.site("right_palm").xpos.copy()
        bottom = float(cube[2] - CUBE_HALF)
        best = max(best, float(cube[2] - z0))
        if bottom > wall_top + 0.012:
            return q, pose, True, best, False
        gap = site - cube
        rise = np.array([0.0, 0.0, 0.012])
        if np.linalg.norm(gap) > 0.028:
            rise[:2] = np.clip(cube[:2] - site[:2], -0.008, 0.008)
        else:
            opening = data.body("carton").xpos[:2] - site[:2]
            if np.linalg.norm(opening) > 0.03:
                rise[:2] = np.clip(opening, -0.008, 0.008)
        target = site + rise
        scratch.qpos[:] = data.qpos
        nxt, err, _ang = solve(model, scratch, "right", q, target, FINGERS_OUT, PALM_DOWN, iters=16)
        if err > 0.03:
            break
        glide(model, data, "right", nxt, 0.18, pose, "left", left_q)
        q = measured_arm(model, data, "right")
        best = max(best, float(data.body("geo_cube").xpos[2] - z0))
    return q, pose, False, best, not still_held(model, data)


def _carry(model, data, scratch, q, pose, left_q, carton, wall_top):
    """Move over the opening without letting the cube touch a wall."""
    clipped = False
    high = max(float(data.site("right_palm").xpos[2]), wall_top + 0.08)
    start = data.site("right_palm").xpos.copy()
    goal = np.array([carton[0], carton[1], high])
    for frac in (0.25, 0.5, 0.75, 1.0):
        target = (1.0 - frac) * start + frac * goal
        nxt, err, _ang = solve(model, scratch, "right", q, target, FINGERS_OUT, PALM_DOWN, iters=40)
        if err > 0.025:
            break
        glide(model, data, "right", nxt, 0.4, pose, "left", left_q)
        q = nxt
        if wall_contact(model, data):
            clipped = True
            break
        if not still_held(model, data):
            return q, False, clipped
    over = np.linalg.norm(data.body("geo_cube").xpos[:2] - carton[:2]) < 0.06
    return q, still_held(model, data) and over and not clipped, clipped


def _floor_reachable(model, scratch, q, carton, floor_top):
    """True only if the palm can put the cube bottom on the floor."""
    # The site sits about 2 cm above the cube center when the ball is inside.
    target = np.array([carton[0], carton[1], floor_top + CUBE_HALF + 0.02])
    _q, err, ang = solve(model, scratch, "right", q, target, FINGERS_OUT, PALM_DOWN, iters=40)
    return err < 0.02 and ang < 15.0, float(err)


def _drop(model, data, q, left_q):
    pose = np.array([data.ctrl[model.actuator(name).id] for name, *_rest in FINGER_SPEC])
    n = int(0.5 / model.opt.timestep)
    for i in range(n):
        blend = _smooth((i + 1) / n)
        _set_arm(model, data, "right", q)
        _set_arm(model, data, "left", left_q)
        _set_fingers(model, data, (1.0 - blend) * pose)
        mujoco.mj_step(model, data)
    for _ in range(int(1.6 / model.opt.timestep)):
        _set_arm(model, data, "right", q)
        _set_arm(model, data, "left", left_q)
        _set_fingers(model, data, np.zeros(6))
        mujoco.mj_step(model, data)


def _safe_cube_xy(carton):
    """Cube position that leaves WALL_MARGIN between the hand and every wall."""
    lo = carton[:2] - OPEN_HALF + WALL_MARGIN - HAND_FROM_CUBE[:, 0]
    hi = carton[:2] + OPEN_HALF - WALL_MARGIN - HAND_FROM_CUBE[:, 1]
    return 0.5 * (lo + hi)


def _hand_fits(cube, carton):
    lo = cube[:2] + HAND_FROM_CUBE[:, 0]
    hi = cube[:2] + HAND_FROM_CUBE[:, 1]
    return bool(np.all(lo >= carton[:2] - OPEN_HALF + WALL_MARGIN) and np.all(hi <= carton[:2] + OPEN_HALF - WALL_MARGIN))


def _finish_place(model, data, scratch, q, pose, left_q, carton, wall_top):
    """Lift clear, then enter from above. Do not cross a wall while the cube is low."""
    safe = _safe_cube_xy(carton)
    floor = data.geom("carton_floor")
    floor_top = float(floor.xpos[2] + model.geom_size[floor.id][2])
    phase = "lift"

    def step_toward(target):
        scratch.qpos[:] = data.qpos
        nxt, err, _ang = solve(model, scratch, "right", q, target, FINGERS_OUT, PALM_DOWN, iters=16)
        if err > 0.04:
            return q, False
        glide(model, data, "right", nxt, 0.12, pose, "left", left_q)
        if wall_contact(model, data) or touching(model, data, "right_", "carton"):
            return measured_arm(model, data, "right"), False
        return measured_arm(model, data, "right"), still_held(model, data)

    start_x = float(data.body("geo_cube").xpos[0])
    for _ in range(90):
        if not still_held(model, data):
            return q, False
        cube = data.body("geo_cube").xpos.copy()
        bottom = float(cube[2] - CUBE_HALF)
        if cube[0] < -0.12:
            return q, False
        if bottom > wall_top + WALL_MARGIN:
            phase = "over"
            break
        site = data.site("right_palm").xpos.copy()
        q, ok = step_toward(site + np.array([-0.003, 0.002, 0.014]))
        if not ok:
            return q, False
    else:
        return q, False

    for _ in range(120):
        if not still_held(model, data):
            return q, False
        cube = data.body("geo_cube").xpos.copy()
        bottom = float(cube[2] - CUBE_HALF)
        if bottom < wall_top - 0.01:
            return q, False
        if _hand_fits(cube, carton) and bottom > wall_top:
            phase = "down"
            break
        site = data.site("right_palm").xpos.copy()
        toward = np.clip(safe - site[:2], -0.008, 0.008)
        lift = 0.004 if bottom < wall_top + 0.03 else 0.0
        q, ok = step_toward(site + np.array([toward[0], toward[1], lift]))
        if not ok:
            return q, False
    else:
        return q, False

    for _ in range(30):
        if not still_held(model, data):
            return q, False
        if wall_contact(model, data) or touching(model, data, "right_", "carton"):
            return q, False
        bottom = float(data.body("geo_cube").xpos[2] - CUBE_HALF)
        if bottom < floor_top + 0.012 and cube_inside(model, data):
            _drop(model, data, q, left_q)
            landed = float(data.body("geo_cube").xpos[2] - CUBE_HALF)
            return q, cube_inside(model, data) and landed < floor_top + 0.03
        site = data.site("right_palm").xpos.copy()
        q, ok = step_toward(np.array([safe[0], safe[1], site[2] - 0.01]))
        if not ok:
            return q, False
    return q, False


def _regrasp(model, data, scratch, q, left_q):
    """A drop is no finger and no palm. Open, let the cube settle, grasp where it is."""
    _open(model, data, q, left_q)
    for _ in range(int(0.5 / model.opt.timestep)):
        _set_arm(model, data, "right", q)
        _set_arm(model, data, "left", left_q)
        _set_fingers(model, data, np.zeros(6))
        mujoco.mj_step(model, data)
    return _grasp_once(model, data, scratch, left_q)


def _grasp_once(model, data, scratch, left_q):
    q, entered, tilt = _descend(model, data, scratch, left_q)
    if not entered:
        return q, np.zeros(6), False, tilt, 0
    pose, nstop = contact_stop(model, data, measured_arm(model, data, "right"), left_q)
    grasped = nstop >= 1 and touching(model, data, "right_", "geo_cube") and ball_inside(model, data)
    return measured_arm(model, data, "right"), pose, grasped, tilt, nstop


def trial(seed, shots=None):
    model, data = prepare(seed)
    home_err = max(
        abs(float(data.qpos[model.jnt_qposadr[model.joint(name).id]]) - value)
        for name, value in HOME.items()
        if name.startswith("openarm_")
    )
    carton0 = data.body("carton").xpos.copy()
    cube0 = data.body("geo_cube").xpos.copy()
    right_home = data.site("right_palm").xpos.copy()
    left_home = data.site("left_palm").xpos.copy()
    nearer = "right" if np.linalg.norm(right_home[:2] - cube0[:2]) <= np.linalg.norm(left_home[:2] - cube0[:2]) else "left"
    floor = data.geom("carton_floor")
    floor_top = float(floor.xpos[2] + model.geom_size[floor.id][2])
    wall_top = float(data.geom("carton_wall_y0").xpos[2] + model.geom_size[data.geom("carton_wall_y0").id][2])
    palms_above = min(right_home[2], left_home[2]) > wall_top + 0.02
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    left_q, braced = brace(model, data, scratch)
    regrasps = 0
    grasped = False
    tilt = 90.0
    nstop = 0
    pose = np.zeros(6)
    q = measured_arm(model, data, "right")
    clear = False
    over = False
    clipped = False
    rise_cm = 0.0
    dropped = False
    grasped = False
    for attempt in range(3):
        scratch.qpos[:] = data.qpos
        if not grasped:
            q, pose, grasped, tilt, nstop = _grasp_once(model, data, scratch, left_q)
            if not grasped:
                regrasps += 1
                _open(model, data, q, left_q)
                continue
        q, placed = _finish_place(model, data, scratch, q, pose, left_q, carton0, wall_top)
        if placed:
            over = True
            clear = True
            dropped = True
            break
        regrasps += 1
        q, pose, grasped, tilt, nstop = _regrasp(model, data, scratch, q, left_q)
    reachable, floor_err = _floor_reachable(model, scratch, q, carton0, floor_top)
    if over and not reachable and not dropped:
        _drop(model, data, q, left_q)
        dropped = True
    for _ in range(int(0.4 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    shift = float(np.linalg.norm(data.body("carton").xpos[:2] - carton0[:2]))
    inside = cube_inside(model, data)
    on_desk = carton_on_desk(data)
    started_outside = abs(cube0[0] - carton0[0]) + CUBE_HALF > 0.15 or abs(cube0[1] - carton0[1]) + CUBE_HALF > 0.11
    empty = not inside
    passed = bool(
        home_err < 0.25
        and palms_above
        and nearer == "right"
        and started_outside
        and on_desk
        and tilt < 15.0
        and grasped
        and clear
        and braced
        and shift < 0.01
        and not clipped
        and inside
        and dropped
        and not reachable
        and not empty
    )
    if shots is not None:
        _save(model, data, shots)
    return {
        "seed": int(seed),
        "home_err": round(home_err, 4),
        "patch_cm": [round((PATCH_X[1] - PATCH_X[0]) * 100, 1), round((PATCH_Y[1] - PATCH_Y[0]) * 100, 1)],
        "cube0": [round(float(v), 3) for v in cube0],
        "nearer": nearer,
        "braced": bool(braced),
        "palm_deg": round(tilt, 1),
        "stopped": int(nstop),
        "grasped": bool(grasped),
        "clear": bool(clear),
        "rise_cm": round(rise_cm, 1),
        "over": bool(over),
        "clipped": bool(clipped),
        "floor_reachable": bool(reachable),
        "floor_err_cm": round(floor_err * 100, 1),
        "dropped": bool(dropped),
        "regrasps": int(regrasps),
        "inside": bool(inside),
        "on_desk": bool(on_desk),
        "shift_cm": round(shift * 100, 2),
        "floor_top": round(floor_top, 4),
        "wall_top": round(wall_top, 4),
        "cube": [round(float(v), 3) for v in data.body("geo_cube").xpos],
        "carton": [round(float(v), 3) for v in data.body("carton").xpos],
        "pass": passed,
    }


def _save(model, data, path):
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    from PIL import Image
    renderer = mujoco.Renderer(model, 360, 640)
    renderer.update_scene(data, camera="overview")
    Image.fromarray(renderer.render()).save(path)
    renderer.close()


def run(n=50):
    rows = [trial(seed) for seed in range(n)]
    return rows, sum(row["pass"] for row in rows)


if __name__ == "__main__":
    rows, passed = run(1)
    print(json.dumps(rows, indent=2))
    print("passed", passed, "/", len(rows))
