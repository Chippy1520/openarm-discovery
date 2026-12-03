"""Scripted motions for the five packing layouts. Does not edit scene.xml."""

import mujoco
import numpy as np

from pack.demo_scenes import build
from pack.scene import arm_ids, hand_ids, load_ik, measured_arm

OPEN = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
WRAP = (0.9, 0.9, 0.9, 0.9, -1.1, 0.8)


def plan(name):
    model, data = build(name)
    ik = load_ik()
    jobs = {
        "one_item": [("demo_cube", False)],
        "brace_place": [("demo_cube", True)],
        "two_items": [("demo_cube", False), ("demo_can", False)],
        "dunnage": [("demo_foam", False)],
        "close_flaps": [],
    }[name]
    segments = []
    home_l, home_r = measured_arm(model, data, "left"), measured_arm(model, data, "right")
    carton = data.body("demo_carton").xpos.copy()
    brace_q = home_l
    if any(brace for _, brace in jobs):
        brace_q, _ = _solve(model, data, ik, "left", carton + np.array([-0.14, 0.02, 0.10]))
    for item, brace in jobs:
        pos = data.body(item).xpos.copy()
        above = pos + np.array([0.04, 0.0, 0.12])
        grasp = pos + np.array([0.04, 0.0, 0.08])
        carry = np.array([carton[0], carton[1], carton[2] + 0.16])
        place = np.array([carton[0], carton[1], carton[2] + 0.06])
        left = brace_q if brace else home_l
        segments += [
            _seg(left, _solve(model, data, ik, "right", above)[0], 0.0, "approach"),
            _seg(left, _solve(model, data, ik, "right", grasp)[0], 0.0, "descend"),
            _seg(left, _solve(model, data, ik, "right", grasp)[0], 1.0, "close"),
            _seg(left, _solve(model, data, ik, "right", carry)[0], 1.0, "carry"),
            _seg(left, _solve(model, data, ik, "right", place)[0], 1.0, "place"),
            _seg(left, _solve(model, data, ik, "right", above)[0], 0.0, "release"),
        ]
    if name == "close_flaps":
        segments.append(_seg(home_l, home_r, 0.0, "close-flaps"))
    if not segments:
        segments.append(_seg(home_l, home_r, 0.0, "hold"))
    return model, data, segments


def step_segment(model, data, segment, tick, ticks=40):
    blend = min(1.0, tick / ticks)
    _arm(model, data, "left", segment["left"], blend)
    _arm(model, data, "right", segment["right"], blend)
    if segment["phase"] == "close-flaps":
        _flaps(model, data, blend)
    else:
        _hand(model, data, "right", segment["grasp"] * blend if segment["phase"] == "close" else segment["grasp"])
    if segment["phase"] == "close":
        _stop_on_contact(model, data, "right")
    for _ in range(8):
        mujoco.mj_step(model, data)


def _solve(model, data, ik, side, target):
    down = np.array([0.0, 0.0, -1.0])
    across = np.array([1.0, 0.0, 0.0])
    q, err, _ = ik(model, data, side, np.asarray(target, float), aim=(down, across), starts=4, iters=100, seed=1)
    return np.asarray(q, float), float(err)


def _seg(left, right, grasp, phase):
    return {"left": np.asarray(left, float), "right": np.asarray(right, float), "grasp": grasp, "phase": phase}


def _arm(model, data, side, target, blend):
    current = measured_arm(model, data, side)
    goal = current + blend * (target - current) if blend < 1 else target
    for actuator, value in zip(arm_ids(model, side), goal):
        lo, hi = model.actuator_ctrlrange[actuator]
        data.ctrl[actuator] = float(np.clip(value, lo, hi))


def _hand(model, data, side, amount):
    amount = float(np.clip(amount, 0, 1))
    for actuator, opened, closed in zip(hand_ids(model, side), OPEN, WRAP):
        lo, hi = model.actuator_ctrlrange[actuator]
        data.ctrl[actuator] = float(np.clip((1 - amount) * opened + amount * closed, lo, hi))


def _stop_on_contact(model, data, side):
    touching = set()
    for i in range(data.ncon):
        names = {model.geom(data.contact[i].geom1).name, model.geom(data.contact[i].geom2).name}
        digit = next((name for name in names if name.startswith(f"{side}_")), "")
        if digit:
            touching.add(digit.split("_")[1])
    for actuator in hand_ids(model, side):
        digit = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator).split("_")[1]
        if digit in touching:
            joint = model.actuator_trnid[actuator, 0]
            data.ctrl[actuator] = data.qpos[model.jnt_qposadr[joint]]


def push_one_item(model, data):
    """Slide the cube into the carton with the palm. Returns True if it stays inside."""
    from pack.scene import measured_arm

    cube_adr = int(model.joint("demo_cube_free").qposadr[0])
    data.qpos[cube_adr:cube_adr + 7] = [0.02, -0.30, 1.081, 1, 0, 0, 0]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    home = measured_arm(model, data, "right")
    ik = load_ik()
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    mujoco.mj_forward(model, scratch)
    aim = (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
    delta = np.array([-0.026, -0.001, 0.032])
    cube0 = data.body("demo_cube").xpos.copy()
    carton = data.body("demo_carton").xpos.copy()
    points = [
        cube0 + np.array([-0.03, 0.0, 0.08]),
        cube0 + np.array([0.0, 0.0, 0.08]),
        carton + np.array([0.0, 0.0, 0.06]),
    ]
    goals = [home]
    for point in points:
        q, err, _ = ik(model, scratch, "right", point - delta, aim=aim, starts=3, iters=40, seed=1)
        goals.append(np.asarray(q, float))
    steps = (80, 160, 120, 140)
    for _ in range(60):
        mujoco.mj_step(model, data)
    for i in range(len(goals) - 1):
        n = steps[i + 1]
        for s in range(n):
            blend = (s + 1) / n
            q = (1 - blend) * goals[i] + blend * goals[i + 1]
            for act, val in zip(arm_ids(model, "right"), q):
                lo, hi = model.actuator_ctrlrange[act]
                data.ctrl[act] = float(np.clip(val, lo, hi))
            for _ in range(6):
                mujoco.mj_step(model, data)
    for _ in range(40):
        mujoco.mj_step(model, data)
    dist = float(np.linalg.norm(data.body("demo_cube").xpos[:2] - carton[:2]))
    return dist < 0.05, dist


def _flaps(model, data, blend):
    for name in ("front", "back", "left", "right"):
        joint = model.joint(f"demo_flap_{name}")
        data.qpos[joint.qposadr] = 0.7 + blend * 1.4
    mujoco.mj_forward(model, data)
