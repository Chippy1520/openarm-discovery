"""State machine. Recovers until the object is in the carton, or a CI cap says GAVE_UP."""

from __future__ import annotations

import time

import mujoco
import numpy as np

from gt_pickplace.feasibility import desk_span, nearer_arm, on_desk, outside_carton, pose_feasible, sample_spawn
from gt_pickplace.hand import close_step, grasp_verified
from gt_pickplace.ik import hand_aim_forward, solve
from gt_pickplace.motion import hold, min_jerk
from gt_pickplace.scene import compile_scene, quat_from_yaw, read_arm
from gt_pickplace.gt import digit_forces
from gt_pickplace.success import check

# Palm sits behind the object so the closing fingers pinch instead of sweeping.
# Measured on this hand: object + (-0.03, 0, 0.03) lifts a 4 cm cube.
GRASP_OFFSET = np.array([-0.03, 0.0, 0.03])
CLOSE = {
    "index_q1": 1.50,
    "middle_q1": 1.50,
    "ring_q1": 1.35,
    "pinky_q1": 1.10,
    "thumb_q1": -1.06,
    "thumb_q2": 1.55,
}


class GaveUp(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _hold_hand(model, data, side: str) -> None:
    for name, goal in CLOSE.items():
        aid = model.actuator(f"{side}_{name}").id
        data.ctrl[aid] = float(np.clip(goal, *model.actuator_ctrlrange[aid]))


def _open_hand(model, data, side: str, seconds: float = 0.7) -> None:
    n = int(seconds / model.opt.timestep)
    for _ in range(n):
        for name in CLOSE:
            data.ctrl[model.actuator(f"{side}_{name}").id] = 0.0
        mujoco.mj_step(model, data)


def _goto(model, data, side, target, seconds=1.4, starts=4, keep_hand=False) -> float:
    """Move to a palm target. Returns the tracked position error, not the IK error."""
    aim = hand_aim_forward(side)
    q, err, _ang = solve(model, data, side, target, aim=aim, iters=140, starts=starts, seed=1)
    if err > 0.025:
        return err
    if keep_hand:
        _hold_hand(model, data, side)
    min_jerk(model, data, side, q, seconds)
    if keep_hand:
        _hold_hand(model, data, side)
    palm = data.site(f"{side}_palm").xpos
    return float(np.linalg.norm(palm - np.asarray(target)))


def _close(model, data, handles, side, seconds=1.6, gentle=False) -> dict:
    n = int(seconds / model.opt.timestep)
    forces = {}
    if not gentle:
        for _ in range(n):
            _hold_hand(model, data, side)
            mujoco.mj_step(model, data)
            forces = digit_forces(model, data, handles.finger_geoms, handles.object_geom, side)
        return forces
    for _ in range(n):
        forces = close_step(
            model, data, side, handles.finger_geoms, handles.object_geom,
            CLOSE, 0.45, 0.15, 0.25,
        )
        mujoco.mj_step(model, data)
    return forces


def _approach(model, data, handles, side) -> tuple[float, bool]:
    """Stage clear of the object, then creep to the pinch.

    A 4 cm cube uses the measured stage. Anything taller would put that stage
    inside the body, so those start further out and pinch just above the top.
    """
    obj = data.xpos[handles.object_body].copy()
    sign = 1.0 if side == "left" else -1.0
    geom = model.geom(handles.object_geom)
    tall = float(geom.size[2] if model.geom_type[handles.object_geom] != 5 else geom.size[1]) > 0.03
    if tall:
        stage = np.array([0.02, obj[1] + sign * 0.10, max(1.18, obj[2] + 0.08)])
        top = obj[2] + float(geom.size[1] if model.geom_type[handles.object_geom] == 5 else geom.size[2])
        grasp = np.array([obj[0], obj[1], top + 0.015])
        gentle = True
    else:
        stage = np.array([obj[0], sign * 0.30, 1.24])
        grasp = obj + GRASP_OFFSET
        gentle = False
    err = _goto(model, data, side, stage, seconds=2.0, starts=6)
    if err > 0.02:
        return err, gentle
    err = _creep(model, data, side, grasp, keep_hand=False)
    return err, gentle


def _off_table(data, handles) -> bool:
    """The desk's near edge is x = -0.15. Past that, the cube has left the table."""
    return float(data.xpos[handles.object_body][0]) < -0.08


def _object_xy_inside(data, handles, cfg) -> bool:
    pos = data.xpos[handles.object_body]
    center = data.xpos[handles.carton_body]
    hx = cfg.success.inner_half[0] - cfg.success.inner_shrink
    hy = cfg.success.inner_half[1] - cfg.success.inner_shrink
    return abs(pos[0] - center[0]) < hx and abs(pos[1] - center[1]) < hy


def _creep(model, data, side, target, keep_hand=False) -> float:
    """Reach a palm target by small continuation steps. A direct jump to a
    far IK solution often collides and stalls; creeping from a reached pose does not.
    """
    aim = hand_aim_forward(side)
    palm = data.site(f"{side}_palm").xpos.copy()
    goal = np.asarray(target, dtype=float)
    distance = float(np.linalg.norm(goal - palm))
    steps = max(1, int(np.ceil(distance / 0.02)))
    err = 0.0
    for i in range(1, steps + 1):
        point = palm + (goal - palm) * (i / steps)
        q, err, _ang = solve(model, data, side, point, aim=aim, iters=40, starts=1, seed=1)
        if err > 0.02:
            return err
        if keep_hand:
            _hold_hand(model, data, side)
        min_jerk(model, data, side, q, 0.55)
        if keep_hand:
            _hold_hand(model, data, side)
    return float(np.linalg.norm(data.site(f"{side}_palm").xpos - goal))


def run_attempt(model, data, handles, side, cfg) -> str:
    """One pick-and-place. Returns a failure reason, or '' if the checker passes."""
    sign = 1.0 if side == "left" else -1.0
    err, gentle = _approach(model, data, handles, side)
    if err > 0.02:
        return "NO_IK"
    forces = _close(model, data, handles, side, gentle=gentle)
    if not grasp_verified(forces, cfg.hand.grasp_force):
        return "NO_CONTACT"
    if _off_table(data, handles):
        return "OBJECT_OFF_DESK"
    z0 = float(data.xpos[handles.object_body][2])
    # Lift straight up. Do not let the arm fold back off the near edge.
    palm = data.site(f"{side}_palm").xpos.copy()
    err = _creep(model, data, side, palm + np.array([0.0, 0.0, 0.10]), keep_hand=True)
    if _off_table(data, handles):
        return "OBJECT_OFF_DESK"
    if float(data.xpos[handles.object_body][2]) - z0 < 0.03:
        return "SLIP_ON_LIFT"
    carton = np.array(cfg.layout.carton_pos)
    # Stay over the desk, then over the opening. No waypoint behind the robot.
    carry_points = [
        np.array([0.08, sign * 0.12, 1.28]),
        np.array([carton[0] - 0.06, carton[1], 1.30]),
    ]
    for point in carry_points:
        err = _creep(model, data, side, point, keep_hand=True)
        if err > 0.03:
            return "NO_IK"
        if _off_table(data, handles):
            return "OBJECT_OFF_DESK"
        if float(data.xpos[handles.object_body][2]) < cfg.layout.wall_top_z:
            return "SLIP_ON_CARRY"
    if not _object_xy_inside(data, handles, cfg):
        return "MISSED_OPENING"
    _open_hand(model, data, side, 0.8)
    palm = data.site(f"{side}_palm").xpos.copy()
    _creep(model, data, side, palm + np.array([0.0, 0.0, 0.08]), keep_hand=False)
    hold(model, data, cfg.success.rest_time + 0.4)
    verdict = check(
        model, data, handles.object_body, handles.carton_body,
        data.xpos[handles.carton_body], data.xquat[handles.carton_body], cfg.success,
    )
    return "" if verdict["success"] else "MISSED_OPENING"


def execute(cfg, kind: str, seed: int) -> dict:
    """Run until success, respawning on an unrecoverable state. Deterministic in seed."""
    rng = np.random.default_rng(seed)
    started = time.time()
    resets = 0
    attempts = 0
    reasons = []
    span = None
    while True:
        if cfg.wall_clock_limit is not None and time.time() - started > cfg.wall_clock_limit:
            return _result(False, "GAVE_UP", "WALL_CLOCK", seed, kind, attempts, resets, reasons)
        if cfg.max_resets is not None and resets > cfg.max_resets:
            return _result(False, "GAVE_UP", reasons[-1] if reasons else "MAX_RESETS", seed, kind, attempts, resets, reasons)
        spec = sample_spawn(rng, kind, cfg, span or {"x": (-0.15, 0.65), "y": (-0.7, 0.7), "z": cfg.layout.desk_height})
        model, data, handles = compile_scene(
            cfg, kind, spec["size"], spec["mass"], spec["friction"], spec["pos"], quat_from_yaw(spec["yaw"]),
        )
        if span is None:
            span = desk_span(model, data)
        side = nearer_arm(float(data.xpos[handles.object_body][1]))
        attempts += 1
        # The carton reference is the pose at the start of the attempt.
        carton_pos = data.xpos[handles.carton_body].copy()
        carton_quat = data.xquat[handles.carton_body].copy()
        reason = _attempt_checked(model, data, handles, side, cfg, carton_pos, carton_quat)
        if reason == "":
            return _result(True, "SUCCESS", "", seed, kind, attempts, resets, reasons, model, data, handles)
        reasons.append(reason)
        if reason in ("NO_IK", "NO_CONTACT", "SLIP_ON_LIFT"):
            # Same spawn, one more try is unlikely to change. Count a reset and resample.
            resets += 1
            continue
        resets += 1


def _attempt_checked(model, data, handles, side, cfg, carton_pos, carton_quat) -> str:
    reason = run_attempt(model, data, handles, side, cfg)
    if reason:
        return reason
    verdict = check(model, data, handles.object_body, handles.carton_body, carton_pos, carton_quat, cfg.success)
    return "" if verdict["success"] else "MISSED_OPENING"


def _result(ok, status, reason, seed, kind, attempts, resets, reasons, model=None, data=None, handles=None) -> dict:
    return {
        "success": ok,
        "status": status,
        "reason": reason,
        "seed": seed,
        "kind": kind,
        "attempts": attempts,
        "resets": resets,
        "reasons": list(reasons),
        "model": model,
        "data": data,
        "handles": handles,
    }
