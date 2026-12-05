"""One grasp attempt, used by the executor and by the rollout check.

The approach that tracks on this arm is a minimum-jerk joint move to a
continuation-IK solution. A single position-target jump stalls.
"""

from __future__ import annotations

import mujoco
import numpy as np

from gt_pickplace.gt import digit_forces, object_in_palm
from gt_pickplace.hand import close_step, grasp_verified, open_hand
from gt_pickplace.ik import hand_aim_forward, solve
from gt_pickplace.motion import hold, min_jerk
from gt_pickplace.scene import read_arm


def _copy(model, data):
    scratch = mujoco.MjData(model)
    if hasattr(mujoco, "mj_copyData"):
        mujoco.mj_copyData(scratch, model, data)
    else:
        scratch.qpos[:] = data.qpos
        scratch.qvel[:] = data.qvel
        scratch.ctrl[:] = data.ctrl
        scratch.time = data.time
        mujoco.mj_forward(model, scratch)
    return scratch


def _goto(model, data, side, target, aim, seconds=0.8, iters=50):
    q, err, ang = solve(
        model, data, side, target, aim=aim, iters=iters, starts=1, pos_tol=0.005, ori_weight=0.25,
    )
    if err > 0.03:
        return err
    min_jerk(model, data, side, q, seconds)
    return err


def attempt_lift(model, data, handles, side, cfg, xy_offset=(0.0, 0.0), z_offset=0.03, aim=None) -> dict:
    """Approach, close until contact, lift 5 cm. Returns a score dict. Mutates data."""
    if aim is None:
        aim = hand_aim_forward(side)
    obj = data.xpos[handles.object_body].copy()
    z0 = float(obj[2])
    above = obj + np.array([xy_offset[0], xy_offset[1], 0.10])
    grasp = obj + np.array([xy_offset[0], xy_offset[1], z_offset])
    err = _goto(model, data, side, above, aim, seconds=0.9)
    if err > 0.03:
        return {"lifted": False, "reason": "NO_IK", "err": err, "rise": 0.0}
    err = _goto(model, data, side, grasp, aim, seconds=0.8)
    if err > 0.03:
        return {"lifted": False, "reason": "NO_IK", "err": err, "rise": 0.0}
    goals = {
        "index_q1": cfg.hand.finger_close,
        "middle_q1": cfg.hand.finger_close,
        "ring_q1": cfg.hand.finger_close * 0.9,
        "pinky_q1": cfg.hand.finger_close * 0.8,
        "thumb_q1": cfg.hand.opposition_thumb_q1,
        "thumb_q2": cfg.hand.thumb_flex,
    }
    forces = {}
    for _ in range(int(1.2 / model.opt.timestep)):
        forces = close_step(
            model, data, side, handles.finger_geoms, handles.object_geom,
            goals, cfg.hand.close_rate, cfg.hand.squeeze_rad, cfg.hand.touch_force,
        )
        mujoco.mj_step(model, data)
    if not grasp_verified(forces, cfg.hand.grasp_force):
        # One more squeeze with a slightly higher cap, still under the actuator limit.
        for _ in range(int(0.6 / model.opt.timestep)):
            for name, goal in goals.items():
                aid = model.actuator(f"{side}_{name}").id
                data.ctrl[aid] = float(np.clip(goal, *model.actuator_ctrlrange[aid]))
            mujoco.mj_step(model, data)
        forces = digit_forces(model, data, handles.finger_geoms, handles.object_geom, side)
    if not grasp_verified(forces, cfg.hand.grasp_force):
        return {"lifted": False, "reason": "NO_CONTACT", "forces": forces, "rise": 0.0, "err": err}
    palm_rel = object_in_palm(model, data, side, handles.object_body).copy()
    for _ in range(4):
        target = data.site(f"{side}_palm").xpos.copy()
        target[2] += 0.02
        err = _goto(model, data, side, target, aim, seconds=0.45, iters=30)
    rise = float(data.xpos[handles.object_body][2] - z0)
    drift = float(np.linalg.norm(object_in_palm(model, data, side, handles.object_body) - palm_rel))
    lifted = rise >= 0.04 and drift < 0.04
    return {
        "lifted": lifted,
        "reason": "OK" if lifted else "SLIP_ON_LIFT",
        "rise": rise,
        "drift": drift,
        "forces": {k: round(v, 2) for k, v in forces.items()},
        "err": err,
        "q": read_arm(model, data, side).copy(),
    }


def rollout_lift(model, data, handles, side, cfg, **kwargs) -> dict:
    scratch = _copy(model, data)
    return attempt_lift(model, scratch, handles, side, cfg, **kwargs)


def park_other(model, data, side, cfg) -> None:
    other = "left" if side == "right" else "right"
    sign = 1.0 if other == "left" else -1.0
    aim = hand_aim_forward(other)
    target = np.array([-0.05, sign * 0.32, 1.35])
    q, err, _ang = solve(model, data, other, target, aim=aim, iters=80, starts=4, seed=0)
    if err < 0.04:
        min_jerk(model, data, other, q, 1.0)
        open_hand(model, data, other)
        hold(model, data, 0.2)
