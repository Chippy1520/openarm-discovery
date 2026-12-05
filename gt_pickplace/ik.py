"""Damped least-squares IK on the palm site.

Solved on a scratch MjData so the live simulation is not moved.
A 7-DoF arm has one spare degree; a null-space term holds the current posture.
"""

from __future__ import annotations

import mujoco
import numpy as np

from gt_pickplace.scene import arm_dofadr, arm_qposadr


def _limits(model, side):
    joints = [model.joint(f"openarm_{side}_joint{k}").id for k in range(1, 8)]
    return model.jnt_range[joints, 0], model.jnt_range[joints, 1]


def hand_aim_down(yaw: float = 0.0):
    """Fingers down, palm normal horizontal at yaw. Thumb approaches from -body-x."""
    fingers = np.array([0.0, 0.0, -1.0])
    palm = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    return fingers, palm


def hand_aim_forward(side: str):
    """Fingers forward and down, palm down. Reaches the carton; the rig's own aim."""
    inward = 1.0 if side == "right" else -1.0
    fingers = np.array([1.0, 0.15 * inward, -0.65])
    fingers /= np.linalg.norm(fingers)
    palm = np.array([0.0, 0.0, -1.0])
    palm = palm - fingers * np.dot(palm, fingers)
    palm /= np.linalg.norm(palm)
    return fingers, palm


def solve(
    model,
    data,
    side: str,
    target,
    aim=None,
    iters: int = 180,
    starts: int = 6,
    seed: int = 0,
    pos_tol: float = 0.004,
    ori_weight: float = 0.3,
    damping: float = 1e-3,
    q0=None,
) -> tuple[np.ndarray, float, float]:
    """Return (q, position_error_m, finger_aim_error_deg). Does not write `data`.

    The first start is the current arm pose. Later starts are uniform in the
    joint limits. Damping stays small: a large damping term sticks this arm
    in the raised ready pose and never finds the low grasp configuration.
    """
    qadr = arm_qposadr(model, side)
    dadr = arm_dofadr(model, side)
    lo, hi = _limits(model, side)
    sid = model.site(f"{side}_palm").id
    bid = model.body(f"{side}_base").id
    target = np.asarray(target, dtype=float)
    rng = np.random.default_rng(seed)
    current = np.array([data.qpos[a] for a in qadr], dtype=float)
    if aim is None:
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        mujoco.mj_kinematics(model, scratch)
        rotation = scratch.xmat[bid].reshape(3, 3)
        f_des = rotation[:, 2].copy()
        n_des = rotation[:, 1].copy()
    else:
        f_des = np.asarray(aim[0], dtype=float)
        f_des = f_des / np.linalg.norm(f_des)
        n_des = np.asarray(aim[1], dtype=float)
        n_des = n_des - f_des * np.dot(n_des, f_des)
        n_des = n_des / np.linalg.norm(n_des)
    best = None
    jp = np.zeros((3, model.nv))
    jr = np.zeros((3, model.nv))
    seeds = [current if q0 is None else np.asarray(q0, dtype=float)]
    seeds.append(np.zeros(7))
    for _ in range(max(0, starts - 1)):
        seeds.append(rng.uniform(lo, hi))
    for q_init in seeds:
        q = np.clip(np.asarray(q_init, dtype=float), lo, hi)
        scratch = mujoco.MjData(model)
        scratch.qpos[:] = data.qpos
        for _ in range(iters):
            scratch.qpos[qadr] = q
            mujoco.mj_kinematics(model, scratch)
            mujoco.mj_comPos(model, scratch)
            rotation = scratch.xmat[bid].reshape(3, 3)
            pos_err = target - scratch.site_xpos[sid]
            ori_err = 0.5 * (np.cross(rotation[:, 2], f_des) + np.cross(rotation[:, 1], n_des))
            if np.linalg.norm(pos_err) < pos_tol and np.linalg.norm(ori_err) < 0.05:
                break
            error = np.r_[pos_err, ori_weight * ori_err]
            mujoco.mj_jacSite(model, scratch, jp, jr, sid)
            jac = np.r_[jp[:, dadr], ori_weight * jr[:, dadr]]
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), error)
            q = np.clip(q + np.clip(step, -0.2, 0.2), lo, hi)
        scratch.qpos[qadr] = q
        mujoco.mj_kinematics(model, scratch)
        rotation = scratch.xmat[bid].reshape(3, 3)
        perr = float(np.linalg.norm(target - scratch.site_xpos[sid]))
        aerr = float(np.degrees(np.arccos(np.clip(np.dot(rotation[:, 2], f_des), -1, 1))))
        score = perr + 0.002 * aerr
        if best is None or score < best[0]:
            best = (score, q.copy(), perr, aerr)
    return best[1], best[2], best[3]


def reachable(model, data, side, target, aim=None, tol=0.015, seed=0) -> bool:
    _q, err, _ang = solve(model, data, side, target, aim=aim, iters=120, starts=4, seed=seed, pos_tol=tol)
    return err < tol
