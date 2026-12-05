"""Section 10 success checker. Standalone: it only reads a simulator state."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from gt_pickplace.config import SuccessCfg
from gt_pickplace.gt import body_velocity


def _yaw_pitch_roll_delta(q_now, q_ref) -> float:
    # Relative quaternion angle in degrees.
    # q is w, x, y, z
    rel = _quat_mul(_quat_conj(q_ref), q_now)
    w = float(np.clip(rel[0], -1, 1))
    return math.degrees(2 * math.acos(abs(w)))


def _quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def check(model, data, object_body: int, carton_body: int, carton_ref_pos, carton_ref_quat, cfg: SuccessCfg, vertices=None) -> dict:
    pos = data.xpos[object_body]
    center = data.xpos[carton_body]
    half_x = cfg.inner_half[0] - cfg.inner_shrink
    half_y = cfg.inner_half[1] - cfg.inner_shrink
    # Wall top is 0.15 m above the carton body origin (walls size 0.075 at pos z 0.075).
    wall_top = float(center[2] + 0.15)
    inside_xy = abs(pos[0] - center[0]) < half_x and abs(pos[1] - center[1]) < half_y
    below_rim = pos[2] < wall_top - 0.01
    lin, ang = body_velocity(model, data, object_body)
    resting = float(np.linalg.norm(lin)) < cfg.rest_lin and float(np.linalg.norm(ang)) < cfg.rest_ang
    released = not _robot_contact(model, data, object_body)
    carton_shift = float(np.linalg.norm(data.xpos[carton_body] - np.asarray(carton_ref_pos)))
    carton_rot = _yaw_pitch_roll_delta(data.xquat[carton_body], np.asarray(carton_ref_quat, dtype=float))
    carton_ok = carton_shift < cfg.carton_pos_tol and carton_rot < cfg.carton_ang_tol_deg
    soft_ok = True
    if vertices is not None and len(vertices):
        inside = 0
        for vertex in vertices:
            if abs(vertex[0] - center[0]) < half_x and abs(vertex[1] - center[1]) < half_y and vertex[2] < wall_top - 0.01:
                inside += 1
        soft_ok = inside / len(vertices) >= cfg.soft_vertex_fraction
    ok = bool(inside_xy and below_rim and resting and released and carton_ok and soft_ok)
    return {
        "success": ok,
        "inside_xy": bool(inside_xy),
        "below_rim": bool(below_rim),
        "resting": bool(resting),
        "released": bool(released),
        "carton_ok": bool(carton_ok),
        "carton_shift_m": carton_shift,
        "carton_rot_deg": carton_rot,
        "soft_ok": bool(soft_ok),
        "lin": float(np.linalg.norm(lin)),
        "ang": float(np.linalg.norm(ang)),
    }


def _object_geom(model, body_id: int) -> int:
    for i in range(model.ngeom):
        if int(model.geom_bodyid[i]) == int(body_id):
            return i
    return -1


def _robot_contact(model, data, object_body: int) -> bool:
    geom = _object_geom(model, object_body)
    if geom < 0:
        return False
    for i in range(data.ncon):
        contact = data.contact[i]
        pair = (int(contact.geom1), int(contact.geom2))
        if geom not in pair:
            continue
        other = pair[1] if pair[0] == geom else pair[0]
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[other])) or ""
        if body.startswith(("openarm_", "left_", "right_", "head")) or "hand" in body or "palm" in body:
            return True
    return False
