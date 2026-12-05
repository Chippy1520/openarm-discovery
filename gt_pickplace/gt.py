"""Ground-truth readers. The teacher may use these. A camera policy must not."""

from __future__ import annotations

import mujoco
import numpy as np


def body_pose(model, data, body: str | int) -> dict:
    bid = model.body(body).id if isinstance(body, str) else body
    return {
        "pos": data.xpos[bid].copy(),
        "mat": data.xmat[bid].reshape(3, 3).copy(),
        "quat": data.xquat[bid].copy(),
    }


def body_velocity(model, data, body: str | int) -> tuple[np.ndarray, np.ndarray]:
    bid = model.body(body).id if isinstance(body, str) else body
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, vel, 0)
    # mj_objectVelocity returns angular then linear in the world frame when flg_local=0
    return vel[3:].copy(), vel[:3].copy()


def contact_force(model, data, geom_ids: list[int], object_geom: int) -> float:
    total = 0.0
    wanted = set(geom_ids)
    for i in range(data.ncon):
        contact = data.contact[i]
        pair = {int(contact.geom1), int(contact.geom2)}
        if object_geom not in pair or not (pair & wanted):
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, force)
        total += float(force[0])
    return total


def digit_forces(model, data, finger_geoms: dict[str, list[int]], object_geom: int, side: str) -> dict[str, float]:
    out = {}
    for digit in ("palm", "thumb", "index", "middle", "ring", "pinky"):
        out[digit] = contact_force(model, data, finger_geoms.get(f"{side}_{digit}", []), object_geom)
    return out


def object_in_palm(model, data, side: str, object_body: int) -> np.ndarray:
    """Object position in the palm site frame (site x along body x, etc.)."""
    bid = model.body(f"{side}_base").id
    rotation = data.xmat[bid].reshape(3, 3)
    palm = data.site(f"{side}_palm").xpos
    return rotation.T @ (data.xpos[object_body] - palm)


def robot_touching_object(model, data, object_geom: int) -> bool:
    for i in range(data.ncon):
        contact = data.contact[i]
        if int(contact.geom1) == object_geom or int(contact.geom2) == object_geom:
            other = int(contact.geom2) if int(contact.geom1) == object_geom else int(contact.geom1)
            body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[other]) or ""
            if body.startswith(("openarm_", "left_", "right_", "head")) or "hand" in body:
                return True
    return False
