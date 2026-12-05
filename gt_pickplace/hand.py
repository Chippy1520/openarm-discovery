"""Hand calibration and the close-until-contact policy."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from gt_pickplace.gt import digit_forces
from gt_pickplace.scene import HAND_ACTUATORS


TIP = {
    "index": "{side}_index_mesh_coll_2",
    "middle": "{side}_middle_mesh_coll_2",
    "ring": "{side}_ring_mesh_coll_2",
    "pinky": "{side}_pinky_mesh_coll_2",
    "thumb": "{side}_thumb_hull_mesh_2",
}


def _set_finger(model, data, side, finger, q1):
    data.qpos[model.joint(f"{side}_{finger}_q1").qposadr[0]] = q1
    q2_name = f"{side}_{finger}_q2"
    try:
        data.qpos[model.joint(q2_name).qposadr[0]] = min(1.844, 1.0585 * q1)
    except Exception:
        pass


def _tip(model, data, side, digit) -> np.ndarray:
    return data.geom(TIP[digit].format(side=side)).xpos.copy()


def calibrate(model, data, side: str = "right") -> dict:
    """Find opposition. Thumb rotation alone, with the thumb straight, never
    meets the index. The sweep therefore flexes the thumb and curls the
    fingers, which is the only pose in which they can reach each other.
    """
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    best = None
    samples = []
    for thumb_q1 in np.linspace(0.0, -1.74, 13):
        for thumb_q2 in np.linspace(0.4, 1.74, 8):
            for finger in (0.8, 1.2, 1.6):
                for name in ("index", "middle", "ring", "pinky"):
                    _set_finger(model, scratch, side, name, finger)
                scratch.qpos[model.joint(f"{side}_thumb_q1").qposadr[0]] = thumb_q1
                scratch.qpos[model.joint(f"{side}_thumb_q2").qposadr[0]] = thumb_q2
                mujoco.mj_kinematics(model, scratch)
                dist = float(np.linalg.norm(_tip(model, scratch, side, "thumb") - _tip(model, scratch, side, "index")))
                samples.append((dist, float(thumb_q1), float(thumb_q2), float(finger)))
                if best is None or dist < best[0]:
                    best = (dist, float(thumb_q1), float(thumb_q2), float(finger))
    # Curl path at the saved opposition, fingers from open to closed.
    path = []
    for finger in np.linspace(0.0, 1.74, 8):
        for name in ("index", "middle", "ring", "pinky"):
            _set_finger(model, scratch, side, name, finger)
        scratch.qpos[model.joint(f"{side}_thumb_q1").qposadr[0]] = best[1]
        scratch.qpos[model.joint(f"{side}_thumb_q2").qposadr[0]] = best[2]
        mujoco.mj_kinematics(model, scratch)
        bid = model.body(f"{side}_base").id
        rotation = scratch.xmat[bid].reshape(3, 3)
        palm = scratch.site(f"{side}_palm").xpos
        path.append({
            "finger_q1": float(finger),
            "index_palm": (rotation.T @ (_tip(model, scratch, side, "index") - palm)).tolist(),
            "thumb_palm": (rotation.T @ (_tip(model, scratch, side, "thumb") - palm)).tolist(),
        })
    # Pocket: volume between palm, a mid curl, and the thumb. Non-empty if the
    # three points are not colinear and span more than 1 cm.
    a = np.array(path[3]["index_palm"])
    b = np.array(path[3]["thumb_palm"])
    # Triangle between the palm site, the index tip and the thumb tip.
    # Non-empty if those three are not colinear.
    pocket = float(0.5 * np.linalg.norm(np.cross(a, b)))
    return {
        "side": side,
        "opposition_thumb_q1": best[1],
        "thumb_flex": best[2],
        "finger_at_opposition": best[3],
        "tip_distance_m": best[0],
        "pocket_volume": pocket,
        "curl_path": path,
        "pass": best[0] < 0.02 and pocket > 1e-4,
    }


def save_calibration(result: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(result, indent=2) + "\n")


def close_step(model, data, side: str, finger_geoms, object_geom, goals: dict, rate: float, squeeze: float, touch: float) -> dict[str, float]:
    """Advance each finger toward its goal unless it is already touching.

    A touching finger holds ctrl at q + squeeze, which caps torque near kp*squeeze.
    """
    forces = digit_forces(model, data, finger_geoms, object_geom, side)
    dt = float(model.opt.timestep)
    for actuator, goal in goals.items():
        aid = model.actuator(f"{side}_{actuator}").id
        q = float(data.qpos[model.jnt_qposadr[model.actuator_trnid[aid, 0]]])
        digit = actuator.split("_")[0]
        touching = forces.get(digit, 0.0) >= touch
        lo, hi = model.actuator_ctrlrange[aid]
        if touching:
            command = q + squeeze * np.sign(goal - q if abs(goal - q) > 1e-4 else (1 if goal >= 0 else -1))
        else:
            command = float(data.ctrl[aid]) + float(np.clip(goal - data.ctrl[aid], -rate * dt, rate * dt))
        # Squeeze cap even while approaching, so a stalled finger cannot wind up torque.
        command = q + float(np.clip(command - q, -squeeze * 2, squeeze * 2))
        data.ctrl[aid] = float(np.clip(command, lo, hi))
    return forces


def open_hand(model, data, side: str) -> None:
    for actuator in HAND_ACTUATORS:
        aid = model.actuator(f"{side}_{actuator}").id
        data.ctrl[aid] = 0.0


def grasp_verified(forces: dict[str, float], threshold: float = 0.2) -> bool:
    touching = [name for name, force in forces.items() if force >= threshold and name != "palm"]
    return "thumb" in touching and len(touching) >= 2
