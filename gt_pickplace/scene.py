"""Load a copy of the private scene and apply the section-3 fixes in memory.

The private scene.xml is never written.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from gt_pickplace.config import Config

# Raised ready pose. Zero pose hangs the hands through the desk, so every
# scored run starts here. Values are the rig's known clear pose.
HOME = {
    "openarm_left_joint1": 0.081752,
    "openarm_left_joint2": -0.041928,
    "openarm_left_joint3": 0.197118,
    "openarm_left_joint4": 1.895102,
    "openarm_left_joint5": -0.013478,
    "openarm_left_joint6": 0.113181,
    "openarm_left_joint7": 0.876178,
    "openarm_right_joint1": -0.081752,
    "openarm_right_joint2": 0.041929,
    "openarm_right_joint3": -0.197119,
    "openarm_right_joint4": 1.895102,
    "openarm_right_joint5": 0.013472,
    "openarm_right_joint6": -0.113177,
    "openarm_right_joint7": -0.876178,
}

FINGERS = ("index", "middle", "ring", "pinky")
HAND_ACTUATORS = ("index_q1", "middle_q1", "ring_q1", "pinky_q1", "thumb_q1", "thumb_q2")
OBJECT_NAME = "gt_object"


@dataclass
class Handles:
    object_body: int
    object_geom: int
    carton_body: int
    desk_joint: int
    finger_geoms: dict[str, list[int]]


def apply_fixes(spec: mujoco.MjSpec, cfg: Config) -> None:
    """Section 3. Operates on an MjSpec copy, not the file."""
    for eq in list(spec.equalities):
        if not eq.name:
            spec.delete(eq)
    if cfg.carton == "fixed":
        spec.delete(spec.joint("carton_free"))
    spec.body("carton").pos = list(cfg.layout.carton_pos)
    # Park the stock items. They are not the task object. Fix them so they
    # cannot fall and spam contacts.
    for name, pos in (
        ("item_box", [4.0, 0.0, 0.3]),
        ("item_bottle", [4.0, 1.0, 0.3]),
        ("item_pouch", [4.0, -1.0, 0.3]),
    ):
        spec.body(name).pos = pos
        try:
            spec.delete(spec.joint(f"{name}_free"))
        except Exception:
            pass


def add_object(spec: mujoco.MjSpec, kind: str, size: np.ndarray, mass: float, friction: float, pos, quat) -> None:
    body = spec.worldbody.add_body(name=OBJECT_NAME, pos=list(pos), quat=list(quat))
    body.add_freejoint(name=f"{OBJECT_NAME}_free")
    rgba = {"cuboid": [0.2, 0.45, 0.85, 1], "cylinder": [0.85, 0.3, 0.2, 1], "packet": [0.85, 0.75, 0.2, 1]}[kind]
    if kind == "cylinder":
        # size argument is (radius, half-height)
        geom_size = [float(size[0]), float(size[1]), 0.0]
        gtype = mujoco.mjtGeom.mjGEOM_CYLINDER
    else:
        geom_size = [float(v) for v in size]
        gtype = mujoco.mjtGeom.mjGEOM_BOX
    body.add_geom(
        name=OBJECT_NAME,
        type=gtype,
        size=geom_size,
        mass=float(mass),
        rgba=rgba,
        friction=[float(friction), 0.01, 0.001],
        condim=4,
        priority=1,
    )


def sync_ctrl(model, data) -> None:
    """Section 3.1. Position actuators must start at the joint angle, not 0."""
    for i in range(model.nu):
        joint = model.actuator_trnid[i, 0]
        data.ctrl[i] = data.qpos[model.jnt_qposadr[joint]]


def apply_home(model, data, tilt: float = -0.9) -> None:
    for name, value in HOME.items():
        data.qpos[model.joint(name).qposadr[0]] = value
    data.qpos[model.joint("head_tilt").qposadr[0]] = tilt
    data.qpos[model.joint("head_pan").qposadr[0]] = 0.0
    for side in ("left", "right"):
        for actuator in HAND_ACTUATORS:
            data.qpos[model.joint(f"{side}_{actuator}").qposadr[0]] = 0.0
    sync_ctrl(model, data)
    # Desk stays at its key value. Do not command 0.
    desk = model.actuator("desk_height").id
    data.ctrl[desk] = float(data.qpos[model.joint("desk_height").qposadr[0]])
    mujoco.mj_forward(model, data)


def finger_geom_ids(model) -> dict[str, list[int]]:
    groups = {}
    for side in ("left", "right"):
        for finger in (*FINGERS, "thumb", "palm"):
            groups[f"{side}_{finger}"] = []
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        for side in ("left", "right"):
            if not name.startswith(f"{side}_"):
                continue
            if "palm" in name and "coll" in name:
                groups[f"{side}_palm"].append(i)
            for finger in FINGERS:
                if name.startswith(f"{side}_{finger}_") and "coll" in name:
                    groups[f"{side}_{finger}"].append(i)
            if "thumb" in name and ("coll" in name or "hull" in name):
                groups[f"{side}_thumb"].append(i)
    return groups


def compile_scene(cfg: Config, kind: str, size: np.ndarray, mass: float, friction: float, pos, quat):
    spec = mujoco.MjSpec.from_file(str(cfg.scene))
    apply_fixes(spec, cfg)
    add_object(spec, kind, size, mass, friction, pos, quat)
    model = spec.compile()
    data = mujoco.MjData(model)
    apply_home(model, data, cfg.head_tilt)
    handles = Handles(
        object_body=model.body(OBJECT_NAME).id,
        object_geom=model.geom(OBJECT_NAME).id,
        carton_body=model.body("carton").id,
        desk_joint=model.joint("desk_height").id,
        finger_geoms=finger_geom_ids(model),
    )
    return model, data, handles


def steps_per_control(model, hz: int) -> int:
    return max(1, int(round((1.0 / hz) / model.opt.timestep)))


def arm_qposadr(model, side: str) -> list[int]:
    return [int(model.jnt_qposadr[model.joint(f"openarm_{side}_joint{k}").id]) for k in range(1, 8)]


def arm_dofadr(model, side: str) -> list[int]:
    return [int(model.jnt_dofadr[model.joint(f"openarm_{side}_joint{k}").id]) for k in range(1, 8)]


def read_arm(model, data, side: str) -> np.ndarray:
    return np.array([data.qpos[a] for a in arm_qposadr(model, side)], dtype=float)


def write_arm_ctrl(model, data, side: str, q) -> None:
    for k, value in enumerate(q):
        actuator = model.actuator(f"openarm_{side}_joint{k + 1}").id
        lo, hi = model.actuator_ctrlrange[actuator]
        data.ctrl[actuator] = float(np.clip(value, lo, hi))


def quat_from_yaw(yaw: float) -> list[float]:
    # w, x, y, z
    return [float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))]
