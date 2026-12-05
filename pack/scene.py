"""Geometry stage on the supplied rig. Does not edit the private scene file.

Stage 2, realistic meshes, uses the same object ids. It is not implemented here.
"""

from pathlib import Path

import mujoco
import numpy as np

DEFAULT_SCENE = Path.home() / ".local/share/openarm-discovery-private/openarm-sim/mjcf/scene.xml"
PRIVATE_SIM = DEFAULT_SCENE.parents[1]

GEOMETRY = {
    "carton": (0.05, -0.02, 1.0521),
    "cube": (0.00, -0.34, 1.081),
    "cylinder": (0.10, -0.24, 1.101),
}
BODY = {"cube": "geo_cube", "cylinder": "geo_cylinder", "carton": "carton"}


def load_geometry(scene=DEFAULT_SCENE, carton_floor_z=None):
    spec = mujoco.MjSpec.from_file(str(scene))
    world = spec.worldbody
    cube = world.add_body(name="geo_cube", pos=list(GEOMETRY["cube"]))
    cube.add_freejoint(name="geo_cube_free")
    cube.add_geom(
        name="geo_cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.03], mass=0.12,
        rgba=[0.15, 0.45, 0.85, 1], friction=[1.2, 0.02, 0.001],
    )
    cylinder = world.add_body(name="geo_cylinder", pos=list(GEOMETRY["cylinder"]))
    cylinder.add_freejoint(name="geo_cylinder_free")
    cylinder.add_geom(
        name="geo_cylinder", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.025, 0.05, 0], mass=0.12,
        rgba=[0.85, 0.25, 0.2, 1], friction=[1.2, 0.02, 0.001],
    )
    for name, z in (("item_box", 0.2), ("item_bottle", 0.35), ("item_pouch", 0.5)):
        spec.body(name).pos = [4.0, 0.0, z]
    spec.body("carton").pos = list(GEOMETRY["carton"])
    if carton_floor_z is not None:
        spec.delete(spec.joint("carton_free"))
        floor = spec.geom("carton_floor")
        floor.pos[2] = carton_floor_z
        floor.size[2] = 0.004
        for name in ("carton_wall_x0", "carton_wall_x1", "carton_wall_y0", "carton_wall_y1"):
            wall = spec.geom(name)
            wall.size[2] = 0.025
            wall.pos[2] = carton_floor_z + 0.02
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    hold_home(model, data)
    return model, data


# Ready pose from ready_overview.png, raised so the hands clear the carton walls (top 1.202 m).
HOME = {
    "openarm_left_joint1": 0.081752,
    "openarm_left_joint2": -0.041928,
    "openarm_left_joint3": 0.197118,
    "openarm_left_joint4": 1.895102,
    "openarm_left_joint5": -0.013478,
    "openarm_left_joint6": 0.113181,
    "openarm_left_joint7": 0.876178,
    "left_index_q1": 0.900000,
    "left_middle_q1": 0.900000,
    "left_ring_q1": 0.900000,
    "left_pinky_q1": 0.900000,
    "left_thumb_q1": -0.800000,
    "left_thumb_q2": 0.600000,
    "openarm_right_joint1": -0.081752,
    "openarm_right_joint2": 0.041929,
    "openarm_right_joint3": -0.197119,
    "openarm_right_joint4": 1.895102,
    "openarm_right_joint5": 0.013472,
    "openarm_right_joint6": -0.113177,
    "openarm_right_joint7": -0.876178,
    "right_index_q1": 0.900000,
    "right_middle_q1": 0.900000,
    "right_ring_q1": 0.900000,
    "right_pinky_q1": 0.900000,
    "right_thumb_q1": -0.800000,
    "right_thumb_q2": 0.600000,
    "head_pan": 0.174533,
    "head_tilt": -0.785398,
}


def apply_home(model, data):
    """Put the arms, hands, and head in the named home pose."""
    for name, value in HOME.items():
        joint = model.joint(name).id
        data.qpos[model.jnt_qposadr[joint]] = value
        if name in [model.actuator(i).name for i in range(model.nu)]:
            data.ctrl[model.actuator(name).id] = value
    mujoco.mj_forward(model, data)


def hold_home(model, data):
    apply_home(model, data)
    for i in range(model.nu):
        joint = model.actuator_trnid[i, 0]
        if model.joint(joint).name not in HOME:
            data.ctrl[i] = data.qpos[model.jnt_qposadr[joint]]


def load_ik():
    import importlib.util
    path = PRIVATE_SIM / "check_sim.py"
    spec = importlib.util.spec_from_file_location("openarm_private_check_sim", path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ik


def arm_ids(model, side):
    return [model.actuator(f"openarm_{side}_joint{i}").id for i in range(1, 8)]


def hand_ids(model, side):
    digits = ("index_q1", "middle_q1", "ring_q1", "pinky_q1", "thumb_q1", "thumb_q2")
    return [model.actuator(f"{side}_{name}").id for name in digits]


def apply_action(model, data, action):
    values = np.clip(np.asarray(action.values, dtype=float), -4, 4)
    for side, offset in (("left", 0), ("right", 8)):
        for actuator, value in zip(arm_ids(model, side), values[offset:offset + 7]):
            lo, hi = model.actuator_ctrlrange[actuator]
            data.ctrl[actuator] = float(np.clip(value, lo, hi))
        _apply_grasp(model, data, side, values[offset + 7])


def _apply_grasp(model, data, side, scalar):
    scalar = float(np.clip(scalar, 0, 1))
    open_pose = (0, 0, 0, 0, 0, 0)
    close_pose = (1.15, 1.15, 1.15, 1.15, -1.05, 0.85)
    for actuator, opened, closed in zip(hand_ids(model, side), open_pose, close_pose):
        lo, hi = model.actuator_ctrlrange[actuator]
        data.ctrl[actuator] = float(np.clip((1 - scalar) * opened + scalar * closed, lo, hi))


def measured_arm(model, data, side):
    out = []
    for actuator in arm_ids(model, side):
        joint = model.actuator_trnid[actuator, 0]
        out.append(data.qpos[model.jnt_qposadr[joint]])
    return np.asarray(out, dtype=float)


def proprio(model, data):
    return np.concatenate([measured_arm(model, data, "left"), measured_arm(model, data, "right")])


def body_pose(model, data, body):
    return {
        "pos": data.body(body).xpos.copy(),
        "mat": data.body(body).xmat.reshape(3, 3).copy(),
    }


def privileged_state(model, data):
    return {
        "poses": {key: body_pose(model, data, name) for key, name in BODY.items()},
        "contacts": contact_pairs(model, data),
    }


def contact_pairs(model, data):
    pairs = []
    for i in range(data.ncon):
        contact = data.contact[i]
        pairs.append((model.geom(contact.geom1).name, model.geom(contact.geom2).name))
    return pairs


def touching(pairs, left_prefix, right_name):
    for a, b in pairs:
        if a.startswith(left_prefix) and right_name in b:
            return True
        if b.startswith(left_prefix) and right_name in a:
            return True
    return False
