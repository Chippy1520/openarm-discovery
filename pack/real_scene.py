"""Realistic packing props on the supplied rig. Does not edit scene.xml.

The meshes are Kenney Food Kit 1.2, CC0, low-poly carton, bottle, and bag.
They are visual meshes with simple box collisions. This is not a grasp result.
"""

from pathlib import Path

import mujoco
import numpy as np

DEFAULT_SCENE = Path.home() / ".local/share/openarm-discovery-private/openarm-sim/mjcf/scene.xml"
ASSETS = Path.home() / ".local/share/openarm-discovery-private/pack-assets"

PROPS = {
    "carton": {"file": "carton.stl", "scale": 0.35, "rgba": [0.72, 0.52, 0.31, 1], "xy": (0.02, -0.02)},
    "bottle": {"file": "sodaBottle.stl", "scale": 0.42, "rgba": [0.12, 0.65, 0.22, 1], "xy": (0.10, -0.28)},
    "bag": {"file": "bag.stl", "scale": 0.28, "rgba": [0.85, 0.72, 0.20, 1], "xy": (0.12, -0.16)},
}


def load_realistic(scene=DEFAULT_SCENE):
    spec = mujoco.MjSpec.from_file(str(scene))
    for name, prop in PROPS.items():
        spec.add_mesh(name=f"pack_{name}", file=str(ASSETS / prop["file"]), scale=[prop["scale"]] * 3)
    world = spec.worldbody
    for name, prop in PROPS.items():
        bottom = _bottom(spec, f"pack_{name}")
        body = world.add_body(name=f"pack_{name}", pos=[prop["xy"][0], prop["xy"][1], 1.051 - bottom])
        body.add_freejoint(name=f"pack_{name}_free")
        body.add_geom(
            name=f"pack_{name}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"pack_{name}",
            rgba=prop["rgba"], mass=0.12, friction=[1.1, 0.02, 0.001],
        )
    for old, z in (("item_box", 0.2), ("item_bottle", 0.35), ("item_pouch", 0.5), ("carton", 0.7)):
        spec.body(old).pos = [4.0, 0.0, z]
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for i in range(model.nu):
        joint = model.actuator_trnid[i, 0]
        data.ctrl[i] = data.qpos[model.jnt_qposadr[joint]]
    return model, data


def _bottom(spec, mesh_name):
    # Compiled later; estimate from the file by a temporary compile is too heavy.
    # Kenney bounds were measured at scale 1. Scale is applied by MuJoCo.
    bounds = {
        "pack_carton": -0.2463,
        "pack_bottle": -0.2175,
        "pack_bag": -0.2726,
    }
    scale = PROPS[mesh_name.removeprefix("pack_")]["scale"]
    return bounds[mesh_name] * scale


def aim_and_render(model, data, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    pan = model.actuator("head_pan").id
    tilt = model.actuator("head_tilt").id
    data.ctrl[pan] = -0.25
    data.ctrl[tilt] = -0.9
    for _ in range(int(0.4 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    shots = {}
    for camera, size in (("d455", (320, 240)), ("overview", (640, 360))):
        with mujoco.Renderer(model, size[1], size[0]) as renderer:
            renderer.update_scene(data, camera=camera)
            rgb = renderer.render().copy()
        path = out_dir / f"{camera}.png"
        from PIL import Image
        Image.fromarray(rgb).save(path)
        shots[camera] = path
    return shots
