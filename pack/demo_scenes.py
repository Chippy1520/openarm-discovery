"""Five packing starts. A layout is not a grasp.

1. place_near: box and object are both in reach. Put the object in the box.
2. two_order: put two objects in, cube first, then the can.
3. fetch_box: the box is further away. Grab it from the near side, bring it close, then pack.
4. dunnage: the object is already in. Place the foam in after it.
5. close_filled: the box is already filled. Close the flaps.
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image

SCENE = Path.home() / ".local/share/openarm-discovery-private/openarm-sim/mjcf/scene.xml"
DESK = 1.051

SCENARIOS = ("place_near", "two_order", "fetch_box", "dunnage", "close_filled")
# Near band the right arm can reach. The far box sits past that band.
NEAR_CARTON = (0.06, -0.04)
NEAR_CUBE = (0.00, -0.34)
ORDER = {
    "place_near": ("demo_cube",),
    "two_order": ("demo_cube", "demo_can"),
    "fetch_box": ("demo_carton", "demo_cube"),
    "dunnage": ("demo_foam",),
    "close_filled": ("demo_flap_front", "demo_flap_back", "demo_flap_left", "demo_flap_right"),
}


def build(name):
    spec = mujoco.MjSpec.from_file(str(SCENE))
    for old, z in (("item_box", 0.2), ("item_bottle", 0.35), ("item_pouch", 0.5), ("carton", 0.7)):
        spec.body(old).pos = [4.0, 0.0, z]
    world = spec.worldbody
    if name == "place_near":
        _carton(world, NEAR_CARTON, flaps=False, fixed=True)
        _box(world, "demo_cube", NEAR_CUBE, (0.03, 0.03, 0.03), [0.2, 0.45, 0.85, 1])
    elif name == "two_order":
        _carton(world, NEAR_CARTON, flaps=False, fixed=True)
        _box(world, "demo_cube", NEAR_CUBE, (0.03, 0.03, 0.03), [0.2, 0.45, 0.85, 1])
        _cylinder(world, "demo_can", (0.10, -0.28), 0.02, 0.04)
    elif name == "fetch_box":
        _carton(world, (0.28, 0.08), flaps=False, fixed=False)
        _box(world, "demo_cube", NEAR_CUBE, (0.03, 0.03, 0.03), [0.2, 0.45, 0.85, 1])
    elif name == "dunnage":
        _carton(world, NEAR_CARTON, flaps=False, fixed=True)
        _box(world, "demo_packed", NEAR_CARTON, (0.03, 0.025, 0.02), [0.2, 0.45, 0.85, 1], z=DESK + 0.07)
        _box(world, "demo_foam", (0.12, -0.30), (0.04, 0.03, 0.008), [0.95, 0.95, 0.85, 1], mass=0.02)
    elif name == "close_filled":
        _carton(world, NEAR_CARTON, flaps=True, fixed=True)
        _box(world, "demo_packed", NEAR_CARTON, (0.025, 0.02, 0.015), [0.2, 0.45, 0.85, 1], z=DESK + 0.065)
    else:
        raise SystemExit(f"unknown scenario {name}")
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for name in ("carton_free", "item_box_free", "item_bottle_free", "item_pouch_free"):
        adr = int(model.joint(name).qposadr[0])
        data.qpos[adr:adr + 3] = [0.0, 6.0, -2.0]
        data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    for i in range(model.nu):
        joint = model.actuator_trnid[i, 0]
        data.ctrl[i] = data.qpos[model.jnt_qposadr[joint]]
    data.ctrl[model.actuator("head_pan").id] = -0.75
    data.ctrl[model.actuator("head_tilt").id] = -0.92
    for _ in range(int(0.4 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return model, data


def _box(world, name, xy, size, rgba, z=None, mass=0.12):
    z = DESK + size[2] if z is None else z
    body = world.add_body(name=name, pos=[xy[0], xy[1], z])
    body.add_freejoint(name=f"{name}_free")
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, rgba=rgba, mass=mass)


def _cylinder(world, name, xy, radius, half_h, z=None):
    z = DESK + half_h if z is None else z
    body = world.add_body(name=name, pos=[xy[0], xy[1], z])
    body.add_freejoint(name=f"{name}_free")
    body.add_geom(
        name=name, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[radius, half_h, 0],
        rgba=[0.75, 0.15, 0.15, 1], mass=0.1,
    )


def _tote(world, xy):
    body = world.add_body(name="demo_tote", pos=[xy[0], xy[1], DESK + 0.04])
    body.add_freejoint(name="demo_tote_free")
    for part, pos, size in (
        ("bottom", [0, 0, -0.035], [0.09, 0.07, 0.005]),
        ("front", [0.085, 0, 0], [0.005, 0.07, 0.04]),
        ("back", [-0.085, 0, 0], [0.005, 0.07, 0.04]),
        ("left", [0, 0.065, 0], [0.09, 0.005, 0.04]),
        ("right", [0, -0.065, 0], [0.09, 0.005, 0.04]),
    ):
        body.add_geom(
            name=f"demo_tote_{part}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
            rgba=[0.25, 0.28, 0.32, 1], mass=0.04,
        )


def _carton(world, xy, flaps, entry=False, fixed=False):
    body = world.add_body(name="demo_carton", pos=[xy[0], xy[1], DESK + 0.05])
    if not fixed:
        body.add_freejoint(name="demo_carton_free")
    for part, pos, size in (
        ("bottom", [0, 0, -0.045], [0.09, 0.07, 0.005]),
        ("front", [0.085, 0, 0], [0.005, 0.07, 0.05]),
        ("back", [-0.085, 0, 0], [0.005, 0.07, 0.05]),
        ("left", [0, 0.065, 0], [0.09, 0.005, 0.05]),
        ("right", [0, -0.065, 0], [0.09, 0.005, 0.05]),
    ):
        body.add_geom(
            name=f"demo_carton_{part}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size,
            rgba=[0.72, 0.52, 0.31, 1], mass=0.05,
        )
    if entry:
        # The near wall is a low lip so a palm sweep can slide a cube in.
        for geom in body.geoms:
            if geom.name == "demo_carton_back":
                geom.size[2] = 0.006
                geom.pos[2] = -0.042
    if not flaps:
        return
    hinges = (
        ("front", [0.09, 0, 0.05], [0, 1, 0]),
        ("back", [-0.09, 0, 0.05], [0, -1, 0]),
        ("left", [0, 0.07, 0.05], [-1, 0, 0]),
        ("right", [0, -0.07, 0.05], [1, 0, 0]),
    )
    for flap, pos, axis in hinges:
        flap_body = body.add_body(name=f"demo_flap_{flap}", pos=pos)
        flap_body.add_joint(
            name=f"demo_flap_{flap}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis,
            range=[-0.2, 2.4],
        )
        flap_body.add_geom(
            name=f"demo_flap_{flap}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0, 0, 0.04], size=[0.07, 0.045, 0.004], rgba=[0.62, 0.42, 0.22, 1], mass=0.01,
        )


def render(name, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, data = build(name)
    if name == "close_filled":
        for flap in ("front", "back", "left", "right"):
            data.qpos[model.joint(f"demo_flap_{flap}").qposadr] = 0.7
        mujoco.mj_forward(model, data)
    shots = {}
    for camera, size in (("d455", (320, 240)), ("overview", (640, 360))):
        with mujoco.Renderer(model, size[1], size[0]) as renderer:
            renderer.update_scene(data, camera=camera)
            rgb = renderer.render().copy()
        path = out / f"{camera}.png"
        Image.fromarray(rgb).save(path)
        shots[camera] = str(path)
    bodies = []
    for i in range(model.nbody):
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
        if body.startswith("demo_"):
            bodies.append({"name": body, "pos": [round(float(v), 4) for v in data.xpos[i]]})
    layout = {"scenario": name, "order": list(ORDER[name]), "bodies": bodies, "shots": shots, "grasp": False}
    (out / "layout.json").write_text(json.dumps(layout, indent=2))
    print(json.dumps({"scenario": name, "shots": shots, "bodies": len(bodies)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True, choices=SCENARIOS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    render(args.scenario, args.out)
