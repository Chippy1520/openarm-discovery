"""Headless geometry-stage trial. Does not load a VLM or open a viewer."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from pack.controller import SplitController
from pack.interfaces import Observation
from pack.scene import (
    BODY, apply_action, load_geometry, privileged_state, proprio, touching,
)
from pack.selectors import ColorSelector, OracleSelector
from pack.teacher import ScriptedIkPolicy, home_arms

REQUEST = "pack the cube"
OUT = Path.home() / ".local/share/openarm-discovery-private/receipts/geometry-basic"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", choices=("color", "oracle"), default="color")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    model, data = load_geometry()
    _settle(model, data, 0.3)
    rgb, head = _aim_head(model, data)
    args.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(args.out / "d455-start.png")
    task = {"home": home_arms(model, data), "qpos": data.qpos.copy()}
    selector = ColorSelector() if args.selector == "color" else OracleSelector()
    controller = SplitController(selector, ScriptedIkPolicy(model))
    controller.reset(task, REQUEST)
    rows = _rollout(model, data, controller, rgb)
    receipt = _receipt(model, data, controller, rows, head, args.selector)
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    _save_view(model, data, args.out / "overview-end.png", "overview")
    print(json.dumps(receipt, indent=2))


def _rollout(model, data, controller, rgb):
    rows = []
    first = True
    while not controller.done():
        obs = Observation(rgb if first else None, proprio(model, data), privileged_state(model, data))
        action = controller.step(obs)
        first = False
        apply_action(model, data, action)
        for _ in range(20):
            mujoco.mj_step(model, data)
        poses = {key: data.body(name).xpos.copy() for key, name in BODY.items()}
        palm = data.site("right_palm").xpos.copy()
        rows.append({
            "phase": action.phase,
            "poses": poses,
            "palm": palm,
            "contacts": privileged_state(model, data)["contacts"],
        })
        if action.phase == "close" and not any(row["phase"] == "close" for row in rows[:-1]):
            _save_view(model, data, OUT / "overview-close.png", "overview")
    return rows


def _receipt(model, data, controller, rows, head, selector_name):
    selection = controller.selection
    start = rows[0]["poses"]["cube"] if rows else data.body("geo_cube").xpos
    cube = data.body("geo_cube").xpos.copy()
    carton = data.body("carton").xpos.copy()
    lifted = _lifted(rows)
    inside = _inside(model, data)
    released = not touching(rows[-1]["contacts"], "right_", "geo_cube") if rows else False
    braced = any(touching(row["contacts"], "left_", "carton") for row in rows)
    return {
        "stage": "geometry",
        "request": REQUEST,
        "selector": selector_name,
        "selection": None if selection is None else {
            "target_id": selection.target_id, "source": selection.source, "detail": selection.detail,
            "privileged": selection.privileged,
        },
        "policy": "scripted-ik",
        "policy_privileged": True,
        "vlm_loaded": False,
        "head_tilt": head,
        "ik_error_m": getattr(controller.policy, "ik_error_m", {}),
        "ticks": len(rows),
        "cube_start_z": float(start[2]),
        "cube_end": [float(x) for x in cube],
        "carton_end": [float(x) for x in carton],
        "min_palm_to_cube_m": _min_palm(rows),
        "lifted": lifted,
        "brace_contact": braced,
        "released": released,
        "inside_carton": inside,
        "success": bool(lifted and braced and released and inside),
        "note": "Development trial, not a held-out score. Scripted IK uses simulator poses.",
    }


def _min_palm(rows):
    if not rows:
        return None
    dists = [float(np.linalg.norm(row["palm"] - row["poses"]["cube"])) for row in rows if "palm" in row]
    return min(dists) if dists else None


def _lifted(rows):
    if not rows:
        return False
    z0 = rows[0]["poses"]["cube"][2]
    for row in rows:
        held = touching(row["contacts"], "right_", "geo_cube")
        if held and row["poses"]["cube"][2] > z0 + 0.03:
            return True
    return False


def _inside(model, data):
    carton = data.body("carton")
    rel = carton.xmat.reshape(3, 3).T @ (data.body("geo_cube").xpos - carton.xpos)
    return bool(abs(rel[0]) < 0.12 and abs(rel[1]) < 0.08 and 0.0 < rel[2] < 0.13)


def _aim_head(model, data):
    """Fixed calibration pose. Chosen so the D455 sees both primitives; not a policy output."""
    pan = model.actuator("head_pan").id
    tilt = model.actuator("head_tilt").id
    best = None
    for pan_v in (0.0, -0.25, -0.5):
        for tilt_v in (-0.9, -0.75, -0.6):
            data.ctrl[pan] = pan_v
            data.ctrl[tilt] = tilt_v
            _settle(model, data, 0.3)
            rgb = _render(model, data, "d455", 160, 120)
            cube = _count(rgb, "cube")
            cyl = _count(rgb, "cylinder")
            if cube < 40 or cyl < 40:
                continue
            score = min(cube, cyl)
            if best is None or score > best[0]:
                best = (score, float(pan_v), float(tilt_v), cube, cyl)
    if best is None:
        best = (0, 0.0, -0.9, 0, 0)
        data.ctrl[pan] = 0.0
        data.ctrl[tilt] = -0.9
    else:
        data.ctrl[pan] = best[1]
        data.ctrl[tilt] = best[2]
    _settle(model, data, 0.3)
    return _render(model, data, "d455", 320, 240), {
        "pan": best[1], "tilt": best[2], "cube_pixels": best[3], "cylinder_pixels": best[4],
    }


def _count(rgb, kind):
    from pack.selectors import _mask
    return int(_mask(rgb, None, kind).sum())


def _settle(model, data, seconds):
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)


def _render(model, data, camera, width, height):
    with mujoco.Renderer(model, height, width) as renderer:
        renderer.update_scene(data, camera=camera)
        return renderer.render().copy()


def _save_view(model, data, path, camera):
    Image.fromarray(_render(model, data, camera, 640, 360)).save(path)


if __name__ == "__main__":
    main()
