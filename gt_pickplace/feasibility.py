"""Spawn feasibility. A pose is allowed only if the same arm can grasp and release."""

from __future__ import annotations

import numpy as np

from gt_pickplace.ik import hand_aim_forward, reachable


def desk_span(model, data):
    # The large desk_top box. There are two copies; either gives the span.
    for i in range(model.ngeom):
        body = model.geom_bodyid[i]
        name = model.body(body).name
        if name == "desk_top" and model.geom_type[i] == 6 and model.geom_size[i, 0] > 0.2:
            center = data.geom_xpos[i]
            half = model.geom_size[i]
            return {
                "x": (float(center[0] - half[0]), float(center[0] + half[0])),
                "y": (float(center[1] - half[1]), float(center[1] + half[1])),
                "z": float(data.body("desk_top").xpos[2]),
            }
    raise RuntimeError("desk_top box geom not found")


def carton_footprint(cfg) -> tuple[float, float, float, float]:
    cx, cy, _cz = cfg.layout.carton_pos
    # Outer half-extents 0.15 x 0.11, plus the requested margin.
    m = cfg.layout.carton_margin
    return cx - 0.15 - m, cx + 0.15 + m, cy - 0.11 - m, cy + 0.11 + m


def on_desk(pos, half_xy, span, margin) -> bool:
    return (
        pos[0] - half_xy[0] > span["x"][0] + margin
        and pos[0] + half_xy[0] < span["x"][1] - margin
        and pos[1] - half_xy[1] > span["y"][0] + margin
        and pos[1] + half_xy[1] < span["y"][1] - margin
    )


def outside_carton(pos, half_xy, cfg) -> bool:
    x0, x1, y0, y1 = carton_footprint(cfg)
    # Separating axis on the footprints, with the object's own half-extent.
    ox0, ox1 = pos[0] - half_xy[0], pos[0] + half_xy[0]
    oy0, oy1 = pos[1] - half_xy[1], pos[1] + half_xy[1]
    separated = ox1 < x0 or ox0 > x1 or oy1 < y0 or oy0 > y1
    return separated


def nearer_arm(y: float) -> str:
    return "right" if y < 0 else "left"


def grasp_and_release_targets(pos, height, cfg):
    """Palm targets. Grasp is above the object. Release is over the near opening."""
    grasp = np.array([pos[0], pos[1], pos[2] + height + 0.03])
    carton = np.array(cfg.layout.carton_pos)
    # Near half of the opening, high enough to clear the walls with a small object.
    release = np.array([carton[0] - 0.04, carton[1], cfg.layout.wall_top_z + 0.08])
    return grasp, release


def pose_feasible(model, data, pos, height, cfg, seed=0) -> tuple[bool, str]:
    side = nearer_arm(float(pos[1]))
    grasp, release = grasp_and_release_targets(pos, height, cfg)
    aim = hand_aim_forward(side)
    if not reachable(model, data, side, grasp, aim=aim, tol=cfg.motion.ik_pos_tol, seed=seed):
        return False, side
    if not reachable(model, data, side, release, aim=aim, tol=cfg.motion.ik_pos_tol, seed=seed + 1):
        return False, side
    return True, side


def sample_spawn(rng, kind: str, cfg, span) -> dict:
    layout = cfg.layout
    side = "left" if rng.random() < 0.5 else "right"
    y_range = layout.y_left if side == "left" else layout.y_right
    if kind == "cuboid":
        sides = rng.uniform(0.015, 0.03, size=3)  # half-extents, 3 to 6 cm
        mass = float(rng.uniform(0.05, 0.2))
        height = float(sides[2])
        half_xy = (float(sides[0]), float(sides[1]))
        size = sides
    elif kind == "cylinder":
        radius = float(rng.uniform(0.025, 0.04))
        half_h = float(rng.uniform(0.04, 0.09))
        mass = float(rng.uniform(0.1, 0.4))
        height = half_h
        half_xy = (radius, radius)
        size = np.array([radius, half_h])
    else:
        # Thick rigid packet stand-in, 12 x 8 x 3 to 4 cm.
        size = np.array([
            float(rng.uniform(0.055, 0.065)),
            float(rng.uniform(0.035, 0.045)),
            float(rng.uniform(0.015, 0.02)),
        ])
        mass = float(rng.uniform(0.05, 0.1))
        height = float(size[2])
        half_xy = (float(size[0]), float(size[1]))
    for _ in range(40):
        pos = np.array([
            float(rng.uniform(*layout.x_range)),
            float(rng.uniform(*y_range)),
            span["z"] + height,
        ])
        if on_desk(pos, half_xy, span, layout.desk_margin) and outside_carton(pos, half_xy, cfg):
            break
    yaw = float(rng.uniform(-np.pi, np.pi))
    friction = float(rng.uniform(0.6, 1.2))
    return {
        "kind": kind,
        "size": np.asarray(size, dtype=float),
        "mass": mass,
        "friction": friction,
        "pos": pos,
        "yaw": yaw,
        "side": side,
        "height": height,
    }
