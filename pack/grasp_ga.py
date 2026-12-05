"""Evolve a grasp that sees the camera, depth, joints, and pad forces.

The controller never reads the object pose. The scorer may. Each individual
is one genome. Islands are separate populations. The best genome is cloned
and mutated. This is not a trained network and not a cleared grasp.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from pack.d455 import add_depth_camera, apply_d455_noise
from pack.scene import DEFAULT_SCENE, hold_home, load_ik
from pack.tactile import add_tactile_sites, read_touch

GENES = (
    "cam_x", "cam_y", "cam_z", "standoff", "force_stop",
    "close", "lift", "yaw",
)
BOUNDS = np.array([
    [-0.08, 0.08],
    [-0.08, 0.08],
    [-0.06, 0.06],
    [0.01, 0.08],
    [0.2, 8.0],
    [0.4, 1.0],
    [0.04, 0.16],
    [-0.6, 0.6],
])
WRAP = np.array([1.15, 1.15, 1.15, 1.15, -1.05, 0.85])


def build(seed: int):
    spec = mujoco.MjSpec.from_file(str(DEFAULT_SCENE))
    add_depth_camera(spec)
    add_tactile_sites(spec)
    rng = np.random.default_rng(seed)
    cube = spec.worldbody.add_body(
        name="ga_cube",
        pos=[float(rng.uniform(0.12, 0.22)), float(rng.uniform(-0.16, -0.06)), 1.081],
    )
    cube.add_freejoint(name="ga_cube_free")
    cube.add_geom(
        name="ga_cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.03, 0.03],
        mass=0.12, rgba=[0.15, 0.45, 0.85, 1], friction=[1.2, 0.02, 0.001],
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[model.joint("head_pan").qposadr[0]] = 0.0
    data.qpos[model.joint("head_tilt").qposadr[0]] = -0.78
    hold_home(model, data)
    data.ctrl[model.actuator("head_pan").id] = 0.0
    data.ctrl[model.actuator("head_tilt").id] = -0.78
    mujoco.mj_forward(model, data)
    return model, data


def _camera_point(model, data, camera, u, v, z, width, height):
    cam = model.camera(camera).id
    fovy = np.deg2rad(float(model.cam_fovy[cam]))
    aspect = width / height
    x = (u / width - 0.5) * 2.0 * z * np.tan(fovy / 2.0) * aspect
    y = (0.5 - v / height) * 2.0 * z * np.tan(fovy / 2.0)
    local = np.array([x, y, -z])
    rotation = data.cam_xmat[cam].reshape(3, 3)
    return data.cam_xpos[cam] + rotation @ local


def observe(model, data, color, depth_renderer, rng):
    color.update_scene(data, camera="d455")
    rgb = color.render()
    depth_renderer.update_scene(data, camera="d455")
    depth = apply_d455_noise(np.asarray(depth_renderer.render(), dtype=np.float32), rng)
    blue = (rgb[:, :, 2] > 140) & (rgb[:, :, 0] < 80)
    joints = np.array([
        data.qpos[model.jnt_qposadr[model.joint(name).id]]
        for side in ("left", "right")
        for name in [f"openarm_{side}_joint{i}" for i in range(1, 8)]
    ], dtype=float)
    touch = read_touch(model, data)
    if int(blue.sum()) < 8:
        return None, None, joints, touch
    ys, xs = np.nonzero(blue)
    u, v = float(np.median(xs)), float(np.median(ys))
    patch = depth[max(0, int(v) - 2):int(v) + 3, max(0, int(u) - 2):int(u) + 3]
    valid = patch[(patch > 0.4) & (patch < 3.0)]
    if valid.size == 0:
        return None, None, joints, touch
    point = _camera_point(
        model, data, "d455", u, v, float(np.median(valid)), rgb.shape[1], rgb.shape[0],
    )
    return point, u, joints, touch


def _hold(model, data, side, q, close):
    for i, name in enumerate(f"openarm_{side}_joint{k}" for k in range(1, 8)):
        data.ctrl[model.actuator(name).id] = float(q[i])
    pose = close * WRAP
    for act, value in zip(
        ("index_q1", "middle_q1", "ring_q1", "pinky_q1", "thumb_q1", "thumb_q2"),
        pose,
    ):
        data.ctrl[model.actuator(f"{side}_{act}").id] = float(value)


# One predicted action is 50 ms. A chunk is 32 actions. Only the first 16 are
# played, then the sim pauses and the next frame replaces the rest.
POLICY_HZ = 20
CHUNK = 32
EXECUTE = 16


def _physics_per_action(model) -> int:
    return max(1, int(round((1.0 / POLICY_HZ) / model.opt.timestep)))


def _arm_q(model, data, side):
    return np.array([
        data.qpos[model.jnt_qposadr[model.joint(f"openarm_{side}_joint{i}").id]]
        for i in range(1, 8)
    ], dtype=float)


def _plan_chunk(q_now, q_goal, close_now, close_goal):
    """Predict CHUNK joint targets. The caller plays only the first EXECUTE."""
    sequence = []
    for step in range(1, CHUNK + 1):
        blend = step / CHUNK
        sequence.append((
            (1.0 - blend) * q_now + blend * q_goal,
            (1.0 - blend) * close_now + blend * close_goal,
        ))
    return sequence


def _play_prefix(model, data, side, sequence):
    """Play the first half of a chunk. The sim is paused before this is called."""
    per_action = _physics_per_action(model)
    for q, close in sequence[:EXECUTE]:
        _hold(model, data, side, q, close)
        _step(model, data, per_action)
    return EXECUTE


def _paused_plan(model, data, ik, side, target, aim, close_now, close_goal, seed):
    """Plan on a copy so the live sim time does not move while the frame is processed."""
    before = float(data.time)
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    scratch.qvel[:] = data.qvel
    q_goal, err, _ = ik(model, scratch, side, target, aim=aim, iters=30, starts=1, seed=seed)
    if float(data.time) != before:
        raise RuntimeError("sim advanced while a frame was being processed")
    return _plan_chunk(_arm_q(model, data, side), q_goal, close_now, close_goal), float(err)


def _step(model, data, n):
    for _ in range(n):
        mujoco.mj_step(model, data)


def _clear_hands(model, data, ik):
    """Open both hands above the desk before the trial. Not aimed at the cube."""
    for side, y in (("right", -0.22), ("left", 0.22)):
        q, _, _ = ik(model, data, side, np.array([0.15, y, 1.40]), iters=30, starts=1, seed=0)
        _hold(model, data, side, q, 0.0)
    _step(model, data, 60)


def evaluate(genome, seed, ik):
    model, data = build(seed)
    _clear_hands(model, data, ik)
    values = _clip(genome)
    side = "right"
    start_z = float(data.body("ga_cube").xpos[2])
    color = mujoco.Renderer(model, 96, 128)
    depth = mujoco.Renderer(model, 96, 128)
    depth.enable_depth_rendering()
    rng = np.random.default_rng(seed + 17)
    try:
        point, pixel_u, joints, touch = observe(model, data, color, depth, rng)
        if point is None:
            return {"fitness": -30.0, "rise_cm": 0.0, "touch": 0.0, "saw": False, "replans": 0}
        side = "right" if pixel_u > 64 else "left"
        offset = np.array([values["cam_x"], values["cam_y"], values["cam_z"]])
        aim = (np.array([np.cos(values["yaw"]), np.sin(values["yaw"]), -0.75]), np.array([0.0, 0.0, -1.0]))
        close = 0.0
        peak = 0.0
        err = 0.0
        replans = 0
        for phase, close_goal, extra_z in (
            ("approach", 0.0, values["standoff"]),
            ("grasp", values["close"], 0.0),
            ("lift", values["close"], values["lift"]),
        ):
            for _ in range(3):
                before = float(data.time)
                point, _, joints, touch = observe(model, data, color, depth, rng)
                if point is None:
                    break
                if float(data.time) != before:
                    raise RuntimeError("sim advanced while a frame was being processed")
                target = point + offset + np.array([0.0, 0.0, extra_z])
                sequence, err = _paused_plan(
                    model, data, ik, side, target, aim, close, close_goal, seed,
                )
                played = _play_prefix(model, data, side, sequence)
                if played >= CHUNK:
                    raise RuntimeError("a whole chunk was executed without a new frame")
                replans += 1
                close = sequence[played - 1][1]
                peak = max(peak, max(read_touch(model, data).values()))
                if phase == "grasp" and peak >= values["force_stop"]:
                    break
        rise = float(data.body("ga_cube").xpos[2] - start_z)
        touch_now = max(read_touch(model, data).values())
        fitness = 100.0 * rise + (8.0 if touch_now > 0.2 else 0.0) - 0.02 * err
        if rise < 0.01:
            fitness -= 5.0
        return {
            "fitness": float(fitness),
            "rise_cm": float(rise * 100.0),
            "touch": float(touch_now),
            "saw": True,
            "replans": replans,
            "chunk": CHUNK,
            "executed": EXECUTE,
            "joints": joints.tolist() if joints is not None else [],
        }
    finally:
        color.close()
        depth.close()


def _clip(genome):
    raw = np.asarray([genome[name] for name in GENES], dtype=float)
    clipped = np.minimum(np.maximum(raw, BOUNDS[:, 0]), BOUNDS[:, 1])
    return dict(zip(GENES, clipped))


def random_genome(rng):
    values = rng.uniform(BOUNDS[:, 0], BOUNDS[:, 1])
    return dict(zip(GENES, values))


def mutate(parent, rng, scale=0.25):
    child = dict(parent)
    span = BOUNDS[:, 1] - BOUNDS[:, 0]
    for index, name in enumerate(GENES):
        child[name] = float(child[name] + rng.normal(0.0, scale * span[index]))
    return _clip(child)


def evolve(seed: int, population: int = 6, generations: int = 3):
    rng = np.random.default_rng(seed)
    ik = load_ik()
    people = [random_genome(rng) for _ in range(population)]
    history = []
    best = None
    for generation in range(generations):
        scored = []
        for person in people:
            trial = evaluate(person, int(rng.integers(0, 10_000)), ik)
            scored.append((trial["fitness"], person, trial))
        scored.sort(key=lambda item: item[0], reverse=True)
        best = scored[0]
        history.append({
            "generation": generation,
            "best_fitness": best[0],
            "best_rise_cm": best[2]["rise_cm"],
            "best_touch": best[2]["touch"],
            "genome": best[1],
        })
        clones = [dict(scored[0][1]), mutate(scored[0][1], rng, 0.08)]
        children = [mutate(scored[0][1], rng, 0.3) for _ in range(population - 2)]
        people = clones + children
    return {"seed": seed, "best": history[-1], "history": history}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evolve(args.seed, args.population, args.generations)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["best"]))


if __name__ == "__main__":
    main()
