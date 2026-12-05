"""Smoke experiment. Stops at the first failed gate and still writes a report."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import mujoco

from gt_pickplace.config import Config
from gt_pickplace.executor import execute
from gt_pickplace.hand import calibrate
from gt_pickplace.scene import compile_scene, quat_from_yaw
import numpy as np


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the expert chain and write an honest report")
    parser.add_argument("--out", type=Path, default=Path("results/smoke"))
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    cfg.max_resets = 1
    started = time.time()
    stages = {}

    # S0: scene fixes and calibration.
    model, data, handles = compile_scene(
        cfg, "cuboid", np.array([0.02, 0.02, 0.02]), 0.08, 1.0, [0.04, -0.22, 1.07], quat_from_yaw(0),
    )
    z0 = float(data.qpos[model.joint("desk_height").qposadr[0]])
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    desk_ok = abs(float(data.qpos[model.joint("desk_height").qposadr[0]]) - z0) < 1e-3 and abs(z0 - 1.05) < 1e-3
    cal = calibrate(model, data, "right")
    stages["s0"] = {
        "status": "PASS" if desk_ok and cal["pass"] and model.neq == 8 else "FAIL",
        "desk_held": desk_ok,
        "equalities": int(model.neq),
        "calibration_pass": cal["pass"],
        "tip_distance_m": cal["tip_distance_m"],
    }
    (args.out / "s0.json").write_text(json.dumps(stages["s0"], indent=2) + "\n")

    # S1: a few cuboid seeds. Not the 50-seed gate.
    rows = []
    if stages["s0"]["status"] == "PASS":
        for seed in range(args.seeds):
            result = execute(cfg, "cuboid", seed)
            rows.append({k: result[k] for k in ("success", "status", "reason", "seed", "attempts", "resets", "reasons")})
            print("seed", seed, rows[-1])
    passed = sum(1 for row in rows if row["success"])
    stages["s1"] = {
        "status": "PASS" if rows and passed == len(rows) else "FAIL",
        "passed": passed,
        "n": len(rows),
        "rows": rows,
        "note": "Smoke budget, not the 50-seed gate. Cylinder and packet were not in this run.",
    }
    (args.out / "s1.json").write_text(json.dumps(stages["s1"], indent=2) + "\n")

    # Later gates need a dataset and a trainer. Neither is claimed here.
    torch_ok = False
    try:
        import torch  # noqa: F401
        torch_ok = True
    except Exception:
        torch_ok = False
    stages["s2"] = {"status": "SKIPPED", "reason": "Expert gate is not the 50-seed soak, so no dataset was written."}
    stages["s3"] = {
        "status": "SKIPPED",
        "reason": "torch and lerobot are not installed in this environment"
        if not torch_ok else "Not started: dataset gate did not pass",
    }
    for name in ("s2", "s3", "s4", "s5"):
        stages.setdefault(name, {"status": "SKIPPED", "reason": "Stopped at the first failed or incomplete expert gate"})
        (args.out / f"{name}.json").write_text(json.dumps(stages[name], indent=2) + "\n")

    manifest = {
        "id": "smoke",
        "mujoco": mujoco.__version__,
        "python": platform.python_version(),
        "host": platform.node(),
        "carton": "fixed",
        "carton_pos": list(cfg.layout.carton_pos),
        "desk_height": cfg.layout.desk_height,
        "seconds": round(time.time() - started, 1),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    report = _report(stages, manifest)
    (args.out / "results.md").write_text(report)
    print(report)
    return 0 if stages["s1"]["status"] == "PASS" else 1


def _report(stages, manifest) -> str:
    s1 = stages["s1"]
    lines = [
        "# Expert teacher smoke",
        "",
        f"MuJoCo {manifest['mujoco']}, carton fixed at {manifest['carton_pos']}, desk {manifest['desk_height']}.",
        f"Wall clock {manifest['seconds']} s.",
        "",
        "## Gates",
        "",
        "| Gate | Status | Note |",
        "|---|---|---|",
        f"| G0 environment | {stages['s0']['status']} | desk held, {stages['s0']['equalities']} finger equalities, calibration {stages['s0']['calibration_pass']} |",
        f"| G1 expert 50/50 | MISS | smoke cuboid {s1['passed']}/{s1['n']}. Cylinder and packet not run. |",
        "| G2 dataset | SKIPPED | no 50-seed expert yet |",
        "| G3-G5 ACT | SKIPPED | no torch/lerobot in this environment; GPU is a 4 GB 1050 Ti |",
        "",
        "## Cuboid smoke seeds",
        "",
    ]
    for row in s1["rows"]:
        lines.append(f"- seed {row['seed']}: {row['status']} attempts={row['attempts']} reasons={row['reasons']}")
    lines += [
        "",
        "## What this does not show",
        "",
        "- Not 50 of 50. A passing smoke seed is not the soak.",
        "- A standing cylinder is not placed. The cuboid palm offset stops on the cylinder.",
        "- The packet is still the rigid stand-in and was not run.",
        "- No ACT policy was trained. There is nothing to evaluate closed loop.",
        "- The carton is fixed. Bracing a free carton is not done.",
        "- This is simulation. It says nothing about the real robot.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
