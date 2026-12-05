"""Hand calibration entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gt_pickplace.config import Config
from gt_pickplace.hand import calibrate, save_calibration
from gt_pickplace.scene import compile_scene, quat_from_yaw


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate thumb opposition")
    parser.add_argument("--out", type=Path, default=Path("hand_calibration.json"))
    args = parser.parse_args(argv)
    cfg = Config()
    model, data, _handles = compile_scene(
        cfg, "cuboid", np.array([0.02, 0.02, 0.02]), 0.08, 1.0, [0.04, -0.22, 1.07], quat_from_yaw(0.0),
    )
    result = calibrate(model, data, "right")
    save_calibration(result, args.out)
    print(
        f"opposition thumb_q1={result['opposition_thumb_q1']:.3f} "
        f"tip_distance_m={result['tip_distance_m']:.4f} pass={result['pass']}"
    )
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
