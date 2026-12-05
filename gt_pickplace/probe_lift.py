"""Search a lift. Prints the first candidate that raises the object 4 cm."""

from __future__ import annotations

import numpy as np

from gt_pickplace.config import Config
from gt_pickplace.feasibility import desk_span
from gt_pickplace.ik import hand_aim_down, hand_aim_forward
from gt_pickplace.scene import compile_scene, quat_from_yaw
from gt_pickplace.skills import attempt_lift, park_other


def main():
    cfg = Config()
    size = np.array([0.02, 0.02, 0.02])
    pos = np.array([0.02, -0.20, 1.05 + 0.02])
    model, data, handles = compile_scene(
        cfg, "cuboid", size, 0.08, 1.2, pos, quat_from_yaw(0.0),
    )
    print("desk", desk_span(model, data))
    print("obj", data.xpos[handles.object_body], "carton", data.xpos[handles.carton_body])
    park_other(model, data, "right", cfg)
    print("parked other, palm", data.site("right_palm").xpos)
    aims = {
        "forward": hand_aim_forward("right"),
        "down0": hand_aim_down(0.0),
        "down90": hand_aim_down(np.pi / 2),
        "down180": hand_aim_down(np.pi),
    }
    offsets = [(0.0, 0.0), (-0.02, 0.0), (0.02, 0.0), (0.0, -0.02), (0.0, 0.02)]
    heights = (0.02, 0.04, 0.06)
    for name, aim in aims.items():
        for xy in offsets:
            for z in heights:
                # Fresh scene each candidate so a shove does not poison the next.
                model, data, handles = compile_scene(
                    cfg, "cuboid", size, 0.08, 1.2, pos, quat_from_yaw(0.0),
                )
                park_other(model, data, "right", cfg)
                result = attempt_lift(model, data, handles, "right", cfg, xy_offset=xy, z_offset=z, aim=aim)
                print(f"{name} xy={xy} z={z:.2f} lifted={result['lifted']} reason={result['reason']} rise={result.get('rise', 0):.3f} forces={result.get('forces')}")
                if result["lifted"]:
                    print("FOUND", name, xy, z)
                    return
    print("NONE")


if __name__ == "__main__":
    main()
