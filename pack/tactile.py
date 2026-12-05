"""Ability Hand pads the way PSYONIC simulates them, plus D455 depth.

Pad poses are the published sites in ability-hand-api
``abh_right_large.xml`` and ``abh_left_large.xml``. Each site is a small box.
A MuJoCo touch sensor reports the normal contact force inside that box, in
newtons. That is not the hand's 12-bit force-sensor reading. PSYONIC has not
published that conversion.

The coordinates are in the distal-link frame. This rig's L2 link carries that
same mesh, so the poses are copied onto L2. The private scene file is not edited.
"""

from __future__ import annotations

import mujoco
import numpy as np

from pack.d455 import add_depth_camera
from pack.scene import DEFAULT_SCENE

# pos, quat (wxyz), size. Index, middle, and ring share the first six.
_FINGER = (
    ([0.02936, -0.01697, -0.00435], [-0.0, 0.99573, -0.09227, -0.0], [0.005, 0.003, 0.003]),
    ([0.02961, -0.01394, 0.0], [-0.70237, 0.70237, -0.08170, 0.08170], [0.005, 0.003, 0.0035]),
    ([0.02936, -0.01697, 0.00435], [0.99573, -0.0, 0.0, -0.09227], [0.005, 0.003, 0.003]),
    ([0.01472, -0.01100, -0.00435], [-0.0, 0.95953, -0.28160, -0.0], [0.005, 0.003, 0.0035]),
    ([0.01472, -0.01099, 0.00435], [0.95938, -0.0, 0.0, -0.28211], [0.005, 0.003, 0.0035]),
    ([0.03704, -0.01785, 0.0], [-0.16551, 0.68746, 0.16551, 0.68746], [0.005, 0.003, 0.0025]),
)
_PINKY = (
    ([0.02556, -0.01391, -0.00435], [0.0, 0.99797, -0.06376, -0.0], [0.005, 0.003, 0.003]),
    ([0.02517, -0.01110, -0.0], [-0.70527, 0.70527, -0.05099, 0.05099], [0.005, 0.003, 0.003]),
    ([0.02556, -0.01391, 0.00435], [0.99797, -0.0, 0.0, -0.06376], [0.005, 0.003, 0.003]),
    ([0.01310, -0.00943, -0.00435], [-0.0, 0.96544, -0.26063, 0.0], [0.005, 0.003, 0.003]),
    ([0.01310, -0.00943, 0.00435], [0.96544, -0.0, 0.0, -0.26063], [0.005, 0.003, 0.003]),
    ([0.03142, -0.01438, 0.0], [-0.14469, 0.69214, 0.14469, 0.69214], [0.005, 0.003, 0.00385]),
)
_THUMB = {
    "right": (
        ([0.04747, 0.01988, -0.001239], [-0.40374, 0.89107, 0.18885, -0.08557], [0.005, 0.003, 0.006]),
        ([0.04721, 0.02124, 0.006439], [0.77611, -0.59553, -0.12621, 0.16449], [0.005, 0.003, 0.0065]),
        ([0.04896, 0.01654, 0.01241], [0.96520, -0.15936, -0.03377, 0.20456], [0.005, 0.003, 0.004]),
        ([0.03739, 0.01536, -0.001289], [-0.40374, 0.89107, 0.18885, -0.08557], [0.005, 0.003, 0.0065]),
        ([0.03888, 0.01200, 0.01244], [0.96520, -0.15936, -0.03377, 0.20456], [0.005, 0.003, 0.004]),
        ([0.05591, 0.02160, 0.00558], [0.76035, -0.61095, 0.20037, -0.09196], [0.005, 0.003, 0.007]),
    ),
    "left": (
        ([0.04747, 0.01988, -0.00874], [-0.40374, 0.89107, 0.18885, -0.08557], [0.005, 0.003, 0.006]),
        ([0.04721, 0.02124, -0.00106], [0.77611, -0.59553, -0.12621, 0.16449], [0.005, 0.003, 0.006]),
        ([0.04896, 0.01654, 0.00491], [0.96520, -0.15936, -0.03377, 0.20456], [0.005, 0.003, 0.004]),
        ([0.03739, 0.01536, -0.00879], [-0.40374, 0.89107, 0.18885, -0.08557], [0.005, 0.003, 0.0065]),
        ([0.03888, 0.01200, 0.00494], [0.96520, -0.15936, -0.03377, 0.20456], [0.005, 0.003, 0.004]),
        ([0.05591, 0.02160, -0.00192], [0.76035, -0.61095, 0.20037, -0.09196], [0.005, 0.003, 0.0065]),
    ),
}


def published_site(side: str, digit: str, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the published pos, quat, and size in the L2 link frame."""
    if digit == "thumb":
        pos, quat, size = _THUMB[side][index]
    elif digit == "pinky":
        pos, quat, size = _PINKY[index]
    else:
        pos, quat, size = _FINGER[index]
    return np.asarray(pos, dtype=float), np.asarray(quat, dtype=float), np.asarray(size, dtype=float)


def add_tactile_sites(spec: mujoco.MjSpec) -> list[str]:
    """Add the 30 published pads to each hand, with a touch sensor on each."""
    names = []
    for side in ("left", "right"):
        for digit in ("index", "middle", "ring", "pinky", "thumb"):
            body = spec.body(f"{side}_{digit}_L2")
            for index in range(6):
                pos, quat, size = published_site(side, digit, index)
                name = f"{side}_{digit}_fsr{index}"
                site = body.add_site(name=name, pos=pos.tolist(), quat=quat.tolist(), size=size.tolist())
                site.type = mujoco.mjtGeom.mjGEOM_BOX
                site.group = 3
                site.rgba = [0.0, 0.0, 1.0, 0.3]
                sensor = spec.add_sensor()
                sensor.name = name
                sensor.type = mujoco.mjtSensor.mjSENS_TOUCH
                sensor.objtype = mujoco.mjtObj.mjOBJ_SITE
                sensor.objname = name
                names.append(name)
    return names


def load_tactile_scene(scene=DEFAULT_SCENE):
    """Compile the rig with a depth camera and 60 published touch pads."""
    spec = mujoco.MjSpec.from_file(str(scene))
    add_depth_camera(spec)
    names = add_tactile_sites(spec)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data, names


def read_touch(model, data) -> dict[str, float]:
    """Read every pad. Values are MuJoCo normal force in newtons."""
    out = {}
    for index in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, index)
        if name is None or "_fsr" not in name:
            continue
        adr = int(model.sensor_adr[index])
        out[name] = float(data.sensordata[adr])
    return out
