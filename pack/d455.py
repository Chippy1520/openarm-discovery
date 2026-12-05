"""D455 depth from the head camera, with noise inside the published depth spec.

The private scene already has a color camera named ``d455``. This module adds
``d455_depth`` on the same mount. It does not edit the private scene file.

Intel D455 product brief: depth field 86°±3° by 57°±3°, recommended range
0.4 m to 6 m, depth stream up to 1280×720, and Z error less than 2% at 4 m.
The usual depth mode used here is 848×480. Vertical field 58° is inside the
±3° band. At 848×480 the horizontal field is about 89°, also inside that band.

Stereo error grows with range squared, so a 2% bound at 4 m is about 0.4%
at 0.8 m, a few millimetres on the desk. The noise follows that curve. It is
not a recording from a physical D455.
"""

from __future__ import annotations

import mujoco
import numpy as np

DEPTH_CAMERA = "d455_depth"
DEPTH_FOVY = 58.0
# Standard D455 depth mode. The sheet's maximum is 1280×720.
DEPTH_SIZE = (480, 848)
RANGE_M = (0.4, 6.0)
# Sheet: Z error less than 2% at 4 m. Relative error scales with range.
SPEC_RANGE_M = 4.0
SPEC_REL = 0.02
TEMPORAL_AT_4M = 0.01
HOLE_RATE = 0.01
QUANT_M = 0.001


def add_depth_camera(spec: mujoco.MjSpec) -> None:
    """Add the depth camera on the head, matching the color camera mount."""
    if any(cam.name == DEPTH_CAMERA for cam in spec.cameras):
        return
    color = spec.camera("d455")
    depth = spec.body("head_tilt").add_camera()
    depth.name = DEPTH_CAMERA
    depth.pos = np.asarray(color.pos, dtype=float).copy()
    depth.fovy = DEPTH_FOVY
    depth.mode = color.mode
    # Same mount axes as the color camera: xyaxes="0 -1 0 0 0 1".
    depth.quat = np.array([-0.5, -0.5, 0.5, 0.5])


def render_depth(model, data, height=DEPTH_SIZE[0], width=DEPTH_SIZE[1]) -> np.ndarray:
    """Return the clean depth buffer in metres. Invalid pixels are 0."""
    renderer = mujoco.Renderer(model, height, width)
    try:
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=DEPTH_CAMERA)
        depth = np.asarray(renderer.render(), dtype=np.float32)
    finally:
        renderer.close()
    return np.where(np.isfinite(depth), depth, 0.0)


def apply_d455_noise(depth: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply the D455 range, the 4 m error curve, dropout, and 1 mm steps."""
    clean = np.asarray(depth, dtype=np.float32)
    valid = (clean >= RANGE_M[0]) & (clean <= RANGE_M[1])
    noisy = clean.copy()
    rel = (clean / SPEC_RANGE_M).astype(np.float32)
    spatial = rng.normal(0.0, 1.0, size=clean.shape).astype(np.float32) * SPEC_REL * rel
    temporal = rng.normal(0.0, 1.0, size=clean.shape).astype(np.float32) * TEMPORAL_AT_4M * rel
    noisy[valid] = clean[valid] * (1.0 + spatial[valid] + temporal[valid])
    holes = valid & (rng.random(clean.shape) < HOLE_RATE)
    noisy[holes] = 0.0
    noisy[~valid] = 0.0
    noisy[noisy > 0] = np.round(noisy[noisy > 0] / QUANT_M) * QUANT_M
    return noisy.astype(np.float32)


def colorize(depth: np.ndarray, near: float = 0.4, far: float = 1.5) -> np.ndarray:
    """Color a depth image so a few centimetres on the desk are visible.

    Near is red, farther is blue, and invalid is black. The scale stops at
    1.5 m so the far floor does not paint the cube the same color as the desk.
    """
    image = np.zeros(depth.shape + (3,), dtype=np.uint8)
    valid = (depth >= near) & (depth <= far)
    if not np.any(valid):
        return image
    span = max(far - near, 1e-3)
    unit = np.clip((depth - near) / span, 0, 1)
    image[valid, 0] = (255 * (1.0 - unit[valid])).astype(np.uint8)
    image[valid, 1] = (180 * (1.0 - np.abs(unit[valid] - 0.5) * 2)).astype(np.uint8)
    image[valid, 2] = (255 * unit[valid]).astype(np.uint8)
    return image
