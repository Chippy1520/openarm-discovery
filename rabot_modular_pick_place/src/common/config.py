"""Rig constants measured from rabot_openarm_rig, not guessed poses.

``HEAD_TILT_LOOK_DESK`` was locked by reading live ``data.cam_xmat`` on
2026-12-04. Joint ``head_tilt`` axis is ``0 -1 0``. Negative tilt pitches the
D455 downward (look_z = -0.799 at the limit). The geometric look-at of desk
center ``(0.25, 0, 1.05)`` is about -1.13 rad, outside the joint range, so the
locked value is the downward limit. Residual alignment at that angle is 12.7 deg.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SCENE_XML = Path.home() / ".local/share/openarm-discovery-private/openarm-sim/mjcf/scene.xml"

# Locked from the live model. Do not hardcode a camera pose elsewhere.
HEAD_TILT_LOOK_DESK = -0.925025
HEAD_PAN_LIMIT = (-1.29154, 1.29154)
HEAD_TILT_LIMIT = (-0.925025, 0.314159)
SCAN_PANS = (-0.30, 0.0, 0.30)

FSR_CONTACT_N = 0.5
FSR_HOLD_N = 0.2
DESK_RETRACT_MARGIN = 0.25
DESK_RANGE = (0.619, 1.26)
DESK_DEFAULT = 1.0500
DESK_RAMP_MPS = 0.05
DESK_ADJUST_STEP = 0.10
SQUEEZE_RAD = 0.18
LIFT_HOLD_M = 0.08
LIFT_HOLD_S = 1.0
PREGRASP_STANDOFF_M = 0.08
FINGERTIP_DESK_CLEARANCE_M = 0.005
STAGE_XY = (0.22, 0.0)
CARTON_PLACE_BOUNDS = ((0.13, 0.43), (0.07, 0.29), 1.15)

CONTROL_HZ = 20
PHYSICS_TIMESTEP = 0.002
PHYSICS_HZ = 500
STEPS_PER_CONTROL = int(round((1.0 / CONTROL_HZ) / PHYSICS_TIMESTEP))

IMG_H = 480
IMG_W = 640
FOVY_DEG = 65.0

MIMIC_RATIO = 1.05851325
FINGER_Q1_LIMIT = (0.0, 1.74)
THUMB_Q1_LIMIT = (-1.74, 0.0)
THUMB_Q2_LIMIT = (0.0, 1.74)

# MuJoCo camera looks down -Z with +Y up. OpenCV looks down +Z with +Y down.
R_MJ_TO_CV = np.diag([1.0, -1.0, -1.0])

LEFT_ARM = [f"openarm_left_joint{i}" for i in range(1, 8)]
RIGHT_ARM = [f"openarm_right_joint{i}" for i in range(1, 8)]
LEFT_HAND = [
    "left_index_q1",
    "left_middle_q1",
    "left_ring_q1",
    "left_pinky_q1",
    "left_thumb_q1",
    "left_thumb_q2",
]
RIGHT_HAND = [
    "right_index_q1",
    "right_middle_q1",
    "right_ring_q1",
    "right_pinky_q1",
    "right_thumb_q1",
    "right_thumb_q2",
]
HEAD_JOINTS = ["head_pan", "head_tilt"]
DESK_JOINT = ["desk_height"]
STATE_JOINTS = LEFT_ARM + RIGHT_ARM + LEFT_HAND + RIGHT_HAND + HEAD_JOINTS + DESK_JOINT
assert len(STATE_JOINTS) == 29

FSR_SITES = [
    "left_index_touch",
    "left_middle_touch",
    "left_ring_touch",
    "left_pinky_touch",
    "left_thumb_touch",
    "right_index_touch",
    "right_middle_touch",
    "right_ring_touch",
    "right_pinky_touch",
    "right_thumb_touch",
]
FSR_SENSORS = [name.replace("_touch", "_fsr") for name in FSR_SITES]

ARM_LIMITS = {
    "left": np.array(
        [
            [-3.49066, 1.39626],
            [-3.31613, 0.174533],
            [-1.5708, 1.5708],
            [0.0, 2.44346],
            [-1.5708, 1.5708],
            [-0.785398, 0.785398],
            [-1.5708, 1.5708],
        ]
    ),
    "right": np.array(
        [
            [-1.39626, 3.49066],
            [-0.174533, 3.31613],
            [-1.5708, 1.5708],
            [0.0, 2.44346],
            [-1.5708, 1.5708],
            [-0.785398, 0.785398],
            [-1.5708, 1.5708],
        ]
    ),
}

# Palm site in the hand base frame (left_base / right_base).
PALM_LOCAL = np.array([0.0, 0.02, 0.085])

# Multi-start seeds measured to reach the desk. Not a random sampler.
RIGHT_SEEDS = [
    np.array([0.60, -0.10, 0.20, 0.50, 0.00, 0.20, 0.40]),
    np.array([1.00, 0.30, -0.40, 0.80, 0.30, -0.20, 0.60]),
    np.array([0.355, 0.432, -0.331, 1.096, -0.437, 0.686, 0.863]),
    np.array([1.40, 0.80, 0.40, 1.20, 0.00, 0.30, 0.50]),
    np.array([0.80, 0.15, -0.20, 0.40, 0.20, 0.40, 0.20]),
]
LEFT_SEEDS = [np.array([-q[0], -q[1], -q[2], q[3], -q[4], -q[5], -q[6]]) for q in RIGHT_SEEDS]

DESK_XY = ((-0.15, 0.65), (-0.70, 0.70))
CARTON_BODY = "carton"
OBJECT_BODIES = ("item_box", "item_bottle", "item_pouch")
DESTINATION_PROMPTS = ("carton", "box opening", "the carton")

# Handoff palm point in world, relative to the current desk surface.
HANDOFF_XY = np.array([0.18, -0.02])
HANDOFF_Z_ABOVE = 0.32

RETRY_BUDGET = {
    "PERCEPTION_EMPTY_MASK": 2,
    "GRASP_NO_CANDIDATES": 2,
    "PLANNING_IK_FAILED": 2,
    "PLANNING_COLLISION": 2,
    "GRASP_NO_FSR_CONTACT": 2,
    "LIFT_OBJECT_SLIPPED": 1,
    "DESK_ADJUST_FAILED": 1,
    "TIMEOUT": 0,
}
