"""Joint-position PID shared by the script and, later, ACT.

Both output joint targets. This tracker turns those targets into joint effort.
It does not read contacts, current, or object poses.
"""

import numpy as np

from pack.scene import arm_ids, hand_ids

OPEN = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
WRAP = (1.15, 1.15, 1.15, 1.15, -1.05, 0.85)


class JointPID:
    def __init__(self, model):
        self.dt = float(model.opt.timestep)
        self.integral = {}
        self.joints = []
        for side in ("left", "right"):
            for act in arm_ids(model, side):
                self.joints.append(_spec(model, act, kp=150.0, ki=8.0, kd=8.0, limit=40.0))
            for act in hand_ids(model, side):
                self.joints.append(_spec(model, act, kp=3.0, ki=0.2, kd=0.05, limit=1.5))
        for spec in self.joints:
            model.actuator_forcerange[spec["act"]] = 0.0

    def reset(self):
        self.integral.clear()

    def track(self, model, data, targets):
        """targets: joint name -> desired position. Missing joints hold their measured angle."""
        for spec in self.joints:
            q = float(data.qpos[spec["qadr"]])
            qd = float(data.qvel[spec["dadr"]])
            q_des = float(targets.get(spec["name"], q))
            err = q_des - q
            integ = self.integral.get(spec["name"], 0.0) + err * self.dt
            integ = float(np.clip(integ, -0.4, 0.4))
            self.integral[spec["name"]] = integ
            effort = spec["kp"] * err + spec["ki"] * integ + spec["kd"] * (-qd)
            data.qfrc_applied[spec["dadr"]] = float(np.clip(effort, -spec["limit"], spec["limit"]))


def targets_from_action(action):
    """16 numbers from the script or ACT: 7 joints and 1 grasp scalar per arm."""
    values = np.asarray(action, dtype=float)
    if values.shape != (16,):
        raise ValueError("action must be 16 values")
    out = {}
    for side, offset in (("left", 0), ("right", 8)):
        for i in range(7):
            out[f"openarm_{side}_joint{i + 1}"] = float(values[offset + i])
        scalar = float(np.clip(values[offset + 7], 0.0, 1.0))
        for name, opened, closed in zip(
            ("index_q1", "middle_q1", "ring_q1", "pinky_q1", "thumb_q1", "thumb_q2"),
            OPEN,
            WRAP,
        ):
            out[f"{side}_{name}"] = (1.0 - scalar) * opened + scalar * closed
    return out


def _spec(model, act, kp, ki, kd, limit):
    joint = int(model.actuator_trnid[act, 0])
    return {
        "act": int(act),
        "name": model.joint(joint).name,
        "qadr": int(model.jnt_qposadr[joint]),
        "dadr": int(model.jnt_dofadr[joint]),
        "kp": kp,
        "ki": ki,
        "kd": kd,
        "limit": limit,
    }
