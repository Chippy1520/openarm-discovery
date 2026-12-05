"""Joint-space minimum-jerk moves. A single ctrl jump stalls this arm."""

from __future__ import annotations

import mujoco
import numpy as np

from gt_pickplace.scene import read_arm, steps_per_control, write_arm_ctrl


def min_jerk(model, data, side: str, q_goal, seconds: float) -> None:
    q0 = read_arm(model, data, side)
    q_goal = np.asarray(q_goal, dtype=float)
    n = max(1, int(seconds / model.opt.timestep))
    for i in range(n):
        s = (i + 1) / n
        blend = 10 * s**3 - 15 * s**4 + 6 * s**5
        write_arm_ctrl(model, data, side, q0 + (q_goal - q0) * blend)
        mujoco.mj_step(model, data)


def hold(model, data, seconds: float) -> None:
    n = max(1, int(seconds / model.opt.timestep))
    for _ in range(n):
        mujoco.mj_step(model, data)


def settled(model, data, sides=("left", "right"), speed=0.02) -> bool:
    for side in sides:
        for k in range(1, 8):
            joint = model.joint(f"openarm_{side}_joint{k}").id
            if abs(data.qvel[model.jnt_dofadr[joint]]) > speed:
                return False
    return True


def wait_settled(model, data, timeout=1.0, speed=0.02) -> bool:
    n = int(timeout / model.opt.timestep)
    for _ in range(n):
        mujoco.mj_step(model, data)
        if settled(model, data, speed=speed):
            return True
    return settled(model, data, speed=speed)


def control_period(model, hz: int) -> int:
    return steps_per_control(model, hz)
