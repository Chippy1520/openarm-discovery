"""Pan-tilt look-at and multi-view point-cloud fusion.

Camera pose is always read from live ``data.cam_xpos`` / ``data.cam_xmat``.
"""

from __future__ import annotations

import mujoco
import numpy as np

from src.common.config import HEAD_PAN_LIMIT, HEAD_TILT_LIMIT, HEAD_TILT_LOOK_DESK, SCAN_PANS
from src.common.contracts import RGBDFrame


class ActiveCamera:
    def __init__(self, env):
        self.env = env

    def set_pan_tilt(self, pan: float, tilt: float) -> None:
        pan = float(np.clip(pan, *HEAD_PAN_LIMIT))
        tilt = float(np.clip(tilt, *HEAD_TILT_LIMIT))
        self.env.set_joint("head_pan", pan)
        self.env.set_joint("head_tilt", tilt)
        mujoco.mj_forward(self.env.model, self.env.data)

    def look_at(self, target_world: np.ndarray, iters: int = 25) -> tuple[float, float]:
        """2-DOF alignment of the live optical axis (-cam Z) onto ``target_world``."""
        target = np.asarray(target_world, dtype=np.float64).reshape(3)
        pan = float(self.env.data.qpos[self.env._joint_qadr["head_pan"]])
        tilt = float(self.env.data.qpos[self.env._joint_qadr["head_tilt"]])
        for _ in range(iters):
            self.set_pan_tilt(pan, tilt)
            pos, rot = self.env.camera_pose()
            look = -rot[:, 2]
            to = target - pos
            dist = np.linalg.norm(to)
            if dist < 1e-6:
                break
            to = to / dist
            # Finite-difference Jacobian of the look direction.
            cols = []
            base = look
            for delta, axis in ((0.02, "pan"), (-0.02, "tilt")):
                trial_pan, trial_tilt = pan, tilt
                if axis == "pan":
                    trial_pan += delta
                else:
                    trial_tilt += 0.02
                self.set_pan_tilt(trial_pan, trial_tilt)
                _, r2 = self.env.camera_pose()
                cols.append((-r2[:, 2] - base) / (0.02 if axis == "pan" else 0.02))
            self.set_pan_tilt(pan, tilt)
            J = np.column_stack(cols)
            err = to - look
            dq = np.linalg.lstsq(J, err, rcond=1e-4)[0]
            pan += float(np.clip(dq[0], -0.25, 0.25))
            tilt += float(np.clip(dq[1], -0.25, 0.25))
            if np.linalg.norm(err) < 0.02:
                break
        self.set_pan_tilt(pan, tilt)
        return pan, tilt

    def scan_desk(self) -> list[RGBDFrame]:
        frames = []
        for pan in SCAN_PANS:
            self.set_pan_tilt(pan, HEAD_TILT_LOOK_DESK)
            frames.append(self.env.capture_frame())
        return frames

    def fuse(self, frames: list[RGBDFrame], stride: int = 4) -> np.ndarray:
        clouds = [self.env.unproject(frame.depth, frame.T_world_cam, stride=stride) for frame in frames]
        clouds = [c for c in clouds if len(c)]
        if not clouds:
            return np.zeros((0, 3))
        return np.concatenate(clouds, axis=0)
