"""MuJoCo environment for the 29-DOF rabot rig."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from src.common.config import (
    CONTROL_HZ,
    DESK_DEFAULT,
    DESK_RAMP_MPS,
    DESK_RANGE,
    FOVY_DEG,
    FSR_SENSORS,
    HEAD_TILT_LOOK_DESK,
    IMG_H,
    IMG_W,
    OBJECT_BODIES,
    R_MJ_TO_CV,
    SCENE_XML,
    STATE_JOINTS,
    STEPS_PER_CONTROL,
)
from src.common.contracts import Observation29DOF, RGBDFrame


def _intrinsics(width: int, height: int, fovy_deg: float) -> np.ndarray:
    fy = (height / 2.0) / np.tan(np.deg2rad(fovy_deg) / 2.0)
    fx = fy
    return np.array([[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]])


class RabotSimEnv:
    """500 Hz physics, 20 Hz control, live D455 RGB-D, 10 FSR touch sensors."""

    def __init__(self, scene_xml: str | Path | None = None, render: bool = True):
        self.scene_xml = Path(scene_xml) if scene_xml else SCENE_XML
        if not self.scene_xml.is_file():
            raise FileNotFoundError(self.scene_xml)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_xml))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = 0.002
        self._joint_qadr = {}
        self._actuator_index = {}
        for name in STATE_JOINTS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise KeyError(name)
            self._joint_qadr[name] = int(self.model.jnt_qposadr[jid])
            aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if aid < 0:
                raise KeyError(f"actuator {name}")
            self._actuator_index[name] = int(aid)
        self._fsr_adr = []
        for name in FSR_SENSORS:
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sid < 0:
                raise KeyError(f"missing touch sensor {name}")
            self._fsr_adr.append(int(self.model.sensor_adr[sid]))
        self._cam = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "d455")
        self._renderer = None
        self.render_enabled = render
        self.K = _intrinsics(IMG_W, IMG_H, FOVY_DEG)
        self._object_qadr = {}
        for name in (*OBJECT_BODIES, "carton"):
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
            self._object_qadr[name] = int(self.model.jnt_qposadr[jid])
        self._home_qpos = None
        self.reset(randomize=False)

    def _ensure_renderer(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=IMG_H, width=IMG_W)
        return self._renderer

    def reset(self, randomize: bool = False, seed: int | None = None) -> Observation29DOF:
        mujoco.mj_resetData(self.model, self.data)
        if self._home_qpos is None:
            mujoco.mj_forward(self.model, self.data)
            self._home_qpos = self.data.qpos.copy()
        else:
            self.data.qpos[:] = self._home_qpos
            self.data.qvel[:] = 0.0
        self._sync_ctrl_from_qpos()
        if randomize:
            rng = np.random.default_rng(seed)
            self._jitter_objects(rng)
        mujoco.mj_forward(self.model, self.data)
        return self.get_observation(render=False)

    def _jitter_objects(self, rng: np.random.Generator) -> None:
        desk_z = float(self.desk_z)
        spans = {
            "item_box": (0.025, 0.06),
            "item_bottle": (0.09, 0.05),
            "item_pouch": (0.012, 0.05),
            "carton": (0.002, 0.02),
        }
        for name, (half_z, xy) in spans.items():
            adr = self._object_qadr[name]
            base = self._home_qpos[adr : adr + 7].copy()
            base[0] = float(np.clip(base[0] + rng.uniform(-xy, xy), -0.05, 0.55))
            base[1] = float(np.clip(base[1] + rng.uniform(-xy, xy), -0.45, 0.45))
            base[2] = desk_z + half_z + 0.004
            self.data.qpos[adr : adr + 7] = base
            self.data.qvel[self._object_dof(name)] = 0.0

    def _object_dof(self, name: str) -> slice:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
        adr = int(self.model.jnt_dofadr[jid])
        return slice(adr, adr + 6)

    def _sync_ctrl_from_qpos(self) -> None:
        for name, aid in self._actuator_index.items():
            self.data.ctrl[aid] = self.data.qpos[self._joint_qadr[name]]

    @property
    def desk_z(self) -> float:
        return float(self.data.qpos[self._joint_qadr["desk_height"]])

    def state29(self) -> np.ndarray:
        return np.array(
            [self.data.qpos[self._joint_qadr[name]] for name in STATE_JOINTS],
            dtype=np.float32,
        )

    def tactile(self) -> np.ndarray:
        return np.array([self.data.sensordata[adr] for adr in self._fsr_adr], dtype=np.float32)

    def set_state29(self, state: np.ndarray, sync_ctrl: bool = True) -> None:
        state = np.asarray(state, dtype=np.float64).reshape(29)
        for value, name in zip(state, STATE_JOINTS):
            self.data.qpos[self._joint_qadr[name]] = value
        self.data.qvel[:] = 0.0
        if sync_ctrl:
            self._sync_ctrl_from_qpos()
        mujoco.mj_forward(self.model, self.data)

    def set_joint(self, name: str, value: float, sync_ctrl: bool = True) -> None:
        self.data.qpos[self._joint_qadr[name]] = value
        if sync_ctrl:
            self.data.ctrl[self._actuator_index[name]] = value

    def body_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        pos = self.data.xpos[bid].copy()
        rot = self.data.xmat[bid].reshape(3, 3).copy()
        return pos, rot

    def site_pos(self, name: str) -> np.ndarray:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
        return self.data.site_xpos[sid].copy()

    def object_pos(self, name: str) -> np.ndarray:
        adr = self._object_qadr[name]
        return self.data.qpos[adr : adr + 3].copy()

    def camera_pose(self) -> tuple[np.ndarray, np.ndarray]:
        mujoco.mj_forward(self.model, self.data)
        return self.data.cam_xpos[self._cam].copy(), self.data.cam_xmat[self._cam].reshape(3, 3).copy()

    def render_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        renderer = self._ensure_renderer()
        renderer.update_scene(self.data, camera="d455")
        renderer.disable_depth_rendering()
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
        return rgb, np.asarray(depth, dtype=np.float32)

    def capture_frame(self) -> RGBDFrame:
        pos, rot = self.camera_pose()
        rgb, depth = self.render_rgbd()
        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = pos
        return RGBDFrame(
            rgb=rgb,
            depth=depth,
            K=self.K.copy(),
            T_world_cam=T,
            desk_z=self.desk_z,
            pan=float(self.data.qpos[self._joint_qadr["head_pan"]]),
            tilt=float(self.data.qpos[self._joint_qadr["head_tilt"]]),
        )

    def unproject(self, depth: np.ndarray, T_world_cam: np.ndarray, stride: int = 4) -> np.ndarray:
        """Unproject metric depth. MuJoCo depth is distance along the optical axis (-Z)."""
        if depth.ndim == 3:
            depth = depth[..., 0]
        h, w = depth.shape
        vs, us = np.mgrid[0:h:stride, 0:w:stride]
        z = depth[vs, us]
        valid = np.isfinite(z) & (z > 0.05) & (z < 3.0)
        if not np.any(valid):
            return np.zeros((0, 3), dtype=np.float64)
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        z = z[valid]
        u = us[valid].astype(np.float64)
        v = vs[valid].astype(np.float64)
        x_mj = (u - cx) / fx * z
        y_mj = (cy - v) / fy * z
        p_mj = np.stack([x_mj, y_mj, -z], axis=1)
        p_cv = p_mj @ R_MJ_TO_CV.T
        # Keep the MuJoCo-frame points for world projection. R_MJ_TO_CV is applied
        # so callers that want OpenCV camera points can recover them; world points
        # use the MuJoCo camera frame stored in T_world_cam.
        R = T_world_cam[:3, :3]
        t = T_world_cam[:3, 3]
        world = p_mj @ R.T + t
        world.flags.writeable = True
        _ = p_cv  # axis conversion is available via mj_to_cv()
        return world

    @staticmethod
    def mj_to_cv(points_mj: np.ndarray) -> np.ndarray:
        return np.asarray(points_mj) @ R_MJ_TO_CV.T

    def get_observation(self, render: bool = True) -> Observation29DOF:
        if render and self.render_enabled:
            rgb, depth = self.render_rgbd()
        else:
            rgb = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
            depth = np.zeros((IMG_H, IMG_W), dtype=np.float32)
        return Observation29DOF(self.state29(), self.tactile(), rgb, depth)

    def step(self, action29: np.ndarray, n_control: int = 1) -> Observation29DOF:
        action = np.asarray(action29, dtype=np.float64).reshape(29)
        for value, name in zip(action, STATE_JOINTS):
            self.data.ctrl[self._actuator_index[name]] = value
        for _ in range(n_control * STEPS_PER_CONTROL):
            mujoco.mj_step(self.model, self.data)
        return self.get_observation(render=False)

    def step_physics(self, n: int) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def ramp_desk(self, target_z: float, hold_arms: np.ndarray | None = None) -> None:
        """Smooth desk motion at <= 0.10 m/s. Arms must already be retracted."""
        target_z = float(np.clip(target_z, *DESK_RANGE))
        if hold_arms is None:
            hold_arms = self.state29()
        current = self.desk_z
        distance = abs(target_z - current)
        if distance < 1e-4:
            self.set_joint("desk_height", target_z)
            return
        seconds = distance / DESK_RAMP_MPS
        ticks = max(1, int(np.ceil(seconds * CONTROL_HZ)))
        for i in range(1, ticks + 1):
            z = current + (target_z - current) * (i / ticks)
            action = hold_arms.copy()
            action[-1] = z
            self.step(action, n_control=1)
        self.set_joint("desk_height", target_z)
        self.data.ctrl[self._actuator_index["desk_height"]] = target_z

    def look_desk(self) -> None:
        self.set_joint("head_tilt", HEAD_TILT_LOOK_DESK)
        mujoco.mj_forward(self.model, self.data)

    def ncon(self) -> int:
        mujoco.mj_collision(self.model, self.data)
        return int(self.data.ncon)

    def contact_pairs(self) -> list[tuple[str, str]]:
        mujoco.mj_collision(self.model, self.data)
        pairs = []
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or str(c.geom1)
            g2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or str(c.geom2)
            pairs.append((g1, g2))
        return pairs

    @property
    def control_hz(self) -> int:
        return CONTROL_HZ
