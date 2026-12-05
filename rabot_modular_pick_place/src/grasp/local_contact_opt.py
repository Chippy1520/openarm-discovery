"""Ability Hand fingertip contact optimizer.

Solves the 7 arm joints and 6 active hand joints together so the distal touch
sites land on opposite object faces. The result is a joint command, not a palm
position that a later IK pass is allowed to reorient.
"""

from __future__ import annotations

import mujoco
import numpy as np

from src.common.config import MIMIC_RATIO, RIGHT_SEEDS
from src.common.contracts import GraspCandidate
from src.common.registry import register_plugin
from src.grasp.hand import clamp_hand, wrist_from_palm


def _quat(R: np.ndarray) -> np.ndarray:
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2.0
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    return np.array([1.0, 0.0, 0.0, 0.0])


class _ArmHand:
    def __init__(self, model: mujoco.MjModel, side: str) -> None:
        self.model = model
        self.side = side
        self.arm = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"openarm_{side}_joint{i}") for i in range(1, 8)]
        names = ["index_q1", "middle_q1", "ring_q1", "pinky_q1", "thumb_q1", "thumb_q2"]
        self.hand = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{n}") for n in names]
        self.mimic = []
        for finger in ("index", "middle", "ring", "pinky"):
            j2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{finger}_q2")
            self.mimic.append(j2)
        self.qadr = [int(model.jnt_qposadr[j]) for j in self.arm + self.hand]
        self.dof = [int(model.jnt_dofadr[j]) for j in self.arm + self.hand]
        self.mimic_adr = [int(model.jnt_qposadr[j]) for j in self.mimic if j >= 0]
        self.mimic_dof = [int(model.jnt_dofadr[j]) for j in self.mimic if j >= 0]
        self.range = np.array([model.jnt_range[j] for j in self.arm + self.hand])
        self.thumb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_thumb_touch")
        self.index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_index_touch")
        self.middle = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_middle_touch")
        self.sites = (self.thumb, self.index, self.middle)
        self.base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_base")

    def write(self, data: mujoco.MjData, q: np.ndarray) -> None:
        for adr, value in zip(self.qadr, q):
            data.qpos[adr] = float(value)
        for i, adr in enumerate(self.mimic_adr):
            data.qpos[adr] = float(MIMIC_RATIO * q[7 + i])

    def read_sites(self, data: mujoco.MjData) -> np.ndarray:
        return np.vstack([data.site_xpos[sid].copy() for sid in self.sites])


def tripod_contacts(center: np.ndarray, half: np.ndarray) -> list[tuple[np.ndarray, str]]:
    """Thumb on one face, index and middle on the opposite face, 4 mm inside the surface."""
    center = np.asarray(center, dtype=np.float64)
    half = np.asarray(half, dtype=np.float64)
    inset = 0.004
    sets = []
    for axis, name in ((0, "x"), (1, "y")):
        offset = np.zeros(3)
        offset[axis] = max(0.0, half[axis] - inset)
        lateral = np.zeros(3)
        lateral[1 - axis] = 0.012
        thumb = center - offset
        index = center + offset - lateral
        middle = center + offset + lateral
        sets.append((np.vstack([thumb, index, middle]), f"tripod_{name}"))
    return sets


@register_plugin("grasp", "local_contact_opt")
class LocalContactOpt:
    name = "local_contact_opt"
    requires_mesh = False

    def generate(self, perception, arm_side: str, num_candidates: int = 8):
        raise RuntimeError("local_contact_opt solves against a live MuJoCo model; call solve()")

    def solve(self, model: mujoco.MjModel, data: mujoco.MjData, object_name: str, side: str = "right") -> GraspCandidate | None:
        kin = _ArmHand(model, side)
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, object_name)
        center = data.xpos[body].copy()
        gid = int(model.body_geomadr[body])
        half = model.geom_size[gid].copy()
        if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            half = np.array([half[0], half[0], half[1]])
        scratch = mujoco.MjData(model)
        jac = np.zeros((3, model.nv))
        seeds = [np.zeros(7), np.array([0.385, -0.053, 0.767, 0.387, 0.796, 0.572, -0.203])] + [
            np.asarray(s, dtype=np.float64) for s in RIGHT_SEEDS
        ]
        best = None
        for targets, kind in tripod_contacts(center, half):
            for seed in seeds:
                q = np.concatenate([seed, np.array([0.35, 0.35, 0.2, 0.1, -1.25, 0.45])])
                err = 1e9
                for _ in range(60):
                    kin.write(scratch, q)
                    mujoco.mj_forward(model, scratch)
                    sites = kin.read_sites(scratch)
                    e = (targets - sites).reshape(-1)
                    err = float(np.linalg.norm(e))
                    if err < 0.025 and np.min(sites[:, 2]) > 1.055:
                        break
                    rows = []
                    for sid in kin.sites:
                        mujoco.mj_jacSite(model, scratch, jac, None, sid)
                        J = jac[:, kin.dof].copy()
                        for i, dof in enumerate(kin.mimic_dof):
                            J[:, 7 + i] += MIMIC_RATIO * jac[:, dof]
                        rows.append(J)
                    J = np.vstack(rows)
                    dq = J.T @ np.linalg.solve(J @ J.T + 3e-2 * np.eye(9), e)
                    q = np.clip(q + np.clip(0.4 * dq, -0.10, 0.10), kin.range[:, 0], kin.range[:, 1])
                    q[11] = min(q[11], -1.05)
                kin.write(scratch, q)
                mujoco.mj_forward(model, scratch)
                sites = kin.read_sites(scratch)
                err = float(np.linalg.norm(targets - sites))
                span = sites[1] - sites[0]
                straddles = float(np.dot(span, targets[1] - targets[0])) > 0.0
                palm_n = scratch.xmat[kin.base].reshape(3, 3)[:, 1]
                downward = max(0.0, -float(palm_n[2]) - 0.45)
                score = err + (0.0 if straddles else 0.05) + 0.08 * downward
                if best is None or score < best[0]:
                    best = (score, err, q.copy(), sites.copy(), kind, targets.copy())
        if best is None or best[1] > 0.06:
            return None
        _, err, q, sites, kind, targets = best
        kin.write(scratch, q)
        mujoco.mj_forward(model, scratch)
        pre = q[7:].copy()
        pre[:4] = np.minimum(pre[:4], 0.2)
        pre[4] = min(pre[4], -1.15)
        pre[5] = min(pre[5], 0.35)
        R = scratch.xmat[kin.base].reshape(3, 3).copy()
        wrist = scratch.xpos[kin.base].copy()
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = wrist
        quat = _quat(R)
        return GraspCandidate(
            T_world_wrist=T,
            q_hand_pregrasp=clamp_hand(pre),
            q_hand_grasp=clamp_hand(q[7:]),
            score=float(1.0 / (1e-3 + err)),
            arm_side=side,
            grasp_type=kind,
            q_arm=q[:7],
            contact_points_world=targets,
            wrist_pose_world=np.array([wrist[0], wrist[1], wrist[2], quat[0], quat[1], quat[2], quat[3]]),
        )
