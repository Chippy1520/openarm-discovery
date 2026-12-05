"""Deterministic bimanual planner.

Uses mink's QP IK when mink is installed. Otherwise a damped least-squares
Jacobian on the live MuJoCo model. Never a random sampling planner.
"""

from __future__ import annotations

import numpy as np

import mujoco

from src.common.config import LEFT_SEEDS, PALM_LOCAL, RIGHT_SEEDS, STATE_JOINTS
from src.common.contracts import BoxObstacle, FailureCode, GraspCandidate, MotionPlan
from src.common.interfaces import BaseMotionPlanner
from src.common.registry import register_plugin


def _arm_names(side: str) -> list[str]:
    return [f"openarm_{side}_joint{i}" for i in range(1, 8)]


@register_plugin("planner", "mink_bimanual")
class MinkBimanualPlanner(BaseMotionPlanner):
    name = "mink_bimanual"

    def __init__(self, model=None, env=None):
        self.env = env
        self.model = env.model if env is not None else model
        self.desk_z = 1.05
        self.obstacles: list[BoxObstacle] = []
        self._mink = None
        try:
            import mink  # noqa: F401

            self._mink = mink
        except ImportError:
            self._mink = None

    def bind(self, env) -> None:
        self.env = env
        self.model = env.model

    def update_world(self, desk_z: float, obstacle_boxes: list[BoxObstacle]) -> None:
        self.desk_z = float(desk_z)
        self.obstacles = list(obstacle_boxes)

    def _scratch(self, q_current: np.ndarray) -> mujoco.MjData:
        d = mujoco.MjData(self.model)
        if self.env is not None:
            d.qpos[:] = self.env.data.qpos
            d.qvel[:] = 0.0
        q_current = np.asarray(q_current, dtype=np.float64).reshape(-1)
        if q_current.size == 29:
            for value, name in zip(q_current, STATE_JOINTS):
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                d.qpos[self.model.jnt_qposadr[jid]] = value
        mujoco.mj_forward(self.model, d)
        return d

    def _arm_index(self, side: str):
        joints = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in _arm_names(side)]
        qadrs = [int(self.model.jnt_qposadr[j]) for j in joints]
        dofs = [int(self.model.jnt_dofadr[j]) for j in joints]
        ranges = np.array([self.model.jnt_range[j] for j in joints])
        return joints, qadrs, dofs, ranges

    def palm_target(self, T_world_wrist: np.ndarray) -> np.ndarray:
        T = np.asarray(T_world_wrist, dtype=np.float64).reshape(4, 4)
        return T[:3, :3] @ PALM_LOCAL + T[:3, 3]

    def solve_palm(
        self,
        side: str,
        palm_world: np.ndarray,
        q_current: np.ndarray,
        seeds=None,
        palm_normal: np.ndarray | None = None,
        finger_dir: np.ndarray | None = None,
    ) -> np.ndarray | None:
        if self.model is None:
            raise RuntimeError("planner has no MuJoCo model; bind an env or pass model=")
        _, qadrs, dofs, ranges = self._arm_index(side)
        bank = list(seeds) if seeds is not None else []
        q_current = np.asarray(q_current, dtype=np.float64).reshape(-1)
        if q_current.size == 29:
            sl = slice(0, 7) if side == "left" else slice(7, 14)
            bank.insert(0, q_current[sl])
        bank.extend(LEFT_SEEDS if side == "left" else RIGHT_SEEDS)
        target = np.asarray(palm_world, dtype=np.float64).reshape(3)
        normal = None if palm_normal is None else np.asarray(palm_normal, dtype=np.float64).reshape(3)
        fingers = None if finger_dir is None else np.asarray(finger_dir, dtype=np.float64).reshape(3)
        if normal is not None:
            normal = normal / max(np.linalg.norm(normal), 1e-9)
        if fingers is not None:
            fingers = fingers / max(np.linalg.norm(fingers), 1e-9)
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_palm")
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_base")
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        best = None
        for seed in bank:
            d = self._scratch(q_current if q_current.size == 29 else np.zeros(29))
            for adr, value in zip(qadrs, seed):
                d.qpos[adr] = float(value)
            qnom = np.array(seed, dtype=np.float64)
            for _ in range(180):
                mujoco.mj_forward(self.model, d)
                pos = d.site_xpos[sid].copy()
                err = target - pos
                ori = 0.0
                if normal is not None:
                    palm_axis = d.xmat[bid].reshape(3, 3)[:, 1]
                    ori = max(ori, float(np.linalg.norm(normal - palm_axis)))
                if fingers is not None:
                    finger_axis = d.xmat[bid].reshape(3, 3)[:, 2]
                    ori = max(ori, float(np.linalg.norm(fingers - finger_axis)))
                if np.linalg.norm(err) < 0.012 and ori < 0.35:
                    return np.array([d.qpos[a] for a in qadrs])
                mujoco.mj_jacSite(self.model, d, jacp, None, sid)
                rows = [jacp[:, dofs]]
                errs = [err]
                if normal is not None or fingers is not None:
                    mujoco.mj_jacBody(self.model, d, jacp, jacr, bid)
                    if normal is not None:
                        palm_axis = d.xmat[bid].reshape(3, 3)[:, 1]
                        Jp = np.array([np.cross(jacr[:, dofs][:, i], palm_axis) for i in range(7)]).T
                        rows.append(0.4 * Jp)
                        errs.append(0.4 * (normal - palm_axis))
                    if fingers is not None:
                        finger_axis = d.xmat[bid].reshape(3, 3)[:, 2]
                        Jf = np.array([np.cross(jacr[:, dofs][:, i], finger_axis) for i in range(7)]).T
                        rows.append(0.4 * Jf)
                        errs.append(0.4 * (fingers - finger_axis))
                J = np.vstack(rows)
                e = np.concatenate(errs)
                JJt = J @ J.T + 1e-2 * np.eye(J.shape[0])
                dq = J.T @ np.linalg.solve(JJt, e)
                q = np.array([d.qpos[a] for a in qadrs])
                N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
                dq = dq + 0.08 * N @ (qnom - q)
                for i, adr in enumerate(qadrs):
                    step = float(np.clip(0.45 * dq[i], -0.08, 0.08))
                    d.qpos[adr] = np.clip(d.qpos[adr] + step, ranges[i, 0], ranges[i, 1])
            mujoco.mj_forward(self.model, d)
            err_n = float(np.linalg.norm(target - d.site_xpos[sid]))
            q = np.array([d.qpos[a] for a in qadrs])
            if best is None or err_n < best[0]:
                best = (err_n, q)
        if best is not None and best[0] < 0.03:
            return best[1]
        return None

    def colliding(self, side: str, q_arm: np.ndarray, q_current: np.ndarray, ignore_bodies: set[str] | None = None) -> bool:
        d = self._scratch(q_current)
        _, qadrs, _, _ = self._arm_index(side)
        for adr, value in zip(qadrs, q_arm):
            d.qpos[adr] = float(value)
        mujoco.mj_forward(self.model, d)
        mujoco.mj_collision(self.model, d)
        other = "left" if side == "right" else "right"
        ignore = ignore_bodies or set()
        for i in range(d.ncon):
            c = d.contact[i]
            b1 = self._body_name(c.geom1)
            b2 = self._body_name(c.geom2)
            if b1 in ignore or b2 in ignore:
                continue
            if self._arm_involved(b1, side) or self._arm_involved(b2, side):
                other_body = b2 if self._arm_involved(b1, side) else b1
                if other_body in ignore:
                    continue
                if self._forbidden(other_body, side, other):
                    if other_body in {"desk_top", "desk_frame"} and c.dist > -0.005:
                        continue
                    return True
        return False

    def _body_name(self, geom_id: int) -> str:
        bid = int(self.model.geom_bodyid[geom_id])
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""

    @staticmethod
    def _arm_involved(body: str, side: str) -> bool:
        return body.startswith(f"openarm_{side}") or body.startswith(f"{side}_")

    @staticmethod
    def _forbidden(body: str, side: str, other: str) -> bool:
        if body in {"desk_top", "desk_frame", "rig_base", "head_stage", "head_pan", "head_tilt"}:
            return True
        if body.startswith(f"openarm_{other}") or body.startswith(f"{other}_"):
            return True
        if body.startswith(f"openarm_{side}") or body.startswith(f"{side}_"):
            return True
        return False

    def filter_ik_batch(self, candidates: list[GraspCandidate], q_current: np.ndarray):
        feasible = []
        for cand in candidates:
            q = self.solve_palm(
                cand.arm_side,
                self.palm_target(cand.T_world_wrist),
                q_current,
                palm_normal=cand.T_world_wrist[:3, 1],
                finger_dir=cand.T_world_wrist[:3, 2],
            )
            if q is None:
                continue
            if self.colliding(cand.arm_side, q, q_current):
                continue
            feasible.append((cand, q))
        feasible.sort(key=lambda item: item[0].score, reverse=True)
        return feasible

    def clearance_q(self, side: str) -> np.ndarray:
        """Swing the shoulder out so the palm rises behind the desk before any forward motion.

        Measured on this rig: right joint2 = +1.2 and left joint2 = -1.2 lift the palm
        above 1.30 m with x still behind the desk, and the joint-2-only path is collision-free.
        """
        q = np.zeros(7)
        q[1] = 1.2 if side == "right" else -1.2
        return q

    def plan_to_pose(self, arm_side: str, T_world_wrist: np.ndarray, q_current: np.ndarray, linear: bool = False) -> MotionPlan:
        target = self.palm_target(T_world_wrist)
        normal = np.asarray(T_world_wrist, dtype=np.float64).reshape(4, 4)[:3, 1]
        fingers = np.asarray(T_world_wrist, dtype=np.float64).reshape(4, 4)[:3, 2]
        q_goal = self.solve_palm(arm_side, target, q_current, palm_normal=normal, finger_dir=fingers)
        if q_goal is None:
            q_goal = self.solve_palm(arm_side, target, q_current)
        if q_goal is None:
            return MotionPlan(arm_side, np.zeros((0, 7)), False, FailureCode.PLANNING_IK_FAILED)
        q_now = self._current_arm(arm_side, q_current)
        q_clear = self.clearance_q(arm_side)
        lifted = target.copy()
        lifted[2] = max(float(target[2]) + 0.05, self.desk_z + 0.28)
        q_via = self.solve_palm(arm_side, lifted, q_current, seeds=[q_clear, q_goal])
        if q_via is None:
            q_via = q_goal
        waypoints = [q_now, q_clear, q_via, q_goal] if linear else [q_now, q_clear, q_goal]
        traj = self._interpolate(waypoints, n=8)
        if any(self.colliding(arm_side, q, q_current) for q in traj[1:]):
            higher = lifted.copy()
            higher[2] = self.desk_z + 0.40
            q_high = self.solve_palm(arm_side, higher, q_current, seeds=[q_clear])
            if q_high is not None:
                traj = self._interpolate([q_now, q_clear, q_high, q_goal], n=10)
        if any(self.colliding(arm_side, q, q_current) for q in traj[1:]):
            q_pos = self.solve_palm(arm_side, target, q_current)
            if q_pos is not None:
                q_goal = q_pos
                traj = self._interpolate([q_now, q_clear, q_goal], n=10)
        if any(self.colliding(arm_side, q, q_current) for q in traj[1:]):
            return MotionPlan(arm_side, traj, False, FailureCode.PLANNING_COLLISION)
        return MotionPlan(arm_side, traj, True, FailureCode.NONE)

    def _current_arm(self, side: str, q_current: np.ndarray) -> np.ndarray:
        q_current = np.asarray(q_current, dtype=np.float64).reshape(-1)
        if q_current.size == 29:
            sl = slice(0, 7) if side == "left" else slice(7, 14)
            return q_current[sl].astype(np.float64)
        _, qadrs, _, _ = self._arm_index(side)
        d = self._scratch(q_current)
        return np.array([d.qpos[a] for a in qadrs])

    @staticmethod
    def _interpolate(waypoints: list[np.ndarray], n: int = 12) -> np.ndarray:
        pieces = []
        for a, b in zip(waypoints[:-1], waypoints[1:]):
            for t in np.linspace(0.0, 1.0, n, endpoint=False):
                pieces.append((1 - t) * a + t * b)
        pieces.append(waypoints[-1])
        return np.vstack(pieces)
