"""One right-arm approach, tripod close, and 0.14 m lift per object."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import mujoco
import numpy as np

from src.common.config import ARM_LIMITS, STATE_JOINTS
from src.control.fsr_caging import opposing_contact, squeeze
from src.grasp.hand import clamp_hand
from src.grasp.local_contact_opt import LocalContactOpt, _ArmHand
from src.planning.mink_bimanual import MinkBimanualPlanner
from src.sim.rabot_env import RabotSimEnv

OUT = Path(__file__).resolve().parent
HAND = ["right_index_q1", "right_middle_q1", "right_ring_q1", "right_pinky_q1", "right_thumb_q1", "right_thumb_q2"]
TARGET_LIFT = 0.14


def save_png(path: Path, rgb: np.ndarray) -> None:
    image = np.asarray(rgb)
    if image.dtype != np.uint8:
        image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    image = np.ascontiguousarray(image[..., :3])
    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 9))
    png += chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def fsr5(env: RabotSimEnv) -> list[float]:
    fsr = env.tactile()[5:]
    ordered = [fsr[4], fsr[0], fsr[1], fsr[2], fsr[3]]
    return [round(float(v), 3) for v in ordered]


def rnd(q) -> list[float]:
    return [round(float(v), 3) for v in np.asarray(q).reshape(-1)]


class Trial:
    def __init__(self) -> None:
        self.env = RabotSimEnv(render=False)
        self.planner = MinkBimanualPlanner(env=self.env)
        self.opt = LocalContactOpt()
        self.renderer = mujoco.Renderer(self.env.model, height=480, width=640)
        self.limits = ARM_LIMITS["right"]
        self.limit_hits: list[str] = []

    def snap(self, path: Path) -> None:
        self.renderer.update_scene(self.env.data, camera="side")
        save_png(path, self.renderer.render())

    def hand_q(self) -> np.ndarray:
        return np.array(self.env.state29()[20:26], dtype=np.float64)

    def hand_ctrl(self) -> np.ndarray:
        return np.array([self.env.data.ctrl[self.env._actuator_index[n]] for n in HAND], dtype=np.float64)

    def arm(self) -> np.ndarray:
        return np.array(self.env.state29()[7:14], dtype=np.float64)

    def blend(self, q_arm: np.ndarray, hand: np.ndarray) -> np.ndarray:
        action = np.array([self.env.data.ctrl[self.env._actuator_index[n]] for n in STATE_JOINTS], dtype=np.float64)
        action[7:14] = q_arm
        action[20:26] = hand
        action[-1] = self.env.desk_z
        return action

    def note_limits(self, q_arm: np.ndarray, tag: str) -> None:
        for i, (lo, hi) in enumerate(self.limits):
            if q_arm[i] <= lo + 0.01 or q_arm[i] >= hi - 0.01:
                self.limit_hits.append(f"{tag}:joint{i+1}={q_arm[i]:.3f}")

    def go(self, q_arm: np.ndarray, hand: np.ndarray) -> None:
        self.note_limits(q_arm, "cmd")
        start = self.arm()
        for t in np.linspace(0.35, 1.0, 4):
            self.env.step(self.blend((1.0 - t) * start + t * q_arm, hand), n_control=3)
        self.env.step(self.blend(q_arm, hand), n_control=5)

    def creep(self, target: np.ndarray, hand: np.ndarray, normal: np.ndarray, fingers: np.ndarray) -> bool:
        start = self.env.site_pos("right_palm").copy()
        steps = max(1, int(np.ceil(np.linalg.norm(target - start) / 0.025)))
        qstate = self.env.state29()
        for i in range(1, steps + 1):
            point = start + (target - start) * (i / steps)
            qi = self.planner.solve_palm("right", point, qstate, palm_normal=normal, finger_dir=fingers)
            if qi is None:
                qi = self.planner.solve_palm("right", point, qstate)
            if qi is None:
                return False
            self.go(qi, hand)
            qstate = self.env.state29()
        return True

    def run(self, name: str) -> dict:
        self.limit_hits = []
        self.env.reset(randomize=False)
        z0 = float(self.env.object_pos(name)[2])
        folder = OUT / name
        cand = self.opt.solve(self.env.model, self.env.data, name, "right")
        report = {"object": name, "target_lift_dz": TARGET_LIFT, "solver": None if cand is None else cand.grasp_type}
        if cand is None:
            report["failure"] = "GRASP_OPT_NO_CONVERGENCE"
            report["final_obj_dz"] = 0.0
            self.snap(folder / "pre_grasp.png")
            self.snap(folder / "closed.png")
            self.snap(folder / "post_lift.png")
            return report
        kin = _ArmHand(self.env.model, "right")
        scratch = mujoco.MjData(self.env.model)
        scratch.qpos[:] = self.env.data.qpos
        kin.write(scratch, np.concatenate([cand.q_arm, cand.q_contact_hand]))
        mujoco.mj_forward(self.env.model, scratch)
        palm = scratch.site_xpos[mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_SITE, "right_palm")].copy()
        normal = cand.T_world_wrist[:3, 1].copy()
        fingers = cand.T_world_wrist[:3, 2].copy()
        outward = palm - self.env.object_pos(name)
        outward[2] = 0.0
        if np.linalg.norm(outward) < 1e-6:
            outward = -normal
            outward[2] = 0.0
        outward = outward / max(np.linalg.norm(outward), 1e-9)
        pre_palm = palm + outward * 0.08
        pre_hand = cand.q_pregrasp_hand.copy()
        pre_hand[4] = min(pre_hand[4], -1.15)
        self.go(self.planner.clearance_q("right"), pre_hand)
        self.creep(pre_palm + np.array([0.0, 0.0, 0.08]), pre_hand, normal, fingers)
        self.creep(pre_palm, pre_hand, normal, fingers)
        report["pregrasp_ctrl"] = rnd(self.hand_ctrl())
        report["pregrasp_qpos"] = rnd(self.hand_q())
        self.snap(folder / "pre_grasp.png")
        self.creep(palm, pre_hand, normal, fingers)
        self._close(pre_hand)
        report["post_squeeze_ctrl"] = rnd(self.hand_ctrl())
        report["post_squeeze_qpos"] = rnd(self.hand_q())
        report["fsr_after_squeeze"] = fsr5(self.env)
        report["opposed"] = opposing_contact(self.env.tactile()[5:])
        self.snap(folder / "closed.png")
        palm_before = self.env.site_pos("right_palm").copy()
        peak = float(self.env.object_pos(name)[2]) - z0
        self.creep(palm_before + np.array([0.0, 0.0, TARGET_LIFT]), self.hand_q(), normal, fingers)
        peak = max(peak, float(self.env.object_pos(name)[2]) - z0)
        mins = []
        for _ in range(20):
            self.env.step(self.blend(self.arm(), self.hand_q()), n_control=1)
            mins.append(float(self.env.object_pos(name)[2]) - z0)
        palm_after = self.env.site_pos("right_palm")
        report["actual_palm_or_ee_dz"] = round(float(palm_after[2] - palm_before[2]), 4)
        report["peak_obj_dz"] = round(float(max(peak, max(mins))), 4)
        report["final_obj_dz"] = round(float(mins[-1]), 4)
        report["hold_min_dz"] = round(float(min(mins)), 4)
        report["held_1s"] = bool(min(mins) >= 0.08)
        report["fsr_end_hold"] = fsr5(self.env)
        report["end_ctrl"] = rnd(self.hand_ctrl())
        report["end_qpos"] = rnd(self.hand_q())
        report["ctrl_qpos_gap_end"] = rnd(self.hand_ctrl() - self.hand_q())
        report["limit_hits"] = self.limit_hits or ["none"]
        report["obj_end"] = rnd(self.env.object_pos(name))
        self.snap(folder / "post_lift.png")
        if not report["opposed"]:
            report["failure"] = "NO_OPPOSING_FSR"
        elif not report["held_1s"]:
            gap = float(np.max(np.abs(self.hand_ctrl() - self.hand_q())))
            if self.limit_hits:
                report["failure"] = "JOINT_LIMIT"
            elif gap > 0.25:
                report["failure"] = "ACTUATOR_COMPLIANCE"
            else:
                report["failure"] = "SAG_AFTER_LIFT"
        else:
            report["failure"] = "NONE"
        return report

    def _close(self, hand: np.ndarray) -> None:
        arm = self.arm()
        target = clamp_hand(hand + np.array([0.8, 0.8, 0.6, 0.4, -0.2, 0.8]))
        for _ in range(50):
            if opposing_contact(self.env.tactile()[5:]):
                squeezed = squeeze(self.hand_q(), offset=0.22)
                for _ in range(16):
                    self.env.step(self.blend(arm, squeezed), n_control=1)
                return
            for i in range(4):
                hand[i] = min(target[i], hand[i] + 0.06)
            hand[4] = min(hand[4], -1.1)
            hand[5] = min(target[5], hand[5] + 0.06)
            self.env.step(self.blend(arm, hand), n_control=1)


def main() -> None:
    trial = Trial()
    for name in ("item_box", "item_bottle"):
        report = trial.run(name)
        print(f"REPORT {name}")
        for key, value in report.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
