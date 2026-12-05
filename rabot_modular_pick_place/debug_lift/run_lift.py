"""One right-arm lift trial each for item_box and item_bottle.

Not a Gate 1 claim. Prints the measured cage numbers and saves three frames.
"""

from __future__ import annotations

import zlib
import struct
from pathlib import Path

import mujoco
import numpy as np

from src.common.config import PALM_LOCAL, STATE_JOINTS
from src.control.fsr_caging import opposing_contact, squeeze
from src.grasp.hand import PINCH_CLOSE, PINCH_PRE, wrist_from_palm
from src.grasp.obb_presets import straddle_palm
from src.planning.mink_bimanual import MinkBimanualPlanner
from src.sim.rabot_env import RabotSimEnv

OUT = Path(__file__).resolve().parent
HALF = {
    "item_box": np.array([0.05, 0.035, 0.025]),
    "item_bottle": np.array([0.03, 0.03, 0.09]),
}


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


def fsr_report(fsr5: np.ndarray) -> list[float]:
    fsr = np.asarray(fsr5, dtype=np.float64).reshape(5)
    # Stored order is index, middle, ring, pinky, thumb.
    ordered = [fsr[4], fsr[0], fsr[1], fsr[2], fsr[3]]
    return [round(float(v), 3) for v in ordered]


class LiftProbe:
    def __init__(self) -> None:
        self.env = RabotSimEnv(render=False)
        self.planner = MinkBimanualPlanner(env=self.env)
        self.renderer = mujoco.Renderer(self.env.model, height=480, width=640)

    def snap(self, path: Path) -> None:
        self.renderer.update_scene(self.env.data, camera="side")
        save_png(path, self.renderer.render())

    def _blend(self, q_arm: np.ndarray, hand: np.ndarray) -> np.ndarray:
        action = np.array(
            [self.env.data.ctrl[self.env._actuator_index[name]] for name in STATE_JOINTS],
            dtype=np.float64,
        )
        action[7:14] = q_arm
        action[20:26] = hand
        action[-1] = self.env.desk_z
        return action

    def _arm(self) -> np.ndarray:
        state = self.env.state29()
        return np.array(state[7:14], dtype=np.float64)

    def _hand(self) -> np.ndarray:
        return np.array(self.env.state29()[20:26], dtype=np.float64)

    def _direct(self, q_arm: np.ndarray, hand: np.ndarray) -> None:
        start = self._arm()
        for t in np.linspace(0.25, 1.0, 5):
            self.env.step(self._blend((1.0 - t) * start + t * q_arm, hand), n_control=3)
        for _ in range(8):
            self.env.step(self._blend(q_arm, hand), n_control=1)
            if np.linalg.norm(self._arm() - q_arm) < 0.06:
                break

    def _creep(self, target: np.ndarray, hand: np.ndarray, normal: np.ndarray, fingers: np.ndarray) -> bool:
        start = self.env.site_pos("right_palm").copy()
        steps = max(1, int(np.ceil(np.linalg.norm(target - start) / 0.02)))
        q = self.env.state29()
        for i in range(1, steps + 1):
            point = start + (target - start) * (i / steps)
            q_i = self.planner.solve_palm("right", point, q, palm_normal=normal, finger_dir=fingers)
            if q_i is None:
                q_i = self.planner.solve_palm("right", point, q)
            if q_i is None:
                return False
            self._direct(q_i, hand)
            q = self.env.state29()
        return True

    def _pose_err(self, intended: np.ndarray, normal: np.ndarray) -> tuple[float, float]:
        palm = self.env.site_pos("right_palm")
        _, rot = self.env.body_pose("right_base")
        actual = rot[:, 1]
        pos_err = float(np.linalg.norm(palm - intended))
        rot_err = float(np.degrees(np.arccos(np.clip(np.dot(actual, normal), -1.0, 1.0))))
        return pos_err, rot_err

    def run(self, name: str) -> dict:
        self.env.reset(randomize=False)
        center = self.env.object_pos(name)
        half = HALF[name]
        palm, normal, fingers = straddle_palm(center, half, "right")
        T = wrist_from_palm(palm, normal, fingers)
        palm_from_wrist = T[:3, 3] + T[:3, :3] @ PALM_LOCAL
        pre_palm = palm - normal * 0.08
        z0 = float(center[2])
        folder = OUT / name
        report = {
            "object": name,
            "intended_palm": np.round(palm, 4).tolist(),
            "palm_site_from_wrist_err_m": round(float(np.linalg.norm(palm_from_wrist - palm)), 5),
            "thumb_q1_pre": float(PINCH_PRE[4]),
        }
        hover = pre_palm + np.array([0.0, 0.0, 0.12])
        q_hover = self.planner.solve_palm("right", hover, self.env.state29(), palm_normal=normal, finger_dir=fingers)
        if q_hover is None:
            report["failure"] = "PRE_GRASP_IK"
            report["delta_z"] = 0.0
            return report
        self._direct(self.planner.clearance_q("right"), PINCH_PRE)
        self._creep(pre_palm, PINCH_PRE, normal, fingers)
        self.snap(folder / "pre_grasp.png")
        self._creep(palm, PINCH_PRE, normal, fingers)
        pos_err, rot_err = self._pose_err(palm, normal)
        report["palm_to_obj_pos_err"] = round(pos_err, 4)
        report["palm_to_obj_rot_err"] = round(rot_err, 2)
        report["q_hand_pregrasp"] = [round(float(v), 3) for v in self._hand()]
        closed = self._close()
        report["opposed"] = closed
        report["fsr_at_close"] = fsr_report(self.env.tactile()[5:])
        report["q_hand_closed"] = [round(float(v), 3) for v in self._hand()]
        self.snap(folder / "closed.png")
        lifted_palm = self.env.site_pos("right_palm") + np.array([0.0, 0.0, 0.12])
        self._creep(lifted_palm, self._hand(), normal, fingers)
        held = True
        for _ in range(20):
            self.env.step(self._blend(self._arm(), self._hand()), n_control=1)
            if float(self.env.object_pos(name)[2]) < z0 + 0.08:
                held = False
        z1 = float(self.env.object_pos(name)[2])
        report["obj_z_start"] = round(z0, 4)
        report["obj_z_after_lift"] = round(z1, 4)
        report["delta_z"] = round(z1 - z0, 4)
        report["held_1s"] = bool(held and (z1 - z0) >= 0.08)
        report["fsr_at_hold"] = fsr_report(self.env.tactile()[5:])
        report["final_obj"] = np.round(self.env.object_pos(name), 4).tolist()
        self.snap(folder / "post_lift.png")
        if report["palm_site_from_wrist_err_m"] > 1e-4:
            report["failure"] = "PALM_SITE_MISALIGNED"
        elif report["thumb_q1_pre"] > -1.1:
            report["failure"] = "THUMB_NOT_OPPOSED"
        elif not closed:
            report["failure"] = "NO_OPPOSING_FSR"
        elif not report["held_1s"]:
            report["failure"] = "LIFT_DID_NOT_HOLD"
        else:
            report["failure"] = "NONE"
        return report

    def _close(self) -> bool:
        arm = self._arm()
        hand = self._hand().copy()
        target = PINCH_CLOSE
        for _ in range(36):
            fsr = self.env.tactile()[5:]
            if opposing_contact(fsr):
                hand = squeeze(hand)
                for _ in range(8):
                    self.env.step(self._blend(arm, hand), n_control=1)
                return opposing_contact(self.env.tactile()[5:])
            # Keep thumb_q1 opposed. Close the fingers and thumb_q2 after that.
            for i in range(4):
                if fsr[i] < 0.5:
                    hand[i] = min(target[i], hand[i] + 0.08)
            hand[4] = min(hand[4], -1.1)
            if fsr[4] < 0.5:
                hand[5] = min(target[5], hand[5] + 0.08)
            self.env.step(self._blend(arm, hand), n_control=1)
        return False


def main() -> None:
    probe = LiftProbe()
    print("PRECHECK thumb_q1", float(PINCH_PRE[4]), "range_ok", -1.4 <= float(PINCH_PRE[4]) <= -1.1)
    print("PRECHECK palm_local", PALM_LOCAL.tolist())
    for name in ("item_box", "item_bottle"):
        report = probe.run(name)
        print(f"REPORT {name}")
        for key, value in report.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
