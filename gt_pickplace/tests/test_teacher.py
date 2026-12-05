"""Section 12 tests. The place test is the slow one; it uses the private rig."""

from __future__ import annotations

import unittest

import mujoco
import numpy as np

from gt_pickplace.config import Config, SuccessCfg
from gt_pickplace.executor import run_attempt
from gt_pickplace.hand import calibrate
from gt_pickplace.scene import apply_home, compile_scene, quat_from_yaw, sync_ctrl
from gt_pickplace.success import check


def _scene():
    cfg = Config()
    model, data, handles = compile_scene(
        cfg, "cuboid", np.array([0.02, 0.02, 0.02]), 0.08, 1.0,
        [0.04, -0.22, 1.07], quat_from_yaw(0.0),
    )
    return cfg, model, data, handles


class SuccessChecker(unittest.TestCase):
    def test_inside_resting_passes(self):
        cfg, model, data, handles = _scene()
        # Drop the free joint into the carton and kill velocity.
        adr = int(model.jnt_qposadr[model.joint("gt_object_free").id])
        data.qpos[adr:adr + 3] = [0.22, 0.0, 1.08]
        data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        carton = data.xpos[handles.carton_body].copy()
        quat = data.xquat[handles.carton_body].copy()
        verdict = check(model, data, handles.object_body, handles.carton_body, carton, quat, SuccessCfg())
        self.assertTrue(verdict["inside_xy"], verdict)
        self.assertTrue(verdict["below_rim"], verdict)
        self.assertTrue(verdict["released"], verdict)
        self.assertTrue(verdict["success"], verdict)

    def test_outside_fails(self):
        cfg, model, data, handles = _scene()
        carton = data.xpos[handles.carton_body].copy()
        quat = data.xquat[handles.carton_body].copy()
        verdict = check(model, data, handles.object_body, handles.carton_body, carton, quat, SuccessCfg())
        self.assertFalse(verdict["success"])
        self.assertFalse(verdict["inside_xy"])

    def test_still_touching_fails(self):
        cfg, model, data, handles = _scene()
        adr = int(model.jnt_qposadr[model.joint("gt_object_free").id])
        # Put the object in the carton, then shove the palm into it so a contact exists.
        data.qpos[adr:adr + 3] = data.site("right_palm").xpos
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        verdict = check(
            model, data, handles.object_body, handles.carton_body,
            data.xpos[handles.carton_body], data.xquat[handles.carton_body], SuccessCfg(),
        )
        # Either it is not inside the carton (palm is not over the opening) or it is touching.
        self.assertFalse(verdict["success"])


class SceneFixes(unittest.TestCase):
    def test_desk_does_not_drop(self):
        cfg, model, data, handles = _scene()
        z0 = float(data.qpos[model.joint("desk_height").qposadr[0]])
        obj0 = data.xpos[handles.object_body].copy()
        for _ in range(int(1.0 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        z1 = float(data.qpos[model.joint("desk_height").qposadr[0]])
        self.assertAlmostEqual(z0, 1.05, places=3)
        self.assertLess(abs(z1 - z0), 1e-3)
        self.assertLess(abs(data.xpos[handles.object_body][2] - obj0[2]), 0.01)

    def test_duplicate_equality_removed(self):
        _cfg, model, _data, _handles = _scene()
        self.assertEqual(model.neq, 8)

    def test_ctrl_initialised(self):
        cfg, model, data, _handles = _scene()
        self.assertAlmostEqual(float(data.ctrl[model.actuator("desk_height").id]), 1.05, places=3)


class HandCalibration(unittest.TestCase):
    def test_opposition_within_2cm(self):
        _cfg, model, data, _handles = _scene()
        result = calibrate(model, data, "right")
        self.assertLess(result["tip_distance_m"], 0.02, result["tip_distance_m"])
        self.assertGreater(result["pocket_volume"], 0.0)
        self.assertTrue(result["pass"])


class Place(unittest.TestCase):
    def test_known_cuboid_seed_pose(self):
        cfg = Config()
        model, data, handles = compile_scene(
            cfg, "cuboid", np.array([0.02, 0.02, 0.02]), 0.08, 1.2,
            [0.04, -0.22, 1.07], quat_from_yaw(0.0),
        )
        cpos = data.xpos[handles.carton_body].copy()
        cquat = data.xquat[handles.carton_body].copy()
        reason = run_attempt(model, data, handles, "right", cfg)
        verdict = check(model, data, handles.object_body, handles.carton_body, cpos, cquat, cfg.success)
        self.assertEqual(reason, "", reason)
        self.assertTrue(verdict["success"], verdict)


if __name__ == "__main__":
    unittest.main()
