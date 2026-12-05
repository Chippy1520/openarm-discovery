"""Local sim gates: depth, free-space FSR, contact FSR, tilt sign."""

import numpy as np

from src.common.config import HEAD_TILT_LOOK_DESK
from src.sim.rabot_env import RabotSimEnv


def test_free_space_fsr_and_tilt():
    env = RabotSimEnv(render=False)
    assert env.model.neq == 8
    assert env.model.nsensor == 10
    assert np.all(env.tactile() == 0.0)
    env.look_desk()
    assert abs(env.state29()[-2] - HEAD_TILT_LOOK_DESK) < 1e-6
    pos, rot = env.camera_pose()
    look = -rot[:, 2]
    assert look[2] < -0.5, look


def test_depth_against_desk():
    env = RabotSimEnv(render=True)
    env.look_desk()
    frame = env.capture_frame()
    assert frame.rgb.shape == (480, 640, 3)
    assert frame.rgb.dtype == np.uint8
    pts = env.unproject(frame.depth, frame.T_world_cam, stride=4)
    empty = pts[(pts[:, 0] > 0.40) & (pts[:, 0] < 0.55) & (pts[:, 1] > 0.35) & (pts[:, 1] < 0.55)]
    assert len(empty) > 20
    err_m = abs(float(empty[:, 2].mean()) - env.desk_z)
    assert err_m < 0.005, err_m


def test_fsr_on_contact():
    env = RabotSimEnv(render=False)
    env.model.opt.gravity[:] = 0
    env.reset(randomize=False)
    env.model.opt.gravity[:] = 0
    site = env.site_pos("left_index_touch")
    adr = env._object_qadr["item_box"]
    env.data.qpos[adr : adr + 3] = site
    env.data.qpos[adr + 3 : adr + 7] = [1, 0, 0, 0]
    env.data.qvel[:] = 0
    env._sync_ctrl_from_qpos()
    env.step_physics(5)
    assert float(env.tactile()[0]) > 0.5
