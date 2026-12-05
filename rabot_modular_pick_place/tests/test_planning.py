"""Collision-free plans on 20 tabletop palm targets."""

import numpy as np

from src.grasp.hand import wrist_from_palm
from src.planning.mink_bimanual import MinkBimanualPlanner
from src.sim.rabot_env import RabotSimEnv


def test_twenty_targets_collision_free():
    env = RabotSimEnv(render=False)
    planner = MinkBimanualPlanner(env=env)
    planner.update_world(env.desk_z, [])
    rng = np.random.default_rng(4)
    q = env.state29()
    successes = 0
    for i in range(20):
        side = "right" if i % 2 == 0 else "left"
        y = rng.uniform(-0.28, -0.05) if side == "right" else rng.uniform(0.05, 0.28)
        palm = np.array([rng.uniform(0.05, 0.22), y, env.desk_z + rng.uniform(0.18, 0.32)])
        T = wrist_from_palm(palm, np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
        plan = planner.plan_to_pose(side, T, q, linear=True)
        assert plan.success, (i, side, palm, plan.failure_code)
        for waypoint in plan.q_traj:
            assert not planner.colliding(side, waypoint, q)
        successes += 1
    assert successes == 20
