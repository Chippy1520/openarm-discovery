# Ground-truth pick-and-place teacher

This package may read simulator state. A camera policy must not import it for steering.

The private `scene.xml` is not edited. Fixes (ctrl init, duplicate finger equalities, fixed carton) are applied to an in-memory copy.

## What has been run

Cuboid, carton fixed at (0.22, 0, 1.0521), desk left at 1.05:

- Right arm, cube at (0.04, -0.22): placed.
- Right arm, cube at (0.05, -0.24): placed.
- Left arm, cube at (0.03, 0.22): placed.
- Right arm, cube at (0.03, -0.20): slip on the carry. Not a place.
- Left arm, cube at (0.05, 0.20): slip on the lift. Not a place.
- That grid is 3/5. It is not a 50-seed soak.
- Standing cylinder: the hand can reach the cap. With the palm 3 cm further out, thumb and fingers both touch a short bottle, then the bottle falls when the hand moves. Side wrap at mid-height does not track; the palm stalls about 6 cm too high. Not a place.
- Packet: not run.
- ACT: not trained. This environment has no torch and no lerobot.

A direct IK jump stalls on a colliding arm branch. The motion that tracks is a minimum-jerk move to a known stage, then 2 cm continuation steps. The palm has to sit about 3 cm behind the cube or the fingers sweep it instead of pinching it.

## Commands

```sh
cd /home/chip/Desktop/Robotics/openarm-discovery
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m gt_pickplace.calibrate_hand --out hand_calibration.json
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m unittest gt_pickplace.tests.test_teacher -v
MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python -m gt_pickplace.run --object cuboid --seed 7 --carton fixed --max-resets 1 --out runs/
```
