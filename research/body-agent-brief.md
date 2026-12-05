# What we are trying to do

**Date:** 2026-12-04
**For:** a fresh agent with no chat history
**Repo:** `/home/chip/Desktop/Robotics/openarm-discovery`

## The job

Put one cube into the carton on the desk. The cube starts outside the box. Do not stop until that place is done.

You are the robot, not a planner standing outside it. The sim pauses while you look. You see the head color picture, the D455 depth picture, the joint angles, and the pad forces. From those, you choose the next moves. A tracker may turn your choice into joint targets. A script must not choose the move, and you must not read the cube's simulator position to steer.

## How to move

Predict the next 32 actions. Play only the first 16. Pause. Look at the new color frame and the new depth frame. Recalculate. Repeat.

Come down from above with the palm flat on the top of the cube. A side approach is wrong. Keep the hand open until the green palm ball is inside the cube, then close. Stop each finger when it touches the cube. It is a grasp only if a finger is touching the cube and the ball is still inside. If the cube falls, grasp it again. Do not finish with an empty hand.

The other hand braces the carton before the pick arm can shove it. The nearer arm picks. Do not raise the carton, shorten its walls, or lock it in the air. If the wrist cannot reach the carton floor, a drop into the opening is allowed only after a real carry. A place means the cube ends inside the carton and the carton was not shoved.

One start is not the task. The task is 50 randomized starts on the desk carton, all passing. A hand beside the cube is not a grasp. A raised-floor receipt does not count.

## What you may use

- Color camera: `d455`, already in the private scene.
- Depth camera: `d455_depth`, added in `pack/d455.py`. Use this, not the color camera, for depth. Stream is 848×480. Range is 0.4–6 m. Vertical field is 58°, inside the D455 sheet's 57°±3°. Error is scaled from under 2% at 4 m, so table range is a few millimetres. Anything closer than 0.4 m is black. That is the camera, not a bug. Colors are scaled to 0.4–1.5 m so the cube is not painted the same color as the floor.
- Joints: 14 arm joints, left then right.
- Pads: 60 MuJoCo touch sites, newtons, copied from PSYONIC's published boxes. Not the real 12-bit pads. This sim has no current loop, so a current stop cannot run.
- Action chunk constants: `CHUNK = 32`, `EXECUTE = 16`, 20 Hz, in `pack/grasp_ga.py`.
- Paused stepper: `/tmp/chunk_step.py --out <private-dir> --seed <n>`. It does not choose motion. You write `cmd.json` as `{"side","palm":"down","cam":[x,y,z],"grasp"}`. `cam` is in the head camera frame: +x image-right, +y image-up, -z toward the scene. It predicts 32 and plays 16.

Headless renders need `MUJOCO_GL=egl` and `PYTHONPATH` set to this repo. `uv run --locked`. Do not edit the private `scene.xml`.

## What failed, so you do not repeat it

- A search script aimed from a camera point that was 4–9 cm off the cube. It did not lift.
- Picture-driven runs got the hand next to the cube. The fingers curled back toward the palm and missed. No pad felt the cube during a lift.
- Steering from the color picture alone, and from a 240×320 depth buffer, hid the cube. Use the 848×480 depth frame.
- Moves that the picture asked for often did not happen. If `ik_mm` in `ack.json` is over 20, that move missed. Send a smaller one. Do not describe a miss as a reach.
- Eight parallel agents each stopped after 8 looks with the cube still on the desk. Do not stop at a fixed look count.

## Pass

Read `research/grasp-place-near-plan.md` before changing the scene. The carton stays on the desk. Floor top is 1.054 m. Wall tops are about 1.202 m. Clearing the walls needs the cube bottom above that. A hold that slips before the wall is not a place.

Do not train. Do not add current to the 16-number action. Do not claim a grasp without a picture that shows the cube off the desk in the hand, a finger contact, and the green ball still inside.
