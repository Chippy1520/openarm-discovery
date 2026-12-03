# Grasp selector trials

**File:** `/home/chip/Desktop/Robotics/openarm-discovery/research/grasp-selector-plan.md`

**Status:** plan, then trials. A parked contact is not a grab. No family is cleared until a lift frame shows the item off the desk.

## Finish line

- A results table for every item and every grasp.
- A selector file that maps a measured item size to a grasp, or to `abstain`.
- Scene frames, and a short clip for each attempted grab.
- Success is allowed only if the clip shows the item still in the hand after an 8 cm palm lift, and the numbers agree.

## Do not

- Do not edit `scene.xml`.
- Do not launch a second MuJoCo window. Render headless.
- Do not use the 30 touch sensors. This sim does not have them.
- Do not call a Kenney mesh a soft bag. The bag file is a rigid mesh.
- Do not train ACT.
- Do not say the selector learned a grasp if every lift failed.

## Items

Not only cubes. Use the CC0 Kenney meshes in `/home/chip/.local/share/openarm-discovery-private/pack-assets/` and three composed items.

| Item | What it is |
|---|---|
| bottle | `sodaBottle.stl`, scale 0.42 |
| bag | `bag.stl`, scale 0.28. Rigid mesh, not cloth. |
| carton | `carton.stl`, scale 0.35 |
| mug | Cylinder plus a handle box. Composed. |
| can | Tall cylinder. Composed. |
| book | Wide flat box. Composed. |

Place one item at a time on the desk at `z = 1.051`. Hide the others.

## Grasps

Use the three poses already in the slider. Do not invent a fourth.

| Grasp | Slider meaning at the close |
|---|---|
| power_wrap | Fingers close first and stop near 1.0 rad. Thumb starts only after finger progress 0.62. |
| pinch_line | Index and thumb close. Other fingers stay open. Thumb rotator stays near -1.40. |
| parallel_jaw | Thumb is one jaw. The four fingers are the other jaw. Both close together. |

Finger order: index, middle, ring, pinky, thumb rotator, thumb flexor.

## Hold rule

All of these must be true:

- Palm approach error under 8 mm before the close.
- After the close, at least two finger contacts.
- Palm then rises 8 cm from the arm pose it is already in. Do not reset the arm to zero.
- The item rises more than 3 cm.
- At least two finger contacts remain after the lift.
- A saved frame shows the item off the desk in the hand.

If any line fails, `held` is false.

## Selector

The selector may use only the measured width, depth, and height. It may not use body position at run time, and it may not use a camera for this pass.

After the table exists:

1. Keep a row only if `held` is true.
2. If no row is held, write `abstain` for every item and stop.
3. If some rows are held, fit a 1-nearest-neighbor on `(width, depth, height)`.
4. Leave one item out. Predict its grasp. Score a hit only if that grasp held that item in the table.
5. Write `/tmp/grasp-trials/selector.json`.

This is a size lookup trained on these trials. It is not a vision selector and not a packing policy.

## Commands

Shared runner: `/tmp/grasp_trials.py`

```sh
cd /home/chip/Desktop/Robotics/openarm-discovery
MUJOCO_GL=egl PYTHONPATH=/home/chip/Desktop/Robotics/openarm-discovery \
  uv run --locked python /tmp/grasp_trials.py --objects bottle,bag \
  --out /tmp/grasp-trials/agent-a
```

Change `--objects` and `--out` per agent. Do not share an output directory.

## Agent prompts

**Agent A**

```text
Run only this command from /home/chip/Desktop/Robotics/openarm-discovery:
MUJOCO_GL=egl PYTHONPATH=/home/chip/Desktop/Robotics/openarm-discovery uv run --locked python /tmp/grasp_trials.py --objects bottle,bag --out /tmp/grasp-trials/agent-a
Do not edit scene.xml. Do not launch a viewer. Return the results.txt path, every held true/false line, and the mp4 paths. If the script is missing, stop.
```

**Agent B**

```text
Run only this command from /home/chip/Desktop/Robotics/openarm-discovery:
MUJOCO_GL=egl PYTHONPATH=/home/chip/Desktop/Robotics/openarm-discovery uv run --locked python /tmp/grasp_trials.py --objects carton,mug --out /tmp/grasp-trials/agent-b
Do not edit scene.xml. Do not launch a viewer. Return the results.txt path, every held true/false line, and the mp4 paths. If the script is missing, stop.
```

**Agent C**

```text
Run only this command from /home/chip/Desktop/Robotics/openarm-discovery:
MUJOCO_GL=egl PYTHONPATH=/home/chip/Desktop/Robotics/openarm-discovery uv run --locked python /tmp/grasp_trials.py --objects can,book --out /tmp/grasp-trials/agent-c
Do not edit scene.xml. Do not launch a viewer. Return the results.txt path, every held true/false line, and the mp4 paths. If the script is missing, stop.
```

## Stop

Stop the selector if no lift frame shows an item in the hand. Do not collect packing demos from a failed table.
