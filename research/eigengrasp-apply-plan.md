# Apply eigengrasps and power-to-precision

**File:** `/home/chip/Desktop/Robotics/openarm-discovery/research/eigengrasp-apply-plan.md`

**Status:** plan, then a scene run. Do not treat a parked contact as a hold.

This file is the only instruction a subagent needs. Do not read the chat.

## What to copy from the papers

Copy only the non-tactile part.

- Eigengrasps: do not command six motors as six unrelated numbers. Move them along one direction for the chosen family. Search how far to travel on that line.
- Power to precision: pick the family before moving. Do not blend power into pinch. Precision moves the thumb and index. The other fingers stay nearly still.
- Ability Hand grip names that match those two ideas: `power`, `pinch`, and a separate `cylinder` line. `cylinder` is not the midpoint of power and pinch.
- Do not read the 30 force sensors. This sim does not have them. Do not stop a finger because of contact. Close on the arm clock only.

Do not copy the 82.5% number. That was a different hand with fingertip covers.

## Do not

- Do not edit `scene.xml`.
- Do not edit `pack/scene.py` in this run.
- Do not add finger channels to ACT.
- Do not call the old close pose `(1.15, 1.15, 1.15, 1.15, -1.05, 0.85)` a new eigengrasp. That line already failed an 8 cm lift.
- Do not reset the arm to zero before the lift.
- Do not start packing demos.

## Words

| Word | Meaning |
|---|---|
| Family | `power`, `pinch`, or `cylinder`. One line in the 6-motor space. |
| Closure `s` | 0 is open. 1 is the end of that family's line. Not a blend across families. |
| Hold | After the palm rises 8 cm from the pose it is already in: at least two finger contacts remain, and the object rises more than 3 cm. |
| Approach error | Palm site to the IK target, in millimetres. Over 8 mm is a miss. Do not score a miss as a grasp. |

Finger order is always: index, middle, ring, pinky, thumb_q1, thumb_q2.

## The three lines

Build each pose from the actuator control range. Do not type the old close pose in.

```text
open = (0, 0, 0, 0, 0, 0)
power    direction = (1, 1, 1, 1, -1, 1)
pinch    direction = (1, 0.05, 0, 0, -0.35, 1)
cylinder direction = (0.35, 1, 1, 0.55, -0.7, 1)
```

For each motor, if the direction component is positive, the end of the line is the high control limit. If it is negative, the end is the low control limit. Scale by the absolute value of the component, then by `s`.

`pinch` must leave middle, ring, and pinky near open. If those three are past 0.3 at `s = 1`, the pinch line is wrong. Stop and fix the direction. Do not continue.

## Arm clock

Call the finger update on the same steps as the arm move.

1. Solve IK for a pre-pose, 4 cm farther from the object than the contact pose.
2. Solve IK for the contact pose.
3. Over 40 steps, move the arm from the pre-pose to the contact pose. At the same time set closure to `0.2 * s + 0.8 * s * progress`. `progress` is 0 on step 1 and 1 on step 40.
4. Hold that closure for 40 more steps.
5. Lift the palm 8 cm, starting from the current arm joints. Keep the same closure. Do not solve IK from zeros.

## Trials

Use the geometry scene. Add probe objects in the script only. Hide the objects you are not testing.

| Object | Family that should be tried first | Also try, as a mismatch |
|---|---|---|
| 6 cm cube | `power`, from above | `pinch` at `s = 1` only |
| Upright cylinder, radius 2.5 cm | `cylinder`, from the side | `power` from above at `s = 1` only |
| Flat box, 1.6 cm thick | `pinch`, from above | `power` from above at `s = 1` only |

For the matching family, try `s = 0.45`, `0.70`, and `1.00`. Stop that object early only if a hold already passed. A mismatch is one trial, not a search.

If the side approach misses by more than 8 mm, try one more palm offset, `(-0.06, 0, 0.02)` and then `(0, -0.06, 0.02)`, before writing `miss`.

## Pass and fail

**Pass for a family:** one trial meets the hold rule, and the approach error is under 8 mm.

**Fail:** write the row anyway. An empty table is not allowed. A picture of a finger touching the object is not a pass.

Save pictures for the best trial of each object, contact frame and lift frame, under `/tmp/grasp-pose-show/eigen/`.

Write `/tmp/grasp-pose-show/eigen/results.txt` with one line per trial:

```text
object family s approach_mm contacts_before rise_m contacts_after held
```

## Scene result, 2026-12-03

The steps above were run in this session. No family cleared.

| Object | Family | Closure | Approach | Before the lift | Rise |
|---|---|---|---|---|---|
| Cube | power | 0.45, 0.70, 1.00 | 1.9 mm | Pinky and ring at 0.45 only. Later closures missed. | −6.3 to −10.8 cm |
| Cube | pinch | 1.00 | 1.9 mm | Pinky only. | −6.6 cm |
| Cylinder | cylinder | 0.45, 0.70, 1.00 | 2.6 mm | None. Palm reached. Fingers did not wrap. | −6.4 to −6.6 cm |
| Cylinder | power | 1.00 | 1.8 mm | None. | −6.3 cm |
| Flat box | pinch | 0.45, 0.70, 1.00 | 2.0 mm | None. Fingers lay past the box. | −7.8 cm |
| Flat box | power | 1.00 | 2.0 mm | None. | −6.4 cm |

Pinch at full closure was `(1.740, 0.087, 0.000, 0.000, -0.609, 1.740)`. Middle, ring, and pinky stayed under 0.3, so that line was legal. It still did not pinch.

Receipt: `/tmp/grasp-pose-show/eigen/results.txt`

Do not clear a family from this run.

Return the results file path, which families passed, and which failed. If none passed, write `no family cleared`. Do not edit `pack/hand.py` in this run.

## Copy-paste prompt

```text
File: /home/chip/Desktop/Robotics/openarm-discovery/research/eigengrasp-apply-plan.md
Do that file only. Do not edit scene.xml or pack/scene.py. Search power, pinch, and cylinder as separate lines in the 6-motor space. Close the fingers on the same steps as the arm. Lift 8 cm from the current arm pose. A hold needs two remaining contacts and more than 3 cm of object rise. Do not use touch sensors. Write /tmp/grasp-pose-show/eigen/results.txt. Return that path and the words "no family cleared" if nothing held.
```
