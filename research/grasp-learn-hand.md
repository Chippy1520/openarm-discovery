# Hand representation before a second hand number

**File:** `/home/chip/Desktop/Robotics/openarm-discovery/research/grasp-learn-hand.md`

**Status:** comparison. Not a trial. No training was run. `scene.xml` was not edited.

**Date:** 2026-12-03.

This file continues the hand comparison in [grasp-learn-gate.md](grasp-learn-gate.md), [grasp-learn-data.md](grasp-learn-data.md), and [eigengrasp-apply-plan.md](eigengrasp-apply-plan.md). [grasp-learn-models.md](grasp-learn-models.md) says which published methods can carry the current 16 numbers. This file says what the one hand number is, and what must be measured before that number becomes two. It does not clear a family and it does not widen the action.

A learned policy gets one hand number per side until the measurements below exist. A second number is not a pilot.

## Order

Sim finger order, the six position actuators in `pack/scene.py` `hand_ids`:

```text
index, middle, ring, pinky, thumb rotation, thumb bend
```

Those names in the scene are `index_q1`, `middle_q1`, `ring_q1`, `pinky_q1`, `thumb_q1`, `thumb_q2`. Thumb rotation is `thumb_q1`, control range `-1.74` to `0`. Thumb bend is `thumb_q2`, control range `0` to `1.74`. The four finger actuators are `0` to `1.74`.

## Distals are coupled

Index, middle, ring, and pinky each have a distal joint, `q2`. It has no position actuator. Two equality blocks in the private `scene.xml` tie each `q2` to that finger's `q1`. One uses `polycoef="0 1.05851 0 0 0"`. The named mimic block uses `0 1.05851325`. Either way the distal follows the proximal. It is not a seventh command.

Thumb rotation and thumb bend are not in those blocks. They are already the last two numbers of the six. Coupling does not make them one joint, and it does not make a distal a policy output.

## What is being compared

| Representation | What is commanded | How it is chosen | What one number can change | Status here |
|---|---|---|---|---|
| One scalar per hand | `left_grasp` or `right_grasp`, clipped to 0–1 | Policy action indexes 7 and 15. `ACTION_NAMES` in `pack/interfaces.py`. | How far to blend open into one close pose. Not which pose. | Current action. Sixteen numbers total. |
| Fixed 6-tuple | The six actuators above, sent as one block | Copied from the command that lifted. Not searched. | Nothing inside the block. Open is a different block, the zeros. | The side wrap that lifts. Not a synergy. |
| Searched synergy | A direction in the same six motors, times a closure `s` | Search `s` on a chosen line. A new type is a new line, not a larger `s`. | Travel along that line only. | Searched. No family cleared. Not the side wrap. |
| Six policy numbers per hand | Twelve extra action channels | Learned | Independent `q1` and both thumb joints. Distals still follow `q1`. | Not measured. Forbidden until the list below. |
| Contact stop | Freeze a finger that has touched. The others keep the tuple. | Teacher-only contact booleans | One finger stops. The scalar cannot do that. | Not a policy input. Sim has no touch. |

Published pattern, already cited in [packing-scripted-act-plan.md](packing-scripted-act-plan.md), not a new result: a grasp-size variable is legal only after the posture space is chosen for the type. An eigengrasp searches that space. It is not one recorded close. HATO grouped the four non-thumb fingers and kept two thumb degrees of freedom on different arms, with teleop and touch. It is not this action.

## The action has one scalar per hand

`Action` is length 16. Indexes 0–6 and 8–14 are arm joint targets. Index 7 is `left_grasp`. Index 15 is `right_grasp`.

`pack/scene.py` `_apply_grasp` blends each scalar from open to one close:

```text
open  = (0, 0, 0, 0, 0, 0)
close = (1.15, 1.15, 1.15, 1.15, -1.05, 0.85)
```

Order is the order above. A different scalar only closes that same pose more or less. It cannot make a second finger shape. That close is the pose that contacted and dropped. It is not a family.

`pack/teacher.py` sends `CLOSE = 1.0` through that blend. `pack/brace_pack.py` writes the same six numbers directly. Both are the failed close, not a second representation.

Measured hand joints may later sit in proprio. `proprio()` today returns the 14 arm joints only. A wider state is not a wider action.

## The side wrap that lifts is one fixed 6-tuple

The only measured lift is a right-arm side wrap on a cube near `(0, -0.34)`. It then drops the cube about 5 cm. That drop is not a place. The wrap is still one block of six numbers in the order above. It is not a direction that was searched, and it is not the midpoint of two families.

The search that is not this wrap is in [eigengrasp-apply-plan.md](eigengrasp-apply-plan.md). Power, pinch, and cylinder were separate lines. Closure was tried at `0.45`, `0.70`, and `1.00`. No line held. Pinch at full closure was `(1.740, 0.087, 0.000, 0.000, -0.609, 1.740)`. That is a searched end, not the side wrap.

Do not fill the lifting tuple from a name in a script.

| Stored as "wrap" | Six numbers | What it is |
|---|---|---|
| `SIDE_WRAP` in `/tmp/grasp_script_lift.py`, `CLOSED` in `pack/brace_pack.py`, `close_pose` in `pack/scene.py` | `(1.15, 1.15, 1.15, 1.15, -1.05, 0.85)` | The failed close. Contact, then a drop. Not the lift, until a receipt shows these six numbers met the lift rule from the side. |
| `WRAP` in `pack/demo_play.py` | `(0.9, 0.9, 0.9, 0.9, -1.1, 0.8)` | A layout preset. Not a measured lift. |
| Eigengrasp cylinder direction | `(0.35, 1, 1, 0.55, -0.7, 1)`, then scaled to the control limits | A searched line. Palm reached. Fingers did not wrap. |

The hold table does not yet contain the six numbers copied from the command that lifted. That blank is not a license to search a synergy, and it is not a license to add a second policy number.

## What must be measured before a learned policy gets more than one hand number

One hand number means the scalar at index 7 or index 15. More than one means any wider hand slice: a second scalar, a family index, or any of the six finger targets in the policy action.

All three measurements, on receipts, or the width stays 16. This file does not run them.

1. **Copy the lifting tuple.** Write the six numbers that were sent on the lift that held the cube near `(0, -0.34)`, in the order above, with the contact frame and the lift frame. Copy the command. Do not copy `(1.15, 1.15, 1.15, 1.15, -1.05, 0.85)` because a script called it `SIDE_WRAP`. Do not copy an eigengrasp end. Do not invent a third tuple to fill the blank. If the receipt shows the failed close was the command that actually held, say that, and stop treating it as a different shape. Until that copy exists, the lifting wrap is a fixed block that has not been written down.

2. **Repeat that exact block.** 8/8 resets. Cube near `(0, -0.34)`. Right arm. The same six numbers, not a nearby blend and not a new search. From the arm pose already reached, not from a reset to zero: approach error under 8 mm before the close, at least two finger contacts before and after, palm rises 8 cm, object rises more than 3 cm, and a frame shows the cube off the desk in the hand. One neighborhood pass is not this measurement. This is the E1 bar in the gate. It still does not clear a place. The 5 cm drop remains a failed place.

3. **Show the scalar cannot make the required change.** With that copied tuple as the only close end, the scalar only says how closed that tuple is. A second hand number is allowed only after a matched trial, same object and same arm pose, shows a hand change that scalar cannot make, and the wider command passes the same lift rule on the object it will pack. The teacher must be able to label that command. Until then the six targets stay in the scorer sidecar, as [grasp-learn-data.md](grasp-learn-data.md) already requires. A cube tuple does not transfer to the can, the carton, or the flat box. Those objects need their own copied tuple and their own repeat.

A second number that appears without 1–3 trains a shape that was never labeled.

## What does not unlock a second number

- Searching closure along power, pinch, or cylinder. That search already failed.
- Naming the failed close `SIDE_WRAP`.
- `pack/demo_play.py`'s `(0.9, 0.9, 0.9, 0.9, -1.1, 0.8)`.
- Twelve finger channels, so a second shape can appear. Extra channels copy an empty family.
- A distal joint. `q2` is coupled. There is no distal actuator.
- Touch. The scene has no tactile sensors. Contact booleans are teacher labels. Do not invent 60 force values.
- A place, a brace, a 0.4 cm raised-floor set-down, or scorer `success: true`.
- One video of the 5 cm drop.
- ARMBench, LOCO, HoloAssist, or a gripper checkpoint whose last number means a different hand.

## Do not

- Do not train.
- Do not add a hand number to the 16-value action.
- Do not edit `scene.xml`.
- Do not call the side wrap an eigengrasp.
- Do not blend the lifting tuple into power, pinch, or the failed close.
- Do not collect packing demos from this file.
