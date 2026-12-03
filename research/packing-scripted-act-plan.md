# Packing plan for a subagent

**File:** `/home/chip/Desktop/Robotics/openarm-discovery/research/packing-scripted-act-plan.md`

**Status:** plan only. No step below has been run. Do not report a score.

You are a subagent. You do not have the chat that wrote this file. Do only the one step named in your prompt. Do not start the next step. Do not open a viewer. Do not edit `scene.xml`. Do not upload the private rig.

## Words

| Word | Meaning |
|---|---|
| Desktop | This Linux machine. Sim and scripted IK run here. |
| Colab | Google Colab. Use it only for a real VLM or for ACT training. |
| Body position | The simulator's `xpos` of `geo_cube`, `geo_cylinder`, or `carton`. Scripted IK may read this. ACT may not. |
| D455 | The head camera. Save frames. Do not use them to move the scripted arm. |
| Stand-in | A Python function that prints the JSON a correct VLM would have printed. It is not a VLM. |
| Receipt | A JSON file under the private receipts folder. It is evidence. It is not a trained policy. |

Private receipts folder:

```text
/home/chip/.local/share/openarm-discovery-private/receipts/
```

Repo:

```text
/home/chip/Desktop/Robotics/openarm-discovery
```

Private scene, do not edit:

```text
/home/chip/.local/share/openarm-discovery-private/openarm-sim/mjcf/scene.xml
```

## The 16 numbers are not a grasp

Every action today is a length-16 vector. Indexes 0–6 and 8–14 are arm joints. Index 7 and index 15 are hand scalars. `pack/scene.py` `_apply_grasp` blends each scalar between one open pose and one close pose:

```text
open  = (0, 0, 0, 0, 0, 0)
close = (1.15, 1.15, 1.15, 1.15, -1.05, 0.85)
```

A different scalar only closes that same pose more or less. It cannot make a second finger shape. Finger command ranges on the right hand are 0 to 1.740 for the four fingers and thumb_q2, and -1.740 to 0 for thumb_q1.

**Do not add 12 finger channels to the ACT action.** The arm policy stays 14 joint targets. A separate hand controller owns the six finger targets. The card names a grasp family. The hand controller turns that family into finger targets. One continuous number is allowed only inside a family that has already passed a lift test, and only to say how closed that family is.

That split is the published pattern, not a new invention. [Conditional postural synergies](https://doi.org/10.1109/HUMANOIDS53995.2022.10000162) use one variable, grasp size, only after the synergy space has been chosen for the grasp type. Changing the type means changing the space, not moving further along the same line. [Eigengrasps](https://doi.org/10.1177/0278364909105606) also search in a low-dimensional posture space, not one recorded close pose. [Power versus precision](https://arxiv.org/html/2511.13710v1) trains two policies and a switch, because one policy does not cover both. The existing [hand-controller survey](../openarm-discovery-planning/hand-controller-survey.md) already says to keep finger targets in a hand module and to expand to a joint arm–finger policy only if that module leaves a coupled failure.

## What the scene showed on 2026-12-03

The arm was placed at the object. The hand was closed. Then the palm was lifted 8 cm from that pose. A hold means at least two finger contacts remain and the object rises more than 3 cm. None did.

| Object | Pose and approach | Contact before the lift | After an 8 cm lift |
|---|---|---|---|
| 6 cm cube | Current power pose, from above. Approach error 1.9 mm. | Palm, pinky, ring. Thumb not opposing. | Dropped. Rise −9.2 cm. |
| Vertical cylinder, radius 2.5 cm | Same power pose, from above. Approach error 1.8 mm. | Palm, pinky, ring on the top rim. | Dropped. Rise −9.7 cm. |
| Same cylinder | A side wrap pose. Approach error 11.2 mm. | None. The palm never reached. | Dropped. |
| 6 cm sphere | Power pose, from above. Approach error 1.9 mm. | None. | Dropped. |
| Flat box, 1.6 cm thick | Pinch pose, from above. Approach error 2.0 mm. | Index, palm, pinky, thumb. Fingers lay on the box. | Dropped. Rise −11.7 cm. |
| Same flat box | Power pose, from above. | Palm, pinky, ring. | Dropped. |

Contact while the hand is parked is not a grasp. The cube picture from the first parked close is not a lift. No family is cleared for demos.

Stills from the failed lift search:

- Cube, power, before the lift: `/tmp/grasp-pose-show/holds/cube-power-contact.png`
- Cylinder, power, before the lift: `/tmp/grasp-pose-show/holds/cylinder-power-contact.png`
- Cylinder, side wrap, missed: `/tmp/grasp-pose-show/holds/cylinder-wrap-contact.png`
- Flat box, pinch, before the lift: `/tmp/grasp-pose-show/holds/flat-pinch-contact.png`

## Hand controller to add

Add `pack/hand.py`. It is not an ACT head. A family name plus one blend is not enough. The fingers have to move on the same clock as the arm, or the hand closes too late, too early, or in a shape the wrist has already left.

Call it every control tick, not once per phase:

```text
hand_command(family, phase, arm_progress, palm_gap_m, finger_contact) -> six finger targets
```

| Input | Who may fill it | Why the arm needs it |
|---|---|---|
| `family` | Stand-in or VLM card. One of `open`, `brace`, `power`, `pinch`, `wrap`. | Selects the finger shape. Do not blend one family into another. |
| `phase` | Arm segment name: `descend`, `close`, `carry`, `lower`, `release`, `retreat`. | The same progress means "close" on the way in and "open" on the way out. |
| `arm_progress` | 0 at the start of the current arm segment, 1 at the end. Same ticks as the IK segment. | Fingers start the preshape while the palm is still moving, and finish closing as the palm arrives. A step change at the end of the segment is not fluid. |
| `palm_gap_m` | Teacher only, from body positions. Not an ACT input. | Closing starts when the palm is near the object, not on a fixed timer that ignores a slow or blocked arm. |
| `finger_contact` | Teacher only. Six booleans, or empty if unknown. | A finger that has touched the object stops. The others keep closing. One blend cannot do that. |

`open` may return zeros at every tick. The other families stay empty until an 8 cm lift holds. An empty family must not fall back to `(1.15, 1.15, 1.15, 1.15, -1.05, 0.85)`.

| Family | Role | Status |
|---|---|---|
| `open` | Release and retreat, tracked to `arm_progress` so the hand opens as the palm leaves. | Allowed now. |
| `brace` | Left hand settles on the carton while the right arm moves. | Empty until a carton-hold test passes. |
| `power` | Cube-like object from above. | Empty. The parked close pose failed the lift. |
| `pinch` | Thin object between thumb and index. | Empty. The flat-box pinch failed the lift. |
| `wrap` | Upright cylinder from the side. | Empty. The side approach did not reach. |

Store the six finger targets that were actually sent, on the same rows as the 14 arm targets. Do not store a single scalar and pretend it was a trajectory. ACT does not receive `palm_gap_m` or `finger_contact`. Those are teacher labels. If a later ACT run has to move the fingers itself, it learns the stored six-number trajectory. It does not grow to 12 extra channels before a family can lift.

Do not collect P1–P4 demos until at least `power` holds the cube through the 8 cm lift. The cylinder waits for `wrap` or another family that passes the same lift.

## What the VLM card is

The arm does not follow the card. The card names the object and the grasp preset. Scripted IK then reads that object's body position and plans the joints.

Write this JSON. Use these keys. No extra keys.

```json
{
  "target_id": "cube",
  "point_xy": null,
  "stage": "descend",
  "grasp": "power",
  "abstain": false,
  "source": "stand-in"
}
```

| Key | Allowed values |
|---|---|
| `target_id` | `"cube"`, `"cylinder"`, or `null` |
| `point_xy` | `null` for scripted motion. A later projector or a real VLM may fill `[x, y]`. |
| `stage` | `select`, `brace`, `descend`, `close`, `carry`, `lower`, `release`, `retreat`, `reselect`, `done` |
| `grasp` | `open`, `brace`, `power`, `pinch`, `wrap` |
| `abstain` | `true` or `false` |
| `source` | `stand-in` or `vlm`. Never write `vlm` unless Colab returned the card. |

Call this card at the start, when the phase changes, and before a second item. Do not call it on every simulator step. Do not call Colab from the simulator loop.

## Order of work

```text
Step 1  Fix the approach so the hand can reach the cube.
Step 2  Add pack/hand.py. Do not clear a grasp family unless an 8 cm lift holds.
Step 3  Add the stand-in card.
Step 4  Run four scripted packing variations.
Step 5  Export a dataset with no body positions.
Step 6  Train ACT on Colab.
Step 7  Replay ACT on this desktop.
Step 8  Run a real VLM on Colab. Do not mix this with step 6.
```

If a step says stop, stop. Do not skip ahead.

## Step 1 — reach the cube

**Edit only:** `/home/chip/Desktop/Robotics/openarm-discovery/pack/teacher.py`

**Do not edit:** `scene.xml`, `selectors.py`, `interfaces.py`.

The last run solved IK on a scratch copy within 2 mm, then the live hand stayed 0.118 m from the cube. The carton moved from `(0.05, -0.02)` to `(0.37, 0.04)`. The arm was commanded through a pose that goes under the desk. Fix that path.

Do this:

1. Open `plan()` in `teacher.py`.
2. Read the item position from `scratch.body("geo_cube").xpos` or `scratch.body("geo_cylinder").xpos`. Read the carton from `scratch.body("carton").xpos`. Do not read a camera.
3. Before accepting an IK solution, reject it if a left or right arm geom would be below the desk. Use a higher waypoint and solve again.
4. Keep the phase names already in the file: `lift`, `brace`, `descend`, `close`, `carry`, `lower`, `release`, `retreat`, `settle`.
5. Run this from the repo:

```sh
cd /home/chip/Desktop/Robotics/openarm-discovery
MUJOCO_GL=egl uv run --locked python -m pack.run_basic --selector oracle
```

Use `oracle`, not `color`. A wrong color match is not an IK failure.

6. Read the new receipt. It is printed as JSON and written under the private receipts folder.

**Pass:** the receipt shows the live palm closer to the cube than 0.118 m, the arm did not go below the desk, and the carton moved less than it did in the failed run.

**Fail:** scratch IK is under 2 mm but the live palm is still about 0.118 m away. That is a tracking bug. Stop. Do not start step 2.

**Return:** receipt path, palm distance, carton start XY, carton end XY, and the word `pass` or `fail`. Do not say the cube was packed unless the receipt says the hand released and the cube was inside.

## Step 2 — hand controller, no cleared family yet

**Add:** `/home/chip/Desktop/Robotics/openarm-discovery/pack/hand.py`

**Do not edit** `scene.xml`.

The 2026-12-03 lift test already failed. Do not repeat it and call the old close pose a pass. Read the table in "What the scene showed on 2026-12-03".

Do this:

1. Write `hand_command(family, phase, arm_progress, palm_gap_m, finger_contact)` so it returns six numbers every tick. `arm_progress` is 0 at the start of the arm segment and 1 at the end. Do not accept a call that only has a family and a blend.
2. `open` returns zeros.
3. `power`, `pinch`, `wrap`, and `brace` raise an error if called, until a lift test fills that row. An empty family must not silently fall back to `(1.15, 1.15, 1.15, 1.15, -1.05, 0.85)`.
4. A new family is allowed only if you can show: approach error under 5 mm, at least two finger contacts, and the object rises more than 3 cm when the palm is lifted 8 cm from the current arm pose. Start the lift from that pose. Do not reset the arm to zero.
5. If you find such a pose, put the six numbers in the table and save the contact and lift pictures under `/tmp/grasp-pose-show/holds/`.
6. If you do not find one, leave the table empty and stop. Do not start step 3. Packing demos wait.

**Return:** the families you cleared, or the words `no family cleared`. Do not say a parked contact is a hold.

**Step 2 prompt**

```text
File: /home/chip/Desktop/Robotics/openarm-discovery/research/packing-scripted-act-plan.md
Do step 2 only. Add pack/hand.py. Do not fall back to the old close pose. A family is cleared only if an 8 cm lift from the current arm pose keeps two contacts and raises the object more than 3 cm. The 2026-12-03 table already failed power, pinch, and wrap. Return the cleared families, or "no family cleared". Do not start step 3 if none are cleared.
```

## Step 3 — stand-in card

**Add:** `/home/chip/Desktop/Robotics/openarm-discovery/pack/stand_in.py`

**Do not** load a model. **Do not** read an image to decide `target_id`.

The function signature is:

```python
def stand_in(request: str, stage: str) -> dict:
```

Rules:

- If the request contains `cube` and not `cylinder`, `target_id` is `cube` and `grasp` is `power` only if step 2 cleared `power`. Otherwise `grasp` is `open` and `abstain` is `true`.
- If the request contains `cylinder` and not `cube`, `target_id` is `cylinder` and `grasp` is `wrap` only if step 2 cleared `wrap`. Otherwise `grasp` is `open` and `abstain` is `true`.
- Do not write `top_pinch` or `side_wrap`. Those names are retired.
- If the request names both, return `abstain: true` unless `stage` is `reselect`. On `reselect`, return the object that has not been released yet.
- Otherwise return `abstain: true` and `target_id: null`.
- Always set `source` to `stand-in`.
- Always set `point_xy` to `null` in this step.

Add `stage` and `grasp` to the `Selection` dataclass in `pack/interfaces.py` only as new fields with defaults at the end. Do not change the old positional arguments.

Run:

```sh
cd /home/chip/Desktop/Robotics/openarm-discovery
MUJOCO_GL=egl uv run --locked python -m unittest pack.test_framework
```

**Pass:** exit code 0, and a new test shows the three request cases above.

**Fail:** the stand-in imports a camera image or a neural net. Delete that and stop.

**Return:** the test command and the exit code.

## Step 4 — four scripted packs

**Edit:** `pack/teacher.py` only if step 1 and step 2 passed.

Run each variation as its own process. Save each receipt in its own folder.

| ID | Command request string | What is different |
|---|---|---|
| P1 | `pack the cube` | Default places in `pack/scene.py`. Left hand braces. Right hand packs. |
| P2 | `pack the cylinder` | Same places. Other object. Grasp from step 2. |
| P3 | `pack the cube` | Swap the cube and cylinder freejoint positions before planning. The stand-in must still say `cube`. |
| P4 | `pack the cube, then the cylinder` | After the cube is released, call the stand-in with `stage=reselect`, then plan the cylinder from the new body positions. Do not replay the cube joint path. |

Also save one P4 episode where the second approach hits the cube, the hand retreats, and a second approach is used. Name that receipt `packing-p4-recovery`. It is not a failure if the retreat is logged. It is a failure if the hand pushes the cube out and the log calls it a success.

For every episode, write the stand-in card at each phase change into the receipt. Do not call Colab.

**Pass for one episode:** requested object is inside the carton, packing hand is not touching it, carton XY moved less than the failed run, no arm geom below the desk.

**Stop** at the first episode that fails. Do not export a dataset.

**Return:** one line per receipt: folder, `pass` or `fail`, palm gap, carton XY delta.

## Step 5 — export

Make a new folder outside the private sim tree. Suggested path:

```text
/home/chip/Desktop/Robotics/openarm-discovery/pack/export/act-packing-v1/
```

Copy only these files per episode:

```text
actions.npy     shape (T, 16), float32
proprio.npy     measured arm joints, same T
rgb/000.png     D455 frame at each card
cards.jsonl     one JSON card per phase change
meta.json       variation id, request, source=stand-in
```

Do not copy body positions, contact pairs, or IK errors into this folder.

Write `manifest.json` with byte size and SHA-256 for every file. Then run `sha256sum` again and confirm it matches.

**Pass:** second hash check matches, and `grep -R xpos` in the export finds nothing.

**Fail:** any privileged array is in the export. Delete the export and stop.

**Return:** manifest path and the word `clean` or `dirty`.

## Step 6 — train ACT on Colab

Do not start unless step 5 returned `clean`.

1. Upload only `act-packing-v1/` to Google Drive.
2. Open Colab. Use a T4. Do not request a bigger GPU for the smoke.
3. Print the Drive file hashes. If they do not match `manifest.json`, stop. Do not train.
4. Smoke: one optimizer step, finite loss, save a checkpoint, load it back, and print one action of shape `(chunk, 16)`.
5. Train on the exported episodes. The policy input is the image, the measured joints, and the stand-in card (`target_id`, `stage`, `grasp`). The policy output is 16 numbers. Do not feed body positions. Do not call a VLM.
6. Save the checkpoint, config, and normalization stats to Drive. Read the file sizes back.
7. Shut the runtime down.

**Pass:** a local note with the Drive file id and the hash. **Fail:** an empty Colab status. That is not a finished run.

**Return:** Drive ids, hashes, and confirmation the runtime is stopped.

## Step 7 — replay on this desktop

Load the checkpoint from step 6. Run P1 and P2. Give the policy the image, the joints, and the stand-in card. Do not give it body positions.

Write a receipt that has two columns: scripted result from step 4, ACT result from this step.

**Pass:** the receipt names the checkpoint hash. **Fail:** the replay only finishes if you pass `xpos` into the policy. Stop and say so.

**Return:** the side-by-side receipt path. Do not call the ACT run a VLM test.

## Step 8 — real VLM

Do this after step 7, in a different Colab session. Do not retrain ACT in this step.

Send one saved D455 frame and the request. Ask for the same JSON keys. Reject a reply that is not that JSON.

Compare `target_id` and `grasp` to the stand-in card for that frame. A mismatch is a selector miss. Do not overwrite the card and call the episode a success.

Shut the runtime down after the replies are saved on this desktop.

**Return:** number of frames, number of exact card matches, number of misses. No motion claim.

## Copy-paste prompts

Give a subagent one block only.

**Step 1**

```text
File: /home/chip/Desktop/Robotics/openarm-discovery/research/packing-scripted-act-plan.md
Do step 1 only. Edit pack/teacher.py so the live hand reaches the cube without going below the desk. Use body xpos, not the camera. Run: cd /home/chip/Desktop/Robotics/openarm-discovery && MUJOCO_GL=egl uv run --locked python -m pack.run_basic --selector oracle
Return receipt path, palm distance, carton start XY, carton end XY, and pass or fail. Do not start step 2.
```

**Step 2**

```text
File: /home/chip/Desktop/Robotics/openarm-discovery/research/packing-scripted-act-plan.md
Do step 2 only. Add pack/hand.py. Do not fall back to the old close pose. A family is cleared only if an 8 cm lift from the current arm pose keeps two contacts and raises the object more than 3 cm. Return the cleared families, or "no family cleared". Do not start step 3 if none are cleared.
```

**Step 3**

```text
File: /home/chip/Desktop/Robotics/openarm-discovery/research/packing-scripted-act-plan.md
Do step 3 only. Add pack/stand_in.py. It must name cube or cylinder from the request string, not from an image. Run pack.test_framework. Return the exit code.
```

**Step 4**

```text
File: /home/chip/Desktop/Robotics/openarm-discovery/research/packing-scripted-act-plan.md
Do step 4 only if steps 1 and 2 passed. Run P1, P2, P3, P4, and one P4 recovery. Stop at the first fail. Return one line per receipt.
```

**Step 5**

```text
File: /home/chip/Desktop/Robotics/openarm-discovery/research/packing-scripted-act-plan.md
Do step 5 only. Export actions, joints, D455 frames, and stand-in cards. No body positions. Return manifest path and clean or dirty.
```

**Step 6**

```text
File: /home/chip/Desktop/Robotics/openarm-discovery/research/packing-scripted-act-plan.md
Do step 6 only. Train ACT on Colab from the clean export. Confirm hashes first. Do not call a VLM. Shut the runtime down. Return Drive ids and hashes.
```

**Step 7**

```text
File: /home/chip/Desktop/Robotics/openarm-discovery/research/packing-scripted-act-plan.md
Do step 7 only. Replay the checkpoint locally on P1 and P2 with the stand-in card and no body positions. Return the side-by-side receipt path.
```

**Step 8**

```text
File: /home/chip/Desktop/Robotics/openarm-discovery/research/packing-scripted-act-plan.md
Do step 8 only. Run a real VLM on Colab. Compare its card to the stand-in. Do not retrain. Shut the runtime down. Return matches and misses.
```

## Do not

- Do not add 12 finger channels to ACT. The hand controller owns the fingers. A family stays empty until an 8 cm lift holds.
- Do not train on the 2026-12-03 receipt. The hand never reached the cube.
- Do not feed body positions to ACT.
- Do not call the stand-in a VLM.
- Do not leave Colab running after the files are checked.
- Do not put scanning, labeling, sealing, paper fill, or flap folding in this policy.
