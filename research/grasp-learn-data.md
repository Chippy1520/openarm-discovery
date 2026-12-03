# Data gate for a later ACT or diffusion policy

**Status:** gate only. No collection, no export, no training. Still blocked after the 2026-12-03 raised-floor set-down.

**Date:** 2026-12-03.

This file says when rows may be recorded, what a legal episode contains, and what makes a learned policy illegal on this rig. It does not start that work.

## Update, 2026-12-03 — raised-floor set-down

A raised-floor set-down of 0.4 cm was measured on 2026-12-03. Relative pose about `[-0.024, 0.059, 0.047]`.

That is not a deep-carton place. It is a set-down on a raised floor, not a lower-while-held release onto support inside the carton. It is not a collection license.

The measurement does not change the collection gate. Conditions 1–10 below are unchanged. Collection is still blocked. No training. The 5 cm drop remains a failed place; this later receipt does not replace that rule with a 0.4 cm pass.

ACT and Diffusion Policy are the later learners. They share one observation and one action interface. DAgger is the collection loop once a scripted place exists. A single offline dump of teacher successes is not that loop.

## Current fact, not a clearance

No grasp family has cleared an 8 cm lift with two contacts and an object rise over 3 cm **as a place**.

A side wrap can lift the cube near `(0, -0.34)` and then drops it about 5 cm into the carton. That drop is not a place. A scorer flag of `success` after the drop is not a collection license. Contact while the hand is parked is not a grasp.

Earlier scene tests also failed the lift. Power and pinch contacted a cube, a cylinder, or a flat box, then dropped on an 8 cm palm lift. A side wrap never reached the cylinder (11.2 mm approach error). The selector table was 18 trials and 0 holds. Do not train on those receipts.

`research/brace-pack-worklog.md` is not this gate. A note that a side grasp "already lifts", or that random layouts passed, does not clear the hold rule and does not license demos.

Public sets do not fill the gap. ARMBench, LOCO, and HoloAssist are images or human video. Public OpenArm sets are not this one-camera bimanual Ability Hand pack. Do not train on them.

## Words

| Word | Meaning here |
|---|---|
| Hold | From the arm pose already reached, not from a reset to zero: approach error under 8 mm before the close, at least two finger contacts before and after, palm rises 8 cm, object rises more than 3 cm, and a frame shows the object off the desk in the hand. |
| Place | After that hold, the scripted arm lowers the object while the same contacts remain, releases only once the object is supported inside the carton, withdraws, and leaves the object settled. A fall of about 5 cm is a drop, not a place. |
| Teacher | The scripted controller. It may read simulator body positions, contacts, and IK error. It is not a vision policy. |
| Policy input | Head D455 RGB plus measured joint state, and the request string. Nothing else. |
| Privileged | Simulator poses, free-joint `qpos`, contacts, forces, palm gap, IK error, object ids read from the scene, or any field in `Observation.privileged`. Scorer-only. |
| DAgger | Roll out the current learned policy on policy inputs only. Copy the simulator state. Ask the scripted teacher for the next action chunk at that state. Keep the teacher's command as the label. Aggregate with earlier legal rows and fit again. |
| Offline dump | One frozen folder of successful teacher trajectories, with no later labels on states the learner actually visits. Not the accepted training path once a scripted place exists. |

Finger order, when a hand module is discussed: index, middle, ring, pinky, thumb rotator, thumb flexor. The failed close pose `(1.15, 1.15, 1.15, 1.15, -1.05, 0.85)` is not a family and must not be a fallback.

## What must be true before any collection

All of these. If one fails, do not record a training episode, do not export, and do not open Colab.

1. **A named family holds the object it will pack.** The family is one of `power`, `pinch`, `wrap`, or a later name written into the hold table with its six finger targets. The hold rule above is met on that object, from the current arm pose, with a saved contact frame and a saved lift frame. An empty family raises an error. It does not fall back to the failed close pose.

2. **The same scripted controller places, it does not drop.** On the cube near `(0, -0.34)`, the side wrap's lift-then-drop of about 5 cm is a failed place. Collection waits until a rerun lowers while held, releases inside, and withdraws. The packing hand is not touching the object after release. The object is inside the carton relative to the carton frame after a predeclared dwell.

3. **The brace does not sweep the carton.** The known fail moved the carton from `(0.05, -0.02)` to `(0.22, -0.11)`. That episode is rejected. A predeclared carton-motion tolerance is written down before the first kept row. It is not tuned after seeing training results.

4. **The arm stays above the desk.** A path that solves IK on a scratch copy and then drives a live geom below the desk is a tracking failure, not a demo.

5. **The head D455 sees the work.** One fixed head view shows pickup, the carton rim, release, and withdrawal. If it does not, fix the setup. Do not add a wrist camera, an overview camera, or depth to paper over a blind frame. Head pan, head tilt, and desk height stay episode setup. They are logged. They are not packing-policy outputs unless a later trial shows a fixed setting blocks the task.

6. **The action width is frozen in writing before the first row.** The candidate is the 16 values already named in `pack/interfaces.py`: seven joint targets and one grasp scalar per arm. The scalar is legal only as closure inside a family that has already passed the hold. It cannot invent a second finger shape. Do not add 12 finger channels in this gate. Store the six finger targets the teacher actually sent in the scorer sidecar, not in the policy action, until a later packet freezes a wider interface. That later packet exists only if the 16-value teacher leaves a hand failure that independent digits can rescue, and only if the teacher can label that wider action.

7. **Splits exist before the first training episode.** Train, validation, and held-out seeds are listed first. Layout bounds are declared first. Held-out seeds are not used to tune bounds, the teacher, or the policy. Rejected seeds are logged with a reason. They are not deleted and not relabeled as successes.

8. **The labeler is the scripted teacher that passed 1–4.** No teleoperation. No learned policy as the expert. No VLM inside the control loop. A stand-in may name `target_id` from the request string. It must not read an image or a body pose to do that.

9. **A schema dry-run on one rejected episode is clean.** The policy tree for that episode contains no body position, contact, force, palm gap, or IK error. The check is a file inspection, not a training step. If it is dirty, delete the policy tree and stop.

10. **Sim rows have no touch.** The MuJoCo scene has no tactile sensors. Do not invent 60 force values. A sim policy must still run with touch absent.

Do not collect P1–P4 packing demos, and do not collect the 50-demo target in the runbook, until 1–4 pass on the object being packed. The cylinder waits for its own cleared family. A cube hold does not clear the cylinder.

## What an episode contains

Two trees. A trainer may open only the policy tree. `JointController` already passes `obs.public()` into a joint policy and rejects `uses_privileged`. The files have to match that split. Putting poses in an unused array is still illegal.

Suggested root, not created by this file:

```text
/home/chip/.local/share/openarm-discovery-private/grasp-learn/v1/
  policy/
  scorer/
  rejected/
```

Private. Not in the git checkout. Not uploaded. Not sent to a hosted model.

### Policy tree

One row is the observation **before** the command, the command that should be learned, and a future expert chunk. Time is the control tick. The image and the joint vector are the same tick.

| File | What it is | What it is not |
|---|---|---|
| `rgb/000000.png` and the rest of the sequence | Head D455 RGB, pre-action, fixed view | Wrist, overview, depth, a render used only for a figure |
| `proprio.npy`, shape `(T, J)`, float32 | Measured arm and hand joint state at that tick. `J` is declared in `meta.json` and matches the deployable encoders | Object `qpos`, carton pose, palm site, scratch IK joints |
| `action.npy`, shape `(T, A)`, float32 | The command to imitate. Clean rows: the scripted command that was applied. DAgger rows: the teacher command at the learner's visited state | The learner's own action, a reward, a success bit |
| `chunk.npy`, shape `(T, K, A)`, float32 | The next `K` teacher commands from this tick. `K` and the control rate are written in `meta.json` before the first row. ACT and diffusion read this same array | A Panda schedule copied as if it had been measured here. Do not assume `K = 32` |
| `chunk_mask.npy`, shape `(T, K)`, bool | True where that future command is a real teacher command. False on padding at the end of a label | A place to hide a privileged flag |
| `meta.json` | See the fields below | Body positions under another key |

`A` is 16 unless the frozen-interface note in `meta.json` says a later packet changed it. Names match `ACTION_NAMES` in `pack/interfaces.py`.

`meta.json` keys, and no others:

- `episode_id`, `seed`, `layout_id`, `split` (`train`, `val`, `held_out`)
- `request` (the string the policy may see)
- `task_id`
- `source`: `scripted-clean` or `dagger-expert-label`
- `teacher_id`, `teacher_receipt_sha256`
- `grasp_family` (name only, from the cleared hold table)
- `camera`: `head_d455`
- `control_hz`, `chunk_k`, `action_names`, `proprio_names`
- `uses_privileged`: `false`
- `touch`: `absent`
- `setup`: head pan, head tilt, desk height. Logged. Not actions.

The request string is allowed because it is the task, not a pose. A card key such as `target_id` or `grasp` is allowed in `meta.json` only when it was produced from that request by the stand-in. A card filled from `xpos` stays in the scorer tree.

Normalization stats, if computed later, are fit on train policy rows only and stored once next to the split list. They are not computed on validation or held-out rows. They are not a reason to open the scorer tree.

### Scorer tree

Same episode id. The trainer does not open this directory. A replay check may.

- Object, carton, and palm poses, for the score only
- Contact pairs and contact counts, including the two-contact check
- Approach error, palm lift, object rise, release drop distance
- Carton start XY and end XY
- Phase name, teacher-only `palm_gap_m`, teacher-only finger-contact booleans
- First failure stage, dwell, whether the hand was clear after release
- Seed, layout, receipt path, scene revision

### Rejected tree

One JSON per attempt that was not kept: seed, reason, and no copy of the policy arrays. Reasons include `no_hold`, `drop_not_place`, `carton_swept`, `below_desk`, `blind_frame`, `nonfinite_action`, `privileged_leak`, `wrong_object`.

### Clean episode versus DAgger episode

A **clean** episode is a full scripted success that passed the hold and the place. The teacher drives every tick. The label is the command the teacher applied. These rows are the initial support and the offline validation split. They are not scaled to 50 by recording more of the same corridor.

A **DAgger** episode is recorded only after a first policy can roll out on policy inputs alone, and only in a later packet that says to collect. The learned policy advances the live simulation. It sees only the public observation. At declared query ticks the teacher is run on a copy of the simulator state and may use privileged state there. The saved observation is the learner's public observation. The saved action and chunk are the teacher's. The learner's own chunk is not the target. A query with no finite, desk-safe teacher prefix is dropped, not padded with the learner action.

Keep earlier clean rows and earlier DAgger rounds. Draw training batches from the aggregate. Do not replace the set with the latest dump.

Held-out layouts are excluded from clean collection and from DAgger collection. Scoring a policy with the teacher still in the loop is not a result.

### Why DAgger, not one dump

The failure already on the table is a lift followed by a drop. A clean teacher that has been fixed to lower-while-held rarely visits an early open, an empty close, or a 5 cm fall. The learned policy will. Labels have to be the teacher's command in those visited states, or the fit only copies the successful corridor.

DAgger is a collection loop, not a second architecture. ACT still predicts an action chunk. Diffusion Policy still denoises an action chunk. Neither gets a pose channel because the other one failed. Neither is an ideal-tier rig occupant until its own forward pass, including its vision encoder, is timed on the rig CPU. That timing is not this gate, and it is not a reason to collect early.

Do not start the loop here. The expert that drops the cube about 5 cm must not be the labeler. Fix the place first.

## What makes a learned policy illegal here

A checkpoint is illegal if any line below is true. Do not load it in `JointController`. Do not score it as a vision policy. Do not compare it with ACT or diffusion under this gate.

- `uses_privileged` is true, or inference reads `Observation.privileged`, body `xpos`, free-joint `qpos`, contacts, forces, palm gap, or IK error.
- The training folder contains those fields, even in an array the model is claimed to ignore. A `grep` hit for `xpos`, contact pairs, or pose arrays in the policy tree is a dirty export.
- The observation is anything other than the head D455, measured joints, and the request. A second camera, depth, touch, or a sim force channel makes it illegal.
- It was trained on a drop labeled as a place, on a parked contact labeled as a hold, or on a run whose scorer said success while the carton was swept or the object fell about 5 cm.
- It was trained before the ten collection conditions above were true.
- The action width is not the frozen width, or an empty family was filled with `(1.15, 1.15, 1.15, 1.15, -1.05, 0.85)`.
- Twelve finger channels were added while no family had cleared the hold.
- Normalization was fit with validation or held-out rows.
- The reported score used the teacher at inference, or used a different camera or action map than the other learned policy in the same comparison.
- The only training rows are one offline dump of teacher successes, collected after a scripted place existed, with no expert labels on learner-visited states. That checkpoint may be kept as a smoke file. It is not the learned pack policy from this gate.

Calling the scripted IK teacher a learned policy is also illegal reporting. Calling a point from a VLM a grasp is not this policy and does not clear the gate.

## Order, and the stop

```text
scripted hold  ->  scripted lower-while-held place  ->  schema dry-run
       ->  small clean set and a disjoint validation split
       ->  first public-observation rollout
       ->  DAgger aggregation
       ->  only then ACT or diffusion training
```

Diffusion is not a shortcut around a missing place. It uses the same rows as ACT. Training either one on today's receipts is a violation of this gate, not a pilot.

This file does not create the private folder, does not run the simulator, and does not open a trainer.
