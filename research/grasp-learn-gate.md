# Grasp-learn gate

**File:** `/home/chip/Desktop/Robotics/openarm-discovery/research/grasp-learn-gate.md`

**Status:** gate. Not a trial. No training was run. `scene.xml` was not edited. A raised-floor set-down of 0.4 cm was measured on 2026-12-03. It is not a deep-box place. Training stays blocked.

**Date:** 2026-12-03.

Owner rule: do not grow ACT until a grasp family lifts. Do not call a layout or a reaching arm a packed order. A scorer flag is not a packed order either.

This file says what fails if a pack policy is trained before a scripted place exists, and what evidence unlocks the next experiment. It does not authorize the next experiment. Row schema, privileged-state rules, and the DAgger loop live in [grasp-learn-data.md](grasp-learn-data.md). This file does not override that schema. A clean export is not a license to train.

## What is measured

| Fact | Evidence | What it is not |
|---|---|---|
| Right-arm side wrap lifts a cube near `(0, -0.34)`. | The only measured lift. | Not a family. One pose, one object, one neighborhood. Not repeated here. |
| Placement still drops about 5 cm. | Same line of work. The cube is not lowered while held onto its support. | Not a place. A fall into the opening is a drop. |
| Brace may touch the carton if the arm stops on contact. | Allowed contact. | Not a brace test. No stop-on-contact receipt is the pass for this gate. |
| Driving through the carton wall shoves it. | Geometry stage: carton `(0.05, -0.02)` to `(0.37, 0.04)`. Later: brace sweep to `(0.22, -0.11)` while `pack.run_basic --selector color` set success true. Receipt `/tmp/geometry-pack2/receipt.json`. | Not a clean pack. Success true with a moved carton is a bad label. |
| Power and pinch contacted a cube, a cylinder, or a flat box, then dropped on an 8 cm palm lift. Cylinder side wrap missed by 11.2 mm. | Scene test, 2026-12-03. Stills in `/tmp/grasp-pose-show/holds/`. Rises −9.2 cm, −9.7 cm, −11.7 cm. | Not holds. Parked contact is not a grasp. |
| Five scenario layouts exist: `place_near`, `two_order`, `fetch_box`, `dunnage`, `close_filled`. | [packing-demo-plan.md](packing-demo-plan.md). A scene pass is a script, `layout.json`, and frames. | Not grasps. Not packed orders. |
| Raised-floor set-down of 0.4 cm. Relative pose about `[-0.024, 0.059, 0.047]`. | Measured 2026-12-03. Same receipt note as [grasp-learn-data.md](grasp-learn-data.md). | Not a deep-box place. Not a lower-while-held release onto the carton floor. Not a pass of the 1 cm fall bound. Not a license to train. |

Older notes that disagree do not clear this gate. `research/grasp-selector-worklog.md` recorded 18 trials and 0 holds. `research/brace-pack-worklog.md` claims 8/8 seeds and at most 0.1 cm of carton shift, with the brace after the place, inside about a 2 cm start band, and with the milestone boxes unchecked. That claim is not a repeated place. A brace after release is not a brace. A 2 cm band is not the task.

## Words

| Word | Means | Does not mean |
|---|---|---|
| Layout | Bodies staged in memory. A D455 frame shows the carton and the item. | A grasp, a lift, or a packed order. |
| Reach | The palm gets near the object. The old live miss was 0.118 m. | A hold. |
| Lift | From the arm pose already reached: approach error under 8 mm before the close, at least two finger contacts before and after, palm rises 8 cm, object rises more than 3 cm, and a frame shows the object off the desk in the hand. Do not reset the arm to zero first. | A carry or a place. |
| Family | One finger line that has passed the lift on repeated resets: `wrap` on the cube is the only candidate. `power`, `pinch`, and cylinder `wrap` are empty. | The old close pose `(1.15, 1.15, 1.15, 1.15, -1.05, 0.85)`. One blend cannot change family. |
| Place | Lower while held, open only when the object is supported on the carton floor inside the opening, withdraw, dwell. The object stays inside. The carton stays. | A 5 cm drop. A 0.4 cm set-down on a raised floor. A reach. A layout. |
| Brace | Touch the outside wall and stop. Carton XY stays inside the place bound while the other arm places. | A pick. A drive through the wall. A touch after the cube is already down. |
| Packed order | The requested items are inside, settled, hands clear, carton unmoved, on a predeclared layout, with the failure mode logged if not. | Scorer `success: true` by itself. |

Scripted IK may read body positions. A learned policy may not. First policy input remains one head image plus measured joint state. Sim has no touch. `palm_gap_m` and `finger_contact` are teacher labels.

## Failure modes of training before a scripted place

Training on today's rows teaches the drop, the shove, or the empty family. The loss cannot see which.

1. **The 5 cm drop becomes the place.** If the episode ends by opening about 5 cm up, ACT copies release-from-height. A scorer that only checks "eventually inside" calls the fall a pack. Lower-while-held is a different action and is not in the label. A later 0.4 cm raised-floor set-down does not replace this fail.

2. **A shoved carton becomes a success.** `pack.run_basic` already set success true while the brace swept the carton to `(0.22, -0.11)`. Training on that receipt pairs "left arm drives into the wall" with a positive label. Stop-on-contact is not in the data. The policy cannot tell a packed order from a carton that moved and took the cube with it.

3. **A post-hoc touch is stored as a brace.** A left hand that arrives after the cube is down did not hold the carton during the place. Imitation learns a useless second motion, or a shove, and the bimanual claim is false.

4. **One grasp scalar freezes the failed close.** Indexes 7 and 15 only blend open into `(1.15, 1.15, 1.15, 1.15, -1.05, 0.85)`. That pose contacted and dropped. Every row trains that shape. A second finger shape cannot appear by moving the scalar.

5. **Growing ACT to 12 finger channels does not create a family.** Extra channels copy an empty `power`, `pinch`, or cylinder `wrap`. The owner rule stands: do not grow ACT until a family lifts. One cube wrap near `(0, -0.34)` is not that clearance.

6. **Parked contact is labeled as a hold.** Palm, pinky, and ring on the cube or the cylinder, then an 8 cm lift, dropped the object. A dataset of "close, then move the arm" trains a touch. The cylinder wrap never reached (11.2 mm). Those rows are misses.

7. **Privileged state leaks, or the failed path is what gets imitated.** The teacher reads `xpos`. Scratch IK has been inside 2 mm while the live palm stayed 0.118 m away and the arm was commanded under the desk. Export `xpos` and the policy cheats. Strip it and, if the place was never scripted in joint space, the policy imitates a path that never placed.

8. **The only lift is the whole distribution.** A policy fit to a cube near `(0, -0.34)`, right arm, side wrap, looks competent on that seed. The claimed passing band elsewhere is about 2 cm. Wider starts clip the carton. Held-out layouts of an unsolved place measure drop-copying, not packing.

9. **A new IK solution on the carry twists the wrist and drops the object.** Chunked imitation treats that twist as the transport. There is no scripted carry that keeps the closed wrap and does not re-solve under the object.

10. **Credit assignment hides the broken link.** Select, approach, close, lift, carry, lower, release, brace, and withdraw are not separately passed. A chunk that fails at the 5 cm drop also moves the grasp weights. A later miss cannot be charged to place versus grasp.

11. **No recovery exists to imitate.** There is no logged retreat when a second approach hits the first item. A push-out that leaves both objects "near the carton" can be scored as success. The policy never sees stop-and-retreat.

12. **Later scenarios have no skill in the rows.** `two_order` needs a can or cylinder hold; cylinder wrap missed. `fetch_box` needs a carton move that is not a shove. `dunnage` needs a pinch; the flat box fell 11.7 cm. `close_filled` is a flap fold, not a pick, and no flap contact is verified. Cube-wrap rows cannot supervise those actions. One policy trained now hides which skill failed.

13. **Teacher-only signals get smuggled in to make the loss fall.** Touch is absent. Feeding `palm_gap_m` or contact booleans makes a sim policy that cannot run on the declared input: head image plus measured joints.

14. **Selector error and motor error share one loss.** A VLM point is not a grasp. Qwen misses and false presence are already measured. A joint pack policy trained now cannot say whether it picked the wrong object or failed the place.

15. **Public sets are the wrong actions.** ARMBench, LOCO, and HoloAssist are images or human video. Public OpenArm sets are not one-camera bimanual Ability Hand packing. Training on them does not put a place in this scene.

16. **The hand interface freezes around the wrong vector.** The hand interface is not frozen. An ACT run now locks 16 numbers and one close pose. A later family split throws the run away. That is the cost of training before the place exists, not a reason to train a small run "just to see."

17. **The 0.4 cm raised-floor set-down becomes the place.** The fall is under 1 cm and still fails. The cube was set down on a raised floor. It was not lowered while held onto the carton floor inside the opening. That is not a deep-box place. Training on that receipt copies release onto a stand-in. The 1 cm bound is not retuned to 0.4 cm, and 0.4 cm is not a pass.

## What a scripted place must show

All of these, on one receipt, or the place does not exist:

- Cube starts outside the carton, on the open side, near the measured neighborhood `(0, -0.34)` unless the experiment says a wider band.
- Right hand uses the side wrap that lifted. Contacts still hold through the lower. The hand opens only when the cube is supported inside the opening.
- Fall after the hand opens is at most 1 cm, and the support under the cube is the carton floor. The measured 5 cm drop fails. The measured 0.4 cm raised-floor set-down also fails: 0.4 cm is not a deep-box place, and a raised floor is not the carton floor. This 1 cm bound is declared here, before any kept row, so it cannot be tuned after a training score. It is not a measured pass. It is not met by a smaller fall onto a stand-in.
- After withdraw and a predeclared dwell, the cube is entirely inside the carton frame and the packing hand is not touching it.
- Carton XY shift during the trial is at most 1 cm. That is the collection tolerance for [grasp-learn-data.md](grasp-learn-data.md). The move from `(0.05, -0.02)` to `(0.37, 0.04)`, and the sweep to `(0.22, -0.11)`, fail. A single 0.1 cm note in a 2 cm band does not clear the bound.
- No arm geom goes below the desk.
- Bodies may be added in memory. `scene.xml` stays untouched.
- The receipt stores cube start and end, release height, fall after open, carton start and end XY, contact flags, dwell, and the word `pass` or `fail`. `success: true` without those fields is a fail.

A layout frame, a reaching arm, a parked close, a video of the 5 cm drop, or the 0.4 cm raised-floor set-down does not meet this list.

## Gated order

Do one experiment. Stop on fail. Do not start the next because a layout already renders.

| ID | Experiment | Locked until | Unlock evidence | Still forbidden |
|---|---|---|---|---|
| E0 | Stay here. | Now. | Nothing. The cube wrap lift is necessary and not sufficient. | Training. `scene.xml` edits. ACT finger growth. Calling any scenario packed. |
| E1 | Repeat the lift. | E0 noted. | 8/8 resets. Cube near `(0, -0.34)`. Right arm. Same side wrap. The lift rule in the words table, including a frame of the cube off the desk in the hand. Carton not required. | Demos. A new object. A new family. |
| E2 | Scripted place, no brace. | E1 pass on the receipt, not on a still. | The place list above, 8/8, in the E1 neighborhood. Fall after open ≤ 1 cm. Carton XY shift ≤ 1 cm. Hands clear after dwell. | Recording a training set. Scoring a drop as a near miss. |
| E2 note | The 0.4 cm raised-floor set-down is not E2 evidence. | E1 still required. | Support is the carton floor inside the opening. A raised floor fails even when the fall is 0.4 cm. | Calling 0.4 cm a deep-box place. Starting E2 from that receipt. |
| E3 | Brace that stops on contact, matched to E2. | E2 pass. | Left hand touches the outside wall and stops. It does not lift the carton. Carton stays inside the E2 bound while the right arm repeats the E2 place. A paired drive-through on the same start must shove, and must be scored fail. Brace-after-release fails. | Treating the brace as a pick. Turning the drive-through into a demo. |
| E4 | Leave the 2 cm band. | E2 and E3 pass on the same trials. | 8 of 10 resets. Cube starts on the open side, spread wider than about 2 cm, carton not moved in `scene.xml`. Same place and brace bounds. Log miss, slip, rim hit, drop outside, still held, shove, and clip separately. | Averaging the 2 cm band into this score. |
| E5 | `place_near` schema dry-run. | E4 pass. | One rejected or one clean episode, inspected as in [grasp-learn-data.md](grasp-learn-data.md). Policy tree has actions, measured joints, head D455 frames, and the request. No body positions, contacts, palm gap, or IK error. A search finds no `xpos`. Hashes in `manifest.json` match a second `sha256sum`. Held-out seeds are listed before this row and are not in it. | Upload. Training. Mixing in `two_order`. Scaling to a 50-demo dump. |
| E6 | Smoke checkpoint only. | E5 clean, and E1 still the cleared family. | Finite loss, checkpoint reloads, replay on held-out E4 seeds with policy inputs only. Side-by-side receipt against the scripted place. A 5 cm drop or a shoved carton fails even if the scorer says success. Action stays 16 numbers. Fingers stay the cleared wrap. This file is a smoke. It is not the learned pack policy. A compared policy still needs the data gate's DAgger loop: rollout on public observations, teacher labels on visited states, then train. Do not add 12 finger channels. | `two_order` rows. A VLM in the loop. Calling the smoke a packed-order policy. Skipping DAgger because the smoke loss fell. |
| E7 | `two_order`, scripted. | E6 is not the key. A second family must lift the can, or the cylinder, on the E1 bar. Cube wrap does not transfer. | Scripted place of cube, then can. Reobserve between them. First item not knocked out. Second approach that hits the first item retreats and is logged. Both falls ≤ 1 cm. Carton bound holds. | Training a two-object policy on cube-only rows. Inventing an order if the second approach is blocked. |
| E8 | `fetch_box`, scripted. | E4 place still passes, and a carton move exists that is not a shove. | Near-side carton move into the packing zone, arm stops, cube undisturbed beyond the place bound. Then the E4 place passes at the new carton pose. A reach that touches the carton is not a fetch. | Learning the fetch from cube-wrap demos. |
| E9 | `dunnage`, scripted. | Pinch lifts a thin rigid block on the E1 bar. The flat-box drop does not count. | Foam placed on the packed cube, not beside it, fall ≤ 1 cm, packed cube not dragged out. Paper is out of scene. | A power wrap on the foam. |
| E10 | `close_filled`, scripted. | Each flap fold is its own pass. This is not a pick. | One flap moves from open toward closed by flat contact, then the others, hands withdraw, flaps stay. No tape. Item place is scored separately and must still pass. | A first policy. A grasp claim on a flap. |

The 0.4 cm raised-floor set-down does not clear E0, does not start E2, and does not unlock E5 or E6. Training stays blocked.

Next script experiment: E1, repeat the lift. Nothing else.

E6 does not unlock E7. A learned `place_near` policy stays in its lane until the next scenario has a scripted place of its own. Do not train E7–E10.

## What never unlocks the next row

- `layout.json`, a D455 frame, or an overview render.
- An arm that reaches, or a palm parked on the object.
- Scorer `success: true`.
- One video of the 5 cm drop.
- 8/8 inside a 2 cm band.
- A VLM point inside a box.
- ARMBench, LOCO, HoloAssist, or a single-arm OpenArm set.
- A raised-floor set-down of 0.4 cm, or any fall under 1 cm that is not onto the carton floor.
- A brace that arrives after the cube is down.
- Editing `scene.xml` to move the cube to `(0, -0.34)` or to pin the carton.

## Do not

- Do not train. The 0.4 cm raised-floor set-down does not unlock training.
- Do not edit `scene.xml`.
- Do not add finger channels to ACT.
- Do not collect packing demos from E0.
- Do not feed body positions to a learned policy.
- Do not call the stand-in a VLM.
- Do not mark `place_near`, `two_order`, `fetch_box`, `dunnage`, or `close_filled` packed.
