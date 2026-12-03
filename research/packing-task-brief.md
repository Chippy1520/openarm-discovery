# Packing task brief · Human workflow, varied goods, transferable skills

**Status:** Human references selected by the owner; candidate goods and training experiments are unranked and untested. This brief extends the [source guide](packing-source-list.pdf) without changing the current bimanual brace-and-pack benchmark or authorizing hardware work. The public clips are references, not action-labeled demonstrations for this rig.

## What to carry over from the human clips

| Reference | What the sampled frames establish | Task cue for OpenArm |
|---|---|---|
| Justine Perales: [5:40](https://www.youtube.com/watch?v=b9Q2jMwSihg&t=340s), [18:40](https://www.youtube.com/watch?v=b9Q2jMwSihg&t=1120s) | A hand on closed flaps; open cartons and loose material in a later segment. | Treat packing and finishing as separate phases. Do not infer a continuous order cycle. |
| 3PL order packing: [0:11](https://www.youtube.com/watch?v=wm8YyNIF6zQ&t=11s) | Operator at a workstation with cartons, bins, monitor and tape. | Separate the item staging area from the carton and the finishing supplies. |
| Target POV: [0:10](https://www.youtube.com/watch?v=rZFT9YlBR0w&t=10s), [0:25](https://www.youtube.com/watch?v=rZFT9YlBR0w&t=25s), [0:30](https://www.youtube.com/watch?v=rZFT9YlBR0w&t=30s) | Open carton with items, apparent cushioning, and flaps coming together. | Make checking the contents a separate step before cushioning or closing. Exact tape and label actions were not verified. |

Common loop: **select → choose grasp → lift → orient → choose a feasible placement → place → withdraw → verify**. For subsequent items, re-observe the space the last item left. Treat cushioning and closing as separate skills; they do not need to be modeled to test the core loop.

## Goods matrix — what changes, and how to tell

| Goods | Example prop | Behavior to test | Observable outcome and caveat |
|---|---|---|---|
| Rigid, regular control | Small rectangular retail carton | Preset grasp, clear the rim and place in a free carton; matched single-arm control for bracing. | Correct item fully inside and settled after withdrawal; measure carton motion and forbidden contact. |
| Fragile rigid | Inert vial or thin-walled ornament surrogate | Gentle, supported pickup; orient and lower onto support before releasing rather than dropping. | Orientation, release height and impact/contact proxies. No damage claim without a calibrated fragility model or physical test. |
| Squishy or deformable | Compliant pouch or foam-wrapped bundle | Use distributed contact, avoid excessive compression, retain item through transport, release without dragging. | Slip, compression during grasp and recovery after release. A rigid pouch mesh tests shape only, not squishiness. |
| Awkward shape | Trigger-bottle dummy or handled mug surrogate | Select contact surfaces, rotate to clear the handle/trigger and rim; test whether a different grasp or regrasp helps. | Stable retention, intended orientation, clearance and no snag. A successful multi-finger grasp alone does not establish that a simpler grasp couldn't do it. |
| Mixed order in a partly filled carton | A rigid box plus one awkward or fragile prop | Choose what goes next and where it fits; re-observe after placement; if blocked, try a different route or stop safely. | Whole-order completion, first-item disturbance, carton motion and retry count. Keep this separate from single-item success. |

Change one property at a time on matched layouts before combining them. Separate the **benefit of the second arm** (carton braced vs. unbraced, with grasp strategy matched) from the **benefit of finger control** (preset vs. adaptive grasp, with arm count and bracing matched). Keep failure and retry traces; compare whole-item or whole-order first-attempt success, not just successful examples.

## What transfers from the robotics references

- **[CLIPort, §3 and Appendix A.6](https://arxiv.org/html/2109.12098) · [1:55](https://www.youtube.com/watch?v=UdzoagBgWTA&t=115s) · [4:10](https://www.youtube.com/watch?v=UdzoagBgWTA&t=250s):** It learns from expert demonstrations to use language and scene geometry to select a pick and a corresponding place. The sequential packing example primarily tests grounding the requested item in varying scenes; it does not require precise placements. **Transfer:** separate *which item* from *where and how it fits*, and keep the target request, pick, and placement outcome in each demonstration. Do not copy its overhead RGB-D reconstruction or suction-gripper action space into the D455/Ability Hand setup by assumption.
- **[RoboPack, §IV-B.2, Appendix C and Figure 12](https://arxiv.org/html/2407.01418v1) · [4:20](https://www.youtube.com/watch?v=RUO4wA9gciw&t=260s) · [project replays](https://robo-pack.github.io/):** It tackles insertion into an occupied tray, where contact is informative and the camera is occluded during execution. It uses tactile-informed predictions to choose where to insert and replans after part of the motion. **Transfer:** nominate more than one feasible placement or approach, monitor execution, and include blocked approaches, safe retreats, and alternatives in the demonstration set. Do not assume their tactile sensor, model or force observability is available on this rig.

## Sim-to-training bridge

Use the existing scripted simulation teacher path for successful and failed/aborted traces, not footage imitation from the public videos. Log request, object family, layout, grasp mode, intended placement, action, outcome and intervention/retry reason; keep policy inputs distinct from simulator-only contact and pose used for labels or scoring. Use fixed D455-view observations and permitted synchronized proprioception for the actor. Start experimentation with calibrated contact/visibility checks per prop; mark fragile or compliant variants as diagnostic-only until the physics proxies have been checked. Hold out object instances and layouts, then report each goods family separately as well as mixed-order results. No training, scene edits or rollouts were performed for this brief.
