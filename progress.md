# Rig Sim — shared progress

**Snapshot:** 2026-12-04. This is the canonical handoff for all Rig Sim chats and tasks, including worktrees. The [worklog](WORKLOG.md) holds setup evidence; `fabric --profile work kanban --board rig-sim list` is the live task status.

## Scope and decisions
- Compare packing methods on two OpenArms with Ability Hands in MuJoCo. No real hardware, teleoperation, or paid compute. Private rig data stays local or in approved private workflows; no publication or sending without approval.
- **Public repo (2026-12-04):** [Chippy1520/openarm-discovery](https://github.com/Chippy1520/openarm-discovery) at `6bc1fc5`. Notebooks and sim scripts are there. Drive rig parts, demo videos, datasets, renders, and private receipts are not.
- **Primary benchmark:** bimanual brace-and-pack. S1 is a control only and does not gate the task. Further scenarios are owner-selected. Geometry stage is in `pack/`. A first realistic overlay, Kenney CC0 carton/bottle/bag, is in `pack/real_scene.py`. It is a visual scene, not a grasp result.
- Selector and action policy are separate swap points. A VLA replaces both through `JointController`. The scripted IK teacher may use simulator poses; a learned policy may not.
- Hand interface is **not frozen**. Start with role-specific presets; test a separate pose-conditioned controller on matched scripted starts if hand failures justify it. Full digit outputs are conditional. See [hand controller survey](../openarm-discovery-planning/hand-controller-survey.md).
- **Owner observation and compute constraint (Channa, 2026-12-03):** first policy input is the head D455 plus measured joint state. Touch is a real-rig bonus. Council accepted a two-clock split: motion on the rig, VLM on the 3090s only for target choice. Delay is ranked only after a combination can run. The scripted controller is the only ideal-tier occupant until ACT or Diffusion is timed on the rig CPU. See the [master plan](../openarm-discovery-planning/02-agent-runbook.md).
- **Completion plan (2026-12-03):** one requested item, brace, pack, withdraw. Sequence and dataset test are in [C/completion-plan-2026-12-03.md](../openarm-discovery-planning/C/completion-plan-2026-12-03.md). None of ARMBench, LOCO, HoloAssist, the OpenArm repos, or LeRobot supplies the training rows.
- **VLA rank, not a selection (2026-12-03):** kept in [C/vla-comparison-2026-12-03.md](../openarm-discovery-planning/C/vla-comparison-2026-12-03.md). Task order: MolmoAct 2, π0.5, OpenVLA-OFT, GR00T, then the single-arm models. Constraint order starts with SmolVLA. π0.7 is unranked. None is cleared to run.

## Workstreams
Google Tasks has a one-time snapshot under **Rig Sim — Astra Master Plan** (list ID `YUhqdjMyM3E1SzRXUUJLRw`). Task notes carry the original Kanban card IDs. Kanban Loom remains authoritative; the lists do not sync automatically.

| Area | Verified or current status | Next action |
|---|---|---|
| Rig and actuator bring-up | Private rig smoke verified both arms, D455 rendering and 29 actuators. No physical grasp or placement verified. | Do not start with S1. Use the geometry teacher in `pack/` once its live tracking clears the desk. |
| Bimanual benchmark | Cube moved to y −0.34 so the hand clears the carton wall. `pack.run_basic --selector color` lifts the cube and the scorer sets success true, but the brace sweeps the carton to (0.22, −0.11). Receipt `/tmp/geometry-pack2/receipt.json`. Not a clean pack. | Brace without moving the carton. Do not record demos yet. |
| Data and learned policies | `gt_pickplace/` cuboid grid 3/5 placed into a fixed carton: right (0.04, −0.22) and (0.05, −0.24), left (0.03, 0.22). Right (0.03, −0.20) slipped on the carry. Left (0.05, 0.20) slipped on the lift. Short cylinder reaches the cap; thumb-plus-fingers can touch if the palm is 3 cm further out, then the bottle falls when the hand moves. Not a place. Not 50/50. No dataset, no ACT. | Do not train on that grid. The new stack is `rabot_modular_pick_place/`. |
| Modular expert | Gate 1 is not met. Latest right-arm trial used a thumb+index+middle contact solve and an 8 cm pre-grasp offset. `item_box`: palm rose 0.132 m, object final delta_z −0.033 m. After the close, FSR was thumb 0, index 0, middle 6.3 N, ring 2.9 N, so the opposing gate did not squeeze. Joint 7 was commanded to its 1.571 rad limit during the motion. At the end of the hold, hand ctrl matched qpos, so this miss is not actuator lag. `item_bottle`: solver did not converge. The earlier 0.068 m stable hold was a teleported two-finger pose, not this approach. Not 7/10. No demos. | Do not record. The approach never got thumb contact, so the 6.8 cm sag was not retested on a real path. |
| VLM evaluation | Checklist run on a free T4: 15 ARMBench and 15 LOCO images, plus blur, low light, and absent probes. Qwen2.5-VL-3B put the point in the dataset box on 10/15 and 9/15 clean images. Molmo2-ER, asked for plain JSON, hit 0/15 and 0/15. Gemini was not called. Receipt: `G/vlm-checklist-results.md`. | Keep the teacher ahead of this. Do not treat a point as a grasp. |
| Scenario research | First scene only. Table raised 8 cm. Carton near the center. The lift now clears the wall first: seed 0 cube bottom 1.30 m, wall 1.282 m, still held, no wall contact, at (−0.10, −0.30). The move in from above then slips. The fingers let go before the opening. Not a place. | Do not enter while the cube is under the wall. Do not keep sliding after the fingers leave. |

## Start here in a new chat
1. Read this file, then [research/body-agent-brief.md](research/body-agent-brief.md) if the task is the embodied place. Then the relevant [Astra runbook](../openarm-discovery-planning/02-agent-runbook.md) section and live card. Recheck evidence before reporting results.
2. For findings and supporting sources, use the [research and evidence ledger](research-ledger.md). For code and document relationships, use the [Graphify report](graphify-out/GRAPH_REPORT.md) or [interactive graph](graphify-out/graph.html). Task status lives on Kanban, not in Graphify.
3. Before ending meaningful work, update the relevant row with evidence and the next action; use the canonical path, not a worktree copy. Leave detailed notes in source artifacts.

## Graph maintenance
Local snapshot from allowlisted project source and planning Markdown. Not a chat transcript index. Excludes private rig assets, archives, account notes, outputs and worktrees. See `graphify-out/BUILD.md` for rebuild guidance. Keep heavy operations headless and memory-capped; no automatic watcher.
