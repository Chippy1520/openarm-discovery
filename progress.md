# Rig Sim — shared progress

**Snapshot:** 2026-12-03. This is the canonical handoff for all Rig Sim chats and tasks, including worktrees. The [worklog](WORKLOG.md) holds setup evidence; `fabric --profile work kanban --board rig-sim list` is the live task status.

## Scope and decisions
- Compare packing methods on two OpenArms with Ability Hands in MuJoCo. No real hardware, teleoperation, or paid compute. Private rig data stays local or in approved private workflows; no publication or sending without approval.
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
| Data and learned policies | No family has cleared an 8 cm lift with two contacts and a rise over 3 cm as a place. A side wrap can lift the cube near (0, −0.34). The raised-floor geom, repeated twice with no weld, drops 0.67 cm onto a sunk slab, not the prior 0.4 cm receipt. No desk-sitting floor the hand can enter drops more than 1.25 cm. Receipt: [grasp-script-place.md](research/grasp-script-place.md). Data gate: [grasp-learn-data.md](research/grasp-learn-data.md). Experiment order: [grasp-learn-gate.md](research/grasp-learn-gate.md). Hand width: [grasp-learn-hand.md](research/grasp-learn-hand.md). One scalar per hand. No collection and no training started. | Do not treat 0.67 cm on a sunk slab as a place. Do not weld the carton. Do not add a second hand number. Do not record demos or train on the drop. |
| VLM evaluation | Checklist run on a free T4: 15 ARMBench and 15 LOCO images, plus blur, low light, and absent probes. Qwen2.5-VL-3B put the point in the dataset box on 10/15 and 9/15 clean images. Molmo2-ER, asked for plain JSON, hit 0/15 and 0/15. Gemini was not called. Receipt: `G/vlm-checklist-results.md`. | Keep the teacher ahead of this. Do not treat a point as a grasp. |
| Scenario research | Action breakdown for the five chosen layouts is in [scenario-actions.md](research/scenario-actions.md). Owner scenario order and unlocks are in [grasp-learn-gate.md](research/grasp-learn-gate.md): `place_near`, `two_order`, `fetch_box`, `dunnage`, `close_filled`. Later phase scripts, not runs, are in [grasp-script-later.md](research/grasp-script-later.md). `two_order` and `fetch_box` have not been executed. A layout is not a packed order. | Do not mark either later script packed. The raised-floor repeat is 0.67 cm, not 0.4 cm, and is not a deep-box place. See [grasp-script-place.md](research/grasp-script-place.md). |

## Start here in a new chat
1. Read this file, then the relevant [Astra runbook](../openarm-discovery-planning/02-agent-runbook.md) section and live card. Recheck evidence before reporting results.
2. For findings and supporting sources, use the [research and evidence ledger](research-ledger.md). For code and document relationships, use the [Graphify report](graphify-out/GRAPH_REPORT.md) or [interactive graph](graphify-out/graph.html). Task status lives on Kanban, not in Graphify.
3. Before ending meaningful work, update the relevant row with evidence and the next action; use the canonical path, not a worktree copy. Leave detailed notes in source artifacts.

## Graph maintenance
Local snapshot from allowlisted project source and planning Markdown. Not a chat transcript index. Excludes private rig assets, archives, account notes, outputs and worktrees. See `graphify-out/BUILD.md` for rebuild guidance. Keep heavy operations headless and memory-capped; no automatic watcher.
