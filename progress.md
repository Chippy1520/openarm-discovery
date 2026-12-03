# Rig Sim — shared progress

**Snapshot:** 2026-12-03. This is the canonical handoff for all Rig Sim chats and tasks, including worktrees. The [worklog](WORKLOG.md) holds setup evidence; `fabric --profile work kanban --board rig-sim list` is the live task status.

## Scope and decisions
- Compare packing methods on two OpenArms with Ability Hands in MuJoCo. No real hardware, teleoperation, or paid compute. Private rig data stays local or in approved private workflows; no publication or sending without approval.
- **Primary benchmark:** bimanual brace-and-pack. S1 is a control only and does not gate the task. Further scenarios are owner-selected. The first implemented scene is the geometry stage in `pack/`: cube, cylinder, open carton. Stage 2 is realistic meshes and has not started.
- Selector and action policy are separate swap points. A VLA replaces both through `JointController`. The scripted IK teacher may use simulator poses; a learned policy may not.
- Hand interface is **not frozen**. Start with role-specific presets; test a separate pose-conditioned controller on matched scripted starts if hand failures justify it. Full digit outputs are conditional. See [hand controller survey](../openarm-discovery-planning/hand-controller-survey.md).
- **Owner observation and compute constraint (Channa, 2026-12-03):** first policy input is the head D455 plus measured joint state. Touch is a real-rig bonus. Council accepted a two-clock split: motion on the rig, VLM on the 3090s only for target choice. Delay is ranked only after a combination can run. The scripted controller is the only ideal-tier occupant until ACT or Diffusion is timed on the rig CPU. See the [master plan](../openarm-discovery-planning/02-agent-runbook.md).

## Workstreams
Google Tasks has a one-time snapshot under **Rig Sim — Astra Master Plan** (list ID `YUhqdjMyM3E1SzRXUUJLRw`). Task notes carry the original Kanban card IDs. Kanban Loom remains authoritative; the lists do not sync automatically.

| Area | Verified or current status | Next action |
|---|---|---|
| Rig and actuator bring-up | Private rig smoke verified both arms, D455 rendering and 29 actuators. No physical grasp or placement verified. | Do not start with S1. Use the geometry teacher in `pack/` once its live tracking clears the desk. |
| Bimanual benchmark | Geometry trial `pack.run_basic --selector color` selected the cube (379 pixels) and found reachable IK targets, all under 2 mm. Live hands stayed about 12 cm from the cube; the carton was shoved to about (0.37, 0.04). Receipt: private `receipts/geometry-basic/receipt.json`. Not a score. | Raise the approach so the forearm does not drive through the desk, then rerun the same script before any learned policy. |
| Data and learned policies | ACT notebook preview checked; no learned-policy rollout verified by this snapshot. | `t_993d15a2` scripted demos → `t_2fa3b43b` ACT → `t_ddc64c0e` held-out scoring. Free Colab allocation is unverified (`t_655d8ca6`). |
| VLM evaluation | Local Qwen 24-call public-photo calibration completed (one D455-view near-match, two stress views). Native contract decoded 15/15 after fence removal but missed both clean carton requests on the near-match and falsely pointed on 3/3 absent prompts. | `t_08bd9bfb`: [review](../openarm-discovery-planning/G/workstation-contract-v2/REVIEW.md) and [two-page model brief](../openarm-discovery-planning/OpenArm-model-review.pdf). Grow the independent camera-near set and compare another open model. No scenario, held-out score or model rank. |
| Scenario research | Owner selected Justine Perales, 3PL and Target POV as human workflow references. The [packing task brief](research/packing-task-brief.md) maps them to fragile, squishy and awkward goods and extracts transferable skills from RoboPack and CLIPort. | `t_03d3777f`; candidate variations are untested and unranked. See the [source guide](research/packing-source-list.pdf) for the full bibliography. |

## Start here in a new chat
1. Read this file, then the relevant [Astra runbook](../openarm-discovery-planning/02-agent-runbook.md) section and live card. Recheck evidence before reporting results.
2. For findings and supporting sources, use the [research and evidence ledger](research-ledger.md). For code and document relationships, use the [Graphify report](graphify-out/GRAPH_REPORT.md) or [interactive graph](graphify-out/graph.html). Task status lives on Kanban, not in Graphify.
3. Before ending meaningful work, update the relevant row with evidence and the next action; use the canonical path, not a worktree copy. Leave detailed notes in source artifacts.

## Graph maintenance
Local snapshot from allowlisted project source and planning Markdown. Not a chat transcript index. Excludes private rig assets, archives, account notes, outputs and worktrees. See `graphify-out/BUILD.md` for rebuild guidance. Keep heavy operations headless and memory-capped; no automatic watcher.
