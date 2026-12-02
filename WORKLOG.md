# Setup and handoff ledger (local only)

## Scope
First setup pass for Channa's VLM/robot-policy discovery. No real hardware or teleoperated trials for this sprint; use scripted simulator demonstrations only. Human video informs task design, not action labels. No paid resources, no training in the setup pass, no external publication, no emails. Initial planning docs live alongside this project in `openarm-discovery-planning`.

## Verified setup receipts
- Source workspace: local Git initialized on `main`, no remote or commit yet. Python 3.12.13 venv synced from `uv.lock`; MuJoCo 3.3.7, NumPy 2.2.6, Pillow 11.3.0.
- Rig: original four Drive parts concatenated and SHA-256 checked; ZIP checked; extracted to owner-only `~/.local/share/openarm-discovery-private` (0700). Bounded smoke saved under `receipts/`: 29 actuators, 4 cameras, simulated 0.100 s hold, finite state, nonblank 320×240 D455 RGB. `MUJOCO_GL=egl uv run --locked python tools/private_rig.py --smoke-only` is the repeatable check.
- Supplied `check_sim.py`: ran to exit 0 in a private scratch copy, `vendor-check-XDXtae`. Confirmed both ready-pose IK checks, fingers/head/desk, renders and author-supplied reach grid. The ready-pose helper is not evidence of servo-only trajectory feasibility; the reach survey omitted desk collisions. No grasp or pack was performed.
- GPU tools: `uv tool run --from google-colab-cli==0.8.0 colab version` worked; no CLI session provisioned. Browser MCP connection returned false. Use free browser Colab; quotas and GPU remain unverified. `uv tool run --python 3.12 --with six --from kaggle==2.2.5 kaggle --version` worked; Kaggle MCP quota call returned Unauthenticated. GitHub CLI auth read-only check passed (worker); no repo created. No Gemini credential found in checked shell; hosted requests not attempted.
- ACT notebook: validated nbformat; executed default preview locally successfully, without installs, files from the rig, or training. Runtime installation and actual data smoke remain gated.
- Task: actual scene-name binding check passed for 29 actuators, D455, both palm sites, and free joints on carton/designated box. All 20 task fixture tests passed; numeric thresholds remain intentionally unset. No physical outcome scored.
- VLM: 10 synthetic parsing/scoring cases passed; exact public subsets and usage permissions pending, and no model inference was performed.
- Release: nine export tests passed, and current allowlist passed a read-only check. It is a starter allowlist, not a completed publish bundle.
- Fabric: `rig-sim` is active and the source workspace is its primary folder. Planning and the original project directory are attached as secondary folders; no source or private files were physically relocated.

## Master plan and live board
- Astra execution packets: `../openarm-discovery-planning/02-agent-runbook.md` (canonical scope, constraints and acceptance criteria).
- Live task state: Fabric **Kanban Loom → Rig Sim — Astra master plan** (`rig-sim`, bound to Fabric project `rig-sim`). Cards are unassigned; this setup did not dispatch workers. Read status with `fabric --profile work kanban --board rig-sim list`.
- First handoff: `t_8e865b50` live evidence adapter/calibration and `t_868d66d7` actuator-driven S1 pilot in parallel, then primary bimanual brace-and-pack `t_4090aab7`, then `t_09a67376` teacher gate. The one-arm S1 contract is bring-up/control only, not the dataset or score for the primary task. H0 has not been assumed from setup timestamps.

## Scene tour recovery
- 2026-12-02 16:36 local: journal shows `systemd-oomd` killed GNOME Shell/Fabric and other scopes under memory pressure just before logout. Offender within the Fabric scope not established. Did not relaunch the live viewer; verified the saved four-camera PNG and opened it in the image viewer after re-login. Board state unchanged. Future sim probes should be headless, bounded and isolated with hard memory limits.

## Next verified gate (not started)
1. Implement the S1 simulator evidence adapter and teach one rigid-item placement using physical contacts, bounded actuator controls and scratch-state IK. Calibrate thresholds on nonheld-out starts; confirm camera visibility and collision-aware approach/retreat. Worklog defines 20 held-out seeds in `task/contract.json`; do not use them for development.
2. Baseline gate: evaluate consecutive preregistered development starts with actual release/settling; report all outcomes and failures. When demonstrated, collect ≥50 successful training demonstrations and reserve disjoint validation; do not point Colab at private data until the owner approves staging.
3. Open the setup notebook in free Colab when needed. Record device and successful package install first; do not buy CUs, enable automatic sync, or stage restricted assets on a hosted inference service. If free GPU is unavailable, report resource blocker and continue local simulation.

## Model validation setup
- Resume from `../openarm-discovery-planning/MODEL-VALIDATION-LEDGER.md`. Keep model outputs, annotated probes, latency, and failure counts visible; the owner makes the overall comparison. The procedural panel is an evaluator check, not a learned-policy or public benchmark result.
- Reusable VLM review and local adapter under `vlm/`; action-policy handoff at `notebooks/policy_validation_template.md`. No change to scenario selection, teacher gate, or held-out starts.
