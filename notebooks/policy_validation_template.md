# Action-policy validation handoff

Do not launch a benchmark until the owner selects scenarios and the scripted teacher clears its development gate. Public/vendor examples and synthetic tensor checks are **smoke only**. No paid compute or private uploads by default.

| Stage | Fill in before running | Evidence to show first |
|---|---|---|
| 0 · Environment smoke (now) | Model ID/revision, runtime, precision, resource cap, vendor or synthetic input, command | Real input and output shapes, wall time, peak memory if measured, errors, and checkpoint reload receipt if relevant |
| 1 · Scripted teacher | Task ID, chosen scene revision, predeclared development starts, scorer version/thresholds, signed-off hand mapping, permitted observations | Every attempt and replay; brace contact overlap, lift retention, release, settling, hand withdrawal, first failure and collision flags |
| 2 · Dataset | 50+ successful demos target, rejected attempts, distinct train/validation/held-out starts, synchronized frames/state/applied commands, units/layout, hashes and decoder | Example episode with actions aligned, a verified batch and replay, exact split counts |
| 3 · ACT / SmolVLA / optional alternative | Same observations and action mapping; for language change the correct target on matched layouts; train-only normalization; resource and retry budgets | Finite optimizer step, checkpoint save/reload, one closed-loop development replay, then held-out per-start outcomes and errors; no tuning on holdout |
| 4 · External checkpoint | Vendor input/view order, action spec/normalization and units, embodiment code, runtime, evidence type | Vendor example first; adapter shape/limits checks before simulation. If mismatched, report source-only or smoke-only, never a rig result |

Each run gets its own folder: `run.json` (scope, model+revision, environment, command, scenario/config+digests, input privileges, splits, seed bank, action units and bounds), `trials.csv` (one attempted start per row, model, phase, status, first failure, timings, score components, replay path), `errors.log`, and selected replays. Keep raw receipts with the review. The operator reviews outcomes side by side; the report does not auto-rank models.
