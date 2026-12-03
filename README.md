# OpenArm packing discovery — setup workspace

The overall task is two-arm packing. This repository contains the swap framework and test fixtures, not a verified grasp or placement. The first implemented scenario is a cube and a cylinder into an open carton, with one hand bracing and the other packing. Single-arm S1 is a control, not the path.

## Start here

```sh
uv sync --locked --python 3.12
MUJOCO_GL=egl uv run --locked python tools/private_rig.py --smoke-only
uv run --locked python -m unittest discover -s task -v
uv run --locked python -m unittest discover -s release -v
```

The rig smoke requires the owner-only local install; if needed, pass the four authorized archive parts (part0 through part3) to `tools/private_rig.py` in order, or use `--root` for a different private location outside this checkout. Keep the archive, rig, data, renders, logs, credentials and weights outside the repo. The smoke does not validate grasp or placement.

- `task/contract.json`: S1 task, held-out seeds, phase/failure rules, explicitly unset calibration. Fixture tests are synthetic; a MuJoCo adapter must provide the actual evidence.
- `research/`: primary-source audit and scenario candidates; one focus task, extensions only when justified.
- `notebooks/colab_act_setup.ipynb`: private browser-Colab training environment preflight; use free runtime only. Select GPU in the browser and run setup cells separately from any future training.
- `vlm/`: public-data-only grounding setup; no hosted calls with rig assets.
- `ops/`: account preflight, not credential storage.
- `release/`: fail-closed allowlist tool; a fresh release list and manual inspection are required before any public export.

Do not train until the scripted baseline produces repeatable contact-based release and stable placement on a disjoint development bank. Preserve all failed attempts. Simulator truth may be used to debug or score but not passed to a camera-only actor. Never use the supplied pose setter to move an arm inside a scored rollout. No remote repository is configured by setup.
