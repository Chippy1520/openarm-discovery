# Paired PG1 simulation

This entrypoint runs the repaired actors from the separately supplied owner kit. It does not import the earlier baseline in this checkout. Path A tracks the requested color in simulated RGB-D and uses a guarded kinematic controller. Path B uses a live local Qwen selection at reset, then a checkpoint-backed ACT policy. Neither path sends commands to a physical arm.

## Setup

From the repository root, activate the trusted owner's Linux simulation environment (Python 3.10+, NumPy, SciPy, OpenCV, Pillow, MuJoCo with headless EGL, and CPU-capable PyTorch). Set these shell variables to absolute paths **outside this checkout**:

- `KIT`: the owner's **final private handoff ZIP**, not the intermediate runtime ZIP. Keep it in a private, writable directory; no manual extraction is needed.
- `SIM`: the matching native simulation directory containing `workspace.py`, `teacher.py`, and `head.py`. Preserve the owner's sibling `rig/local` scene and mesh layout. The kit alone is not a simulator installation.

```sh
python -IB pg1_handoff/paired/paired_sim.py verify --archive "$KIT" --sim "$SIM"
python -IB pg1_handoff/paired/paired_sim.py smoke --archive "$KIT" --sim "$SIM"
```

`verify` authenticates the runtime manifest against the SHA-256 pin in this source, copies only its named members into a private temporary directory beside the ZIP, and checks the pinned native source and scene. It does not authenticate individual external meshes or the host environment. Each invocation repeats verification and removes its temporary runtime on normal exit. Archived results, receipts and media outside the runtime are never extracted.

`smoke` also loads each actor in an isolated interpreter, renders a fresh simulated observation, steps Path A once, and checks Path B proposal generation, checkpoint loading and refusal without a valid cue. It neither calls Qwen nor substitutes a synthetic selection. A pass is an integration check, not a placement result.

## Full simulation (explicit opt-in)

Only for a live paired run: supply the matching private Qwen GGUF, projector, llama.cpp server and libraries in the owner's cache layout; export `QWEN_CACHE` to that directory. Linux user systemd and `taskset` are required. Leave the kit's loopback service and port unused. The private launcher checks model, projector and server digests and manages the service during the run.

```sh
# OUTPUT must name a new directory in private storage, not a repository results folder.
python -IB pg1_handoff/paired/paired_sim.py run --archive "$KIT" --sim "$SIM" --output "$OUTPUT"
```

This runs the kit's original four-layout handoff check, not an archived replay. For the subsequent **100-trial bank**, see [results and limitations](results/README.md). To rerun all 100 trials, use a new private output directory; to audit an existing 100-trial output, use `audit` instead of `run`:

```sh
python -IB pg1_handoff/paired/repeat100.py run --archive "$KIT" --sim "$SIM" --output "$OUTPUT"
```

The 100-trial runner preserves observed misses. Its audit checks the integrity of the records independently of how many passed; inspect `audit100.json` for actual placements. The public per-trial CSV contains numerical outcomes only. Keep private dependencies, observations, commands, raw responses and logs outside Git. The `source/` snapshots show the exact repaired motion logic for review; the executable path uses the pinned runtime with its private inputs.
