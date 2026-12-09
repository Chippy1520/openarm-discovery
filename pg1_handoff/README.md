# Channa — PG1 parallel gripper, sensor-only bring-up

**Current paired handoff:** [100 new simulated placements: results and per-trial data](paired/results/README.md) · [verify and run the repaired modular and live Qwen + ACT paths](paired/README.md). Both placed 50/50 on the same 25 new layouts, testing each color separately. The 19/20 result below is the earlier geometric baseline. Nothing here authorizes powered motion.

**The geometric controller picked and placed the requested cube in 19/20 autonomous simulation trials.** [See the results, the failed blue lift, and how to run the stationary observation check.](SIM-RESULTS.md) Use the branch for simulation and unpowered sensor inspection. **Do not connect either controller to motors.** ACT is a separate research path; its results are not the geometric controller's results. This task uses the right arm, a fixed RGB-D camera, red/blue cubes and a plain carton, not arbitrary objects.

## What runs

The simulation-qualified controller is [`sim_a/`](sim_a/), not the earlier waypoint planner below. The private simulation kit is for reproducing results; the two shadow paths below are for inspecting measurements and proposals without moving the arm.

| Path | What it observes | What it returns |
|---|---|---|
| A · world model + planner | Registered RGB-D, fixed camera calibration, measured arm angles and full jaw gap, operator's color request | Tracks the visible target and carton floor/rim in base coordinates; remembers recent tracks and marks their age. Proposes approach/align/grasp/test-lift/carry waypoints if measured FK and fresh tracks support them. No FK means approach/hold only. This is a geometric state estimator, not a learned physics predictor. |
| B · VLM + recurrent ACT | Same RGB-D and measured state, 32 world-model features, plus a Qwen selection from the initial RGB survey with its measured depth | An 8-frame GRU memory feeds a transformer that predicts 12 future arm/jaw commands. The recorder replays the first estimate as a diagnostic. Missing grounding or stale target/carton suppresses the shadow output. There is no simulator-state or time-indexed motion fallback. |

[World feature order](world.py) · [data and training boundary](DATA.md) · [policy/trainer](MODEL.md) · [Colab notebook](colab_train.ipynb). World-model and ACT proposals are **alternatives**, not a teacher that silently takes over for ACT. Neither authorizes release: the carton floor patch and visible surface do not prove the hidden underside, enclosed footprint or loss of support.

## First physical session (no powered motion)

1. Get the private `PG1-Channa-first-article.zip` from the owner. SHA-256: `1c3a61ea2d0b47c48764122b69a8e5aa3fab4534b108790925e595815be25bba`. Open `START-HERE.md` and the build guide. Print only the three fit gauges first. Check the **XL430-W250-T new case**, factory horn and wrist screw access on the supported, unpowered arm. Document any mismatch rather than forcing a fit. Bench check direction, full-gap calibration and stops off-arm; never home by stall.
2. Mount the fixed D455. Measure rectified RGB intrinsics and the rigid **optical → robot base** transform in metres; base +Z is up. Verify on independently measured targets across the work area. Register depth to the RGB image; check returned millimetres, not raw device counts, on a known distance. Record lighting, exposure, baseline error and dropout near the carton rim. The simulated camera calibration is **not** a hardware calibration.
3. Identify seven measured right-arm joint channels in kinematic order (radians) and one measured **full jaw gap in metres**. Servo command, ticks and one slider's displacement are not that channel. Supply a read-only synchronized `JointState` aggregate. Record an independent jaw measurement across travel. Confirm real range against the training labels before transfer. Do not invent missing encoder measurements.
4. Make a local `rig.json` with `calibration_id`, `color_optical_frame`, `K_640x360` (3×3), `T_base_camera` (4×4), `joint_names` (eight names in the order above). Keep calibration/URDF, serials and recordings private. If camera or gripper moves, invalidate the calibration. The recorder rejects unaligned frame IDs, >12 ms cross-stream skew and intervals outside 40–60 ms; arrange a validated synchronized 20 Hz stream upstream rather than relabeling timestamps.

## Install, record, then replay

From the root of the handoff branch, use Python 3.11+ for policy work:

```sh
python3 -m venv .venv-shadow
. .venv-shadow/bin/activate
python -m pip install -r pg1_handoff/requirements.txt
python -m pytest -q pg1_handoff
```

For capture use the ROS installation's own Python (tested with ROS 2 Jazzy on Ubuntu). It needs `rclpy`, `sensor_msgs`, `message_filters`, `cv_bridge`, OpenCV and NumPy, not Torch. Use actual rectified RGB8/BGR8 and registered `16UC1` depth (640×360). User-defined topic names below are shell variables, not default robot topics.

```sh
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 -m pg1_handoff.capture_ros --config rig.json \
  --rgb "$RGB_TOPIC" --depth "$REGISTERED_DEPTH_TOPIC" --joints "$MEASURED_JOINT_TOPIC" \
  --frames 100 --out capture.npz
python -m pg1_handoff.shadow capture.npz --request blue --out world-shadow.jsonl
```

Optional FK for Path A: append `--urdf "$MEASURED_URDF" --base-link "$BASE" --tcp-link "$JAW_CENTER_TCP" --arm-joints NAME1 NAME2 NAME3 NAME4 NAME5 NAME6 NAME7`. Use a fixed, surveyed jaw-center link (not a fingertip); validate FK manually at several poses. Planner output is **not** IK, trajectory generation or a collision check.

For Path B, supply the owner's **shadow-only** checkpoint and a local trusted Qwen3-VL-8B-Instruct server with the correct vision projector. Pin and verify the pair; a model alias alone is not proof. Training cues used IQ1_S text and a Q8_0 projector. Serve via a compatible multimodal `llama-server -m "$TEXT_GGUF" --mmproj "$VISION_GGUF" --alias Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 8080 -c 2048`. Use a machine sized for this model; do not forward private camera images to a remote service. On a stationary initial survey the client presents two enlarged candidates; A/B selects one, N or a missing candidate abstains. This grounding is once per scene, not a 20 Hz VLM. Reset on a changed request/scene.

```sh
python -m pg1_handoff.shadow capture.npz --request blue --checkpoint shadow-only.pt \
  --qwen-port 8080 --out both-shadow.jsonl
```

The JSONL contains sensor-derived state, proposed waypoints and (when valid) predicted joints, not a command channel. On physical recordings, compare the selected cube, floor estimate, occlusion/hold decisions and candidate joint direction to an operator's annotations. Return the calibration ID, joint mapping/units, timing, pass/fail notes and a short stationary capture privately to the owner.

## Evidence and next gate

- Training export: 50 **simulated expert** demonstrations, 14,500 synchronized steps, 40/5/5 layouts. Forty training and five test layouts have authentic archived Qwen answers; the five original validation layouts have no answers. No GT cue, segmentation, contact, phase, pose or future observation goes into the deployed policy. The expert may use those to produce labels; ground truth also scores simulation **after** decisions.
- On five held-out recorded trajectories (1,450 exposures), the world model returned a fresh target on **965** and a fresh carton estimate on **1,450**. At reset it found 4/5 targets; their visible-surface XY errors against simulation truth were **4.96–7.02 mm**. No physical error bound is established.
- A separate 24-update CPU wiring checkpoint had **0.263 rad** mean arm error and **17.1 mm** jaw error over valid held-out action chunks. On ten unseen-by-training starts, queried at each tick with no expert, it achieved **0/10 lifts and 0/10 placements**. The shadow guard was not bypassed on hardware: these raw outputs were tried only in simulation. The ROS recorder was exercised with synthetic synchronized ROS messages, not a physical D455.
- The requested A100/G4 training has **not** run. The notebook rejects other hardware; supply the sanitized private `data/`, use private Drive output, and review the compute budget before allocating. For longer training establish a cue-complete internal validation split from training layouts (or obtain genuine calls on the original validation surveys). Do not select on the final test set.
- Before hardware motion: independently verify metric estimates, target identity, encoder direction and full jaw gap on stationary physical captures. A physical controller also needs enforced stale-input stops, collision/limit checks, e-stop and operator sign-off. Require a validated support/release witness and footprint/clearance uncertainty before any loaded release. A single RGB-D frame or jaw width is not that witness. See [current path-by-path results](SIM-RESULTS.md).
