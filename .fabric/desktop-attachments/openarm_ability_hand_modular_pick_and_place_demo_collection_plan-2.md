# Bimanual OpenArm + PSYONIC Ability Hand (`rabot_openarm_rig`): Swappable Modular Action Model, DAgger, BiD & Future VLM Architecture

---

## 0. End-Goal Architecture: System 2 (VLM) + System 1 (Action Model)

The long-term goal of this project is a **hierarchical two-tier robot brain** designed for **high-end GPU production hardware** (e.g., RTX 4090 / L40S / A6000 / A100):

* **System 2 — High-Level VLM Task Planner *(Phase 4 — END GOAL, DO NOT IMPLEMENT YET)*:**
  A vision-language planner (**`gemini-3.8-flash` API** or low-parameter **Qwen-VL**) that observes the `d455` scene image and a user's natural-language goal (e.g., *"pack the red cylinder first, then the blue cube"*), reasons about task order and obstacles, and outputs a structured JSON queue of `Subtask` commands.
* **System 1 — Low-Level Action Model *(Phases 0–3 — BUILD THIS NOW)*:**
  The complete action stack detailed below: **29-DOF bimanual MuJoCo environment**, **swappable modular expert** (active pan-tilt perception + collision-safe dynamic desk + offline & learned dexterous grasp evaluation + **cuRobo** motion planning + adaptive Behavior Tree with deterministic failure recoveries), **LeRobot demo collector**, **ACT / Diffusion Policy**, **Automated DAgger**, and **BiD (Bidirectional Decoding)** inference.

> **Design Rule for Subagents:** Do **not** implement the VLM API or Qwen-VL weights during Phases 0–3. Preserve the exact `Subtask` and `ExecutionReport` contracts in `src/common/contracts.py` so Phase 4 plugs directly into `TaskSequencer` with zero refactoring.

---

## 1. Production Target vs. Development Workflow (GTX 1050 Ti + Full-Scene Colab)

**Architecture Principle:** Never downgrade the core architecture for the GTX 1050 Ti. Build the best-in-class stack for production hardware. During development, split work cleanly between your local PC and **self-contained, full-scene Google Colab runs**—with **zero back-and-forth network streaming** between your PC and Colab.

| Environment | What Runs Here During Development | Why? |
| :--- | :--- | :--- |
| **Local PC (CPU + GTX 1050 Ti)** | XML/sim bringup, `RabotSimEnv`, active pan-tilt camera, CPU OBB/caging grasp baseline, Jacobian/Mink IK, Behavior Tree recovery logic, bimanual staging relay, `pytest` unit tests, and **Gate 1 (Local Lift-and-Place)**. | Fast interactive debugging without Colab overhead. Must prove a real physical cage-lift-place locally before pushing to Colab. |
| **Google Colab (T4 / L4 / A100)** | **Entire headless MuJoCo scene (`MUJOCO_GL=egl`)** + Grounded-SAM 2 + AdaPoinTr + GraspQP / DRO-Grasp / GraspGraphNet + **cuRobo** + LeRobot demo collection + ACT / Diffusion Policy + Automated DAgger + BiD evaluation. | Avoids PC $\leftrightarrow$ Colab streaming latency and Pascal (`sm_61`) GPU incompatibilities (cuRobo requires Volta `sm_70` or newer). |

---

## 2. Exact Hardware & Scene Specification (`rabot_openarm_rig`)

* **Total Actuated DOFs:** **29 DOF** (`7 left_arm` + `7 right_arm` + `6 left_hand` + `6 right_hand` + `2 head` + `1 desk`).
* **Arms:**
  * `openarm_left_link0` at `(-0.245, +0.1027, 1.554)` — primary workspace $y > 0$.
  * `openarm_right_link0` at `(-0.245, -0.1027, 1.554)` — primary workspace $y < 0$.
* **Hands:** Left and Right PSYONIC Ability Hands (`left_base`, `right_base`) with `*_palm` sites at `pos="0 0.02 0.085"`.
  * 6 active DOFs per hand (`index_q1`, `middle_q1`, `ring_q1`, `pinky_q1`, `thumb_q1`, `thumb_q2`) + 4 mimic joints ($q_2 = 1.05851325 \cdot q_1$).
  * **10 Palmar `<touch>` Sensors:** 5 per hand on distal links (`*_index_L2`, `*_middle_L2`, `*_ring_L2`, `*_pinky_L2`, `*_thumb_L2`).
* **Pan-Tilt Camera (`d455`):** Mounted on `head_tilt` (`head_pan` $\in [-1.29154, +1.29154]$, `head_tilt` $\in [-0.925025, +0.314159]$). Negative `head_tilt` pitches down; `HEAD_TILT_LOOK_DESK = -0.925025`. Always read live extrinsics from `data.cam_xpos` and `data.cam_xmat`.
* **Adjustable Desk (`desk_top`):** Center `(0.25, 0.0, desk_z)`, surface $x \in [-0.15, +0.65]$, $y \in [-0.70, +0.70]$, `desk_height` $\in [0.619, 1.26]$. Always read live `desk_z` from `data.xpos[desk_top_id][2]`.
* **Scene Objects (Default Spawn):**
  * `carton`: `(0.280, +0.180, 1.0521)` — `<freejoint>`, light `0.05 kg` walls (`0.15 m` tall).
  * `item_box`: `(0.110, -0.170, 1.0760)` — `0.10 x 0.07 x 0.05 m` blue box.
  * `item_bottle`: `(0.230, -0.070, 1.1410)` — `0.06 m` diameter, `0.18 m` tall red cylinder.
  * `item_pouch`: `(0.350, -0.200, 1.0630)` — `0.15 x 0.10 x 0.024 m` thin pouch.
* **XML Hygiene Checklist:**
  * Duplicate unnamed `<equality>` block removed (8 named mimic constraints remain).
  * 10 palmar `<touch>` sites and `<touch>` sensors installed.
  * Set `condim="4"` (torsional friction) on Ability Hand fingertip collision geoms and tabletop items to prevent in-hand rotation during transport.

---

## 3. Swappable Modular Plugin Architecture

Every subsystem implements a strict abstract interface in `src/common/interfaces.py` and registers via `src/common/registry.py` so any component can be swapped via YAML config or CLI flag:

1. **`BasePerceptionBackend`**:
   * `cpu_obb` (local CPU depth crop above `desk_z`)
   * `grounded_sam2_adapointr` (Colab/prod GPU)
   * `grounded_sam2_triposr` (Colab/prod GPU)
2. **`BaseGraspBackend`**:
   * `obb_multi_grasp` (local CPU: top + 8-yaw side candidates)
   * `graspqp` (offline differentiable QP mesh optimizer — native Ability Hand support)
   * `dro_grasp` / `graspgraphnet` (learned cross-embodiment point-cloud generators)
   * *Startup Compatibility Check:* Registry raises a `ConfigError` if a mesh-requiring grasp backend (`graspqp`) is paired with a point-cloud-only perception backend without meshing enabled.
3. **`BaseMotionPlanner`**:
   * `jacobian_ik` / `mink` (local CPU)
   * `curobo` (Colab/prod GPU — primary production planner)
4. **`BaseHandController`**:
   * `fsr_caging_controller` (opposing-digit FSR gate + post-contact squeeze offset)
5. **`BaseEpisodeRecorder`**:
   * `lerobot_recorder` (20 Hz synchronized Parquet/MP4)
6. **`BaseHighLevelPlanner`**:
   * `static_sequencer` (Phases 0–3)
   * `vlm_planner_stub` (Phase 4 placeholder)

---

## 4. Pipeline Variants, Datasets & Model-Specific Caveats

### 4.1 Swappable Pipeline Variants

| Variant | Perception | Grasp Generator | Needs Watertight Mesh? | Target Environment |
| :--- | :--- | :--- | :---: | :--- |
| **V0 (Local Baseline)** | `cpu_obb` (depth crop above `desk_z`) | `obb_multi_grasp` (top + 8-yaw side candidates) | No | Local PC (CPU) |
| **V1 (Learned Dexterous)** | Grounded-SAM 2 + AdaPoinTr | `dro_grasp` or `graspgraphnet` | No | Colab / Prod GPU |
| **V2 (Offline Optimizer)** | Grounded-SAM 2 + AdaPoinTr + Open3D Poisson | `graspqp` (native Ability Hand config) | **Yes** | Colab / Prod GPU |
| **V3 (Single-View Mesh)** | Grounded-SAM 2 + TripoSR + ICP scale/align | `graspqp` | **Yes** | Colab / Prod GPU |

### 4.2 Datasets & Evaluation Benchmarks

* **Object Assets for Sim Diversity:** YCB Object Set and Google Scanned Objects (GSO) for scaling beyond the 3 primitive items (`item_box`, `item_bottle`, `item_pouch`).
* **Dexterous Grasp Pretraining / Benchmarking:** `DexGraspNet` / `DexGraspBench` (for evaluating grasp stability under gravity) and `GraspQP` native Ability Hand configs.
* **Demo Recording Format (ACT / Diffusion / VLA):** **LeRobot v2 format** (Parquet state/action tables + MP4 video frames at **20 Hz**):
  * `observation.image.d455`: `480x640x3` RGB frame.
  * `observation.state`: **29-DOF** `[7 left_arm, 7 right_arm, 6 left_hand, 6 right_hand, 2 head, 1 desk]`.
  * `observation.tactile`: **10-dim** `[5 left_fsr, 5 right_fsr]` in Newtons.
  * `action`: **29-DOF** target joint positions at the next timestep.
  * `task`: Natural-language subtask string (e.g., `"pick up the red cylinder and place it in the carton"`).

### 4.3 Critical Model Caveats

* **AdaPoinTr:** Expects canonicalized, unit-sphere-normalized point clouds. Always store `(centroid, scale)` before inference and un-normalize back to world frame afterward.
* **Open3D Poisson Meshing:** AdaPoinTr outputs raw `(x, y, z)` without normals. Always run `estimate_normals()` followed by `orient_normals_consistent_tangent_plane()` before Poisson reconstruction.
* **TripoSR:** Takes RGB only (no depth). Must scale and align the output mesh to the D455 depth cloud via bounding-box scaling + ICP.
* **Ability Hand Mimic Joints:** All grasp generators must enforce $q_2 = 1.05851325 \cdot q_1$ on index, middle, ring, and pinky fingers.
* **cuRobo Collision Spheres:** Requires a URDF + `collision_spheres` YAML for `openarm_left` and `openarm_right` + Ability Hand (generate via `bubblify` without needing Isaac Sim).

---

## 5. Failure Taxonomy & Deterministic Recovery Strategies

Every Behavior Tree failure must map to a standardized `FailureCode` and execute its deterministic recovery before aborting an episode. **Do not skip straight to abort on the first failure.**

### 5.1 Standardized `FailureCode` Enum (`src/common/contracts.py`)

```python
from enum import Enum

class FailureCode(str, Enum):
    # Core Local & Execution Failures
    PERCEPTION_NO_TARGET = "PERCEPTION_NO_TARGET"
    PLANNING_IK_FAILED = "PLANNING_IK_FAILED"
    PLANNING_COLLISION = "PLANNING_COLLISION"
    GRASP_FALSE_POSITIVE_FSR = "GRASP_FALSE_POSITIVE_FSR"
    GRASP_LIFT_SLIP = "GRASP_LIFT_SLIP"
    PLACE_UNREACHABLE = "PLACE_UNREACHABLE"

    # Predicted Future Failures (Transport, GPU Perception, Bimanual, Policy)
    TRANSPORT_IN_HAND_SLIP = "TRANSPORT_IN_HAND_SLIP"
    GRASP_THIN_OBJECT_FAIL = "GRASP_THIN_OBJECT_FAIL"
    ENV_DISTURBED_CARTON = "ENV_DISTURBED_CARTON"
    PERCEPTION_MASK_INVALID = "PERCEPTION_MASK_INVALID"
    PERCEPTION_COMPLETION_ANOMALY = "PERCEPTION_COMPLETION_ANOMALY"
    PLANNING_START_IN_COLLISION = "PLANNING_START_IN_COLLISION"
    BIMANUAL_MIDLINE_CONFLICT = "BIMANUAL_MIDLINE_CONFLICT"
    DESK_MOVE_DISTURBED_OBJECT = "DESK_MOVE_DISTURBED_OBJECT"
    POLICY_STALL_OR_OSCILLATION = "POLICY_STALL_OR_OSCILLATION"
    BID_STALE_CHUNK_DRIFT = "BID_STALE_CHUNK_DRIFT"
    RUNTIME_GPU_OOM_OR_TIMEOUT = "RUNTIME_GPU_OOM_OR_TIMEOUT"
```

### 5.2 Core Local & Execution Recovery Playbook (Mandatory for Gate 1)

| Failure Code | Root Cause | Deterministic Recovery Steps (Execute in Order) | Retry Budget |
| :--- | :--- | :--- | :---: |
| **`GRASP_FALSE_POSITIVE_FSR`** *(Non-caging grasp)* | Stopping flexion when *any* single FSR hits `0.5 N` halts the hand on a grazing touch before opposing digits engage. | 1. **Opposing-Contact Gate:** Require `thumb_fsr > 0.5 N` AND at least one of `{index, middle, ring}_fsr > 0.5 N`.<br>2. **Post-Contact Squeeze:** Once opposing contact triggers, command an additional `+0.18 rad` flexion offset (clamped to `ctrlrange`) to build holding friction with `kp="3"`.<br>3. **True Lift Check:** Verify `obj_z_after_lift - obj_z_start >= 0.08 m` held for `1.0 s`. | 2 |
| **`PLANNING_COLLISION`** *(Low-profile box)* | Full-hand collision checking rejects valid low-clearance grasps on `5 cm` tall `item_box` near `desk_top`. | 1. Enforce strict collision checking only to **pre-grasp** (`+0.08 m` along approach normal).<br>2. Switch to a **contact-aware linear Cartesian approach** that masks `target_obj` collisions and uses a `5 mm` fingertip-to-desk clearance margin. | 2 |
| **`PLANNING_IK_FAILED`** *(Tall cylinder)* | Single rigid top-down grasp pose puts the sideways-mounted OpenArm wrist in an unreachable configuration on `18 cm` tall `item_bottle`. | 1. Generate **multi-yaw side-grasp candidates** (8 yaw angles around object Z-axis with palm vertical, approaching from `-Y` / `-X`).<br>2. Batch-filter all candidates through IK and select the highest-manipulability reachable pose.<br>3. If all candidates fail IK, trigger a **collision-safe `desk_height` adjustment** (`±0.10 m`), update planner world, and `RePerceive()`. | 2 |
| **`PLACE_UNREACHABLE`** *(Cross-midline carton)* | Right arm (`y = -0.1027`) can pick items at `y < 0` but cannot reach `carton` at `y = +0.18`. | 1. **Bimanual Desk-Staging Relay:** Right arm places object at neutral center `(0.22, 0.0, desk_z)` $\rightarrow$ retracts to home $\rightarrow$ Left arm picks from center and packs into `carton`. | 1 |
| **`GRASP_LIFT_SLIP`** | Object slips out of fingers during vertical lift (`obj_z` fails to rise `0.08 m` or opposing FSRs drop to `0 N`). | 1. Open hand, retract arm to home, run `RePerceive()` to get updated object pose, increase squeeze offset by `+0.05 rad` (within limits), and retry. | 2 |
| **`PERCEPTION_NO_TARGET`** | Target object occluded or out of D455 FOV. | 1. Sweep `head_pan` across `[-0.35, 0.0, +0.35] rad` at `HEAD_TILT_LOOK_DESK` and fuse clouds. | 1 |

### 5.3 Predicted Future Failure Cases & Deterministic Recoveries

#### A. MuJoCo Contact & Transport Failures (Local & Colab)

| Failure Code | Likely Root Cause | Detection Signal | Preventive Guard & Deterministic Recovery | Retry Budget |
| :--- | :--- | :--- | :--- | :---: |
| **`TRANSPORT_IN_HAND_SLIP`** | Standard 3D friction (`condim="3"`) lacks torsional resistance; wrist acceleration spins `item_box` or `item_bottle` out of the fingers. | Object Z drops more than `0.02 m` relative to `*_palm`, OR opposing FSRs drop below `0.3 N` during transport. | **Prevent:** Set `condim="4"` (torsional friction) on fingertip collision geoms and tabletop items; cap transport joint velocity.<br>**Recover:** Abort transport, open hand at safe clearance, retract arm to home, re-perceive object pose, and retry grasp. | 2 |
| **`GRASP_THIN_OBJECT_FAIL`** | `item_pouch` is `0.024 m` thick (`z = 1.063` on `1.05` desk); top-down fingers hit the desk or slide over the top face. | Thumb + finger FSRs trip from desk contact, OR `obj_z` stays below `desk_z + 0.03 m` after lift. | **Recover:** Switch to a **pinch-offset grasp** (raise palm target `0.02 m`, tilt wrist `20–30 deg`, close thumb + index only) or slide-to-edge approach. If exhausted, log failure and advance to next subtask. | 2 |
| **`ENV_DISTURBED_CARTON`** | `carton` has a `<freejoint>` and light `0.05 kg` walls (`0.15 m` tall); low place trajectories clip `carton_wall_*` and tip it. | Carton up-vector tilts more than `15 deg` from world `+Z`, OR carton XY shifts more than `0.04 m`. | **Prevent:** Route to a mandatory via-point at `carton_z + 0.22 m` above carton center before descending to `carton_z + 0.12 m` to release.<br>**Recover:** Abort episode, discard recording, and reset scene. | 0 (Reset) |

#### B. Colab GPU Perception & Grasp Failures

| Failure Code | Likely Root Cause | Detection Signal | Preventive Guard & Deterministic Recovery | Retry Budget |
| :--- | :--- | :--- | :--- | :---: |
| **`PERCEPTION_MASK_INVALID`** | Grounded-SAM 2 matches a reflection, part of the arm, or returns an empty mask due to `carton` wall occlusion. | Mask area is under `150 px` or over `40%` of frame, OR segmented centroid lies outside desk bounds (`x` not in `[-0.15, 0.65]`). | **Recover:** Pan `head_pan` by `+/-0.25 rad` to shift viewpoint and re-run Grounded-SAM 2. If still invalid, fall back to CPU Open3D table-plane clustering + color filter. | 2 |
| **`PERCEPTION_COMPLETION_ANOMALY`** | AdaPoinTr canonicalization shifts the centroid or hallucinates floating/under-desk backside geometry. | Completed cloud Z-extent exceeds raw D455 partial cloud by more than `2.0x`, OR over `15%` of points fall below `desk_z`. | **Recover:** Clip completed points to `z >= desk_z + 0.002 m` and re-check bounding-box aspect ratio. If still anomalous, bypass AdaPoinTr and run OBB/side-grasp on the raw D455 cloud. | 1 |
| **`PLANNING_START_IN_COLLISION`** | Right after caging an object, fingertips touch the object and cuRobo's sphere activation distance (`~0.03 m`) flags the start state as in collision. | cuRobo returns `START_CONFIG_IN_COLLISION` when planning lift or transport. | **Recover:** Disable the target object in cuRobo's world obstacle list (`enable_obstacle(target, False)`), attach it as a bounding sphere to `*_palm`, and run a `0.05 m` linear Cartesian lift before invoking cuRobo for transport. | 1 |

#### C. Bimanual Staging & Dynamic Desk Failures

| Failure Code | Likely Root Cause | Detection Signal | Preventive Guard & Deterministic Recovery | Retry Budget |
| :--- | :--- | :--- | :--- | :---: |
| **`BIMANUAL_MIDLINE_CONFLICT`** | Right arm has not fully cleared the `(0.22, 0.0)` staging zone before the left arm begins reaching. | Minimum link-to-link distance between `openarm_left_*` and `openarm_right_*` drops below `0.05 m`. | **Prevent:** Enforce a BT mutex: `RightArmRetractHome` must reach joint tolerance (`< 0.05 rad`) before `LeftArmPickStaged` starts.<br>**Recover:** Halt both arms, retract the arm with greater joint-space clearance first, then resume. | 1 |
| **`DESK_MOVE_DISTURBED_OBJECT`** | High-gain `desk_height` step (`kp="40000"`) jolts top-heavy `item_bottle` and tips it over. | Bottle up-vector tilts more than `20 deg` after desk move, OR any object XY shifts more than `0.02 m`. | **Prevent:** Ramp `desk_height` smoothly at `<= 0.05 m/s` while both arms are parked at least `0.25 m` above `max(old_z, new_z)`.<br>**Recover:** Run mandatory `RePerceive()` after every desk move before planning grasps. | 1 |

#### D. Imitation Learning (ACT / Diffusion), DAgger, & BiD Failures

| Failure Code | Likely Root Cause | Detection Signal | Preventive Guard & Deterministic Recovery | Retry Budget |
| :--- | :--- | :--- | :--- | :---: |
| **`POLICY_STALL_OR_OSCILLATION`** | Training demos included idle perception pauses, or the policy oscillates between grasp modes due to covariate shift. | End-effector displacement is under `0.01 m` for `2.0 s` while subtask is incomplete. | **Prevent:** Start LeRobot episode recording only after perception and planning finish.<br>**Recover (DAgger):** Trigger automatic modular expert takeover from current state, complete subtask, and log only the expert recovery transitions. | 1 (Takeover) |
| **`BID_STALE_CHUNK_DRIFT`** | BiD backward coherence weight is too high, clinging to a stale action chunk after an object shifts or slips. | Action-chunk variance spikes, OR FSR contact drops while policy continues lifting an empty hand. | **Recover:** Decay BiD backward coherence weight to `0.0` immediately on FSR contact loss or `> 0.015 m` visual centroid shift, forcing fresh chunk selection from the latest D455 frame. | Continuous |
| **`RUNTIME_GPU_OOM_OR_TIMEOUT`** | Long Colab demo generation or ACT training hits VRAM limits or session idle disconnects. | `torch.cuda.OutOfMemoryError` or Colab runtime disconnect. | **Prevent:** Save LeRobot Parquet/MP4 shards and model checkpoints directly to Google Drive every 10 episodes / 5 epochs; call `torch.cuda.empty_cache()` between subtasks. | Auto-Resume |

---

## 6. Adaptive Expert, Automated DAgger & BiD Inference

### 6.1 Event-Driven Adaptive Modular Expert
* **Milestone Replan:** Re-perceive and replan at every subtask boundary (e.g., after placing `item_bottle`, re-scan for `item_box`).
* **Event-Driven Replan:** Trigger mid-subtask replanning on any `FailureCode` above (grasp miss, lift slip, carton disturbance, or `> 1.5 cm` object shift).

### 6.2 Automated Intervention-Based DAgger (Colab)
1. Train initial **ACT** (50–100 demos) or **Diffusion Policy** (150–300 demos) on verified modular runs.
2. Roll out the student policy in headless MuJoCo with the **DAgger Takeover Monitor** watching for:
   * Safety margin violation (`< 1.5 cm` to `rig_base`, `desk_top`, or opposite arm).
   * `POLICY_STALL_OR_OSCILLATION` (`< 1 cm` movement over `2.0 s`).
   * `GRASP_LIFT_SLIP` / `TRANSPORT_IN_HAND_SLIP`.
3. On trigger, pause the student, run the **Adaptive Modular Expert** from the current state to finish the subtask, and append **only the expert recovery transitions** to the LeRobot dataset. Fine-tune and repeat.

### 6.3 BiD (Bidirectional Decoding) Inference Wrapper
* Keep one early/weak checkpoint alongside the converged policy checkpoint.
* Sample $N = 16$ candidate action chunks per replanning step.
* Score each chunk by combining **Backward Coherence** (agreement with the overlapping tail of the previous chunk) and **Forward Contrast** (likelihood ratio between strong and weak checkpoints).
* Immediately zero the backward coherence weight on any `BID_STALE_CHUNK_DRIFT` event (FSR drop or visual shift).

---

## 7. Testing Pass/Fail Gates & Metrics

Do **not** advance phases or record training demos until the current gate passes:

| Gate | Environment | Pass Criteria |
| :--- | :--- | :--- |
| **Gate 0: Unit & Contract Tests** | Local PC | `pytest` passes sim, `1.4 mm` depth accuracy, FSR free-space `0 N` / contact `> 0.5 N`, registry checks, and recorder reload. |
| **Gate 1: Local Lift-and-Place** | Local PC (CPU) | **$\ge$ 7/10** consecutive runs succeed on `item_box` and `item_bottle`: true lift (`>= 0.08 m` held `1.0 s`) + true place inside `carton` bounds (`x ∈ [0.13, 0.43]`, `y ∈ [0.07, 0.29]`, `z < 1.15`) without tipping `carton`. |
| **Gate 2: Colab Modular Benchmark** | Colab GPU | **$\ge$ 70%** pack success across V1/V2/V3 variants with cuRobo; zero `START_CONFIG_IN_COLLISION` crashes; 50–100 clean LeRobot episodes saved to Google Drive. |
| **Gate 3: Policy + DAgger + BiD** | Colab GPU | ACT/Diffusion Policy achieves **$\ge$ 70%** autonomous multi-step pack rate; DAgger reduces intervention rate across 2 rounds; BiD lowers jerk without increasing slip rate. |

---

## 8. Parallel Subagent Delegation Plan

Each subagent owns a strict directory and communicates only through `src/common/contracts.py` and `src/common/interfaces.py`:

* **Subagent 1 (`src/sim/`):** `RabotSimEnv` (500 Hz physics / 20 Hz control), `condim="4"` XML patch, live `d455` RGB-D unprojection, active `head_pan`/`head_tilt` Look-At, collision-safe `desk_height` ramp, and 10-channel FSR reader.
* **Subagent 2 (`src/perception/`):** `cpu_obb` baseline + Colab GPU plugins (`grounded_sam2_adapointr`, `grounded_sam2_triposr`) with `PERCEPTION_MASK_INVALID` and `PERCEPTION_COMPLETION_ANOMALY` guards.
* **Subagent 3 (`src/grasp/`):** `obb_multi_grasp` (top + 8-yaw side + thin-object pinch) + Colab GPU plugins (`graspqp`, `dro_grasp`, `graspgraphnet`) enforcing Ability Hand mimic ratios.
* **Subagent 4 (`src/planning/`):** Local `jacobian_ik`/`mink` + Colab GPU `curobo` plugin with dynamic `desk_z` obstacle updates, `START_CONFIG_IN_COLLISION` recovery, and bimanual midline clearance checks.
* **Subagent 5 (`src/control/` & `src/bt/`):** Opposing-FSR caging controller (`+0.18 rad` squeeze), Behavior Tree with all Section 5.2 & 5.3 recoveries, bimanual desk-staging relay, and `TaskSequencer` (with Phase 4 VLM stub).
* **Subagent 6 (`src/data/` & `notebooks/`):** 20 Hz LeRobot Parquet/MP4 recorder (starts only after perception/planning), Google Drive shard checkpointing, and self-contained Colab notebooks (`MUJOCO_GL=egl`).
* **Subagent 7 (`src/policy/`):** ACT / Diffusion Policy training scripts, automated DAgger takeover monitor, and BiD inference wrapper.

---

## 9. Autonomous Decision Playbook (When You Are Away)

1. **Never fabricate metrics or record failed lifts.** If Gate 1 fails, stop and fix grasp/IK/recovery logic locally before touching Colab.
2. **Respect the local vs. Colab boundary.** Never stream MuJoCo frames over the network between PC and Colab; run the full headless scene inside Colab.
3. **Prefer deterministic fallback over crashing.** Every GPU module (Grounded-SAM 2, AdaPoinTr, cuRobo) must fall back cleanly or retry within its Section 5 retry budget and log the exact `FailureCode`.
4. **Preserve Phase 4 VLM compatibility.** Do not change `Subtask` or `ExecutionReport` schemas without updating `src/common/contracts.py` and re-running `pytest`.