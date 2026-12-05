# Bimanual OpenArm + PSYONIC Ability Hand (`rabot_openarm_rig`): Swappable Modular Action Model, DAgger, BiD & Future VLM Architecture

## 0. End-Goal Architecture: System 2 (VLM) + System 1 (Action Model)

The long-term goal of this project is a **hierarchical two-tier robot brain** designed for **high-end GPU production hardware** (e.g., RTX 4090 / L40S / A6000 / A100):

* **System 2 — High-Level VLM Task Planner *(Phase 4 — END GOAL, DO NOT IMPLEMENT YET)*:**
  A vision-language planner (**`gemini-3.8-flash` API** or low-parameter **Qwen-VL**) that observes the `d455` scene image and a user's natural-language goal (e.g., *"pack the red cylinder first, then the blue cube"*), reasons about task order and obstacles, and outputs a structured JSON queue of `Subtask` commands.

* **System 1 — Low-Level Action Model *(Phases 0–3 — BUILD THIS NOW)*:**
  The complete action stack detailed below: **29-DOF bimanual MuJoCo environment**, **swappable modular expert** (active pan-tilt perception + collision-safe dynamic desk + **hand-specific optimization-based & learned dexterous grasp synthesis** + **cuRobo** motion planning + adaptive Behavior Tree with deterministic failure recoveries), **LeRobot demo collector**, **ACT / Diffusion Policy**, **Automated DAgger**, and **BiD (Bidirectional Decoding)** inference.

> **Design Rule for Subagents:** Do **not** implement the VLM API or Qwen-VL weights during Phases 0–3. Preserve the exact `Subtask`, `GraspCandidate`, and `ExecutionReport` contracts in `src/common/contracts.py` so Phase 4 plugs directly into `TaskSequencer` with zero refactoring.

---

## 1. Production Target vs. Development Workflow (GTX 1050 Ti + Full-Scene Colab)

**Architecture Principle:** Never downgrade the core architecture for the GTX 1050 Ti. Build the best-in-class stack for production hardware. During development, split work cleanly between your local PC and **self-contained, full-scene Google Colab runs**—with **zero back-and-forth network streaming** between your PC and Colab.

| Environment | What Runs Here During Development | Why? |
| :--- | :--- | :--- |
| **Local PC (CPU + GTX 1050 Ti)** | XML/sim bringup, `RabotSimEnv`, active pan-tilt camera, **Ability-Hand-specific contact optimizer (`local_contact_opt`)**, Jacobian/Mink IK (`mink_bimanual`), Behavior Tree recovery logic, bimanual staging relay, `pytest` unit tests, and **Gate 1 (Local Lift-and-Place)**. | Fast interactive debugging without Colab overhead. Proves real physical finger-level caging, lifting, and bimanual placement locally before scaling to Colab. |
| **Google Colab (T4 / L4 / A100)** | **Entire headless MuJoCo scene (`MUJOCO_GL=egl`)** + Grounded-SAM 2 + AdaPoinTr + **`graspqp` (optimization-based)** / **`dro_grasp` & `graspgraphnet` (learned)** + **cuRobo** + LeRobot demo collection + ACT / Diffusion Policy + Automated DAgger + BiD evaluation. | Avoids PC $\leftrightarrow$ Colab streaming latency and Pascal (`sm_61`) GPU incompatibilities (cuRobo requires Volta `sm_70` or newer). |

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
  * `carton`: `(0.280, +0.180, 1.0521)` — `<freejoint>`, light `0.05 kg` walls (`0.15` m tall).
  * `item_box`: `(0.110, -0.170, 1.0760)` — `0.10 x 0.07 x 0.05 m` blue box.
  * `item_bottle`: `(0.230, -0.070, 1.1410)` — `0.06 m` diameter, `0.18 m` tall red cylinder.
  * `item_pouch`: `(0.350, -0.200, 1.0630)` — `0.15 x 0.10 x 0.024 m` thin pouch.
* **XML Hygiene Checklist:**
  * Duplicate unnamed `<equality>` block removed (8 named mimic constraints remain).
  * 10 palmar `<touch>` sites and `<touch>` sensors installed.
  * `condim="4"` (torsional friction) set on Ability Hand fingertip collision geoms and tabletop items (`item_box`, `item_bottle`, `item_pouch`).

---

## 3. Swappable Modular Plugin Architecture

Every subsystem implements a strict abstract interface in `src/common/interfaces.py` and registers via `src/common/registry.py` so any component can be swapped via YAML config or CLI flag.

### 3.1 Core Interfaces
1. **`BasePerceptionBackend`**:
   * `cpu_pointcloud` (local CPU depth crop above `desk_z` with surface normals)
   * `grounded_sam2_adapointr` (Colab/prod GPU)
   * `grounded_sam2_triposr` (Colab/prod GPU)
2. **`BaseGraspBackend`** *(Hand-Specific Optimization & Learned Dexterous)*:
   * **`local_contact_opt` *(New Local Gate 1 Primary — Optimization-Based)*:** Ability-Hand-specific fingertip contact optimizer running on CPU/PyTorch. Samples antipodal / tripod contact points with surface normals directly on the object surface (point cloud or sim mesh), then optimizes the 6-DOF `*_base` wrist pose + 6 active Ability Hand DOFs (enforcing $q_2 = 1.05851325 \cdot q_1$, joint limits, `desk_top` clearance, and non-penetration) to place the distal palmar touch sites onto the target contacts.
   * **`graspqp` *(Production Optimization-Based — Colab/GPU)*:** Differentiable QP-based force-closure / wrench-space optimizer with native PSYONIC Ability Hand kinematics and mimic-joint support. Optimizes both wrist pose and per-finger contact forces for physical stability.
   * **`dro_grasp` / `graspgraphnet` *(Production Learned — Colab/GPU)*:** Learned cross-embodiment dexterous grasp generators predicting wrist + per-finger joint configurations directly from point clouds.
   * **`obb_multi_grasp` *(Deprecated Legacy Stub)*:** Retained only for contract unit tests. Do **not** use OBB, eigenposes, or preset synergies for Gate 1 or demo collection—they fail to align individual Ability Hand digits reliably.
   * *Startup Compatibility Check:* Registry raises a `ConfigError` if a mesh-requiring grasp backend (`graspqp`) is paired with a point-cloud-only perception backend without meshing enabled (unless `use_gt_sim_mesh=True` is explicitly set for Gate 1 validation).
3. **`BaseMotionPlanner`**:
   * `mink_bimanual` / `jacobian_ik` (local CPU)
   * `curobo_bimanual` (Colab/prod GPU — primary production planner)
4. **`BaseHandController`**:
   * `fsr_caging_controller` (tracks optimizer-supplied `q_pregrasp_hand` $\rightarrow$ `q_contact_hand`, gates on opposing-digit FSR contact, and applies post-contact squeeze offset)
5. **`BaseEpisodeRecorder`**:
   * `lerobot_recorder` (20 Hz synchronized Parquet/MP4)
6. **`BaseHighLevelPlanner`**:
   * `static_sequencer` (Phases 0–3)
   * `vlm_planner_stub` (Phase 4 placeholder)

### 3.2 Hand-Specific `GraspCandidate` Contract (`src/common/contracts.py`)
To support both optimization-based (`local_contact_opt`, `graspqp`) and learned (`dro_grasp`, `graspgraphnet`) hand-specific solvers without preset synergies, every `GraspCandidate` must output:
* `wrist_pose_world`: 7D pose `[x, y, z, qw, qx, qy, qz]` of `*_base`.
* `q_pregrasp_hand`: 6D array of active Ability Hand pre-grasp joint angles (fingers opened slightly along contact normals; `thumb_q1` pre-positioned for opposition).
* `q_contact_hand`: 6D array of active Ability Hand target contact joint angles (strictly within `ctrlrange`, mimic-consistent).
* `contact_points_world`: Optional `(K, 3)` target contact points for distal links (used for diagnostics and visualization).
* `quality_score`: Scalar wrench/force-closure or model confidence score for ranking candidates before IK filtering.

---

## 4. Pipeline Variants, Datasets & Model-Specific Caveats

### 4.1 Swappable Pipeline Variants

| Variant | Perception | Grasp Generator | Method Type | Needs Watertight Mesh? | Target Environment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **V0 (Local Hand-Specific Opt)** | `cpu_pointcloud` (depth crop + normals) or GT sim mesh | `local_contact_opt` (Ability Hand fingertip-contact + IK optimizer) | **Optimization-Based** | No (works on cloud or mesh) | Local PC (CPU / 1050 Ti) |
| **V1 (Learned Dexterous)** | Grounded-SAM 2 + AdaPoinTr | `dro_grasp` or `graspgraphnet` | **Learned (Point Cloud)** | No | Colab / Prod GPU |
| **V2 (Full QP Optimizer)** | Grounded-SAM 2 + AdaPoinTr + Open3D Poisson | `graspqp` (native Ability Hand config) | **Optimization-Based (QP)** | **Yes** | Colab / Prod GPU |
| **V3 (Single-View Mesh + QP)** | Grounded-SAM 2 + TripoSR + ICP scale/align | `graspqp` | **Optimization-Based (QP)** | **Yes** | Colab / Prod GPU |

### 4.2 Datasets & Evaluation Benchmarks
* **Object Assets for Sim Diversity:** YCB Object Set and Google Scanned Objects (GSO) for scaling beyond the 3 primitive items (`item_box`, `item_bottle`, `item_pouch`).
* **Dexterous Grasp Benchmarking:** `DexGraspNet` / `DexGraspBench` (for evaluating grasp stability under gravity) and `GraspQP` native Ability Hand configs.
* **Demo Recording Format (ACT / Diffusion / VLA):** **LeRobot v2 format** (Parquet state/action tables + MP4 video frames at **20 Hz**):
  * `observation.image.d455`: `480x640x3` RGB frame.
  * `observation.state`: **29-DOF** `[7 left_arm, 7 right_arm, 6 left_hand, 6 right_hand, 2 head, 1 desk]`.
  * `observation.tactile`: **10-dim** `[5 left_fsr, 5 right_fsr]` in Newtons.
  * `action`: **29-DOF** target joint positions at the next timestep.
  * `task`: Natural-language subtask string (e.g., `"pick up the red cylinder and place it in the carton"`).

### 4.3 Critical Model & Optimization Caveats
* **Why OBB, Eigenposes & Preset Synergies Are Retired:** OBB treats the hand as a parallel-jaw clamp, and low-dimensional eigenposes/synergies fail to respect the Ability Hand's specific thumb-opposition kinematics (`thumb_q1` $\in [-1.74, 0]$) and `*_palm` offset (`0, 0.02, 0.085`). All production and Gate 1 grasps must solve directly for the 6 active Ability Hand DOFs against actual object geometry.
* **Ability Hand Mimic Joints:** All optimization-based and learned grasp generators must enforce $q_2 = 1.05851325 \cdot q_1$ on index, middle, ring, and pinky fingers when computing forward kinematics of the distal touch sites.
* **AdaPoinTr:** Expects canonicalized, unit-sphere-normalized point clouds. Always store `(centroid, scale)` before inference and un-normalize back to world frame afterward.
* **Open3D Poisson Meshing:** AdaPoinTr outputs raw `(x, y, z)` without normals. Always run `estimate_normals()` followed by `orient_normals_consistent_tangent_plane()` before Poisson reconstruction.
* **TripoSR:** Takes RGB only (no depth). Must scale and align the output mesh to the D455 depth cloud via bounding-box scaling + ICP.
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
    GRASP_OPT_NO_CONVERGENCE = "GRASP_OPT_NO_CONVERGENCE"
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
| `GRASP_OPT_NO_CONVERGENCE` | Hand-specific contact optimizer (`local_contact_opt` or `graspqp`) fails to find a collision-free, force-closure contact set. | 1. Re-seed optimizer with rotated wrist initializations (8 yaw angles around object `+Z`).<br>2. Relax finger count from 5-finger power grasp to 3-finger tripod (`thumb + index + middle`) or 2-finger pinch (`thumb + index`).<br>3. If `desk_top` clearance blocks all seeds, trigger dynamic `desk_height` adjustment. | 3 |
| `GRASP_FALSE_POSITIVE_FSR` | Single fingertip brushes object and trips `0.5 N` without opposing digit contact. | 1. Gate grasp completion strictly on **`thumb_fsr > 0.5 N` AND at least one of `{index, middle, ring}_fsr > 0.5 N`**.<br>2. Apply a **`+0.18 rad` post-contact squeeze offset** (clamped to `ctrlrange`) to build normal force.<br>3. If opposing contact fails to trigger, open hand, retract `0.08 m`, re-solve `local_contact_opt` / `graspqp` with tighter palm clearance, and retry. | 2 |
| `PLANNING_COLLISION` | Low-profile object (`item_box`, `5 cm` tall) triggers desk or object collision during final approach. | 1. Enforce strict collision checking only to **`PRE_GRASP` (`+0.08 m` along approach vector)**.<br>2. Switch to a **contact-aware linear Cartesian approach** that masks target-object collisions and uses a `0.005 m` fingertip-to-desk margin.<br>3. If still blocked, try next highest-scoring `GraspCandidate`. | 3 |
| `PLANNING_IK_FAILED` | Single rigid wrist pose is unreachable for sideways-mounted `openarm_*_link0`. | 1. Iterate through the top-$K$ ranked `GraspCandidate`s from `local_contact_opt` / `graspqp` (which span multiple approach yaws).<br>2. If all candidates fail IK for a reachable `(x, y)`, trigger collision-safe dynamic `desk_height` adjustment (`RetractArms` $\rightarrow$ `MoveDesk` $\rightarrow$ `RePerceive`). | 2 |
| `PLACE_UNREACHABLE` | Right arm (`y = -0.1027`) cannot reach `carton` at `y = +0.18` across the midline. | 1. Trigger **Bimanual Desk-Staging Relay**: Right arm places object at neutral center `(0.22, 0.0, desk_z)` $\rightarrow$ retracts to home (mutex `< 0.05 rad`) $\rightarrow$ Left arm picks from center $\rightarrow$ places into `carton`. | 1 |
| `GRASP_LIFT_SLIP` | Object slips out of fingers during the `0.08 m` lift verification. | 1. Open hand at safe height, return arm to home, run `RePerceive()` to get updated object pose.<br>2. Re-run grasp optimizer with increased normal-force weight / squeeze offset (`+0.22 rad`). | 2 |

### 5.3 Predicted Future Failure Cases & Deterministic Recoveries

| Failure Code | Likely Root Cause | Detection Signal | Preventive Guard & Deterministic Recovery | Retry Budget |
| :--- | :--- | :--- | :--- | :---: |
| `TRANSPORT_IN_HAND_SLIP` | Insufficient torsional friction or excessive wrist acceleration spins object out of fingers. | Object Z drops more than `0.02 m` relative to `*_palm`, OR opposing FSRs drop below `0.3 N` during transport. | **Prevent:** Maintain `condim="4"` on fingertips and items; cap transport joint velocity.<br>**Recover:** Abort transport, open hand at safe clearance, retract arm, re-perceive, and retry grasp. | 2 |
| `GRASP_THIN_OBJECT_FAIL` | `item_pouch` (`0.024 m` thick) causes top-down fingertips to hit `desk_top` or slide over top face. | Thumb + finger FSRs trip from desk contact, OR `obj_z` stays below `desk_z + 0.03 m` after lift. | **Recover:** Re-run optimizer in **2-finger tilted pinch mode** (`thumb + index`, wrist tilted `20–30 deg`, palm raised `0.02 m`) or slide-to-edge strategy. If exhausted, log failure and advance subtask. | 2 |
| `ENV_DISTURBED_CARTON` | `carton` has `<freejoint>` and light `0.05 kg` walls (`0.15 m` tall); low place trajectory tips it. | Carton up-vector tilts more than `15 deg` from world `+Z`, OR carton XY shifts more than `0.04 m`. | **Prevent:** Route to mandatory via-point at `carton_z + 0.22 m` above carton center before descending to `carton_z + 0.12 m` to release.<br>**Recover:** Abort episode, discard recording, and reset scene. | 0 (Reset) |
| `PERCEPTION_MASK_INVALID` | Grounded-SAM 2 matches reflection/arm or returns empty mask due to occlusion. | Mask area under `150 px` or over `40%` of frame, OR centroid outside desk bounds (`x` not in `[-0.15, 0.65]`). | **Recover:** Pan `head_pan` by `+/-0.25 rad` and re-run Grounded-SAM 2. If still invalid, fall back to CPU Open3D table-plane clustering + color filter. | 2 |
| `PERCEPTION_COMPLETION_ANOMALY` | AdaPoinTr canonicalization shifts centroid or hallucinates floating/under-desk backside. | Completed cloud Z-extent exceeds raw D455 partial cloud by more than `2.0x`, OR over `15%` of points fall below `desk_z`. | **Recover:** Clip points to `z >= desk_z + 0.002 m` and re-check aspect ratio. If still anomalous, bypass AdaPoinTr and run `local_contact_opt` on the raw D455 cloud. | 1 |
| `PLANNING_START_IN_COLLISION` | Fingertips touch caged object; cuRobo sphere activation distance (`~0.03 m`) flags start state in collision. | cuRobo returns `START_CONFIG_IN_COLLISION` when planning lift or transport. | **Recover:** Disable target object in cuRobo world (`enable_obstacle(target, False)`), attach it as a bounding sphere to `*_palm`, and run a `0.05 m` linear Cartesian lift before invoking cuRobo. | 1 |
| `BIMANUAL_MIDLINE_CONFLICT` | Right arm has not fully cleared `(0.22, 0.0)` before left arm starts reaching. | Minimum link-to-link distance between `openarm_left_*` and `openarm_right_*` drops below `0.05 m`. | **Prevent:** Enforce BT mutex: `RightArmRetractHome` must reach joint tolerance (`< 0.05 rad`) before `LeftArmPickStaged` starts.<br>**Recover:** Halt both arms, retract arm with higher clearance first, then resume. | 1 |
| `DESK_MOVE_DISTURBED_OBJECT` | High-gain `desk_height` step jolts top-heavy `item_bottle`. | Bottle tilt more than `20 deg` after desk move, OR any object XY shifts more than `0.02 m`. | **Prevent:** Ramp `desk_height` smoothly at `<= 0.05 m/s` while both arms are parked at least `0.25 m` above `max(old_z, new_z)`.<br>**Recover:** Mandatory `RePerceive()` after every desk move. | 1 |
| `POLICY_STALL_OR_OSCILLATION` | Demos included idle perception pauses, or policy oscillates between grasp modes. | End-effector displacement under `0.01 m` for `2.0 s` while subtask is incomplete. | **Prevent:** Start LeRobot recording only after perception and planning finish.<br>**Recover (DAgger):** Trigger automatic modular expert takeover from current state; log only expert recovery transitions. | 1 (Takeover) |
| `BID_STALE_CHUNK_DRIFT` | BiD backward coherence weight is too high, clinging to a stale chunk after slip/shift. | Action-chunk variance spikes, OR FSR contact drops while lifting empty hand. | **Recover:** Decay BiD backward coherence weight to `0.0` immediately on FSR contact loss or `> 0.015 m` visual centroid shift. | Continuous |
| `RUNTIME_GPU_OOM_OR_TIMEOUT` | Long Colab demo generation or ACT training hits VRAM limits or session disconnects. | `torch.cuda.OutOfMemoryError` or Colab runtime disconnect. | **Prevent:** Checkpoint LeRobot Parquet/MP4 shards and weights to Google Drive every 10 episodes / 5 epochs; call `torch.cuda.empty_cache()` between subtasks. | Auto-Resume |

---

## 6. Active Perception, Dynamic Desk, DAgger & BiD

* **Active Pan-Tilt Perception:** Multi-view scan (`head_pan` sweep) or active Look-At per subtask using live MuJoCo camera extrinsics. Log `head_pan` and `head_tilt` in the 29-DOF state/action vectors.
* **Collision-Safe Dynamic Desk (`desk_height`):** Triggered only when IK/clearance fails. Sequence: `RetractArmsAbove(max(old_z, new_z) + 0.25 m)` $\rightarrow$ `RampDesk(<= 0.05 m/s)` $\rightarrow$ `UpdatePlannerWorld(desk_z)` $\rightarrow$ `RePerceive()`.
* **Event-Driven Adaptive Expert:** Re-perceives and replans at every subtask boundary and on failure triggers (`> 1.5 cm` object shift, grasp miss, lift slip, or collision block).
* **Automated DAgger (HG-DAgger in Sim):** Roll out trained ACT / Diffusion Policy; automatically trigger modular expert takeover on near-collision (`< 1.5 cm`), stall (`< 1 cm` over `2.0 s`), FSR grasp failure, or high BiD chunk variance. Record **only expert recovery transitions** and fine-tune on `Base Demos + DAgger Recoveries`.
* **BiD (Bidirectional Decoding) at Inference:** Sample $N$ candidate action chunks (e.g., $N = 16$) at each short replanning horizon $k$; score by **Backward Coherence** (smoothness against previous chunk tail) + **Forward Contrast** (reactivity of strong checkpoint vs. early/weak checkpoint).

---

## 7. Phased Testing Gates (Strict Pass/Fail Criteria)

**Hard Rule:** Do not advance to the next gate or record imitation-learning demos until the current gate passes with measured numbers.

* **Gate 0 (Local Plumbing & Contracts — PASSED):** Cleaned XML (8 mimic constraints, 10 touch sensors, `condim="4"`), `1.4 mm` empty-desk depth error, `pytest` unit tests passing for sim, perception, grasp contracts, planner, and recorder.
* **Gate 1 (Local Hand-Specific Lift & Place — CURRENT BLOCKER):**
  * **Grasp Solver:** `local_contact_opt` (no OBB/synergies).
  * **True Lift:** `obj_z_after_lift - obj_z_start >= 0.08 m` held for `1.0 s` with opposing FSRs (`thumb > 0.5 N` + at least one finger `> 0.5 N`).
  * **True Place:** Object lands inside `carton` bounds (`x in [0.13, 0.43]`, `y in [0.07, 0.29]`, `z < 1.15`) via bimanual desk-staging relay without tipping `carton`.
  * **Pass Threshold:** $\ge 7/10$ consecutive local runs succeed on `item_box` and `item_bottle`.
* **Gate 2 (Colab Full-Scene Modular Expert & Demo Collection):**
  * Full headless MuJoCo (`MUJOCO_GL=egl`) + Grounded-SAM 2 + AdaPoinTr + **`graspqp` / `dro_grasp`** + **`curobo_bimanual`**.
  * **Pass Threshold:** $\ge 70\%$ end-to-end multi-subtask pack success across randomized tabletop spawns; collect 50–100 clean LeRobot v2 episodes (zero idle pauses, zero failed lifts).
* **Gate 3 (Closed-Loop Policy, DAgger & BiD):**
  * Train ACT / Diffusion Policy on Gate 2 demos, run 2–3 rounds of Automated DAgger, and evaluate with BiD inference.
  * **Pass Threshold:** Closed-loop policy achieves $\ge 75\%$ multi-step pack success on held-out randomized spawns.
* **Gate 4 (Phase 4 — Future System 2 VLM Integration):**
  * Connect `gemini-3.8-flash` API or Qwen-VL to `BaseHighLevelPlanner` to generate dynamic `Subtask` queues from natural language + `d455` RGB.