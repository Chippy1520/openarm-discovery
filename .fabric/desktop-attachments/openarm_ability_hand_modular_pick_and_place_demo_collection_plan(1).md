# Bimanual OpenArm + PSYONIC Ability Hand (`rabot_openarm_rig`): Swappable Modular Action Model, DAgger, BiD & Future VLM Architecture

---

## 0. End-Goal Architecture: System 2 (VLM) + System 1 (Action Model)

The long-term goal of this project is a **hierarchical two-tier robot brain** designed for **high-end GPU production hardware** (e.g., RTX 4090 / L40S / A6000 / A100):

* **System 2 — High-Level VLM Task Planner *(Phase 4 — END GOAL, DO NOT IMPLEMENT YET)*:**
  A vision-language planner (**`gemini-3.8-flash` API** or low-parameter **Qwen-VL**) that observes the `d455` scene image and a user's natural-language goal (e.g., *"pack the red cylinder first, then the blue cube"*), reasons about task order and obstacles, and outputs a structured JSON queue of `Subtask` commands.
* **System 1 — Low-Level Action Model *(Phases 0–3 — BUILD THIS NOW)*:**
  The complete, best-in-class action stack detailed below: **29-DOF bimanual MuJoCo environment**, **swappable modular expert** (active pan-tilt perception + collision-safe dynamic desk + offline & learned dexterous grasp evaluation + **cuRobo** motion planning + adaptive Behavior Tree), **LeRobot demo collector**, **ACT / Diffusion Policy**, **Automated DAgger**, and **BiD (Bidirectional Decoding)** inference.

> **Design Rule for Subagents:** Do **not** implement the VLM API or Qwen-VL weights during Phases 0–3. Preserve the exact `Subtask` and `ExecutionReport` contracts in `src/common/contracts.py` so Phase 4 plugs directly into `TaskSequencer` with zero refactoring.

---

## 1. Production Target vs. Development Workflow (GTX 1050 Ti + Full-Scene Colab)

**Architecture Principle:** Never downgrade the core architecture for the GTX 1050 Ti. Build the **best-in-class stack** for production hardware. During development, split work cleanly between your local PC and **self-contained, full-scene Google Colab runs**—with **zero back-and-forth network streaming** between your PC and Colab.

### Development Split (No PC $\leftrightarrow$ Colab Streaming)

| Environment | What Runs Here During Development | Why? |
| :--- | :--- | :--- |
| **Local PC (GTX 1050 Ti, 4 GB VRAM, CPU)** | • Interactive MuJoCo viewer (`mujoco.viewer`)<br>• XML, `<touch>` sensor, & `d455` camera debugging<br>• Code editing, Git, unit tests (`pytest`)<br>• Fast local smoke tests using **CPU-only plugins** (`open3d_cluster` + `obb_presets` + `mink_bimanual`) | Gives instant visual feedback on your rig, BT state machine, active pan-tilt, and desk-height logic without waiting for Colab. |
| **Google Colab (T4 16 GB / L4 24 GB / A100 — Headless Full-Scene)** | • **Entire MuJoCo scene (`MUJOCO_GL=egl`)** + **cuRobo** + **Grounded-SAM 2** + **AdaPoinTr** + **GraspQP / DRO-Grasp / GraspGraphNet** + **BT** + **LeRobot Recorder**<br>• **ACT / Diffusion Policy Training**<br>• **Automated DAgger** & **BiD Inference** | Everything runs in one GPU runtime in RAM—**zero network latency or PC $\leftrightarrow$ Colab data transfer per step**. |

### Local $\leftrightarrow$ Colab Sync Workflow
1. **Code:** Develop and unit-test locally $\rightarrow$ `git push` $\rightarrow$ `git pull` in Colab.
2. **Full-Scene Execution in Colab:** Run headless episodes, grasp benchmarks, demo collection, or DAgger rollouts directly inside Colab with `MUJOCO_GL=egl` (renders `d455` RGB-D on the Colab GPU without a display).
3. **Artifacts:** Save recorded LeRobot datasets (Parquet + MP4), MP4 rollout videos, benchmark CSVs, and policy checkpoints directly to **Google Drive** or **Hugging Face Hub**. Inspect rollout videos locally on your PC.
4. **Production Deployment:** When moving to your target high-end GPU workstation, run the exact same `prod_*.yaml` configs locally with zero code changes.

---

## 2. Exact Rig Specification (`rabot_openarm_rig`) & 6 Golden Rules

### Target Hardware / MuJoCo Model
* **Robot Rig:** Dual 7-DOF OpenArm manipulators on a central column (`rig_base`), dual 6-active-DOF PSYONIC Ability Hands (`left_base`, `right_base`), a 2-DOF pan-tilt head carrying a single RealSense D455 (`d455`), and a 1-DOF adjustable-height desk (`desk_top`).
* **Total Actuated State Space (29 DOFs):**
  * **Left Arm (7):** `openarm_left_joint1` … `openarm_left_joint7`
  * **Right Arm (7):** `openarm_right_joint1` … `openarm_right_joint7`
  * **Left Ability Hand (6 active + 4 mimic):** `left_index_q1`, `left_middle_q1`, `left_ring_q1`, `left_pinky_q1`, `left_thumb_q1`, `left_thumb_q2`
  * **Right Ability Hand (6 active + 4 mimic):** `right_index_q1`, `right_middle_q1`, `right_ring_q1`, `right_pinky_q1`, `right_thumb_q1`, `right_thumb_q2`
  * **Pan-Tilt Head (2):** `head_pan` (`[-1.29154, +1.29154]` rad), `head_tilt` (`[-0.925025, +0.314159]` rad)
  * **Adjustable Desk (1):** `desk_height` (`[0.619, 1.26]` m, default `ref="1.0500"`)
* **Exact Spatial Layout (World Frame):**
  * `openarm_left_link0`: `pos="(-0.245, +0.1027, 1.554)"`, `quat="(0.707105, -0.707108, 0, 0)"` — primary workspace $y > 0$.
  * `openarm_right_link0`: `pos="(-0.245, -0.1027, 1.554)"`, `quat="(0.707105, +0.707108, 0, 0)"` — primary workspace $y < 0$.
  * `d455` Camera (at neutral `head_pan=0, head_tilt=0`): `pos≈(-0.1455, 0.0, 1.8865)`, `fovy="65"`, `xyaxes="0 -1 0 0 0 1"`. Distance to desk center `(0.25, 0, 1.05)` is $\approx 0.925\text{ m}$ (well beyond the D455's $0.52\text{ m}$ near-limit).
  * `desk_top`: Center `(0.25, 0.0, desk_height)`, surface extents $x \in [-0.15, +0.65]$, $y \in [-0.70, +0.70]$, slab half-thickness $0.0125\text{ m}$.
  * **Default Scene Objects:** `carton` at `(0.280, +0.180, 1.0521)` (left), `item_box` at `(0.110, -0.170, 1.0760)`, `item_bottle` at `(0.230, -0.070, 1.1410)`, `item_pouch` at `(0.350, -0.200, 1.0630)` (right).

### 6 Golden Rules
1. **Active Capture Before Moving:** Park both arms clear of the `d455` FOV before scanning, then actively pan/tilt `head_pan` and `head_tilt` to center the target object (or sweep 2–3 views for multi-view fusion).
2. **Collision-Safe Desk Adjustments:** Never move `desk_height` while either arm is inside the desk's swept volume. Retract arms above $\max(z_{\text{cur}}, z_{\text{target}}) + 0.25\text{ m}$, ramp `desk_height` smoothly, update cuRobo/Mink collision bounds, and re-perceive.
3. **Deterministic Motion Only:** Use **cuRobo** (primary) or **Mink** (local dev fallback) + straight-line Cartesian approaches. Never use random sampling planners (like default OMPL) for demo generation.
4. **Never Record Thinking Time:** Start the episode recorder *after* perception and grasp generation finish (right as the active arm/head/desk begins moving). Pause during inter-subtask thinking and stop immediately after `RELEASE`.
5. **Always Close on Tactile (FSRs):** Command the active Ability Hand's 6 motors slightly *past* the predicted contact angles and stop each finger individually when its MuJoCo `<touch>` sensor crosses a force threshold.
6. **Respect Coupled Joints & Live Extrinsics:** Never hardcode camera pose or table height—read `data.cam_xpos`/`data.cam_xmat` and `desk_top` $Z$ live every capture. Only command the 6 active DOFs per hand; let `<equality>` mimic constraints drive `*_q2`.

---

## 3. Immediate XML Fixes Required in `rabot_openarm_rig`

Apply these three edits to your MJCF file locally on your PC before launching Subagent 1:

1. **Delete the duplicate `<equality>` block:** Remove the first unnamed `<equality>` block right after `</worldbody>` and keep only the second named block (`left_index_mimic` … `right_pinky_mimic` with `solref="0.005 1"`).
2. **Add `<site>` touch pads + `<sensor>` block for both Ability Hands:** Add palmar fingertip `<site>` pads inside `left_{index,middle,ring,pinky,thumb}_L2` and `right_{index,middle,ring,pinky,thumb}_L2` (10 total) and attach `<touch>` sensors inside `<sensor>`.
3. **Verify `head_tilt` sign convention:** Open the XML in the local MuJoCo viewer, confirm which sign pitches `d455` downward toward `(0.25, 0, 1.05)`, and lock `HEAD_TILT_LOOK_DESK` in `src/common/config.py`.

---

## 4. Swappable Modular Plugin Architecture

### A. Repository Layout
```text
rabot_modular_pick_place/
├── assets/                                  # STL meshes + cleaned rabot_openarm_rig.xml
├── configs/
│   ├── dev_local_1050ti.yaml                # Local PC smoke test: open3d_cluster + obb_presets + mink
│   ├── prod_learned_curobo.yaml             # Production/Colab: sam2_adapointr + graspgraphnet + curobo
│   ├── prod_offline_graspqp.yaml            # Production/Colab: sam2_adapointr_poisson + graspqp + curobo
│   └── dagger_bid_eval.yaml                 # Production/Colab: Diffusion/ACT + BiD + DAgger takeover
├── colab_notebooks/
│   ├── 01_full_scene_grasp_benchmark.ipynb  # Runs MuJoCo (EGL) + Perception + Grasp + cuRobo in Colab
│   ├── 02_full_scene_demo_collection.ipynb  # Runs headless modular expert -> saves LeRobot to Drive/HF
│   └── 03_train_policy_dagger_bid.ipynb     # Trains ACT/DP + runs headless DAgger & BiD eval in Colab
├── src/
│   ├── common/
│   │   ├── contracts.py                     # All dataclasses + FailureCode enum
│   │   ├── interfaces.py                    # Abstract Base Classes (ABCs) for all swappable modules
│   │   ├── registry.py                      # @register_plugin decorator + compatibility checker
│   │   └── config.py                        # Joint names, limits, workspace bounds, thresholds
│   ├── sim/
│   │   ├── rabot_env.py                     # RabotSimEnv (MuJoCo + live D455 RGB-D + 10 FSRs + desk)
│   │   └── active_camera.py                 # Pan-tilt Look-At IK + multi-view point cloud fusion
│   ├── perception/
│   │   ├── open3d_cluster.py                # Local CPU baseline (table crop + clustering)
│   │   ├── sam2_adapointr.py                # Grounded-SAM 2 + AdaPoinTr (point cloud output)
│   │   ├── sam2_adapointr_poisson.py        # + Open3D normal orientation & Poisson mesh
│   │   └── sam2_triposr_icp.py              # Grounded-SAM 2 + TripoSR + ICP scale/pose alignment
│   ├── grasp/
│   │   ├── obb_presets.py                   # Local CPU baseline (OBB -> Pinch/Tripod/Power)
│   │   ├── graspqp_backend.py               # Offline QP optimizer (native Ability Hand)
│   │   ├── dro_grasp_backend.py             # Learned D(R,O) Grasp
│   │   └── graspgraphnet_backend.py         # Learned GraspGraphNet
│   ├── planning/
│   │   ├── curobo_bimanual.py               # Primary GPU motion planner + batch IK (Colab / Prod)
│   │   ├── mink_bimanual.py                 # Local CPU QP IK fallback (1050 Ti dev)
│   │   └── arm_router.py                    # Left/Right arm selection + dual-arm clearance
│   ├── orchestrator/
│   │   ├── task_sequencer.py                # Multi-step Subtask queue (future System 2 hook)
│   │   ├── behavior_tree.py                 # Adaptive BT (active cam, dynamic desk, FSRs, recovery)
│   │   └── expert_runner.py                 # Top-level modular expert runner
│   ├── data/
│   │   ├── lerobot_recorder.py              # 20 Hz Parquet + MP4 recorder (29-DOF)
│   │   └── benchmark_logger.py              # Grasp & episode metrics CSV/JSON logger
│   ├── learning/
│   │   ├── dagger_monitor.py                # Automated safety/stall/FSR takeover monitor
│   │   ├── bid_decoder.py                   # BiD (Bidirectional Decoding) inference wrapper
│   │   └── policy_runner.py                 # Runs ACT/Diffusion Policy + BiD + DAgger loop
│   └── vlm/
│       └── planner_stub.py                  # Phase 4 BaseHighLevelPlanner stub (NOT implemented)
└── tests/
    ├── test_sim.py
    ├── test_perception.py
    ├── test_grasp.py
    ├── test_planning.py
    └── test_end_to_end_local.py
```

### B. Swappable Abstract Interfaces (`src/common/interfaces.py`)
Every plugin inherits from one of these ABCs and registers itself with `@register_plugin(category, name)`:

1. `BasePerceptionBackend`:
   * `requires_mesh: bool = False` / `outputs_mesh: bool = False`
   * `perceive(frames: List[RGBDFrame], prompt: str, desk_z: float) -> PerceptionOutput`
2. `BaseGraspBackend`:
   * `requires_mesh: bool` (`True` for GraspQP/BODex, `False` for DRO-Grasp/GraspGraphNet/OBB)
   * `generate(perception: PerceptionOutput, arm_side: str, num_candidates: int = 32) -> List[GraspCandidate]`
3. `BaseMotionPlanner`:
   * `update_world(desk_z: float, obstacle_boxes: List[BoxObstacle]) -> None`
   * `filter_ik_batch(candidates: List[GraspCandidate], q_current: np.ndarray) -> List[Tuple[GraspCandidate, np.ndarray]]`
   * `plan_to_pose(arm_side: str, T_world_wrist: np.ndarray, q_current: np.ndarray, linear: bool = False) -> MotionPlan`
4. `BaseEpisodeRecorder`:
   * `start_episode(task_text: str, metadata: dict) -> None`
   * `record_step(obs: Observation29DOF, action: np.ndarray) -> None`
   * `finish_episode(success: bool, failure_code: FailureCode) -> None`
5. `BaseActionDecoder` (for Policy Inference):
   * `select_action_chunk(obs_history, weak_policy, strong_policy, prev_chunk) -> np.ndarray`
6. `BaseHighLevelPlanner` *(Phase 4 Stub Only)*:
   * `plan_subtasks(rgb: np.ndarray, user_goal: str, last_report: Optional[ExecutionReport]) -> List[Subtask]`

### C. Startup Compatibility Check (`src/common/registry.py`)
Before an episode starts, the factory asserts:
```python
if grasp_backend.requires_mesh and not perception_backend.outputs_mesh:
    raise ConfigMismatchError(
        f"{grasp_backend.name} requires a watertight mesh, "
        f"but {perception_backend.name} only outputs a point cloud."
    )
```

---

## 5. Pipeline Variants & Model-Specific Caveats

### Variant Matrix

| Variant | Perception | Grasp Generator | Planner | Where to Run |
| :--- | :--- | :--- | :--- | :--- |
| **A (Prod Learned)** | `sam2_adapointr` | `graspgraphnet` or `dro_grasp` | `curobo_bimanual` | Colab / Prod GPU |
| **B1 (Prod Offline — Point Cloud $\rightarrow$ Mesh)** | `sam2_adapointr_poisson` | `graspqp` | `curobo_bimanual` | Colab / Prod GPU |
| **B2 (Prod Offline — RGB $\rightarrow$ Mesh)** | `sam2_triposr_icp` | `graspqp` | `curobo_bimanual` | Colab / Prod GPU |
| **C (Local 1050 Ti Dev Baseline)** | `open3d_cluster` | `obb_presets` | `mink_bimanual` | Local GTX 1050 Ti |

### Critical Model-Specific Caveats (Read Before Coding)
1. **AdaPoinTr Normalization & Domain Shift:**
   * Expects a centered, unit-sphere-normalized partial point cloud (`2048` points).
   * **Mandatory steps:** Crop points above `desk_z + 0.005` $\rightarrow$ compute centroid $\mu$ and max radius $r$ $\rightarrow$ normalize $P_{\text{norm}} = (P - \mu)/r$ $\rightarrow$ run AdaPoinTr $\rightarrow$ un-normalize $P_{\text{full}} = P_{\text{out}} \cdot r + \mu$.
   * Clamp any hallucinated points below `desk_z` so the object doesn't penetrate the desk.
2. **Open3D Poisson Meshing (`sam2_adapointr_poisson`):**
   * AdaPoinTr outputs raw `(x, y, z)` without normals. You **must** run `pcd.estimate_normals()` followed by `pcd.orient_normals_consistent_tangent_plane(k=15)` before `create_from_point_cloud_poisson(depth=8)`.
   * Trim low-density vertices (bottom 5–10% density quantile) to remove ballooning artifacts.
3. **TripoSR (`sam2_triposr_icp`):**
   * Takes **RGB only** (no depth). Output mesh has arbitrary scale and canonical orientation.
   * **Mandatory steps:** Scale the mesh bounding box to match the D455 partial cloud's visible extent, then run Open3D global registration (FPFH + RANSAC) + point-to-plane ICP to align it to the D455 depth points.
4. **GraspQP (Offline Optimizer):**
   * Natively bundles the PSYONIC Ability Hand config. Ensure the left/right hand mirror convention matches `left_base` and `right_base` in `rabot_openarm_rig.xml`.
   * Output grasps are in the **object frame**—multiply by `T_world_obj` before passing to cuRobo.
5. **DRO-Grasp / GraspGraphNet (Learned Generators):**
   * Must enforce the Ability Hand's 4 coupled finger mimic joints (`q2 = 1.05851325 * q1`). Never pass independent `q2` commands to MuJoCo.
6. **cuRobo Bimanual Setup:**
   * Approximate `openarm_left_link0..7`, `openarm_right_link0..7`, `left_base`, `right_base`, and `rig_base` with collision spheres in `configs/curobo_rabot.yml`.
   * Update the `desk_top` box obstacle's Z-center to `desk_z - 0.0125` every time `desk_height` changes.
7. **MuJoCo Headless Rendering in Colab:**
   * Always set `export MUJOCO_GL=egl` **before** importing `mujoco` in Colab notebooks. Verify `renderer.render()` returns non-black RGB and valid metric depth.
8. **MuJoCo Camera Axis Convention:**
   * MuJoCo cameras look down **`-Z`** with **`+Y` up** (`+X` right). OpenCV/RealSense looks down **`+Z`** with **`+Y` down**. Apply `R_mj_to_cv = diag(1, -1, -1)` when unprojecting depth pixels to world coordinates.

---

## 6. Active Perception, Dynamic Desk, Adaptive Expert, DAgger & BiD

### A. Multi-Step Task Sequencer (`src/orchestrator/task_sequencer.py`)
* Accepts an ordered list of `Subtask(id, object_prompt, destination_prompt, preferred_arm="auto")`.
* Example: `[Subtask("1", "red cylinder", "carton"), Subtask("2", "blue cube", "carton")]`.
* Executes each subtask sequentially through the Adaptive BT and emits an `ExecutionReport` per subtask (which Phase 4's VLM will consume).

### B. Active Pan-Tilt Camera (`src/sim/active_camera.py`)
* **Multi-View Scan:** Sweeps `head_pan` across `[-0.30, 0.0, +0.30]` rad at `head_tilt = HEAD_TILT_LOOK_DESK`, unprojects each view using live `data.cam_xpos`/`data.cam_xmat`, and fuses them into one world-frame cloud (reduces backside occlusion before AdaPoinTr).
* **Active Look-At:** Once the target object's centroid is detected, pans/tilts `d455_optical` directly at the object for a centered high-res crop before grasp generation.

### C. Collision-Safe Dynamic Desk Adjustment
Triggered automatically if cuRobo/Mink IK fails on all grasp candidates for a reachable `(x, y)` due to wrist clearance or shoulder limits:
1. `RetractArms`: Move both arms to safe height `z >= max(desk_z_cur, desk_z_target) + 0.25 m`.
2. `RampDesk`: Smoothly interpolate `desk_height` at $\le 0.10\text{ m/s}$ so objects on the desk do not bounce or tip.
3. `UpdatePlannerWorld`: Shift the `desk_top` collision box in cuRobo/Mink to the new `desk_z`.
4. `RePerceive`: Re-capture the scene at the new height.

### D. Event-Driven Adaptive Modular Expert
No slow 20 Hz continuous replanning—replan **only** on milestones and events:
* **Milestone Replan:** At every subtask transition.
* **Event Replan:** Mid-subtask if (1) target centroid shifted $> 1.5\text{ cm}$ at pre-grasp check, (2) fingers close past target without hitting FSR threshold, or (3) FSR force drops to $0\text{ N}$ during lift.

### E. Automated DAgger (Intervention-Based)
1. Roll out the trained **ACT** or **Diffusion Policy** in headless Colab MuJoCo.
2. `dagger_monitor.py` watches 4 automatic takeover triggers:
   * **Collision Risk:** Minimum distance to `rig_base`, `desk_top`, or the other arm $< 1.5\text{ cm}$.
   * **Stall / Oscillation:** Active palm moves $< 1.0\text{ cm}$ over $2.0\text{ s}$ without advancing stage.
   * **Grasp Miss / Slip:** FSR threshold missed after close or lost during lift.
   * **High Policy Uncertainty:** Action chunk variance from BiD exceeds threshold.
3. On trigger: pause student $\rightarrow$ invoke **Adaptive Modular Expert** from the current state to recover and complete the subtask $\rightarrow$ log **only the expert's `(obs, expert_action)` recovery transitions** $\rightarrow$ aggregate into dataset and fine-tune.

### F. BiD (Bidirectional Decoding) at Inference
* At each control step (replan horizon $k = 4$ steps at 20 Hz), sample $N = 16$ candidate action chunks from the converged strong policy.
* Score each chunk $c_i$:
  $$\text{Score}(c_i) = -\lambda_{\text{back}} \| c_i[:H_{\text{ov}}] - c_{\text{prev}}[-H_{\text{ov}}:] \|_2^2 + \lambda_{\text{fwd}} \left(\log p_{\text{strong}}(c_i \mid o_t) - \log p_{\text{weak}}(c_i \mid o_t)\right)$$
* **Backward Coherence** prevents jerky mode-switching; **Forward Contrast** (comparing final checkpoint vs. an early/weak checkpoint saved at ~25% training) keeps the policy reactive to live D455 frames and FSR readings.

---

## 7. Datasets, 29-DOF LeRobot Contract & Pretrained Weights

### Pretrained Weights & Datasets to Use
* **Grounded-SAM 2:** Official Grounding DINO (`swint_ogc`) + `sam2.1_hiera_small` (or `base_plus`).
* **AdaPoinTr:** Pretrained on **PCN / ShapeNet-55** (use ShapeNet-55 checkpoint for broader tabletop object generalization).
* **GraspQP:** Uses its bundled Ability Hand URDF/config; no neural weights needed.
* **DRO-Grasp / GraspGraphNet:** Official pretrained cross-embodiment checkpoints (trained on DexGraspNet / multi-hand synthetic datasets).
* **TripoSR:** Official `stabilityai/TripoSR` Hugging Face checkpoint.

### 29-DOF LeRobot Recording Contract (20 Hz)
Every recorded timestep logs:
* `observation.images.d455_rgb`: `(480, 640, 3)` `uint8` (MP4).
* `observation.state`: `(29,)` `float32` — `[7 left_arm, 7 right_arm, 6 left_hand, 6 right_hand, 2 head_pan_tilt, 1 desk_height]`.
* `observation.tactile`: `(10,)` `float32` — `[5 left_fsr, 5 right_fsr]` in Newtons.
* `action`: `(29,)` `float32` — target joint positions at $t+1$.
* `task`: `str` — e.g., `"pack the red cylinder into the carton"`.
* `is_dagger_recovery`: `bool` — `False` for base demos, `True` for DAgger interventions.

---

## 8. Parallel Subagent Delegation Plan

### Phase 0 (Run First — Blocks All Subagents)
Create these 4 files locally so all subagents code against identical types:
1. `src/common/contracts.py`: `RGBDFrame`, `PerceptionOutput`, `GraspCandidate`, `MotionPlan`, `Subtask`, `ExecutionReport`, `Observation29DOF`, `FailureCode`.
2. `src/common/interfaces.py`: All 6 ABCs from Section 4B.
3. `src/common/registry.py`: `@register_plugin` + `build_pipeline(yaml_path)` with mesh compatibility assertion.
4. `src/common/config.py`: Exact 29 joint names, limits, `HEAD_TILT_LOOK_DESK`, `FSR_CONTACT_N = 0.5`, `FSR_HOLD_N = 0.2`, `DESK_RETRACT_MARGIN = 0.25`.

### Phase 1 (Launch Subagents 1–5 in Parallel)

* **Subagent 1 — MuJoCo Environment & Active Camera (`src/sim/`)**
  * **Target:** Local 1050 Ti + Colab EGL compatible.
  * **Build:** `rabot_env.py` (`RabotSimEnv` with 500 Hz physics / 20 Hz control, live `d455` RGB-D unprojection with MuJoCo-to-OpenCV axis fix, 10 `<touch>` FSR readings, smooth `desk_height` ramp, episode reset with randomized object poses) and `active_camera.py` (pan-tilt Look-At + 3-view point cloud fusion).
  * **Verify:** `tests/test_sim.py` passes locally on 1050 Ti AND headless in Colab (`MUJOCO_GL=egl`).

* **Subagent 2 — Perception Plugins (`src/perception/`)**
  * **Target:** `open3d_cluster.py` (Local CPU); `sam2_adapointr.py`, `sam2_adapointr_poisson.py`, `sam2_triposr_icp.py` (Colab / Prod GPU).
  * **Build:** Implement all 4 `BasePerceptionBackend` plugins with strict AdaPoinTr normalization/un-normalization, desk-Z clamping, and Open3D normal orientation before Poisson meshing.
  * **Verify:** `tests/test_perception.py` validates point-cloud bounds (no points below `desk_z`) and watertight mesh check (`mesh.is_watertight()` or non-empty triangles) on saved D455 fixtures.

* **Subagent 3 — Grasp Generator Plugins (`src/grasp/`)**
  * **Target:** `obb_presets.py` (Local CPU); `graspqp_backend.py`, `dro_grasp_backend.py`, `graspgraphnet_backend.py` (Colab / Prod GPU).
  * **Build:** Implement all 4 `BaseGraspBackend` plugins outputting ranked `GraspCandidate(T_world_wrist, q_hand_pregrasp[6], q_hand_grasp[6], score, arm_side)`. Enforce 6 active DOFs only (never output independent `q2`).
  * **Verify:** `tests/test_grasp.py` confirms valid SE(3) wrist matrices, joint limits within `[0, 1.74]` (and thumb `q1` in `[-1.74, 0]`), and `requires_mesh` flags.

* **Subagent 4 — Motion Planning & Arm Routing (`src/planning/`)**
  * **Target:** `mink_bimanual.py` (Local CPU dev fallback); `curobo_bimanual.py` (Primary Colab / Prod GPU); `arm_router.py`.
  * **Build:** Collision-sphere YAML for `rabot_openarm_rig`, dynamic `update_world(desk_z, obstacles)`, batched IK filtering for 32–64 candidates, straight-line Cartesian approach/lift, and Left/Right arm routing (`y > 0` $\rightarrow$ Left, `y < 0` $\rightarrow$ Right, dual-IK tiebreak near `y ≈ 0`).
  * **Verify:** `tests/test_planning.py` confirms zero self-collision and zero desk collision across 20 random tabletop targets.

* **Subagent 5 — Data Recorder & Benchmark Logger (`src/data/`)**
  * **Target:** Local CPU + Colab.
  * **Build:** `lerobot_recorder.py` (20 Hz Parquet + MP4, 29-DOF state/action + 10 FSRs, pause/resume support so thinking time is never recorded) and `benchmark_logger.py` (logs latency, IK hit rate, grasp success, failure codes to CSV/JSON).
  * **Verify:** Unit test records a 50-step dummy episode and reloads it cleanly with `pyarrow` / `lerobot`.

### Phase 2 (Launch After Phase 1 Passes)

* **Subagent 6 — Adaptive Behavior Tree & Task Sequencer (`src/orchestrator/`)**
  * **Target:** Local CPU + Colab.
  * **Build:** `task_sequencer.py` (multi-step `Subtask` queue + `ExecutionReport`), `behavior_tree.py` (Active Scan $\rightarrow$ Perceive $\rightarrow$ Grasp $\rightarrow$ Batch IK $\rightarrow$ [Optional Collision-Safe Desk Adjust] $\rightarrow$ Start Recording $\rightarrow$ Pre-Grasp $\rightarrow$ Linear Approach $\rightarrow$ FSR-Gated Close $\rightarrow$ Lift & Tactile Check $\rightarrow$ Transport $\rightarrow$ Release $\rightarrow$ Stop Recording), and `expert_runner.py`.
  * **Verify:** `tests/test_end_to_end_local.py` completes a full 2-object pick-and-place locally on GTX 1050 Ti using `dev_local_1050ti.yaml`, then `01_full_scene_grasp_benchmark.ipynb` runs Variants A, B1, B2 in Colab.

### Phase 3 (Launch After 50–100 Clean Demos Are Collected in Colab)

* **Subagent 7 — Policy Training, Automated DAgger & BiD (`src/learning/` + `colab_notebooks/03_train_policy_dagger_bid.ipynb`)**
  * **Target:** Full-scene Colab GPU / Prod GPU.
  * **Build:** `dagger_monitor.py` (4 automatic takeover triggers), `bid_decoder.py` (Backward Coherence + Forward Contrast with early weak checkpoint), and `policy_runner.py`.
  * **Verify:** Collect 50–100 base demos $\rightarrow$ train ACT (save 25% weak checkpoint + 100% strong checkpoint) $\rightarrow$ run 20-episode DAgger rollout $\rightarrow$ fine-tune $\rightarrow$ benchmark BiD vs. standard chunking.

---

## 9. Testing Success & Failure Metrics (Pass/Fail Gates)

| Stage / Test | Metric | Pass Gate |
| :--- | :--- | :--- |
| **Sim (`test_sim.py`)** | D455 depth accuracy vs. known `desk_z`; FSR response on contact | Depth error $< 5\text{ mm}$; FSR $> 0.5\text{ N}$ on finger touch; $0\text{ N}$ in free space |
| **Perception (`test_perception.py`)** | Mask IoU (SAM 2); Point cloud Z-leakage; Mesh validity | $0\%$ points below `desk_z`; valid non-empty mesh for B1/B2 |
| **Grasp + IK (`test_grasp.py` + `test_planning.py`)** | IK-feasible candidates per 32 sampled; collision-free rate | $\ge 3$ feasible candidates per object; $100\%$ collision-free trajectories |
| **Local Smoke Test (`dev_local_1050ti.yaml`)** | 10-trial single-object pick-and-place | $\ge 70\%$ end-to-end success (object lands inside `carton`) |
| **Colab Grasp Benchmark (Variants A, B1, B2)** | 30-trial success rate across `item_box`, `item_bottle`, `item_pouch` | Winning variant $\ge 80\%$ pick-and-place success; log median latency |
| **Demo Dataset Quality** | Auto-labeled success rate; idle-frame ratio | $100\%$ of saved episodes pass FSR lift check; $< 5\%$ stationary frames |
| **ACT / DP + DAgger + BiD** | 20-trial unseen pose rollout success; jerkiness | Success $\ge 75\%$ after 1 DAgger round; BiD reduces action jerk by $\ge 20\%$ |

---

## 10. Failure Taxonomy, Recovery Strategies & Retry Budgets

### Standardized `FailureCode` Enum (`src/common/contracts.py`)
* `NONE`
* `PERCEPTION_EMPTY_MASK`
* `PERCEPTION_BAD_MESH`
* `GRASP_NO_CANDIDATES`
* `PLANNING_IK_FAILED`
* `PLANNING_COLLISION`
* `GRASP_NO_FSR_CONTACT`
* `LIFT_OBJECT_SLIPPED`
* `DESK_ADJUST_FAILED`
* `TIMEOUT`

### Autonomous Behavior Tree Recovery Table

| Failure Code | Immediate Recovery Action | Max Retries | If Budget Exhausted |
| :--- | :--- | :---: | :--- |
| `PERCEPTION_EMPTY_MASK` | Pan `head_pan` $\pm 0.25\text{ rad}$ and re-scan `d455`. | 2 | Abort subtask; return `ExecutionReport(success=False)`. |
| `GRASP_NO_CANDIDATES` / `PLANNING_IK_FAILED` | 1) Try opposite arm (`arm_router`).<br>2) If still infeasible, run **Collision-Safe Desk Adjust** ($\pm 0.12\text{ m}$) and re-perceive. | 2 | Abort subtask; discard recording. |
| `GRASP_NO_FSR_CONTACT` | Open hand, retract $8\text{ cm}$, re-perceive (`Look-At`), select next-highest-scoring `GraspCandidate`. | 2 | Abort subtask; discard recording. |
| `LIFT_OBJECT_SLIPPED` | Stop lift, return to safe height, re-scan desk for dropped object, re-plan from scratch. | 1 | Abort subtask; discard recording. |
| `PLANNING_COLLISION` | Park inactive arm further out (`joint2` retract) and replan active arm. | 2 | Abort subtask; discard recording. |

---

## 11. Autonomous Decision Playbook (If You Are Not There)

Subagents must follow these exact tie-breaking rules without pausing for human input:

1. **If a Colab GPU runs out of VRAM (OOM) on T4 (16 GB):**
   * Unload Grounded-SAM 2 / AdaPoinTr from GPU (`torch.cuda.empty_cache()`) immediately after `PerceptionOutput` is produced and before loading GraspQP / DRO-Grasp / cuRobo.
2. **If `sam2_adapointr_poisson` produces torn/non-watertight meshes on flat objects (`item_pouch`):**
   * Automatically fall back to `sam2_triposr_icp` for Variant B2, or route flat objects ($h < 2.5\text{ cm}$) to Variant A (`graspgraphnet` / `dro_grasp`) which does not require a mesh.
3. **If cuRobo installation fails in a specific Colab CUDA image:**
   * Do not block demo collection—switch the YAML `planner` key to `mink_bimanual` to finish the run, log a warning, and pin the cuRobo wheel/CUDA version in `01_full_scene_grasp_benchmark.ipynb`.
4. **If Variant A (Learned) and Variant B (Offline GraspQP) are within 5% success rate:**
   * Choose the **faster** variant for bulk 100+ demo collection (typically Variant A) and keep the other for evaluation comparisons.
5. **For Phase 4 (VLM Planner — Future):**
   * When ready to connect `gemini-3.8-flash` or `Qwen-VL`, implement `src/vlm/planner_vlm.py` inheriting from `BaseHighLevelPlanner`. Run it **asynchronously** only at task start and upon receiving an `ExecutionReport`—never inside the 20 Hz control loop.