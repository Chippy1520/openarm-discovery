# Bimanual OpenArm + PSYONIC Ability Hand (`rabot_openarm_rig`): Swappable Modular Action Model, DAgger, BiD & Future VLM Architecture

---

## 0. End-Goal Architecture: System 2 (VLM) + System 1 (Action Model)

The long-term goal of this project is a **hierarchical two-tier robot brain**:

* **System 2 — High-Level VLM Task Planner *(Phase 4 — END GOAL, DO NOT IMPLEMENT YET)*:**
  A vision-language planner (local low-parameter **Qwen-VL** or **`gemini-3.8-flash` / `gemini-3.5-flash-lite` API**) that looks at the `d455` scene image and a user's high-level goal (e.g., *"pack the fragile items first, then stack the box on the side"*), reasons about object order, obstacles, and task progress, and emits a structured JSON queue of `Subtask` commands.
* **System 1 — Low-Level Action Model *(Phases 0–3 — BUILD THIS FIRST)*:**
  Everything detailed in Sections 1–12 below: the **29-DOF bimanual MuJoCo environment**, **swappable modular expert** (active pan-tilt perception + dynamic desk + grasp evaluation + cuRobo + adaptive BT), **LeRobot demo collector**, **ACT / Diffusion Policy**, **Automated DAgger**, and **BiD inference**.

> **Design Rule for Subagents:** Do **not** implement the VLM API or local Qwen-VL weights during Phases 0–3. Instead, preserve the exact `Subtask` and `ExecutionReport` contracts in `src/common/contracts.py` so that Phase 4 can plug directly into `TaskSequencer` with zero refactoring.

---

## 1. System Overview & Exact Rig Specification

### Target Hardware / MuJoCo Model (`rabot_openarm_rig`)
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
  * `d455` Camera (at neutral `head_pan=0, head_tilt=0`): `pos≈(-0.1455, 0.0, 1.8865)`, `fovy="65"`, `xyaxes="0 -1 0 0 0 1"` (looks straight ahead along $+X$ until `head_tilt` pitches it down). Distance to desk center `(0.25, 0, 1.05)` is $\approx 0.925\text{ m}$ (well clear of the D455's $\approx 0.52\text{ m}$ near-limit).
  * `desk_top`: Center `(0.25, 0.0, desk_height)`, surface extents $x \in [-0.15, +0.65]$, $y \in [-0.70, +0.70]$, slab half-thickness $0.0125\text{ m}$ (top face sits at $z = \text{desk\_height}$).
  * **Default Scene Objects:** `carton` at `(0.280, +0.180, 1.0521)` (left side), `item_box` at `(0.110, -0.170, 1.0760)`, `item_bottle` at `(0.230, -0.070, 1.1410)`, `item_pouch` at `(0.350, -0.200, 1.0630)` (right side).

### 6 Golden Rules
1. **Active Capture Before Moving:** Park both arms clear of the `d455` FOV before scanning, then actively pan/tilt `head_pan` and `head_tilt` to center the target object (or sweep 2–3 views for multi-view fusion).
2. **Collision-Safe Desk Adjustments:** Never move `desk_height` while either arm is inside the desk's swept volume. Retract arms above $\max(z_{\text{cur}}, z_{\text{target}}) + 0.25\text{ m}$, ramp `desk_height` smoothly, update cuRobo's world box, and re-perceive.
3. **Deterministic Motion Only:** Avoid random sampling planners (like default OMPL) when generating imitation-learning demos. Use **cuRobo** trajectory optimization + straight-line Cartesian approaches so similar object poses produce consistent trajectories.
4. **Never Record Thinking Time:** Start the episode recorder *after* perception and grasp generation finish (right as the active arm/head/desk begins moving). Pause recording during inter-subtask thinking and stop immediately after `RELEASE`.
5. **Always Close on Tactile (FSRs):** Command the active Ability Hand's 6 motors slightly *past* the predicted contact angles and stop each finger individually when its MuJoCo `<touch>` sensor (or real FSR) crosses a force threshold.
6. **Respect Coupled Joints & Live Extrinsics:** Never hardcode camera pose or table height—read `data.cam_xpos`/`data.cam_xmat` and `desk_top` $Z$ live every capture. Only command the 6 active DOFs per hand (`*_q1` + `*_thumb_q1/q2`); let `<equality>` mimic constraints drive `*_q2`.

---

## 2. Immediate XML Fixes Required in `rabot_openarm_rig`

Before running Subagent 1, apply these three edits to your MJCF file:
1. **Delete the duplicate `<equality>` block:**
   * Remove the first unnamed `<equality>` block right after `</worldbody>` and keep only the second named block (`left_index_mimic` … `right_pinky_mimic` with `solref="0.005 1"`).
2. **Add `<site>` touch pads + `<sensor>` block for both Ability Hands:**
   * Add palmar fingertip `<site>` pads inside `left_{index,middle,ring,pinky,thumb}_L2` and `right_{index,middle,ring,pinky,thumb}_L2` (5 pads per hand = 10 total; expandable to 30 per hand later).
   * Attach `<touch name="fsr_left_index_tip" site="left_index_tip_pad"/>` (and the remaining 9 pads) inside `<sensor>`.
3. **Verify `head_tilt` sign convention:**
   * `head_tilt` has `axis="0 -1 0"` and `range="-0.925025 0.314159"`. Verify in the MuJoCo viewer which sign pitches `d455` downward toward `(0.25, 0, 1.05)` and lock `HEAD_TILT_LOOK_DESK` in `src/common/config.py`.

---

## 3. Swappable Modular Pipeline Architecture

The entire codebase uses a **Registry + Abstract Interface + YAML Config** pattern so perception, grasp generators, planners, recorders, policy decoders, and the future VLM planner can be swapped via a single YAML or CLI flag.

### A. Repository Layout
```text
rabot_modular_pick_place/
├── configs/
│   └── pipelines/
│       ├── variant_a_oracle_graspqp.yaml
│       ├── variant_b_sam2_adapointr_graspqp.yaml
│       ├── variant_c_sam2_dro.yaml
│       ├── variant_d_sam2_obb_presets.yaml
│       └── dagger_bid_policy.yaml
├── src/
│   ├── common/
│   │   ├── contracts.py      # Shared dataclasses (Subtask, ExecutionReport, SceneState, PerceptionOutput, GraspCandidate, FailureCode)
│   │   ├── interfaces.py     # Abstract Base Classes (ABC) for all swappable stages (including stubbed BaseHighLevelPlanner)
│   │   ├── registry.py       # Decorator-based plugin registry + YAML factory builder + compatibility checker
│   │   └── config.py         # Global constants (29 joint names, HOME poses, thresholds, retry budgets)
│   ├── sim/                  # Subagent 1: MuJoCo env, active pan-tilt D455, dynamic desk, dual FSRs
│   ├── perception/           # Subagent 2: Swappable perception backends + multi-view point-cloud fusion
│   ├── grasp_backends/       # Subagents 3 & 4: Swappable offline & learned grasp generators
│   ├── motion/               # Subagent 5: Swappable bimanual motion planners (cuRobo, Mink/Pink)
│   ├── orchestrator/         # Subagent 6: Multi-step task sequencer, adaptive BT, recovery, LeRobot recorder
│   ├── policy/               # Subagent 7: ACT/Diffusion training hook, Automated DAgger monitor, BiD decoder
│   └── high_level_vlm/       # Phase 4 (STUB ONLY — NOT IMPLEMENTED YET): Qwen-VL / Gemini 3.8 Flash planner
├── tests/                    # Automated unit & integration tests (pytest)
└── results/                  # Benchmark CSVs, DAgger logs, decisions.log, and LeRobot datasets
```

### B. Unified Data Contracts (`src/common/contracts.py`)
All 3D coordinates and transforms are in the **MuJoCo World Frame (`world` / `rig_base`)**.

```python
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Literal, Optional
import numpy as np

ArmSide = Literal["left", "right"]

class FailureCode(str, Enum):
    NONE = "NONE"
    ERR_PERCEPTION_EMPTY_MASK = "ERR_PERCEPTION_EMPTY_MASK"
    ERR_PERCEPTION_PCD_SPARSE = "ERR_PERCEPTION_PCD_SPARSE"
    ERR_MESH_NON_WATERTIGHT = "ERR_MESH_NON_WATERTIGHT"
    ERR_GRASP_NO_CANDIDATES = "ERR_GRASP_NO_CANDIDATES"
    ERR_IK_UNREACHABLE = "ERR_IK_UNREACHABLE"
    ERR_DESK_ADJUST_FAILED = "ERR_DESK_ADJUST_FAILED"
    ERR_PLANNER_COLLISION = "ERR_PLANNER_COLLISION"
    ERR_TACTILE_NO_CONTACT = "ERR_TACTILE_NO_CONTACT"
    ERR_LIFT_SLIP = "ERR_LIFT_SLIP"
    ERR_PLACE_UNREACHABLE = "ERR_PLACE_UNREACHABLE"
    ERR_PLACE_MISSED_CARTON = "ERR_PLACE_MISSED_CARTON"
    ERR_TIMEOUT = "ERR_TIMEOUT"

class TakeoverReason(str, Enum):
    NONE = "NONE"
    SAFETY_COLLISION_PROXIMITY = "SAFETY_COLLISION_PROXIMITY"
    STALL_OR_OSCILLATION = "STALL_OR_OSCILLATION"
    TACTILE_GRASP_MISS = "TACTILE_GRASP_MISS"
    TACTILE_LIFT_SLIP = "TACTILE_LIFT_SLIP"
    HIGH_POLICY_UNCERTAINTY = "HIGH_POLICY_UNCERTAINTY"

@dataclass
class Subtask:
    """Atomic command passed from CLI/Hardcoded Queue (Phases 1-3) or VLM Planner (Phase 4) to System 1."""
    subtask_id: str                      # e.g., "step_01"
    action_type: Literal["pick_and_place", "adjust_desk", "inspect"] = "pick_and_place"
    object_prompt: str = ""              # e.g., "red cylinder"
    destination_name: str = "carton"     # e.g., "carton"
    preferred_arm: Optional[ArmSide] = None
    notes: str = ""                      # Optional hint from VLM (e.g., "grasp gently")

@dataclass
class ExecutionReport:
    """Structured feedback returned by System 1 to System 2 (VLM) after each Subtask."""
    subtask_id: str
    success: bool
    failure_code: FailureCode = FailureCode.NONE
    retries_used: int = 0
    recovered: bool = False
    elapsed_sim_s: float = 0.0
    final_rgb_path: Optional[str] = None # Snapshot for VLM verification/replanning in Phase 4

@dataclass
class SceneState:
    desk_z: float                        # Current top surface Z of desk_top (meters)
    head_pan: float                      # Current head_pan joint angle (rad)
    head_tilt: float                     # Current head_tilt joint angle (rad)
    cam_pos_world: np.ndarray            # (3,) float32 live d455 camera position
    cam_rot_world: np.ndarray            # (3, 3) float32 live d455 rotation (MuJoCo -Z forward)

@dataclass
class PerceptionOutput:
    object_name: str
    rgb_crop: np.ndarray                 # (H, W, 3) uint8, masked object crop
    partial_pcd_world: np.ndarray        # (N, 3) float32, meters, in world frame (single or fused multi-view)
    completed_pcd_world: Optional[np.ndarray] = None  # (M, 3) float32, from AdaPoinTr
    mesh_path: Optional[str] = None      # Path to watertight .obj/.stl in world frame
    centroid_world: Optional[np.ndarray] = None       # (3,) float32 object center for arm routing & Look-At
    failure_code: FailureCode = FailureCode.NONE

@dataclass
class GraspCandidate:
    arm_side: ArmSide
    T_world_wrist: np.ndarray            # (4, 4) float32 target pose of left_base or right_base in world frame
    q_hand_pregrasp: np.ndarray          # (6,) float32 active Ability Hand joint angles (rad)
    q_hand_grasp: np.ndarray             # (6,) float32 target contact joint angles (rad)
    approach_dir_world: np.ndarray       # (3,) float32 unit vector pointing from wrist toward object
    score: float
    method_name: str

@dataclass
class PlannedTrajectory:
    arm_side: ArmSide
    waypoints_q_arm: np.ndarray          # (T, 7) float32 arm joint positions at 20 Hz
    success: bool
    failure_code: FailureCode = FailureCode.NONE
    failure_reason: str = ""
```

### C. Swappable Abstract Interfaces (`src/common/interfaces.py`)
* `BasePerceptionBackend`: `perceive(views: List[Tuple[rgb, depth, SceneState]], text_prompt: str) -> PerceptionOutput`
* `BaseGraspBackend`: `generate_grasps(perception: PerceptionOutput, arm_side: ArmSide, num_candidates: int = 64) -> List[GraspCandidate]`
* `BaseMotionPlanner`: `update_world(desk_z, parked_arm_side, parked_q_arm, object_pcd)`, `route_and_filter_grasps(...)`, `plan_to_pose(...)`
* `BaseEpisodeRecorder`: `start_episode(task_text, metadata)`, `record_step(rgb, state_29, tactile_10, action_29)`, `finish_episode(success)`
* `BaseActionDecoder`: `select_action_chunk(obs_history, prev_chunk) -> (action_chunk, uncertainty_score)`
* `BaseHighLevelPlanner` *(Phase 4 Stub Only)*: `plan_subtasks(user_instruction: str, scene_rgb: np.ndarray, history: List[ExecutionReport]) -> List[Subtask]`

### D. Registry & Startup Validation (`src/common/registry.py`)
Every plugin registers via `@register_perception(...)`, `@register_grasp(...)`, `@register_planner(...)`, `@register_recorder(...)`, `@register_decoder(...)`, and `@register_vlm_planner(...)`. `build_pipeline(config_path, cli_overrides)` validates compatibility at startup (e.g., raising `ValueError` if `grasp.requires_mesh == True` while `perception.requires_mesh_export == False`).

---

## 4. Active Perception, Dynamic Desk & Multi-Step Sequencing

### A. Multi-Step Command Sequencer
In Phases 1–3, commands like *"pack the red cylinder first, then the blue cube"* are loaded from a YAML/CLI list of `Subtask` objects. In Phase 4, the VLM planner populates this exact same `Subtask` queue. The Behavior Tree executes subtasks sequentially, returning an `ExecutionReport` after each one and re-perceiving the scene before the next subtask.

### B. Active Pan-Tilt Camera (`head_pan`, `head_tilt`)
* **Multi-View Scan:** Sweep `head_pan` across `[-0.35, 0.0, +0.35]` rad at `head_tilt = HEAD_TILT_LOOK_DESK`. Using live MuJoCo extrinsics (`data.cam_xpos`, `data.cam_xmat`), unprojected points fuse directly in world frame—reducing backside occlusion before AdaPoinTr runs.
* **Active Look-At:** Once `centroid_world` is estimated, compute `(target_pan, target_tilt)` to point `d455_optical` directly at `centroid_world` for a centered high-res crop and to keep the object in frame during approach/grasp.
* **Unprojection Formula:** $f_y = \frac{H/2}{\tan(\text{deg2rad}(65)/2)}$, $f_x = f_y$, $c_x = W/2$, $c_y = H/2$; flip OpenCV $(x, y, z)$ to MuJoCo $(x, -y, -z)$, then $p_{\text{world}} = R_{\text{cam}} p_{\text{mj\_cam}} + t_{\text{cam}}$, and crop $z \le \text{desk\_z} + 0.005\text{ m}$.

### C. Collision-Safe Dynamic Desk Adjustment (`desk_height`)
`desk_height` ($[0.619, 1.26]\text{ m}$) is a **gated workspace adjustment**, not a continuous arm joint:
* **Trigger:** Invoked automatically if cuRobo IK fails on all grasp candidates for a reachable $(x, y)$ (e.g., tall object needs lower desk for overhead wrist clearance, or flat object needs higher desk to stay within comfortable shoulder limits).
* **Mandatory Safe Sequence:**
  1. `RetractArmsAbove(max(desk_z_cur, desk_z_target) + 0.25 m)` — clears both arms from the desk's swept volume.
  2. `MoveDeskSmooth(desk_z_target, max_vel=0.08 m/s)` — smooth ramp so free-body objects on the desk do not bounce or tip.
  3. `planner.update_world(desk_z=desk_z_target, ...)` — shifts cuRobo's desk collision box to center `(0.25, 0.0, desk_z_target - 0.0125)`.
  4. `ActiveLookAt` + `RePerceive` — refreshes object Z and point cloud at the new desk height.

### D. Bimanual Arm Routing Policy
* $y > +0.05\text{ m}$ $\rightarrow$ `"left"` arm; $y < -0.05\text{ m}$ $\rightarrow$ `"right"` arm.
* $-0.05 \le y \le +0.05\text{ m}$ $\rightarrow$ run cuRobo batch IK on **both** arms and pick the highest-scoring collision-free candidate.

---

## 5. Adaptive (Event-Driven) Modular Expert

Rather than continuous 20 Hz replanning (too slow for AdaPoinTr/GraspQP), the modular expert uses **milestone + event-driven adaptive replanning**:
1. **Milestone Replan:** Re-perceive and replan at every subtask boundary.
2. **Event-Driven Mid-Subtask Replan:** Interrupt and replan from the current state if:
   * **Pre-grasp drift:** Object centroid in `d455` shifted $> 1.5\text{ cm}$ before final approach.
   * **Grasp miss:** Fingers close past target angles without $\ge 2$ FSRs exceeding $0.5\text{ N}$.
   * **Lift slip:** Active FSRs drop below $0.2\text{ N}$ during lift.
   * **Dynamic collision / IK block:** Parked arm, desk, or another object blocks the planned trajectory.

---

## 6. Pipeline Variants & Evaluation Matrix

Benchmark all 4 variants on identical multi-step scenes (randomizing `desk_height` across $[0.85, 1.10]\text{ m}$ and object poses):

| Variant | `perception.name` | Needs Mesh? | `grasp.name` | Pros | Cons |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Variant A (Oracle)** | `oracle_gt` | **Yes** (GT) | `graspqp` | Isolates grasp & cuRobo/BT quality. | Sim-only upper bound. |
| **Variant B (Offline + Recon)** | `sam2_adapointr_poisson` *(or `sam2_triposr_icp`)* | **Yes** | `graspqp` *(or `bodex`)* | True 5-finger force-closure on novel objects; native Ability Hand config. | Slower (2–10 s/obj); sensitive to meshing. |
| **Variant C (Learned Dexterous)** | `sam2_partial` *(or `sam2_adapointr`)* | **No** | `dro_grasp` *(or `graspgraphnet`)* | No meshing needed; fast inference. | Needs `<mimic>` projection. |
| **Variant D (Fast Demo Baseline)** | `sam2_partial` | **No** | `obb_presets` *(or `anygrasp_presets`)* | Fastest to deploy; high reliability for bootstrapping first 100 ACT demos. | Preset grips (Pinch/Tripod/Power) only. |

---

## 7. Technical Caveats & Failure Modes (Rechecked Checklist)

1. **MuJoCo Camera Convention:** MuJoCo cameras look down `-Z` with `+Y` up; OpenCV/RealSense looks down `+Z` with `-Y` up. Always flip `(x, -y, -z)` before applying `data.cam_xmat`, and verify with a known `item_bottle` centroid test (Gate G1).
2. **Grounded-SAM 2 Edge Artifacts:** Erode 2D binary mask by 2–3 px before depth unprojection to remove flying background pixels; clip $z \le \text{desk\_z} + 0.005\text{ m}$.
3. **AdaPoinTr Normalization:** Expects **zero-mean, unit-sphere normalized** point clouds. Save `(centroid, scale)`, normalize $\rightarrow$ infer $\rightarrow$ un-normalize back to world frame, and clip points below `desk_z`.
4. **Open3D Poisson Meshing:** Run only *after* AdaPoinTr or multi-view fusion. Always call `pcd.estimate_normals()` + `pcd.orient_normals_consistent_tangent_plane(k=15)` before `create_from_point_cloud_poisson(depth=8)`, then trim the bottom 5% density vertices.
5. **TripoSR / InstantMesh / TRELLIS:** RGB-only; output meshes have arbitrary canonical scale/rotation and must be scaled to the D455 partial cloud bounding box + aligned via Open3D ICP.
6. **GraspQP Left vs. Right Hand:** Requires watertight meshes. Load the matching **left** or **right** Ability Hand URDF (`ah_FB_palm_ref` vs `ah_FB_palm_ref_MIR`) for `arm_side`.
7. **DRO-Grasp / GraspGraphNet Mimic Joints:** Project outputs onto the 6 active DOFs ($q_2 = 1.05851325 \cdot q_1$) and match left/right hand URDFs.
8. **cuRobo Bimanual Collisions:** Model **both** OpenArms, **both** Ability Hands, `rig_base`, `head_stage`, and dynamic `desk_top` with collision spheres/cuboids. Disable object-hand collision only during the final $5\text{ cm}$ `CartesianApproach`.
9. **LeRobot Sync & Idle Frames:** Always record at a fixed 20 Hz (`0.05 s` = 25 MuJoCo steps at `timestep=0.002`). Never record multi-second perception/planning pauses or policies will learn to freeze.
10. **DAgger Distribution Shift:** Keep base clean demos and DAgger recovery segments in tagged subsets so you can weight recovery transitions (e.g., 50/50 sampling) without diluting nominal trajectories.
11. **BiD Checkpoint Pairing:** Ensure $\pi_{\text{weak}}$ and $\pi_{\text{strong}}$ share the exact same observation/action normalization statistics (`dataset_stats.json`), otherwise forward contrast scores will be miscalibrated.
12. **Future VLM (Phase 4) API & Latency Caveats:**
    * Keep System 2 strictly **asynchronous** (0.1–0.5 Hz at subtask boundaries or failures), never inside the 20 Hz control loop.
    * Enforce strict **JSON Schema structured outputs** so malformed text never crashes `TaskSequencer`.
    * Note for **`gemini-3.8-flash` / `gemini-3.5-flash-lite`**: sampling parameters (`temperature`, `top_p`, `top_k`) and prefilled model turns are deprecated in the Gemini API—do not pass them in Phase 4 requests.

---

## 8. Datasets, Automated DAgger & BiD Inference (ACT / Diffusion Policy)

### A. Output Demonstration Dataset (LeRobot Format: Parquet + MP4)
Log at a fixed **20 Hz** via `LeRobotDataset.create()`:
* `observation.images.d455_rgb`: `(480, 640, 3)` uint8 (MP4)
* `observation.state`: `(29,)` float32 = `[7 left_arm, 7 right_arm, 6 left_hand, 6 right_hand, head_pan, head_tilt, desk_height]`
* `observation.tactile`: `(10,)` float32 = `[5 left_fsr, 5 right_fsr]`
* `action`: `(29,)` float32 = next-timestep target joint positions (including `head_pan`, `head_tilt`, and `desk_height`)
* `task`: Language string (matches `Subtask.object_prompt` + `destination_name` so System 1 is directly language-conditioned for Phase 4 VLM commands)

### B. Automated Intervention-Based DAgger (Expert Takeover Loop)
After training an initial **ACT** or **Diffusion Policy** on **50–100 base demos**, run automated DAgger in MuJoCo:
1. **Student Rollout:** The learned policy controls the 29-DOF rig using BiD inference.
2. **Automatic Takeover Monitor (`src/policy/dagger_monitor.py`):** Triggers expert takeover if any condition fires:
   * `SAFETY_COLLISION_PROXIMITY`: Active arm/hand within $1.5\text{ cm}$ of `rig_base`, `desk_top`, or parked arm.
   * `STALL_OR_OSCILLATION`: Active wrist moves $< 1.0\text{ cm}$ over $2.0\text{ s}$ without stage progress.
   * `TACTILE_GRASP_MISS` / `TACTILE_LIFT_SLIP`: FSRs fail contact threshold after closing or drop during lift.
   * `HIGH_POLICY_UNCERTAINTY`: Action-chunk variance across BiD samples exceeds threshold $\sigma_{\max}$.
3. **Expert Takeover & Aggregation:** Pause student $\rightarrow$ invoke the **Adaptive Modular Expert** from the current state to recover and finish the subtask $\rightarrow$ log **only the expert's `(obs, expert_action)` recovery transitions** into `dataset_dagger_round_k` $\rightarrow$ fine-tune policy on `Base Demos + DAgger Recoveries`.

### C. BiD (Bidirectional Decoding) Inference (`src/policy/bid_decoder.py`)
At each replan step (horizon $k$), sample $N = 16$ candidate action chunks $\{A^{(1)}, \dots, A^{(N)}\}$ from $\pi_{\text{strong}}$ and score each chunk:
$$S(A^{(i)}) = -\alpha \cdot \underbrace{\|A^{(i)}_{1:H_{\text{ov}}} - A^{\text{prev}}_{k+1:k+H_{\text{ov}}}\|_2}_{\text{Backward Coherence (Smoothness)}} + \beta \cdot \underbrace{\big(\log \pi_{\text{strong}}(A^{(i)} \mid o_t) - \log \pi_{\text{weak}}(A^{(i)} \mid o_t)\big)}_{\text{Forward Contrast (Reactivity)}}$$
Execute the first $k$ actions of $\arg\max_i S(A^{(i)})$.

---

## 9. Phase 4 End-Goal Roadmap: High-Level VLM Planner *(Not Implemented Yet)*

Once System 1 (Phases 0–3) passes Gate G6, Phase 4 interconnects a high-level VLM planner into `src/high_level_vlm/`:
* **Candidate Backends (Swappable via `@register_vlm_planner`):**
  1. **Local Low-Parameter Qwen-VL** (e.g., 3B–7B class quantized for local GPU inference, zero API cost, offline).
  2. **Gemini API (`gemini-3.8-flash` or `gemini-3.5-flash-lite`)** (high-speed multimodal reasoning with native JSON Schema structured outputs).
* **Closed-Loop System 2 $\leftrightarrow$ System 1 Protocol:**
  1. Capture overview RGB from `d455` (`head_pan=0, head_tilt=HEAD_TILT_LOOK_DESK`).
  2. VLM receives `(user_goal, scene_rgb, prior_execution_reports)` and outputs `List[Subtask]` in strict JSON.
  3. System 1 executes each `Subtask` (using either the Adaptive Modular Expert or the DAgger+BiD Policy) and returns an `ExecutionReport` + `final_rgb_path`.
  4. If `ExecutionReport.success == False` after System 1's local retries are exhausted, System 2 re-inspects `final_rgb_path` and issues a revised `Subtask` plan (e.g., *"move the blocking blue cube aside first"*).

---

## 10. Parallel Subagent Delegation Plan (Phases 0–3)

**Phase 0 (You, 10 mins):** Create `src/common/{contracts,interfaces,registry,config}.py` and apply XML fixes (Section 2).
**Phase 1 (Fully Parallel):** Launch **Subagents 1–5** simultaneously.
**Phase 2 (Integration):** Launch **Subagent 6** once Agents 1–5 pass unit tests (Gates G1–G4).
**Phase 3 (Policy + DAgger + BiD):** Launch **Subagent 7** once Variant D produces 50+ LeRobot demos (Gate G5).
**Phase 4 (Future):** Implement `src/high_level_vlm/` once Gate G6 passes.

* **Subagent 1 (`src/sim/`):** Clean `rabot_openarm_rig.xml` (remove duplicate `<equality>`, add 10 `<touch>` sensors); build `RabotSimEnv` with `reset()`, `get_scene_state()`, `set_head_look_at(target_xyz)`, `move_desk_smooth(target_z)`, `get_d455_rgbd()`, `unproject_masked_pcd()`, and 20 Hz `step(q_cmd_29)`.
* **Subagent 2 (`src/perception/`):** Implement `BasePerceptionBackend` for `oracle_gt`, `sam2_partial`, `sam2_adapointr`, and `sam2_adapointr_poisson`—all supporting single-view or multi-view pan-tilt point-cloud fusion.
* **Subagent 3 (`src/grasp_backends/offline_graspqp.py`):** Wrap `GraspQP` (`requires_mesh=True`) for both left and right Ability Hand URDFs matching `left_base`/`right_base`.
* **Subagent 4 (`src/grasp_backends/`):** Build `obb_presets` (first) and `dro_grasp` (`requires_mesh=False`), enforcing $q_2 = 1.05851325 \cdot q_1$ and left/right mirroring.
* **Subagent 5 (`src/motion/`):** Build `BimanualCuRoboPlanner` (`curobo_bimanual`) with dynamic `desk_z` box updates, parked-arm collision spheres, `rig_base`/`head_stage` obstacles, and bimanual IK routing.
* **Subagent 6 (`src/orchestrator/`):** Build the multi-step `TaskSequencer` (emitting `ExecutionReport`s), adaptive `py_trees` Behavior Tree (active Look-At, collision-safe desk adjustment, recovery branches), `LeRobotRecorder` / `NoOpRecorder`, and `run_benchmark.py`.
* **Subagent 7 (`src/policy/`):** Build `BiDDecoder(BaseActionDecoder)`, `DAggerMonitor` (implementing all 4 automated takeover triggers), and `run_dagger_loop.py` that hands control seamlessly between student policy and Subagent 6's adaptive expert.

---

## 11. Testing Success & Failure Metrics (Rechecked Pass/Fail Gates)

All gates are verified via `pytest tests/` and logged to `results/benchmark_summary.csv`.

| Gate | Owner | Automated Test File | Pass Criteria | Fail Action |
| :--- | :--- | :--- | :--- | :--- |
| **G1: Sim & Sensors** | Subagent 1 | `tests/test_sim.py` | `item_bottle` unprojected centroid error $< 5\text{ mm}$ across 3 `head_pan` angles; `desk_height` ramp causes $< 2\text{ mm}$ object bounce; FSRs $> 0.5\text{ N}$ on contact; 0 NaNs over 1,000 steps. | Fix camera axis sign, `desk_height` ramp speed, or `<site>` pad placement. |
| **G2: Perception** | Subagent 2 | `tests/test_perception.py` | Valid mask on $\ge 95\%$ frames; AdaPoinTr Chamfer Distance $< 1.5\text{ cm}$; Poisson mesh watertight on $\ge 90\%$ trials; world-frame centroid within $1\text{ cm}$ of GT. | Tune SAM 2 erosion, AdaPoinTr normalization, or Poisson density trim. |
| **G3: Grasp Quality** | Subagents 3–4 | `tests/test_grasps.py` | $\ge 5$ valid candidates in $< 0.5\text{ s}$ (learned/OBB) or $< 10\text{ s}$ (GraspQP); $0\%$ joint-limit or `<mimic>` violations. | Fix wrist frame offset or `<mimic>` projection. |
| **G4: Motion & Desk** | Subagent 5 | `tests/test_motion.py` | $0$ collisions with `desk_top`, `rig_base`, or parked arm across `desk_z` $\in \{0.85, 1.05, 1.15\}\text{ m}$; IK solve $< 150\text{ ms}$; smooth trajectory velocity. | Inflate cuRobo collision spheres by $1\text{ cm}$ and re-verify URDF origins. |
| **G5: Multi-Step Expert** | Subagent 6 | `tests/test_orchestrator.py` | **Variant D** $\ge 70\%$ 2-object pack success over 20 trials; **Variant A** $\ge 80\%$; LeRobot episodes replay cleanly with $0$ NaNs and accurate `ExecutionReport`s. | Inspect `failure_code` distribution and tune BT recovery thresholds. |
| **G6: DAgger + BiD** | Subagent 7 | `tests/test_policy_bid.py` | BiD reduces action jerk by $\ge 20\%$ vs. naive chunking without hurting success rate; 1 DAgger round improves student success rate by $\ge 10\%$ and reduces takeover rate. | Tune BiD weights $(\alpha, \beta)$ or tighten `DAggerMonitor` stall/uncertainty thresholds. |
| **G7: VLM Integration *(Phase 4)*** | Future | `tests/test_vlm_planner.py` | $100\%$ valid JSON `Subtask` schema over 20 prompts; successful replanning on injected `ExecutionReport` failure. | Tighten VLM system prompt / JSON schema validation. |

---

## 12. Autonomous Recovery Strategies & Retry Budgets

Every subtask has a strict **per-subtask budget** (max **3 total retries**, max **60 s** sim time) so batch runs never hang:

| Failure Code | Automated Recovery Action | Max Retries | If Exhausted |
| :--- | :--- | :---: | :--- |
| `ERR_PERCEPTION_EMPTY_MASK` / `PCD_SPARSE` | Pan `head_pan` $\pm 0.25\text{ rad}$ and re-capture; lower SAM 2 threshold by `0.05`. | 2 | Abort subtask & return `ExecutionReport(success=False)`. |
| `ERR_MESH_NON_WATERTIGHT` | Run `trimesh` hole-fill/voxel-remesh; if still invalid, fall back to `obb_presets` (eval mode: log failure). | 1 | Abort subtask. |
| `ERR_IK_UNREACHABLE` / `ERR_PLANNER_COLLISION` | 1) Try next-ranked grasp candidate. 2) Try opposite `arm_side`. 3) Trigger **Collision-Safe Desk Adjustment** ($\Delta z = \pm 0.10\text{ m}$). | 3 | Abort subtask. |
| `ERR_TACTILE_NO_CONTACT` | Open hand, retract $8\text{ cm}$, re-perceive with active Look-At, retry with next candidate. | 2 | Abort subtask. |
| `ERR_LIFT_SLIP` | Stop lift, open hand, retract to `HOME`, re-perceive dropped object, retry once. | 1 | Abort subtask (mark `recovered=True` if retry succeeds). |
| `ERR_PLACE_UNREACHABLE` / `MISSED_CARTON` | Adjust `desk_height` or shift drop point toward carton centerline; if still unreachable, abort. | 1 | Abort subtask. |

---

## 13. Autonomous Decision Playbook (If You Are Not There)

Subagents must follow these deterministic rules without pausing for human approval, logging any triggered rule to `results/decisions.log`:

1. **Cross-Desk Carton Unreachable by One Arm:** Do *not* build a mid-air bimanual handover in Phases 1–3. Move `carton` to center (`y = 0.0`) for single-arm demo collection.
2. **Variant B Meshing Fails Repeatedly ($< 50\%$ watertight):** Automatically switch Variant B's perception config from `sam2_adapointr_poisson` to `sam2_triposr_icp` (TripoSR + Open3D ICP) and continue benchmarking.
3. **cuRobo Installation Blocked on Host CUDA/PyTorch:** Immediately implement `MinkBimanualPlanner(BaseMotionPlanner)` (`@register_planner("mink_bimanual")`) as a drop-in fallback so Subagents 6 & 7 are never blocked.
4. **Recording Recovered vs. Clean Episodes:**
   * During **Base Demo Collection**, set `save_recovered_episodes: false` (discard episodes with slips/retries so ACT/DP learns clean, unimodal trajectories).
   * During **DAgger Rounds**, save **only the expert takeover recovery segments** into the DAgger dataset so the student explicitly learns how to recover from mistakes.
5. **Choosing Which Variant Generates the First 100 ACT Demos:** Pick whichever variant achieves the highest `place_success_rate` with `grasp_gen_time_s < 2.0 s` in the 50-trial benchmark (defaulting to **Variant D** if Variant C is within $5\%$).
6. **BiD Checkpoint Selection:** Save policy checkpoints every 25% of training epochs. Use the **25% checkpoint** as $\pi_{\text{weak}}$ and the **100% checkpoint** as $\pi_{\text{strong}}$ with default weights $\alpha = 1.0, \beta = 0.5, N = 16$.