# PG1 qualification: what the right arm actually did

**Use Path A to reproduce the simulated cube-to-carton task. Do not connect it to motors.** The new `sim_a` module is independent of ACT. It estimates the requested cube center from the colored top face in registered RGB-D. It estimates the carton floor using the rim and a known carton dimension, solves arm poses from those estimates, and checks measured jaw width, tool height and floor freshness. No object pose, contact, segmentation, expert action or success flag enters the controller. It assumes upright 36 mm red/blue cubes, a plain carton of the simulated dimensions, and a fixed calibrated view. It is not a controller for arbitrary packages.

## Frozen test

Ten consecutive randomized layouts not used for controller tuning (634210–634219). The scene was fully reset once per color: **20 autonomous attempts**. A pass required an opposed lift, carry, supported release, stable placement and arm withdrawal, with no recorded native errors. The predeclared bar was at least eight successes per color, zero forbidden-contact or distractor/carton-displacement events, and independent replay. A refusal would count as a miss.

| Requested cube | Placed | Attempts |
|---|---:|---:|
| Red | 10 | 10 |
| Blue | 9 | 10 |

All 20 recorded action sequences reproduced their native scores. The portable modules in `sim_a/`, given the original fixture calibration and robot-only model, regenerated all 20 sequences exactly. The 19 successful releases had the entire target footprint inside the opening and floor support at release. **Blue 634213 failed**: while lifting, pad opposition was lost and external support registered. The cube eventually settled in the carton, but the failure stayed on the score. No run registered forbidden collision, distractor displacement or carton displacement beyond the scorer's thresholds.

**Sensor-loss controls:** With blank depth at the start, the controller did not reach. When depth disappeared *after* acquisition, it continued the approach and carry using the earlier survey and measured joints, but did not open at the carton. This is not an immediate stale-camera stop, a collision planner, or a physical support witness. A valid jaw opening is not proof of a retained load. Hardware requires an independent watchdog, interlock and validated support/clearance evidence; neither replay nor the inspection tool provides them.

## Running the right component

- **Inspect an unpowered stationary capture:** from the repository root, after `capture_ros` and installation per [README](README.md), run `python -m pg1_handoff.sim_a.inspect_survey capture.npz --request blue`. It uses only the initial 640×360 survey and the capture's calibration. Output is a candidate cube center, carton floor center and rim height in metres (or `null`). Compare against independent physical measurements. No IK, joint target, ROS publisher or motor command is created. This does not reproduce a 20-step-per-second closed loop on a recording.
- **Reproduce simulation:** the owner's private replay kit generates the action sequences from camera and joint inputs, then scores them from a separate reset. The original rig scene, meshes and calibration are **not** distributed on GitHub. The Python adapters here take your supplied calibration and a seven-hinge robot-only chain. For the reference stack use MuJoCo 3.3.7 and SciPy 1.14.1 in addition to the shadow requirements. Never substitute simulator calibration for a real camera.
- **Synthetic ROS capture:** on the same host using ROS 2 Jazzy with Fast DDS, select `pg1_handoff/sim_a/fastdds-local.xml` with `FASTRTPS_DEFAULT_PROFILES_FILE` in both processes and `RMW_IMPLEMENTATION=rmw_fastrtps_cpp`. This SHM-only profile is for local participants, not networked cameras. In the test fixture the publisher waited for matching at both ends on all three streams before tick zero. All ten 100-frame recordings had consecutive 50 ms sensor timestamps; maximum skew was 8 ms. Missing depth and injected 14 ms skew each correctly caused refusal without a saved capture. This is not a real-camera rate or a hard real-time guarantee.

## Learned comparison — not promoted

The original CPU ACT pilot placed 0/10. A separately trained Qwen + recurrent ACT hybrid now predicts sensor-conditioned arm keyposes and action chunks using a demonstration-derived timing and jaw template. It is **not end-to-end learned**, and the geometric controller never takes over. The latest CPU candidate placed 7/10 on development starts: seven accepted Qwen selections all placed, and three conflicting selections were refused. Independent closed-loop evaluation with exact archived genuine Qwen replies on the five original test layouts placed 4/5. Neither set substitutes for the frozen 20-request promotion bank. No learned checkpoint is released here as a working robot policy. The requested Colab A100/G4 training did not run; local CPU training is not a substitute for that claim.
