# 100 new simulated placements

Both frozen controllers placed the requested cube in the carton on every trial in this bank. The modular controller (A7a) used a fixed RGB-D camera, measured joints, a color tracker and guarded kinematics. B7a sent a fresh camera-derived request to local Qwen3-VL-2B-Instruct, then used the selected pixel and metric depth with its trained recurrent ACT controller. Neither path used expert actions. **These are simulation results, not clearance for powered hardware.**

| Strict placements | Red | Blue | Total |
|---|---:|---:|---:|
| Modular (A7a) | 25/25 | 25/25 | 50/50 |
| Live Qwen + ACT (B7a) | 25/25 | 25/25 | 50/50 |

**Design.** We fixed the next 25 consecutive layouts (seeds 648747–648771, inclusive) before scoring. Each layout was reset independently for red and blue on each path: 100 rollouts, **25 distinct layouts** and 50 paired requests. No rejected starts, substitutions, retries or tuning on these layouts. The two paths started at identical measured simulation states for all 50 paired requests. The strict scorer required supported placement, settling, and no disqualifying contact or displacement.

**Verification.** The independent audit reproduced all 100 full score records exactly from their commands on fresh native resets. No forbidden contacts/displacements or runtime errors were recorded. All 50 new Qwen replies selected the requested candidate; ACT accepted every cue and executed 3,650 decoder forwards. Qwen saw two camera crops **and** a measured color inventory: this tests the full handoff, not unaided color recognition. Both controllers passed the same 50 requests; this bank establishes no advantage for the learned controller. It covers two colored cubes and a carton, not arbitrary objects or physical hardware.

[Per-trial results](trials.csv) · [Run instructions and private prerequisites](../README.md) · [Geometric controller source](../source/A7a/controller.py) · [ACT motion policy source](../source/B7a/policy.py). The source snapshots match the tested actor files byte-for-byte. The matching calibration, private rig and weights are not distributed in Git.
