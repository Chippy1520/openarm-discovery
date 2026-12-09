# PG1 v1 sensor-only demonstration export

Private corpus: `parallel_gripper/color_pack/local/channa-sensor-pilot/data` in the primary workspace, **not** in this worktree. Point the ACT trainer's data argument at that directory. `manifest.json` indexes complete episodes; `verification.json` records the checksum readback. This is an offline simulation corpus, not a learned-policy success result.

| Original split | Episodes | Pre-command rows | Red / blue episodes | Real Qwen / missing / abstained episodes | Valid cue rows |
|---|---:|---:|---:|---:|---:|
| Train | 40 | 11,600 | 20 / 20 | 40 / 0 / 0 | 11,600 |
| Validation | 5 | 1,450 | 3 / 2 | 0 / 5 / 0 | 0 |
| Test | 5 | 1,450 | 2 / 3 | 5 / 0 / 0 | 1,450 |

Neither request class is absent. **Validation entirely lacks a real VLM cue** and is a missing-cue diagnostic, not a valid-cue model-selection benchmark. Preserve the test split. For cue-conditioned tuning, use an inner split by whole training layouts. All 50 source seeds and survey archives are distinct. An independent audit of the source layout identities (not used in the exporter) found 40/5/5 distinct layouts and zero pairwise overlaps. Ten of the 55 archived calls were fresh evaluation surveys without matching demonstrations; none was joined by proximity or reused.

## Training boundary

- Exact NPZ allowlist: `rgb` uint8 `[T,90,160,3]`; `depth_mm` uint16 `[T,90,160]` (optical Z; zero invalid); `q` float32 `[T,8]`; `world` float32 `[T,32]`; `vlm` float32 `[T,4]`; `action` float32 `[T,8]`; `t` float64 `[T]`. The collector samples the image and measured joints **before** the corresponding 20 Hz command. Actions are absolute joint targets (seven radians and full jaw gap in meters), **labels only**. Time orders observations; not a policy clock input. Splits, seeds, hashes and filenames are indexing/audit metadata only.
- The exporter pins the verified source manifest and fixed-camera verification receipt, checks every source episode and survey checksum, and reads only whole-frame survey RGB-D. No source cue, focused crop, mask, object pose, trajectory phase, outcome, or exact-control archive is an input. All original accepted episodes are retained without selection by VLM correctness. These are successful expert demonstrations by original collection design, not a representative sample of failures.
- `WorldModel` starts fresh each episode and receives only the request, current RGB-D, measured q and current timestamp. Projection uses the fixed D455 calibration for the 160×90 exposures. The rig base coincides with the simulation world; optical-to-MuJoCo camera axes are `diag(1,-1,-1)`. No per-episode pose calibration or future smoothing.
- `survey_cue` verifies the 640×360 survey RGB hash, request, raw response model, finish status and answer. It reconstructs A/B presentation order from image/depth components and the historical shuffle seed and checks the recorded proposal order. The **raw server letter**, not the cached `uv`, selects the point. The seed reproduces display order only, not a policy feature. Output is `[u,v,optical_z_m,valid]` with normalized pixel centers. Freeze this initial cue for the episode. Missing calls, abstention, or unsupported depth give four zeros; corrupt/mismatched receipts stop the build. Never replace a missing response with a color heuristic. This exporter uses existing calls only; it does not require a running VLM or send images anywhere.

## Reproduce or verify

From the handoff worktree, with Python ≥3.10, NumPy and OpenCV installed (`/usr/bin/python3` on the collection machine):

```sh
L=/path/to/private/collector-output
D="$L/channa-sensor-pilot/data"
/usr/bin/python3 -m pg1_handoff.data "$D"                          # verify existing corpus
PG1_SOURCE_LOCAL="$L" /usr/bin/python3 -m pytest -q --import-mode=importlib pg1_handoff/test_data.py
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -m pg1_handoff.data "$D-rebuild" --source-local "$L"
```

The builder refuses an existing destination, uses a private staging directory and publishes only after reading all episodes back. No raw server responses or GT sidecars are copied. Initial manifest SHA-256: `60c9a8328fc0a9c6a1c360400bc2827820fd818aa60a2b81d0a2fb6e844840e2`. Pin this when comparing runs; the verifier checks episode hashes against the supplied manifest, not against an external signature.
