# PG1 observation-only memory policy

This policy imitates the expert's eight action commands. It does not call a VLM or a simulator: pass the prepared grounder's cue and the causal world tracker output. A low action error is not a successful grasp or placement.

## Run from the repository root

Requires Python 3.11+, NumPy and PyTorch (tested on Torch 2.5.1 CPU). `DATA` contains the prepared `manifest.json` and episode NPZs. Use a new `RUN` directory. The data preparation/verifier is responsible for expert-label and grounder provenance.

```sh
python -m unittest -v pg1_handoff.test_model
python -m pg1_handoff.train --data "$DATA" --out "$RUN" --steps 100 --device cpu --batch-size 8 --eval-every 25
python -m pg1_handoff.train --data "$DATA" --out "$RUN" --steps 200 --resume "$RUN/last.pt"
python -m pg1_handoff.train --data "$DATA" --out "$RUN" --eval "$RUN/best.pt" --split test
```

`--steps` is a total update count. For CUDA specify `--device cuda` on each command. Resume restores batch size, optimizer LR, KL weight, architecture and RNG state; use the same device, software and CPU thread count for reproducibility. GPU bitwise determinism is not guaranteed. Validation runs at each checkpoint interval and final update; test evaluation is explicit. `--cache-episodes` bounds decompressed episode storage (default 4); increasing it can reduce repeated NPZ decompression on hosts with sufficient RAM.

## Model and timing contract

Only `rgb` (uint8 H×W×3), `depth_mm` (uint16 H×W), `q` (float32[8]), `world` (float32[32]) and `vlm` (float32[4]) enter the policy. The trainer rejects unexpected NPZ fields; `action` is supervision and `t` is for clock validation only. Samples never cross an episode boundary. Layout seeds cannot span splits. State and action channel means/stds are fitted on train rows only, and stds floored at 1e-4. The sampler is uniform over train time indices with replacement.

RGB is scaled to [0,1]; metric depth (metres) and a valid-depth plane exclude 0 and 65535 mm. A small CNN preserves a 3×3 spatial grid. Its features fuse with normalized measured state and the survey cue `[u,v,optical_z_m,valid]` (invalid cue zeroed). A GRU reads up to `history` frames ending at the current observation, ignoring left padding. The transformer decodes `chunk` learned parallel queries over the final memory and a latent token. During training only, a GRU encodes valid target actions starting at the current frame into a diagonal Gaussian posterior conditioned on memory. Loss is normalized masked L1 plus `beta` times KL to the standard normal. No padded end targets contribute. At inference the latent is zero, with no sampling or access to labels.

```python
from pg1_handoff.model import Stream, load_policy
stream = Stream(load_policy(checkpoint, device='cpu'))
stream.reset()                       # at every new episode or request
chunk = stream.step(observation)     # dict of the five unbatched arrays above
next_command = chunk[0]              # numpy [8], in recorded action units
```

Call once per consecutive observation; the stream encodes only the new image and replays the GRU over a bounded token history to match training. It does not perform actuator clipping, planning or execution. Start a separate stream for each environment. Batch prior API: `policy(obs, history_mask)` with leading `[batch, history]` dimensions, boolean mask, and outputs `[batch, chunk, 8]`.

## Artifacts and interpretation

`last.pt` and `best.pt` use the same v1, `weights_only=True`-loadable dictionary. Each file is atomically replaced independently. `best.pt` minimizes full validation normalized MAE under the deterministic prior; resume `last.pt` in its original directory. Keys:

- `version`, `config` (`width`, `history`, `chunk`, `latent`, `image_size`), `model` (weights and state/action means/stds), `optimizer` (AdamW state and parameter groups).
- `step`, `best`, `beta`, `batch_size`, `data_sha256` (manifest bytes followed by binary episode SHA-256 digests in manifest order; resume/eval reject changes).
- `sampler_rng`, `torch_rng`, `cuda_rng` (current CUDA device or None), `metrics`.

`metrics.json` contains the last update's `train_loss`, `train_l1`, `train_kl`, step, best score and validation metrics. `eval-{val,test}.json` records the selected checkpoint step plus split metrics. All anchors are evaluated; overlapping chunks count a target once per valid prediction horizon. Reports include anchor and valid chunk-step counts, MAE per action in original units, mean seven-joint MAE in radians, jaw MAE in recorded units, and mean train-std-normalized MAE. Do not average arm and jaw in raw units to rank models.

**Synthetic CPU smoke, not task performance:** three tests cover field and split rejection, train-only statistics, both padding boundaries, streaming/batch agreement, reset, model reload, dataset-change rejection and bitwise two-update resume. On five artificial held-out anchors (12 valid horizon steps), best validation normalized MAE 6.4110; best checkpoint test normalized MAE 12.9744. These are deliberately shifted random fixtures, not measured robot behavior.
