# Public-only VLM grounding setup

Run from the repository root (Python 3, standard library only):

```sh
env -i PATH=/usr/bin:/bin python3 -I -B vlm/smoke.py
```

The smoke reads only `plan.json` and `fixture.json`. Its synthetic reference box and hand-written responses exercise response parsing, pixel conversion, box scoring, abstention and false presence. It does not load images, execute a model, call a provider, or produce benchmark scores. The condition tags exercise scoring routes, not actual image degradation.

## Side-by-side outcome review

From the repository root, with the locked environment installed, use a **new** directory outside the checkout:

```sh
env -u PYTHONSAFEPATH .venv/bin/python -m vlm.evaluate prepare /path/to/new-run
env -u PYTHONSAFEPATH .venv/bin/python -m vlm.evaluate baseline /path/to/new-run/manifest.json /path/to/new-run/baseline.jsonl
env -u PYTHONSAFEPATH .venv/bin/python -m vlm.evaluate review /path/to/new-run/manifest.json /path/to/new-run/review /path/to/new-run/baseline.jsonl
```

`prepare` creates two procedural images and four probes per base. `baseline` runs a color heuristic, not a VLM. To add a model, give it the manifest's exact `prompt` and image, and write one JSONL row per attempted case: `case_id`, `model`, `revision`, `manifest_sha256`, `latency_ms`, exact response as the string `raw`, and `error` on failure. Pass multiple response files to `review`. Preserve vendor-native answers if a separate adapter converts coordinates. The HTML review shows overlays and raw answers, while `scored.jsonl` and `counts.json` retain failures and missing responses without assigning an overall rank. For mask annotations set `box` to null and provide `mask` and `mask_sha256`; the mask must be aligned with the image and use nonzero pixels for the target. The evaluator is offline; manifest labels are not authorization to upload data. The short written checklist, with model pages and what was actually timed, is `../openarm-discovery-planning/G/vlm-tests-short.md`. Action models and the sim teacher come first.

`python -m vlm.run_adapter --help` describes the local model adapter: supply argv as JSON (no shell), with `{image}` and `{prompt}` as separate arguments. The adapter should print only the answer to stdout and diagnostics to stderr. Timeouts and nonzero exits are recorded, not dropped. For Gemini, `python -m vlm.run_gemini_procedural --help` describes a separate, opt-in entry point for the exact generated suite only. It requires `google-genai==3.6.1`, an owner-verified free-tier project with billing disabled, and `GEMINI_API_KEY` supplied locally. It cannot be used for benchmark uploads or private data.

## Public data gate

`plan.json` links the ARMBench publisher page and the LOCO paper. The target is **30 distinct base images**, 15 per source if feasible; none have been selected or downloaded. Public discoverability does not establish permission. Before selecting or acquiring assets, verify the official distribution and exact subset terms, record the terms URL, license/version, checked date, and permitted uses, and leave any unresolved source on hold. Local use, hosted processing and redistribution are distinct permissions. Never send private rig imagery, renders, or other private assets to hosted inference. The procedural Gemini adapter does not establish account access.

## Freeze before inference

For each base image record `source`, `subset`, `image_id`, `asset_sha256`, `width`, `height`, `target_label`, `annotation_id`, `annotation_type` (`mask` or `box`), and `absent_target_label` (visually confirmed absent). Freeze the ordered list and any split imbalance before observing model outputs. Each image gets four paired probes: clean, blur, low light, and a named-absent query on the clean image. Freeze preprocessing, transform strengths and seeds before inference; retain the original field of view and aspect ratio. Never count derived probes as additional base images.

The prompt requests one strict JSON object: `{"valid":true,"point":[x,y]}` or `{"valid":false,"point":null}`. The point uses `[0,1]` coordinates from the top-left of the full image. Convert to original pixel indices by multiplying by `width-1` and `height-1` respectively and rounding halves up. The local fixture uses inclusive pixel boxes. For real evaluation, report point-in-mask separately from point-in-box; track present abstentions, absent abstentions, false presence, and parse failures separately, with denominators by condition. Record model ID/revision and one row per image, model and condition; the point-only contract does not produce a box IoU.
