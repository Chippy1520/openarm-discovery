# Public-only VLM grounding setup

Run from the repository root (Python 3, standard library only):

```sh
env -i PATH=/usr/bin:/bin python3 -I -B vlm/smoke.py
```

The smoke reads only `plan.json` and `fixture.json`. Its synthetic reference box and hand-written responses exercise response parsing, pixel conversion, box scoring, abstention and false presence. It does not load images, execute a model, call a provider, or produce benchmark scores. The condition tags exercise scoring routes, not actual image degradation.

## Public data gate

`plan.json` links the ARMBench publisher page and the LOCO paper. The target is **30 distinct base images**, 15 per source if feasible; none have been selected or downloaded. Public discoverability does not establish permission. Before selecting or acquiring assets, verify the official distribution and exact subset terms, record the terms URL, license/version, checked date, and permitted uses, and leave any unresolved source on hold. Local use, hosted processing and redistribution are distinct permissions. Never send private rig imagery, renders, or other private assets to hosted inference. No provider credentials, adapter, or model access are configured here.

## Freeze before inference

For each base image record `source`, `subset`, `image_id`, `asset_sha256`, `width`, `height`, `target_label`, `annotation_id`, `annotation_type` (`mask` or `box`), and `absent_target_label` (visually confirmed absent). Freeze the ordered list and any split imbalance before observing model outputs. Each image gets four paired probes: clean, blur, low light, and a named-absent query on the clean image. Freeze preprocessing, transform strengths and seeds before inference; retain the original field of view and aspect ratio. Never count derived probes as additional base images.

The prompt requests one strict JSON object: `{"valid":true,"point":[x,y]}` or `{"valid":false,"point":null}`. The point uses `[0,1]` coordinates from the top-left of the full image. Convert to original pixel indices by multiplying by `width-1` and `height-1` respectively and rounding halves up. The local fixture uses inclusive pixel boxes. For real evaluation, report point-in-mask separately from point-in-box; track present abstentions, absent abstentions, false presence, and parse failures separately, with denominators by condition. Record model ID/revision and one row per image, model and condition; the point-only contract does not produce a box IoU.
