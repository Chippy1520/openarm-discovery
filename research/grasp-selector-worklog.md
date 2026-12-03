# Grasp selector trials

## Goal
Test three hand poses on Kenney meshes and composed items. Fit a size-only grasp selector. Do not claim a grab without lift footage.

## Constraints
- No scene.xml edits. No second GUI viewer. No touch channels. No ACT.
- Hold: approach < 8 mm, two contacts before and after, item rise > 3 cm on an 8 cm palm lift, plus a frame.

## Milestones
- [x] M1 — runner exists and one bottle frame is saved
- [x] M2 — agent tables for bag, carton, mug, can, book
- [x] M3 — selector.json written from those tables
- [x] M4 — footage checked before any success sentence

## Current state
- Active milestone: none
- Last verified result: 18 trials, 0 holds. Selector abstains. Frames checked for bottle, bag, carton, and can.
- Next exact action: do not collect packing demos. A grasp family is still empty.
- Blockers: no pose lifted an item.

## Decisions
- 2026-12-03: selector uses measured size only. Camera is not an input in this pass.
- 2026-12-03: bag.stl is a rigid Kenney mesh, not cloth.

## Artifacts
- research/grasp-selector-plan.md — plan — written
- /tmp/grasp_trials.py — runner — not written yet
