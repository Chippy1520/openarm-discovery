# OpenArm carton packing | scenario starters

**Status: proposed only.** These are design specs, not scene configurations, replays, measured results or authorization to operate hardware. No private imagery or assets were used. Public source IDs refer to the [source audit](source-audit.md); no source in that audit demonstrates these exact tasks.

## Shared workflow and view

Request or task ID → identify intended item → approach and grasp → lift clear and check retention → transport above the rim → release → withdraw → verify. Use a **fixed D455 view** for the first pass: pickup, rim, item on release and withdrawal must be observable; confirm visibility before freezing layouts. Use same-tick measured joint state for policy input if needed. Additional viewpoints or simulator state may diagnose or score trials but must not silently become policy inputs. A visually likely placement and a physically valid placement are separate checks.

**Proposed first-attempt success:** correct item lifted and transported, released entirely inside the carton relative to its frame, settled for a predeclared dwell after withdrawal, with no forbidden contact or excessive carton motion. Before scoring, calibrate allowed contacts, displacement and dwell; log wrong target, no grasp, slip/drop, rim collision, stuck release and failed verification separately. Log retries separately. VULCAN supports observing wrong-item and neighboring-item disturbance risks; ROBIN supports comparing a heuristic baseline to a modification. The carton sequence and success rules are local design inferences.

## S1 — One rigid box into an open carton · first scored candidate

- **Sequence/manipulands:** one small rigid box, one movable open carton; pick, lift above rim, release and withdraw. Park the second arm; try one repeatable grasp preset and a camera-based scripted baseline before learning.
- **View/grasp/failure:** D455 must view the box and release zone; check finger clearance and retention before transport. Likely diagnostic failures: box slip, rim strike, box still held or not fully contained.
- **Pass/data:** shared success rule. Public imagery may inform appearance checks, not servo actions. Needs local contact/visibility trials and action-labeled sim demonstrations or separately approved future teleop before ACT. ALOHA and LEROBOT-ACT motivate a comparator only.

## S2 — Select the requested item from two · target selection

- **Sequence/manipulands:** small box and bottle, same open carton. On each frozen layout, issue two separate reset-matched requests, one for each item; also swap positions across layouts. One arm; validate shape-specific grasps independently before comparing selectors.
- **View/grasp/failure:** D455 must distinguish both items and the placement zone. Track wrong-item choice and non-target disturbance separately from bottle slip or placement failure.
- **Pass/data:** requested item alone meets the shared rule while the non-target remains within a calibrated disturbance tolerance. Public annotated imagery (pending audit) could help grounding checks only; collect paired request/action episodes for a learned policy. SMOLVLA motivates a conditional language comparator, not a compatibility claim.

## S3 — Pack two items in sequence · placement order

- **Sequence/manipulands:** box and bottle, one carton. Script two placements with a one-arm baseline; on matched resets compare candidate orders while holding grasp execution fixed. Use one validated grasp per item.
- **View/grasp/failure:** D455 must show available space and whether the first item moves during the second release. Likely failures: second approach blocked by the rim or first item, first item displaced or tipped.
- **Pass/data:** both items are contained and stable after withdrawal, with disturbance of the first item within a predeclared tolerance. Needs sequence-level sim or future teleop data and failure examples. Public stills cannot verify this sequence.

## S4 — One hand stabilizes the carton, the other places · bimanual stretch

- **Sequence/manipulands:** matched S1 box and free-carton starts. Keep a stabilizing hand in contact with the carton while the placing hand releases, then withdraw both. Compare with the best one-hand strategy under identical geometry, starts and attempt budgets; do not fix the carton in either condition.
- **View/grasp/failure:** check D455 occlusion from both arms; separate stabilizing contact from unsafe arm/hand interference. Likely failures: carton slide or tip, occluded release, interference on withdrawal.
- **Pass/data:** shared placement and settling criteria after both hands withdraw; record carton displacement and collisions separately. Call two hands necessary **for the tested condition only** if the single hand must release its brace to place and systematically loses the carton-position tolerance, while simultaneous stabilization rescues those matched cases without introducing other violations. If one hand passes, report no demonstrated need. Needs matched contact trials and paired arm traces; ALOHA is precedent for bimanual learning, not validation of stabilization here.

## Before promoting a scenario

Confirm D455 coverage, reach and contact feasibility; freeze layout IDs, starts, allowed contacts, score thresholds and attempt budget before comparison. Track **proposed → scene configured → scripted success measured → learned success measured** independently. A successful S1 cannot establish language benefit, sequencing benefit or a bimanual advantage. Keep S4 optional until the S1 baseline can be scored.
