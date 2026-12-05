# Task

## Goal
Gate 1 lift with `local_contact_opt`: object z rises at least 0.08 m and stays there for 1.0 s with opposing FSR. No demos, no Colab, until that is true from a real approach.

## Constraints
- No VLM. No fabricated scores. No OBB for Gate 1.
- A teleported pose is a diagnostic, not a pass.

## Milestones
- [x] M1 — contact optimizer puts thumb and index on opposite faces. Kinematic site error on `item_box` was 5 mm and 12 mm.
- [ ] M2 — stable 0.08 m hold from a non-teleported approach.
- [ ] M3 — bottle, then place, then 7/10.

## Current state
- Active milestone: M2
- Last verified result: from the solved joints, a physics close gets opposing contact (index 19 N, middle 17 N, thumb 76 N). A vertical lift reaches about 0.10 m, then the 1.0 s hold sags to a stable **0.068 m**. The box stays near its start xy. Not 0.08 m. The bottle solver did not converge within 3.5 cm. Cartesian approaches either miss the solved joints or shove the box before the close.
- Next exact action: reach `q_arm` without moving the object, then hold a higher support so the sag stays above 0.08 m.
- Blockers: approach path and 1.2 cm of hold sag.

## Decisions
- 2026-12-04: council verdict is to keep the contact optimizer and reject OBB, but not to claim Gate 1. The teleport result is diagnostic only.

## Artifacts
- `src/grasp/local_contact_opt.py` — solver written, kinematic box contacts verified, physics hold not at the gate.

## Runs
- Teleport close + vertical lift + 1 s hold: min delta_z 0.0683 m, end 0.0683 m, opposing FSR true, box [0.074, -0.158, 1.144].
