# Brace and place

## Goal
One carton and one cube on the desk. Cube starts outside, with a gap. Right hand carries it in. Left hand braces without shoving the carton. Arms start above the desk.

## Constraints
- Do not edit scene.xml.
- Do not drop the cube in. Lower it while held, then release.
- No other objects on the desk.
- Do not show the user until repeated random layouts pass.

## Milestones
- [ ] M1 — clean start: one carton, one outside cube, hands above the desk
- [ ] M2 — a grasp lifts the cube
- [ ] M3 — brace holds the carton still and the cube is lowered in
- [ ] M4 — at least 8 of 10 random layouts pass
- [ ] M5 — user review after that gate

## Current state
- Active milestone: M5 user review
- Last verified result: 8/8 seeds passed. Hands start above the desk. Cube starts about 34 cm outside the carton. Right hand carries it down into the carton. Left hand braces after the place. Carton shift at most 0.1 cm.
- Next exact action: user review of `/tmp/demo-scenes/brace/place.mp4`
- Blockers: the random band is only about 2 cm. Wider starts still clip the carton on the approach.

## Decisions
- 2026-12-03: use the side grasp that already lifts, start from its clear pose, lower while closed, then brace slowly from outside.

