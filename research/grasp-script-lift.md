# Scripted side-wrap lift

**File:** `/home/chip/Desktop/Robotics/openarm-discovery/research/grasp-script-lift.md`

**Status:** one headless confirmation. Not a family. Not a place. Not E1.

**Date:** 2026-12-03, 19:59 +05:30.

`scene.xml` was not edited. SHA-256 before and after: `dfb05e1d2ba3101a598667692f46bae76ecd15ccaef78c3bd055cd4b906b2e7e`. The cube is the in-memory geometry body at `(0.00, -0.34)`, settled to `z = 1.0797`. The close is the recorded side wrap `(1.15, 1.15, 1.15, 1.15, -1.05, 0.85)`. Receipt: `/tmp/confirm-side-wrap-lift.json`.

The arm was snapped to the teacher clear pose, then glided through approach, descend, and close. The lift is the teacher lift segment from that closed pose. It is not a reset to zero.

## What this run measured

| Point | Cube | Palm | Finger contacts |
|---|---|---|---|
| Rest | `(0.000, -0.340, 1.0797)` | — | none |
| After descend, before close | `(0.0085, -0.3379, 1.0845)` | `(-0.0074, -0.3703, 1.1079)` | index only |
| After close, before lift | `(0.0041, -0.3411, 1.0844)` | `(0.0068, -0.3627, 1.1187)` | index, middle, ring, thumb |
| After the lift segment | `(-0.0504, -0.3560, 1.2095)` | `(-0.0293, -0.3709, 1.2387)` | index, middle, ring, thumb |

| Check | Number | Bar in the words table | This run |
|---|---|---|---|
| Palm to planned grasp target, before close | 33.1 mm | under 8 mm | Fail |
| Palm to cube center, before close | 43.0 mm | — | Not a reach miss of 0.118 m. Not under 8 mm. |
| Finger contacts before the lift | 4 | at least 2 | Pass |
| Finger contacts after the lift | 4 | at least 2 | Pass |
| Palm rise on the lift segment | 12.00 cm | 8 cm | Pass. Recorded. |
| Cube rise on the lift segment | 12.51 cm | more than 3 cm | Pass. Recorded. |
| Cube off the desk | bottom at `z = 1.1795`, 12.85 cm above desk `z = 1.051` | a frame of the cube off the desk | Height only. No frame saved in this run. |

Scratch IK errors on the same plan, not live tracking: clear 1.1 mm, side 0.1 mm, grasp 0.0 mm, up 0.1 mm. The live palm did not reach that grasp target.

The unnamed geom contact present before the lift is gone after it. Remaining contacts are `right_index_mesh_coll_2`, `right_middle_mesh_coll_2`, `right_ring_mesh_coll_2`, `right_thumb_coll_mesh_1`, and `right_thumb_hull_mesh_2`.

A further continue from the already lifted pose, not from the desk, raised the cube another 7.22 cm to `z = 1.2817` and the palm another 7.59 cm to `z = 1.3146`. The same four digits stayed in contact. Continue errors were 4.1, 5.3, 5.8, and 3.6 mm. That second hop is not an 8 cm lift. The 12.00 cm palm rise above is the recorded one.

## What this is not

- Not an 8 mm approach. 33.1 mm fails the hold word even though the rise and the contacts passed.
- Not a cleared family. One pose, one cube, one neighborhood, one trial. Not 8/8.
- Not a place. This run did not lower, open, or withdraw. The earlier raised-floor set-down (cube `z` 1.104 before open, 1.100 after, drop 0.4 cm, relative to the carton about `[-0.024, 0.059, 0.047]`) was not repeated here. That set-down is still not a place into the original deep carton.
- Not a license to record demos or train.
