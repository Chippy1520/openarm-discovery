# Scripted set-down: raised floor, then a lower floor

**File:** `/home/chip/Desktop/Robotics/openarm-discovery/research/grasp-script-place.md`

**Status:** measured. Not a place. Not a training row. `scene.xml` was not edited. Nothing was welded.

**Date:** 2026-12-03.

The right arm uses the side wrap that lifts a cube near `(0, -0.34)`, carries it over the carton, lowers while the fingers stay closed, then opens and pulls back. The carton is the free body from the geometry stage. Floor and wall sizes are changed only in the in-memory spec. Runner: `/tmp/grasp_script_place.py`. `scene.xml` sha256 before and after every trial: `dfb05e1d2ba3101a598667692f46bae76ecd15ccaef78c3bd055cd4b906b2e7e`. File mtime is still 2026-12-02.

Drop is cube `z` at the start of the open, minus cube `z` after the hand has left and the cube has settled. Positive means the cube fell.

## The raised-floor geom does not stay raised

The earlier receipt used `carton_floor` pos `z = 0.062`, size `z = 0.008`, and walls cut to 3 cm half-height at pos `z = 0.10`. That receipt said the drop was 0.4 cm and the relative pose was about `[-0.024, 0.059, 0.047]`.

Those geoms were compiled again. No weld. The shortened walls do not reach the desk, so the free carton sinks until the floor slab does. Settled carton body `z = 0.996`. World floor top is `1.066`, on the desk, not 7 cm up. The hand then cannot take the next 2 cm (IK error 88 mm at height 0.08 above the sunk body). It opens from cube `z = 1.102`.

That is not the 0.4 cm receipt. The pose is not the same either.

## Two repeats of that geom

Same start. Same geoms. No pose noise. Both runs matched.

| Run | Open z | Settle z | Drop | Inside | Hand clear | Carton XY shift | Floor top |
|---|---|---|---|---|---|---|---|
| 1 | 1.102 | 1.095 | **0.67 cm** | yes | yes | 0.21 cm | 1.066 |
| 2 | 1.102 | 1.095 | **0.67 cm** | yes | yes | 0.21 cm | 1.066 |

Four finger contacts before the open (index, middle, ring, thumb). None after. The cube is on `carton_floor`. Relative to the sunk carton body, the pose is `[-0.058, 0.033, 0.100]`. Frame: `/tmp/demo-scenes/setdown/raised-2-d455.png`. The earlier frame `/tmp/demo-scenes/setdown/d455.png` was not overwritten.

A third run with a tighter "already on the floor" test could not go lower. Same open, same 0.67 cm drop.

0.67 cm is under 1.5 cm. It is still not a deep-box place. The support is a sunk slab on the desk, not the carton floor inside a deep opening. The 1 cm fall bound in [grasp-learn-gate.md](grasp-learn-gate.md) is not retuned, and this row is not a pass of it.

## One lower floor, then lower still

Walls stayed at pos `z = 0.10`, half-height 3 cm. Only the floor pos `z` was lowered. The free body sinks less, and the world floor top stays `1.066`. The drop does not grow past 1.5 cm.

| Floor pos z | Carton settled z | Floor top | Open z | Drop | Inside |
|---|---|---|---|---|---|
| 0.062 (the repeat) | 0.996 | 1.066 | 1.102 | 0.67 cm | yes |
| 0.040 | 1.018 | 1.066 | 1.103 | **0.80 cm** | yes |
| 0.020 | 1.038 | 1.066 | 1.104 | 0.82 cm | yes |
| 0.000 | 1.058 | 1.066 | 1.104 | 0.83 cm | yes |

The requested lower floor is the 0.040 row. Drop 0.80 cm. The cube stayed inside. Carton XY shift 0.40 cm.

## When the drop would exceed 1.5 cm

The hand, still holding, bottoms out at cube `z = 1.096`. The next 2 cm of palm target fails IK (error 48 mm). That limit was measured with short walls whose bottoms sit on the desk, so the body does not sink, and with the original thin floor (top `z = 1.054`). The cube settled at `1.083`. **Drop 1.25 cm.** Still inside. Carton XY shift 0.14 cm. Hand clear. Frame: `/tmp/demo-scenes/setdown/short-deep-lower-d455.png`.

A fall over 1.5 cm from that open height would need a settle below `1.081`, so a floor top below `1.051`. That is the desk, not a floor inside the carton. Every floor that still sits on the desk, with walls short enough for the hand to enter, stayed at or under 1.25 cm:

| Floor top z | How the body was held up | Drop |
|---|---|---|
| 1.148 | wall bottoms on the desk, floor above the walls | −0.05 cm (set onto the shelf) |
| 1.120 | same, earlier stop | 1.16 cm |
| 1.090 | same | 0.61 cm |
| 1.070 | same | 0.36 cm |
| 1.066 | specified short walls, body sinks onto the slab | 0.67 cm |
| 1.054 | wall bottoms on the desk, original thin floor | **1.25 cm** |

The floor must be below about `z = 1.051` before this set-down's drop exceeds 1.5 cm. No free carton on this desk can present that floor. Lowering `carton_floor` pos `z` does not do it: the body follows the slab down to the desk, and the hand still reaches.

The original tall walls are a different failure. At the 0.14 m waypoint the fingers lose the cube (last held `z = 1.180`) and the carton is shoved 6.2 cm. The cube is already on the floor before the open. That fall is about 9.7 cm during the lower, not a set-down, and not the 5 cm open-from-1.14 receipt. Do not use it as the 1.5 cm floor height.

## What this does not unlock

- Not a repeat of the 0.4 cm receipt. The measured repeat is 0.67 cm, twice.
- Not a lower-while-held release onto the deep carton floor. The deep opening still knocks the cube out.
- Not a pass of the 1 cm fall bound. 0.67 cm on a sunk slab is not that bound.
- Not a license to record, export, or train.

## Next

Do not weld the carton to keep a floor in the air. Do not edit `scene.xml`. A place still needs the cube lowered while held onto the real carton floor, inside the opening, with the carton unmoved. This search did not find a floor height where a clean set-down drops more than 1.5 cm.
