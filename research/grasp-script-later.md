# Later grasp scripts: `two_order` and `fetch_box`

**File:** `/home/chip/Desktop/Robotics/openarm-discovery/research/grasp-script-later.md`

**Status:** script only. Not a trial. Neither scenario has been executed. No receipt, no frame, no `pass`.

**Date:** 2026-12-03.

This file continues the phase list for the two later packing starts in `pack/demo_scenes.py`. It does not run them. A layout render is not this script. `pack/demo_play.py` plans `two_items` and re-solves IK on the carry. That is not `two_order`, and it has no `fetch_box`. Do not cite it as a run of either script below.

`scene.xml` stays untouched. Bodies are added in memory by `build()`. Head pan `-0.75` and head tilt `-0.92` are setup in `build()`, not phases.

## What is already measured, and what it does not cover

| Fact | Use in these scripts | Not this |
|---|---|---|
| Right-arm side wrap lifts a cube near `(0, -0.34)`. | The only cube-close candidate. Right arm only. That neighborhood only. | Not a cleared family. Not repeated here. Not a can hold. Not a carton hold. |
| The same line then drops the cube about 5 cm. | Every `lower` / `release` below fails if it opens from height. | Not a place. |
| Raised-floor set-down of 0.4 cm on 2026-12-03. Relative pose about `[-0.024, 0.059, 0.047]`. | The only measured set-down. It fails every `lower` and `release` in both scripts. | Not a deep-box place. Not a lower-while-held release onto the carton floor. Not a pass of the 1 cm fall bound. Not a license to start either script's place. |
| Cylinder side wrap missed by 11.2 mm. Power and pinch contacted a cylinder, then dropped. Rises −9.2 cm, −9.7 cm, −11.7 cm. Stills in `/tmp/grasp-pose-show/holds/`. | The can `close` has no family. Cube wrap does not transfer. | Not a can hold. |
| Driving through a carton wall shoves a free carton: `(0.05, -0.02)` to `(0.37, 0.04)`. A brace sweep reached `(0.22, -0.11)` while a scorer set success true. Receipt `/tmp/geometry-pack2/receipt.json`. | A carton move that is a shove fails `fetch_box`. A touch is not a fetch. | Not a near-side grab. Not a clean pack. |
| No stop-on-contact brace receipt. | The brace phase is written. It is not passed. | Not E3. |

The 0.4 cm settle does not unlock either script. Training stays blocked. See [grasp-learn-data.md](grasp-learn-data.md) and [grasp-learn-gate.md](grasp-learn-gate.md). E7 and E8 are still locked.

## Shared phase names

Names already used by the scripted teacher: `clear`, `approach`, `descend`, `close`, `lift`, `carry`, `lower`, `release`, `settle`, `retreat`, `brace`. Plus `select`, `reobserve`, and `stop` from the action list. No other phase is in these scripts.

| Phase | Arm does this | Hand | Pass | Fail |
|---|---|---|---|---|
| `select` | None. Name the next body in `ORDER`. | open | The named body is the next one in the table below. | The other body. Abstain only if that body is absent or hidden. Then `stop`. |
| `clear` | Both palms behind the desk, toward `x = -0.22`, `z = 1.30`. | open | No arm geom below the desk, `z = 1.051`. | A joint jump. A geom under the desk. |
| `approach` | Move to the open side named in the phase row. | open | Palm clear of the named wall. Path does not enter another body. | A straight line through the desk, a wall, or the other object. |
| `descend` | Lower to the grasp pose from the arm pose already reached. | open | Approach error under 8 mm before `close`. Palm stays above the desk. | The old live miss of 0.118 m. An arm commanded under the desk. |
| `close` | Hold the named family. Do not blend families. | that family | At least two finger contacts on the named body, before the lift. | The failed close `(1.15, 1.15, 1.15, 1.15, -1.05, 0.85)`. Parked contact. Contact on the wrong body. An empty family. |
| `lift` | Raise the palm 8 cm from the pose already reached. Do not reset to zero. | same family | Two contacts before and after. Object rises more than 3 cm. A frame shows it off the desk in the hand. | A fall. A slide along the desk. |
| `carry` | Continue from the grasp solution. Do not re-solve IK. | same family | Object still in the hand. Path stays above the rim and clear of the other body. | A new IK branch. That twist drops the object. |
| `lower` | Lower while the same contacts remain. | same family | Object is supported on the named surface before the hand opens. | Opening from height. The 5 cm drop. The 0.4 cm raised-floor set-down. |
| `release` | Open only after that support. | open | Fall after open ≤ 1 cm. Support is the named surface, not a raised floor. Hand no longer touches the object. | Fall > 1 cm. Still held. A 0.4 cm settle on a raised floor. Relative pose about `[-0.024, 0.059, 0.047]` does not pass. |
| `retreat` | Pull back along the path just used, then stop. | open | Hand clear of the opening or the wall. The placed body stays. | A jump home through the carton. A drag. |
| `settle` | Dwell. No new command. | open | After the dwell, the pass pose still holds. | The object walks out during the dwell. |
| `reobserve` | None. Take a new head image. | open | New frame. Do not reuse the image from before the last place. | Packing the next body from the first image. |
| `brace` | Touch the outside wall and stop. | brace | Contact, and the carton XY has not moved past the bound. Brace is on before the other arm descends. | A pick. A drive through the wall. A touch after the object is already down. |
| `stop` | End the trial. | open | The blocked phase is logged. Order is unchanged. | A retry that swaps cube and can, or that packs before the carton is in the near band. |

Finger order, if a later hold table is filled: index, middle, ring, pinky, thumb rotator, thumb flexor. This file does not fill that table. An empty family raises an error. It does not fall back to the failed close.

Scripted IK may read body positions. A learned policy may not. These phases are teacher phases.

## Bounds, declared before any run

These numbers are the score. They are not measured passes. Do not retune them after a receipt.

| Bound | Number | Fails |
|---|---|---|
| Desk | No arm geom below `z = 1.051`. | A path that solves on a scratch copy and then drives a live geom under the desk. |
| Approach | Error under 8 mm before `close`. | 11.2 mm on the cylinder. 0.118 m live miss. |
| Lift | Palm +8 cm, object rise > 3 cm, two contacts before and after. | The cylinder drops. A shove along the desk. |
| Fall after open | ≤ 1 cm, and the support is the surface named in that phase. | About 5 cm. The 0.4 cm raised-floor set-down. |
| Carton during a place | XY shift ≤ 1 cm from the pose where the place started. | `(0.05, -0.02)` to `(0.37, 0.04)`. Sweep to `(0.22, -0.11)`. |
| Other body | XY shift ≤ 1 cm, and it stays on its start surface. | A knock-out. A cube lifted while the carton is carried. |
| Scorer | `pass` only with start, end, release height, fall, support name, carton start and end XY, contact flags, dwell, and the word `pass` or `fail`. | `success: true` without those fields. |

A fixed carton does not make wall contact legal. `two_order` welds the carton, so a shove cannot show up as XY motion. Contact between the packing hand and any `demo_carton_*` wall is still a fail.

## `two_order`

Cube, then can. Carton is already in the near band and is fixed. No brace. No carton pick.

`ORDER` is `("demo_cube", "demo_can")`. Source: `pack/demo_scenes.py`, `build("two_order")`.

### Start, not a result

| Body | Joint | Pose | Size |
|---|---|---|---|
| `demo_carton` | none. `fixed=True`. | Body `(0.06, -0.04, 1.101)`. | Floor top `z = 1.061`. Wall top `z = 1.151`. Inner opening `x [-0.020, 0.140]`, `y [-0.100, 0.020]`. Near wall is the `-X` geom `demo_carton_back`, outer face `x = -0.030`. Far wall outer face `x = 0.150`. `-Y` outer face `y = -0.110`. |
| `demo_cube` | `demo_cube_free` | `(0.00, -0.34, 1.081)` | Half-extents `(0.03, 0.03, 0.03)`. Mass 0.12 kg. |
| `demo_can` | `demo_can_free` | `(0.10, -0.28, 1.091)` | Radius 0.02 m, half-height 0.04 m. Mass 0.1 kg. |

Cube `+Y` face is `y = -0.310`. Carton `-Y` outer face is `y = -0.110`. Gap 0.200 m. That gap is why the cube sits at `y = -0.34`. Can `+Y` face is `y = -0.260`. Gap to the same wall is 0.150 m. Cube-to-can center distance is 0.1166 m. Surface gap is 0.0666 m. The can is not inside the carton.

Declared place slots, unmeasured. They exist so the second `lower` has a target that does not overlap the first. They are not arrivals.

| Slot | Center | Resting `z` | Why this slot |
|---|---|---|---|
| Cube | `(0.025, -0.040, 1.091)` | Floor top `1.061` plus half-height `0.030`. | Extent `x [-0.005, 0.055]`, `y [-0.070, -0.010]`. Margin to the `-X` inner face 0.015 m. |
| Can | `(0.100, -0.040, 1.101)` | Floor top `1.061` plus half-height `0.040`. | Extent `x [0.080, 0.120]`, `y [-0.060, -0.020]`. Gap to the cube slot 0.025 m. Margin to the `+X` inner face 0.020 m. |

### Phases

Right arm packs. Left arm stays at the clear pose. It does not brace. The carton cannot move, and a left-hand touch is not in this script.

| # | Phase | Arm | Hand | Literal move | Pass | Fail |
|---|---|---|---|---|---|---|
| 1 | `select` | none | open | Name `demo_cube`. | Cube named. Can not named. | Can named. Abstain while the cube is at `(0.00, -0.34, 1.081)`. |
| 2 | `clear` | both | open | Palms toward `x = -0.22`, `z = 1.30`. | Both palms behind the desk. Cube and can still on their start poses within 1 cm. No geom below `z = 1.051`. | A clear that hits the cube, the can, or the carton. |
| 3 | `approach` | right | open | Open side of the cube is `-Y`, away from the carton: palm toward `(0.00, -0.44, 1.24)` before the descend. Do not come in from `+Y`. | Path stays clear of `demo_carton_right` and of the can at `(0.10, -0.28)`. | A path through the carton wall or through the can. |
| 4 | `descend` | right | open | From that side pose down to the cube. Same arm solution. No reset. | Approach error under 8 mm. Palm above the desk. | 0.118 m class miss. Geom under the desk. |
| 5 | `close` | right | cube side wrap | The wrap that lifted a cube near `(0, -0.34)`. Not a new shape. | Two contacts on `demo_cube` only. | Can contact. Carton contact. Failed close pose. Power or pinch. |
| 6 | `lift` | right | same wrap | Palm up 8 cm from the closed pose. | Cube rise > 3 cm. Contacts hold. Frame of the cube off the desk. Can unmoved within 1 cm. | Drop. Can knocked. |
| 7 | `carry` | right | same wrap | Continue the grasp solution until the cube is over `(0.025, -0.040)`, above the wall top `z = 1.151`. | Cube still held. Can still outside. | A new IK solution. A hit on the can. A hit on a wall. |
| 8 | `lower` | right | same wrap | Lower while held until the cube is supported on the carton floor, center near `(0.025, -0.040, 1.091)`. | Contacts remain. Cube extent inside `x [-0.020, 0.140]`, `y [-0.100, 0.020]`. Support is the floor at `z = 1.061`, not a raised stand-in. | Open from height. The 5 cm drop. The 0.4 cm raised-floor set-down. |
| 9 | `release` | right | open | Open only after that support. | Fall ≤ 1 cm. Hand not touching the cube. Cube still in the slot. | Fall > 1 cm. Still held. Raised floor. |
| 10 | `retreat` | right | open | Back along the carry, then stop behind the desk. | Arm clear of the opening. Cube stays. Can still at `(0.10, -0.28)` within 1 cm. | Retreat through the carton. Can dragged. |
| 11 | `settle` | none | open | Dwell. | Cube still inside after the dwell. | Cube walks out. |
| 12 | `reobserve` | none | open | New head image. | Cube inside. Can still outside and visible. | Reusing the first image. Starting the can with no new frame. |
| 13 | `select` | none | open | Name `demo_can`. | Can named. | Cube named again. If the can is hidden, abstain and `stop`. Do not invent an order. |
| 14 | `approach` | right | open | Open side of the can is `-Y`: palm toward `(0.10, -0.38, 1.25)`, clear of the carton. | Path does not enter the opening and does not strike the cube already inside. | A path that hits the cube. If the opening blocks the approach, `retreat` and `stop`. Log the block. Do not swap the order. |
| 15 | `descend` | right | open | Down to the can from that side pose. | Approach error under 8 mm. | 11.2 mm or worse. That miss is already measured on a cylinder wrap. It fails this phase. |
| 16 | `close` | right | can family | A family that has passed the lift rule on this can. None has. | Two contacts on `demo_can`. The family name is in the hold table before this phase. | Cube wrap. Power. Pinch. The failed close pose. An empty family that silently closes. |
| 17 | `lift` | right | that family | Palm up 8 cm from the closed pose. | Can rise > 3 cm. Contacts hold. Cube inside, shift ≤ 1 cm. | The measured cylinder drops, rises −9.2 cm or −9.7 cm. Cube knocked. |
| 18 | `carry` | right | that family | Continue the grasp solution until the can is over `(0.100, -0.040)`, above `z = 1.151`. | Can held. Path does not hit the cube. | New IK branch. Hit on the cube. Hit on a wall. |
| 19 | `lower` | right | that family | Lower while held onto the floor, center near `(0.100, -0.040, 1.101)`. | Can extent inside the opening. Gap to the cube at least 0.025 m. Support is the carton floor. | Drop onto the cube. Raised-floor set-down. 5 cm drop. |
| 20 | `release` | right | open | Open only after that support. | Fall ≤ 1 cm onto the carton floor. Cube still inside, XY shift ≤ 1 cm from its place pose. | First item knocked out. Can outside. Still held. |
| 21 | `retreat` | right | open | Back out, then stop. | Both hands clear. Neither object dragged. | Jump home through the carton. |
| 22 | `settle` | none | open | Dwell. | Both objects inside, on the floor, hands clear, no packing-hand contact on a carton wall. | Either object out. Hand still in the opening. |

There is no phase 23. Do not fold flaps. Do not tape. Do not pick the carton. The carton is fixed.

### `two_order` pass and fail

Pass only if phases 1–22 each pass on one receipt, in that order, on this start. Both falls ≤ 1 cm onto the carton floor. The first cube is not knocked out. A second approach that hits the cube retreats and is logged, and the trial then fails closed rather than inventing a new order. Carton body stays at `(0.06, -0.04, 1.101)` because it is fixed, and the packing hand never contacts a wall.

Fail, and stop, on any row above. Also fail if the only place evidence is the 0.4 cm raised-floor set-down, or the 5 cm drop. Also fail if the can close uses the cube wrap. Cube wrap does not transfer. This script cannot pass until a can family has lifted on the E1 bar. That family is not in this file.

Not executed. No receipt.

## `fetch_box`

Grab the carton from the near side, bring it to the near band, stop, then pack the cube. The carton is free. A shove is not a fetch.

`ORDER` is `("demo_carton", "demo_cube")`. Source: `pack/demo_scenes.py`, `build("fetch_box")`.

### Start, not a result

| Body | Joint | Pose | Size |
|---|---|---|---|
| `demo_carton` | `demo_carton_free`. `fixed=False`. Flaps off. | Body `(0.28, 0.08, 1.101)`. | Same wall sizes as `two_order`. Near wall is `demo_carton_back`. Wall center `(0.195, 0.08, 1.101)`. Outer face `x = 0.190`. Far wall is `demo_carton_front`, outer face `x = 0.370`. `+Y` outer face `y = 0.150`. `-Y` outer face `y = 0.010`. Floor top `z = 1.061` in the carton frame, which at this start is world `z = 1.061`. Five wall geoms at 0.05 kg each. |
| `demo_cube` | `demo_cube_free` | `(0.00, -0.34, 1.081)` | Same cube as `two_order`. |

Arm bases in `scene.xml`, not a reach measurement: left `openarm_left_link0` at `(-0.245, 0.1027, 1.554)`, right `openarm_right_link0` at `(-0.245, -0.1027, 1.554)`. Both face `+X`. The near side of the carton is the `-X` face. The left arm is the arm on the carton's side of the desk (`y = 0.08` against a left base at `y = +0.1027`). The right arm is the arm with the only measured cube lift, at the cube's `y`. That split is an assignment. It is not evidence that the left palm can reach `x = 0.190`.

The near band in this file is `NEAR_CARTON = (0.06, -0.04)`, the same body pose the fixed carton uses. Straight-line body move from the start is `(-0.220, -0.120)`. Distance from the far carton body to the cube is 0.505 m. The straight carry does not pass through the cube. An arm sweep still can. The cube bound still applies.

Yaw stays the start quaternion. If the `-X` wall is no longer the near wall, the set-down fails. Do not spin the carton to make a grasp easier.

### Carton phases

Left arm fetches. Right arm stays clear of the cube. It does not push the far wall.

| # | Phase | Arm | Hand | Literal move | Pass | Fail |
|---|---|---|---|---|---|---|
| 1 | `select` | none | open | Name `demo_carton`. | Carton named. Cube not named. | Cube selected first. |
| 2 | `clear` | both | open | Palms toward `x = -0.22`, `z = 1.30`. | Cube still at `(0.00, -0.34, 1.081)` within 1 cm. Carton still at `(0.28, 0.08)` within 1 cm. No geom below the desk. | A clear that sweeps the cube or the carton. |
| 3 | `approach` | left | open | From `-X` only, toward the outer face of `demo_carton_back` at `x = 0.190`, `y = 0.08`, above the desk. Do not come over the far face at `x = 0.370`. | Palm on the robot side of the near wall. Path misses the cube. | Approach from `+X`. A reach over the far wall. A path through the cube. |
| 4 | `descend` | left | open | Down to that outer face from the approach pose. | Approach error under 8 mm to the near-wall outer face. Carton XY shift during the descend ≤ 1 cm. | Cannot reach `x = 0.190` without a geom below `z = 1.051`. Then `stop`. Do not edit `scene.xml`. Do not switch to the right arm after the miss and call that the script. |
| 5 | `close` | left | carton family | A family that holds the carton. None has. Brace is not this family. | Two contacts on `demo_carton_back`, or on that near wall only. Carton XY shift during the close ≤ 1 cm. | Contact on `demo_carton_front`. A close that shoves. The failed close pose. An empty family. |
| 6 | `lift` | left | that family | Palm up 8 cm from the closed pose. | Carton rise > 3 cm. Contacts hold. It does not tip onto the cube. Cube XY shift ≤ 1 cm, center `z` still within 1 cm of `1.081`. | A slide along the desk. That is a shove, not a lift. Cube knocked. Carton tipped. |
| 7 | `carry` | left | that family | Continue the grasp solution. Carton body from `(0.28, 0.08, 1.101)` toward `(0.06, -0.04)`, held above the desk. | Carton still held. Cube undisturbed, XY ≤ 1 cm. | Driving the carton across the desk in contact with the floor. Hitting the cube. A new IK twist that drops the carton. |
| 8 | `lower` | left | that family | Lower while held until the carton floor is on the desk and the body is at `(0.06, -0.04, 1.101)`. | Contacts remain until the desk supports the carton. Upright: `demo_carton_bottom` is still the lowest carton geom. Yaw unchanged, so `demo_carton_back` is still the `-X` wall. | Drop from height. Carton on its side. Landing on the cube. |
| 9 | `release` | left | open | Open only after the desk supports the carton. | Body within 1 cm of `(0.06, -0.04, 1.101)`. Fall after open ≤ 1 cm. Hand not touching the carton. Cube still at its start within 1 cm. | Carton springs back toward `(0.28, 0.08)`. Hand still holding. Cube moved. |
| 10 | `retreat` | left | open | Back along the carry, then stop. | Left palm clear of every `demo_carton_*` geom. Carton XY shift after release ≤ 1 cm. | Retreat that drags the carton. |
| 11 | `settle` | none | open | Dwell. | Carton still in the near band. Cube still outside at `(0.00, -0.34)` within 1 cm. | Carton walks. Cube walks. |
| 12 | `stop` | none | open | This is a check, not a motion. | The fetch arm has stopped and the carton body is in the near band. | A reach that only touches the carton. Carton still near `(0.28, 0.08)`. Calling the touch a fetch. |

### Cube phases, after the carton has stopped

The carton is free. The cube place is the braced place, not a one-arm drop into a loose box. No stop-on-contact receipt exists, so phase 14 cannot pass on today's rows. The place itself also cannot pass: the only measured set-down is the raised floor.

Reobserve before the cube. Do not pack from the fetch image.

| # | Phase | Arm | Hand | Literal move | Pass | Fail |
|---|---|---|---|---|---|---|
| 13 | `reobserve` | none | open | New head image. | Carton in the near band. Cube still outside at `(0.00, -0.34)`. | Packing from the fetch image. |
| 14 | `select` | none | open | Name `demo_cube`. | Cube named. | Carton named again. |
| 15 | `brace` | left | brace | Touch an outside wall of the carton now at `(0.06, -0.04)` and stop. On before the right arm descends. | Contact. Carton XY stays within 1 cm of the pose where phase 12 stopped. Left arm does not lift the carton. | Brace after the cube is down. Drive-through. The sweep to `(0.22, -0.11)`. No receipt of stop-on-contact. |
| 16 | `approach` | right | open | Open side of the cube is `-Y`, palm toward `(0.00, -0.44, 1.24)`. | Path clear of the carton wall. Brace still on. | Path through the wall. Brace released so the right arm can pass. |
| 17 | `descend` | right | open | Down to the cube from that side pose. | Approach error under 8 mm. Carton XY ≤ 1 cm from the braced pose. | 0.118 m class miss. Carton shoved by the descend. |
| 18 | `close` | right | cube side wrap | The wrap that lifted a cube near `(0, -0.34)`. | Two contacts on `demo_cube` only. | Carton contact. Failed close pose. |
| 19 | `lift` | right | same wrap | Palm up 8 cm from the closed pose. | Cube rise > 3 cm. Contacts hold. Carton stays. | Drop. Carton lifted by the brace. |
| 20 | `carry` | right | same wrap | Continue the grasp solution until the cube is over the carton body `(0.06, -0.04)`, above wall top `z = 1.151`. | Cube held. Brace still on. Carton XY ≤ 1 cm. | New IK branch. Brace released mid-carry. |
| 21 | `lower` | right | same wrap | Lower while held until the cube is supported on this carton's floor. One cube, so the slot is the opening center: `(0.06, -0.04, 1.091)` once the carton body is at `(0.06, -0.04, 1.101)`. | Contacts remain. Cube extent inside that opening. Support is the carton floor at world `z = 1.061`. | The 5 cm drop. The 0.4 cm raised-floor set-down. Support named "raised floor". |
| 22 | `release` | right | open | Open only after that support. Brace stays on through the open. | Fall ≤ 1 cm onto the carton floor. Hand not touching the cube. Carton XY ≤ 1 cm from the pose where phase 12 stopped. | Fall > 1 cm. Raised floor. Carton shoved as the hand opens. |
| 23 | `retreat` | right, then left | open | Right arm out first. Then release the brace and retreat the left arm. | Both hands clear. Cube stays inside. Carton stays. | Right arm still in the opening when the brace lets go. Left retreat drags the carton. |
| 24 | `settle` | none | open | Dwell. | Cube inside, on the carton floor, hands clear, carton XY still within 1 cm of the fetch stop. | Cube out. Carton walked. Hand still touching. |

### `fetch_box` pass and fail

Pass only if phases 1–24 each pass on one receipt, in that order, on this start. The carton move is a hold from the near wall, a carry, and a set-down at `(0.06, -0.04, 1.101)`. The arm stops. The cube stays at `(0.00, -0.34, 1.081)` within 1 cm until the cube `lift`. Then the braced place passes at the new carton pose: fall ≤ 1 cm onto that carton's floor, carton XY ≤ 1 cm during the place, hands clear after the dwell.

Fail, and stop, on any row above. A reach that touches the carton is not a fetch. A slide along the desk is a shove. The moves from `(0.05, -0.02)` to `(0.37, 0.04)` and to `(0.22, -0.11)` fail. The 5 cm drop fails. The 0.4 cm raised-floor set-down fails, including when the relative pose is about `[-0.024, 0.059, 0.047]`. Learning this fetch from cube-wrap demos fails. There is no carton family in the hold table.

Not executed. No receipt.

## What a later receipt must show

If either script is run later, the receipt is a fail unless it carries all of these. This file is not that receipt.

- Scenario name: `two_order` or `fetch_box`.
- Start poses of every `demo_*` body, copied from the log, not from this table.
- Phase name, arm, and hand family at each change.
- Approach error before each `close`.
- Contact body names before and after each `lift`.
- Object rise on each `lift`. Release height. Fall after open. Support name: `carton floor`, `desk`, or `raised floor`.
- Carton XY at fetch stop, and carton XY at the end of the cube place.
- Cube XY at the start, after the carton settle, and after the cube settle.
- The word `pass` or `fail`, and the first failed phase number.
- `scene.xml` hash unchanged.

`success: true` without those fields is a fail. A D455 frame of the start layout is a layout, not a phase pass.

## Do not

- Do not say either script ran.
- Do not mark `two_order` or `fetch_box` packed.
- Do not treat the 0.4 cm raised-floor set-down as a deep-box place.
- Do not retune the 1 cm fall bound to 0.4 cm.
- Do not train. Do not collect rows from these phases.
- Do not edit `scene.xml` to move the carton into reach.
- Do not give the can the cube wrap.
- Do not call a carton touch a fetch.
- Do not invent an order if the second approach is blocked.
