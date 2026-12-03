# Scenario action breakdown

Date: 2026-12-03. Analysis only. Scripting and simulation are owned elsewhere. A layout is not a grasp and not a packed order.

Sources: `research/packing-demo-plan.md`, `pack/demo_scenes.py`, `research/packing-task-brief.md`. The public clips are process references. Their licences are not established, and they are not action labels.

## Shared action names

| Action | What it is | Not this |
|---|---|---|
| select | Name the requested object, or abstain if it is absent. | Choosing the packing order. |
| clear | Lift the arm behind the desk before any reach. | A grasp. |
| approach | Move to the open side of the object, clear of the carton wall. | A straight joint jump through the desk or the carton. |
| close | Hold a named hand shape: power, pinch, wrap, or brace. | Blending one shape into another. |
| lift | Raise the object and keep the hold. | A carry across the desk. |
| carry | Move the held object above the opening without a new arm configuration. | A fresh IK solution. That twist drops the object. |
| release | Open over the opening and let the object settle. | Driving the hand down through the rim. |
| withdraw | Pull the arm back along the path it came, then stop. | A jump to home through the carton. |
| brace | Touch the carton and hold it still while the other arm moves. | A pick. A shove is a failed brace. |
| reobserve | Look again after a place, before the next select. | Reusing the first image. |
| fold | Rotate one flap from open to closed. | Tape, a label, or a pick. |
| stop | End the trial if the next action is blocked. | A retry that invents a new order. |

The first policy input is one head image plus measured joint state. World poses are for the script and the scorer, not for a learned policy.

## one_item

Easy pick and place. The carton is fixed. One cube, one open carton.

| Step | Action | Arm | Hand | Done when |
|---|---|---|---|---|
| 1 | select the cube | none | open | The cube is named. Abstain if it is missing. |
| 2 | clear, then approach from the open side | right | open | The palm is above the desk and clear of the wall. |
| 3 | close, power | right | power | The cube is between the fingers, not only at the tips. |
| 4 | lift | right | power | The cube rises and stays in contact. |
| 5 | carry above the opening | right | power | The cube is over the opening, still held. |
| 6 | release, then withdraw | right | open | The cube is inside and settled. The arm is clear. |

No brace. A gripper can do this. The hand shape is not the point. Failure to separate: miss, slip, rim hit, drop outside, still held.

## brace_place

Why the second arm exists. One cube, one free carton. The current layout puts the cube close to the carton wall. That is the same class of miss already measured: a hand that reaches through the wall, or a brace that shoves the carton.

| Step | Action | Arm | Hand | Done when |
|---|---|---|---|---|
| 1 | select the cube | none | open | The cube is named. |
| 2 | clear both arms | both | open | Both palms are behind the desk. |
| 3 | brace the outside wall | left | brace | Contact, and the carton has not moved. |
| 4 | approach, close, lift | right | power | The cube is held. The brace is still on. |
| 5 | carry and release | right | power, then open | The cube is inside. The carton is still where it started. |
| 6 | withdraw the right arm, then release the brace | right, then left | open | Both hands are clear. The cube stays inside. |

The brace is parallel with steps 4 and 5. It is not a pick. A scorer that only checks "cube inside the carton frame" will pass a shoved carton. Carton displacement has to be scored on its own.

## two_items

Re-observe after the first place. Cube and cylinder, one open carton. Two separate picks. Do not pack both from one image.

| Step | Action | Arm | Hand | Done when |
|---|---|---|---|---|
| 1 | select the cube | none | open | The cube is named, not the cylinder. |
| 2 | pack the cube | right | power | Same actions as one_item, steps 2–6. |
| 3 | reobserve | none | open | A new head image. The cube is inside. The cylinder is still outside. |
| 4 | select the cylinder | none | open | The cylinder is named. Abstain if the first place hid it. |
| 5 | approach from its open side | right | open | The path does not strike the cube already in the carton. |
| 6 | close | right | pinch or wrap | Not decided. A power close is a cube shape, not a cylinder shape. |
| 7 | lift, carry, release, withdraw | right | that shape, then open | Both objects are inside and settled. The first object has not been knocked out. |

The cylinder grasp is a candidate, not a proven hold. If the second approach is blocked, stop. Do not invent a new order.

## dunnage

Cushion after the item, before close. One box is already in the carton. The action is to place a foam block, not to pick the packed box. This is a rigid block, not paper.

| Step | Action | Arm | Hand | Done when |
|---|---|---|---|---|
| 1 | select the foam, not the packed box | none | open | The foam is named. |
| 2 | approach and close | right | pinch | The thin block is held flat. A power wrap will crush or miss it. |
| 3 | lift | right | pinch | The block stays flat. |
| 4 | carry above the occupied opening | right | pinch | The packed box is still visible as occupied space. |
| 5 | release onto the packed box | right | open | The foam is in the carton, on the box, not beside it. |
| 6 | withdraw | right | open | The packed box has not been dragged out. |

No flap and no tape. A paper dispenser is a different skill and is not in this scene.

## close_flaps

Hard finish. Two items and foam are already in the carton. Four flaps are open. Tape and a label stay out.

| Step | Action | Arm | Hand | Done when |
|---|---|---|---|---|
| 1 | reobserve the opening | none | open | All four flaps and the contents are visible, or the trial stops. |
| 2 | fold the near flap | one arm | brace or a flat contact | That flap moves from open toward closed. It is not grasped like an item. |
| 3 | fold the far flap | the other arm, or the same arm after a reobserve | same | The two long flaps meet or overlap. |
| 4 | fold the two side flaps | either arm | same | The opening is covered. |
| 5 | withdraw both hands | both | open | The flaps stay closed. Nothing is taped. |

Folding is not a pick. The current hand has no verified flap contact. This scenario is documented, not a first policy.

## What is out of every scenario

Tape, a label, a scan, paper dunnage, and a damage claim. A rigid pouch mesh is not a squishy object. A fragile lower-and-support place is a later goods change, not one of these five layouts.

## Order

1. one_item, because it has no brace and no second object.
2. brace_place, because it adds only the brace.
3. two_items, because it adds a second select and a second shape.
4. dunnage, because the carton is already occupied.
5. close_flaps, last. It is not a pick.
