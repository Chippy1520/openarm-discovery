# Place-near grasp plan

**Date:** 2026-12-04
**File:** `/home/chip/Desktop/Robotics/openarm-discovery/research/grasp-place-near-plan.md`
**Status:** plan only. Not a grasp result and not a packed order.

Work the first scene only: `place_near`. The carton stays on the desk. Do not raise it, lock it in the air, or shorten its walls. The cube starts outside the box.

The 50/50 receipt on a raised floor does not count. That run used a 2 cm by 2 cm start patch and a carton floor that was not on the desk.

## Start

Every run starts in the named `HOME` pose in `pack/scene.py`. That pose comes from the Drive still `ready_overview.png`. The hands are above the carton walls so the home pose does not hit the box. Do not start with the hands in the table or in the carton.

The nearer arm picks. The other arm braces. Brace before the pick arm can shove the carton.

## Grasp

The hand comes down from above. A side approach is wrong.

1. Keep the hand open and flat.
2. Put the palm surface parallel to the cube's top face. The palm normal and the top-face normal are parallel. The palm faces straight down onto the top, not in from the side.
3. Push the green ball into the cube. The ball is the `right_palm` site in the private rig (`rgba 0 1 0`, 8.5 cm out from the hand). Keep the hand open while that ball is pushed in.
4. Do not wait for palm contact. Palm contact is not the gate.
5. Once the green ball is inside the cube, close the fingers. Each finger stops when it touches the cube surface.
6. Call it a grasp only if a finger is touching the cube and the green ball is still inside. If either check fails, it is not a grasp. Do not carry on with an empty hand.

Contact stop here is a MuJoCo contact check on the finger shapes. It is not a tactile reading and not joint current. This sim has no current loop, so a current stop cannot be tested. The real hand could use its force sensors or motor current. Those stay out of the learner.

## Carry and place

- Keep the cube clear of the carton and of anything else on the desk. The bottom of the cube must not hit the box on the way in.
- Carry only after the grasp check passes.
- If the cube falls before it is in the box, go back and grasp it again. Do not finish the sequence without the cube.
- If the wrist cannot reach the carton floor, drop the cube into the opening. That drop is allowed only then. Do not raise the carton to make the floor reachable.
- A place means the cube ends inside the carton and the carton was not shoved.

## Motion and camera

Blend the arm through the poses. Do not pause at each target. Stop-motion is a fail.

Leave the camera on a view of the table. Do not move it unless asked.

## What a pass is

One start passes only if all of these are true:

- It began at `HOME`.
- The carton was on the desk the whole time.
- The palm came down flat on the top face, not from the side.
- The green ball went inside the cube before the fingers closed.
- Fingers stopped on the cube, and the ball was still inside when the carry started.
- The other hand braced, and the carton did not get shoved.
- The cube stayed clear of the walls on the way in.
- The cube ended inside the carton. A drop is allowed only if the floor was out of reach.
- If the cube fell early, it was regrasped. The run did not finish empty-handed.

Done means 50 randomized starts, all passing, on the desk carton. Do not stop at a partial count. Do not shrink the start patch and call that the 50. A layout, a reach, or a held cube outside the box is not a pass.

## What this is not

- Not a side wrap.
- Not a palm-contact gate.
- Not a raised or floating carton.
- Not the old 50/50 receipt.
- Not a learned policy. Training stays blocked until this scripted place exists.
- `pack/contact_stop.py` still raises the carton floor (`carton_floor_z=0.082`). That file is not this plan until it is rewritten to match the steps above.

## ACT, so this is not confused with the grasp

Joint current is not an ACT input. The station rule, set 2026-12-03, is the head D455 plus measured joint positions. That rule is in `progress.md`. It is not an ACT requirement and not an ALOHA requirement.

ALOHA's ACT took four RGB images (left wrist, right wrist, front, above) and the follower arm's joint positions. The action labels were the leader arm's joint positions. It did not take current or touch.
