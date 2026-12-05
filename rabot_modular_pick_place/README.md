# rabot_modular_pick_place

Swappable expert for the 29-DOF `rabot_openarm_rig`: active D455, desk-height ramp, OBB or learned grasps, cuRobo or Jacobian planning, LeRobot recording, DAgger, and BiD.

Private meshes stay in `~/.local/share/openarm-discovery-private/openarm-sim/`. This tree does not vendor them.

```bash
cd rabot_modular_pick_place
PYTHONPATH=. ../.venv/bin/python -m pytest tests -q
```

`HEAD_TILT_LOOK_DESK = -0.925025`. Negative `head_tilt` pitches the camera down. That value is the joint limit; the geometric look-at of the desk center is outside the range.

Phase 4 VLM is a stub. Do not call it from the 20 Hz loop.
