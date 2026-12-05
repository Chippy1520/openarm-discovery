# Modular pick-place ledger

## Goal
Build the swappable 29-DOF expert from the 2026-12-04 master plan. Do not implement the VLM.

## Verified
- Private scene.xml edited in place. Backup: scene.xml.pre-fsr-backup. neq=8, 10 touch sensors. Free-space FSR 0. Contact FSR on left index > 0.5 N.
- HEAD_TILT_LOOK_DESK = -0.925025. Negative tilt looks down. Residual to desk center 12.7 deg.
- Empty-desk depth error 1.4 mm. Floor unprojection 3.7 mm.
- pytest: sim, perception, grasp, planning 20/20, recorder, e2e contract. 2026-12-04.
- Expert smoke: blue box PLANNING_COLLISION, red cylinder PLANNING_IK_FAILED. Not a place.

## Not verified
- 70% local pick-place. Colab variants A/B1/B2. ACT/DAgger/BiD scores. cuRobo install.

## Next
Lower a collision-free side grasp until the fingertips cage item_box and the object rises, then place via the left arm or a raised desk. Do not record demos before that.
