# Learnable models against the 16-number action

**Status:** survey only. No collection, no export, no training, no checkpoint loaded.

**Date:** 2026-12-03.

This note says which published methods can carry the frozen 16-number command, and which cannot. It does not rank them. It does not pick a trainer. A width match is not a clearance to load weights.

The command is fixed in `pack/interfaces.py`. `ACTION_NAMES` is 16 values: `left_j1`…`left_j7`, `left_grasp`, `right_j1`…`right_j7`, `right_grasp`. That is 7+1+7+1. A wrong shape raises `ValueError: action must be 16 values`. A later policy that replaces the scripted controller must still emit that vector.

Do not add the 12 Ability finger channels (6 per hand). The grasp slot on each side is one scalar. Finger targets stay outside this command.

A learned policy's observation is the head D455 RGB image plus measured joint state, and the request string. That rule is in [grasp-learn-data.md](grasp-learn-data.md). Wrist cameras, touch, simulator poses, contacts, and anything in `Observation.privileged` are not policy inputs.

## What "fits" means here

A method fits the 16-D limit only if its published action interface can carry these 16 used numbers — seven joint targets and one grasp scalar per arm — without allocating finger channels.

A fit is not a released checkpoint for this station. Every named checkpoint below was trained on a different camera set, a different arm, or both. None was loaded.

## Three methods that fit the 16-D limit

These three can carry 7+1+7+1 without the 12 finger channels. They are not ordered.

### 1. ACT

Zhao, Kumar, Levine, and Finn, *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, arXiv:2304.13705, 2023. <https://arxiv.org/abs/2304.13705>

ACT's action width is the width of the demonstration, not a fixed hand vector. The published ALOHA tasks use two arms and a gripper on each arm. A 16-vector of the same kind, with seven OpenArm joints and one grasp scalar per side, is that interface with one extra joint per arm. It does not add finger channels.

The policy input in that paper is RGB images plus current joint positions. This station has one head camera, not ALOHA's multi-camera rig. That is an input mismatch. It is not an action-width mismatch.

[grasp-learn-data.md](grasp-learn-data.md) already names ACT as a later learner, paired with Diffusion Policy. Diffusion Policy uses the same width rule: the action dimension is the demonstration dimension (Chi et al., *Diffusion Policy*, arXiv:2303.04137). It is the other later learner in that gate, not a fourth pick in this survey. It also does not add finger channels. Neither is trained here.

### 2. SmolVLA

Shukor et al., *SmolVLA: A vision-language-action model for affordable and efficient robotics*, arXiv:2506.01844, 2025. <https://arxiv.org/abs/2506.01844>

SmolVLA takes images, a language instruction, and robot state. State is projected to one token. The LeRobot config pads state and action to 32 (`max_state_dim = 32`, `max_action_dim = 32` in `configuration_smolvla.py`). A 16-vector sits inside that pad. The unused slots are pad. They are not finger channels.

Published real runs are a small arm plus a gripper, usually with a wrist camera. The released checkpoint does not match one head D455 and two 7-DoF arms. The width does. No fine-tune is started here.

### 3. π0.5

Physical Intelligence, *π0.5: a Vision-Language-Action Model with Open-World Generalization*, arXiv:2504.16054, 2025. <https://arxiv.org/abs/2504.16054>

The paper sets the action vector to one fixed width, large enough for the biggest robot in the mix, and zero-pads robots with fewer dimensions. Released openpi and LeRobot π0.5 configs use width 32. Sixteen used numbers pad into 32. The paper's arms are commanded as joints or end-effector pose, plus a gripper, not as six finger joints. The pad can hold 7+1+7+1.

The paper's own mobile robots are a different command: two 6-DoF arms, grippers, a base, and a lift, 18 or 19 dimensions, with wrist and forward cameras. A released checkpoint does not emit this station's 16. The interface can. No fine-tune is started here.

## Named methods that do not fit

### HATO — 24, including the 12 finger channels

Lin et al., *Learning Visuotactile Skills with Two Multifingered Hands*, arXiv:2404.16823, 2024. ICRA 2025. <https://arxiv.org/abs/2404.16823>

HATO is the closest hardware precedent: two Psyonic Ability Hands. It is not this command.

Each action is a 24-dimensional vector: 6 absolute joint targets per UR5e arm, and 6 finger-joint targets per Ability Hand. Those 12 finger numbers are the channels this station is not adding. The arms are 6-DoF, not 7. The learned policy's proprioception is end-effector pose, not arm joint positions. Vision is three RealSense cameras (two wrist, one head). Touch is 60 fingertip readings. None of that is the head-D455-plus-joints input.

Table I in that paper is a different test: pickup 10/10 on four tasks, and full-task success 10/10, 10/10, 9/10, and 5/10. Those fractions are not a score for this pack.

### HUG — a MANO grasp, not 16 numbers

Wu et al., *Human Universal Grasping*, arXiv:2606.17054, 2026. <https://arxiv.org/abs/2606.17054>

HUG predicts a MANO hand grasp from one RGB-D image and retargets it to a robot hand at deployment. It does not emit 7+1+7+1. It is trained on right-hand grasps only. The paper says left-handed and bimanual grasping are not modeled.

The 66.7% figure is tabletop success on the 30-object HUG-Bench test split, 10 trials per object, one open-loop grasp per trial, on an Ability hand, a ZED camera, and an xArm. The same table lists Dex1B at 43.7% and CAP at 32.7% on that comparison. In-the-wild success in that paper is 62.0%. None of these is a brace-and-pack result, and none is this 16-vector.

### Dex1B — a hand pose, not an arm command

Ye et al., *Dex1B: Learning with 1B Demonstrations for Dexterous Manipulation*, arXiv:2506.17198, RSS 2025. <https://arxiv.org/abs/2506.17198>

Dex1B is a generated demonstration set for grasping and articulation, across Shadow, Inspire, and Ability hands. A hand pose is a root translation, a root rotation, and joint angles. For the Ability Hand that joint vector has dimension 6, the same six finger joints HATO commands. It is not seven arm joints plus one grasp scalar, and it is not bimanual. The 43.7% number above is HUG's measurement of Dex1B on HUG-Bench, not a self-reported pack score.

### OpenVLA-OFT — released policies are 7-D or 14-D

Kim, Finn, and Liang, *Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success*, arXiv:2502.19645, 2025. <https://arxiv.org/abs/2502.19645>

The OFT recipe can change action dimension at fine-tune time. That fine-tune is training, and this note does not start it. What was published does not emit 16.

The base OpenVLA action is 7 discrete tokens: 3 position, 3 orientation, 1 gripper. LIBERO fine-tunes in the paper stay at 7 action dimensions. The ALOHA experiments use two ViperX arms, three cameras (top and two wrists), and 14-dimensional joint angles. Fourteen is 6+1+6+1, not 7+1+7+1. The released policy is not a hand and does not take only a head camera.

### MolmoAct — ready bimanual checkpoint is 14

MolmoAct2, arXiv:2605.02881, 2026. <https://arxiv.org/abs/2605.02881>

The released bimanual checkpoint is absolute joint pose on two YAM arms. The server state is 14: six joints and one gripper per arm. Cameras are top, left wrist, and right wrist. A published joint-14 row is `[left q0..q5, left gripper, right q0..q5, right gripper]`. Six joints per arm is not seven. The DROID server is one Franka, 8 values (`q1..q7` plus a gripper), with an external camera and a wrist camera. Neither checkpoint is this 16-vector. A new embodiment fine-tune would be training.

### GR00T N1.7 — a new embodiment file is a fine-tune

NVIDIA, GR00T N1, arXiv:2503.14734, 2025, and the N1.7 release notes. <https://arxiv.org/abs/2503.14734> <https://github.com/NVIDIA/Isaac-GR00T>

N1.7 can name joints in a new embodiment config, and the internal state and action width is 132, up from 29. A 16-vector could be written into that file. Writing it, then fine-tuning, is training. The released action is not this command. N1.7's shared action is relative end-effector pose, not absolute 7+1+7+1 joint targets. Ordinary configs are a gripper or that relative pose. Tagged dexterous-hand configs are not the Ability Hand, and this note does not add the 12 finger channels into an embodiment file. Inference is specified at 16 GB or more. That memory floor is not a width fit.

## What this survey does not do

No method above is cleared to pack. No weights were loaded. No timing was measured. The three that fit the width still fail today's observation if their checkpoint requires a wrist camera. That failure is an interface fact. It is not a reason to add cameras, finger channels, or a training run.

The scripted set-down measured on 2026-12-03 is a raised floor, 0.4 cm, relative pose about `[-0.024, 0.059, 0.047]`. It is not a lower-while-held release onto support inside the carton. It is not a collection license. A fall of about 5 cm remains a drop, not a place. Conditions in [grasp-learn-data.md](grasp-learn-data.md) are unchanged.
