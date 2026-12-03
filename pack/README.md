# Packing stack

The overall task is bimanual. This package is the swap point for that task. Single-arm S1 is a control, not the path, and further scenarios stay with the owner.

## What plugs in where

```text
D455 image + request  ->  Selector   ->  target id
measured joints       ->  ActionPolicy, given that target  ->  16 actuator values
```

A joint policy such as a VLA replaces both boxes. It still receives only the image, the request, and measured joints, and it still emits 16 values: seven joint targets and one grasp scalar per arm.

| Slot | First implementation | Later swap |
|---|---|---|
| Selector | `ColorSelector` for the blue cube and red cylinder. `OracleSelector` names the object without looking. | `CommandVlmSelector` runs a local open-weight command. It does not load weights by itself. |
| Action policy | `ScriptedIkPolicy` plans on scratch data and sends position targets. It uses simulator poses, so it is a teacher, not a vision policy. | ACT or another policy with `uses_privileged = False`. |
| Both | `JointController` | SmolVLA or another VLA, only after the action interface is proven. |

## Stages

1. **Geometry, this package.** A cube, a cylinder, and the open carton, placed where both arms can reach. The supplied pouch and retail props are parked off the desk. The private `scene.xml` is not edited.
2. **Realistic meshes, not started.** Use the same `cube` / `cylinder` target ids only as a migration aid. A mesh stage has to declare its own object ids and colors; the geometry color map does not transfer.

## Run

From the repository root, headless, after the private rig is installed:

```sh
MUJOCO_GL=egl uv run --locked python -m pack.run_basic --selector color
```

The receipt is written under the private rig receipts directory. A color miss is a selector result. An oracle run is a separate feasibility check. Neither is a held-out score, and neither loads a VLM.
