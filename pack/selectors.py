"""Object selectors. None of these loads model weights."""

import json
import subprocess

import numpy as np

from pack.interfaces import Selection, Selector

# Stage-1 primitive colors. A later realistic stage must not reuse this map.
COLORS = {
    "cube": np.array([40, 90, 160]),
    "cylinder": np.array([170, 50, 40]),
}


class ColorSelector(Selector):
    """Camera heuristic for the geometry stage. Not a VLM."""

    name = "color"
    uses_privileged = False

    def select(self, obs, request):
        kind = _requested_kind(request)
        if obs.rgb is None or kind is None:
            return Selection(request, None, None, self.name, False, "no image or unsupported request")
        mask = _mask(obs.rgb, COLORS[kind], kind)
        count = int(mask.sum())
        if count < 30:
            return Selection(request, None, None, self.name, False, f"{kind} pixels={count}")
        ys, xs = np.nonzero(mask)
        point = (float(xs.mean()), float(ys.mean()))
        return Selection(request, kind, point, self.name, False, f"{kind} pixels={count}")


class OracleSelector(Selector):
    """Names the requested body from the task text. Privileged: it does not look."""

    name = "oracle"
    uses_privileged = True

    def select(self, obs, request):
        kind = _requested_kind(request)
        if kind is None:
            return Selection(request, None, None, self.name, True, "unsupported request")
        return Selection(request, kind, None, self.name, True, "request text only")


class CommandVlmSelector(Selector):
    """Call a local open-weight command. This class does not load weights itself.

    The command receives the image path and the request as two arguments and
    prints one JSON object: {"target_id": "cube"|"cylinder"|null, "point": [x, y]|null}.
    """

    name = "vlm-command"
    uses_privileged = False

    def __init__(self, command):
        if not command:
            raise ValueError("a VLM selector needs an explicit local command")
        self.command = list(command)

    def select(self, obs, request):
        if not obs.artifacts or "image_path" not in obs.artifacts:
            return Selection(request, None, None, self.name, False, "image was not saved for the adapter")
        try:
            done = subprocess.run(
                [*self.command, obs.artifacts["image_path"], request],
                check=False, capture_output=True, text=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return Selection(request, None, None, self.name, False, f"adapter failed: {exc}")
        if done.returncode != 0:
            return Selection(request, None, None, self.name, False, done.stderr[-400:])
        try:
            payload = json.loads(done.stdout)
            target = payload.get("target_id")
            point = payload.get("point")
        except json.JSONDecodeError:
            return Selection(request, None, None, self.name, False, "adapter did not print JSON")
        if target not in ("cube", "cylinder", None):
            return Selection(request, None, None, self.name, False, f"invalid target {target!r}")
        point_xy = tuple(point) if isinstance(point, list) and len(point) == 2 else None
        return Selection(request, target, point_xy, self.name, False, "local command")


def _requested_kind(request):
    text = request.lower()
    if "cube" in text and "cylinder" not in text:
        return "cube"
    if "cylinder" in text and "cube" not in text:
        return "cylinder"
    return None


def _mask(rgb, color, kind=None):
    arr = rgb.astype(np.int16)
    if kind == "cube":
        return (arr[..., 2] > arr[..., 0] + 25) & (arr[..., 2] > 60)
    if kind == "cylinder":
        return (arr[..., 0] > arr[..., 2] + 25) & (arr[..., 0] > 60)
    return np.linalg.norm(arr - color, axis=-1) < 80
