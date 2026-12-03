"""Swap points for a packing trial.

A selector answers which object the request names. An action policy turns that
choice into robot commands. A joint policy, such as a VLA, replaces both and
must still emit the same 16-value action. Privileged simulator state is not a
deployable observation.
"""

from dataclasses import dataclass

import numpy as np

ACTION_NAMES = (
    "left_j1", "left_j2", "left_j3", "left_j4", "left_j5", "left_j6", "left_j7", "left_grasp",
    "right_j1", "right_j2", "right_j3", "right_j4", "right_j5", "right_j6", "right_j7", "right_grasp",
)


@dataclass
class Observation:
    rgb: np.ndarray | None
    proprio: np.ndarray
    privileged: dict | None = None
    artifacts: dict | None = None

    def public(self):
        return Observation(self.rgb, self.proprio, None, self.artifacts)


@dataclass(frozen=True)
class Selection:
    request: str
    target_id: str | None
    point_xy: tuple | None
    source: str
    privileged: bool
    detail: str = ""


@dataclass(frozen=True)
class Action:
    values: np.ndarray
    phase: str

    def __post_init__(self):
        if self.values.shape != (16,):
            raise ValueError(f"action must be 16 values, got {self.values.shape}")


def action_from_arms(left_q, right_q, left_grasp, right_grasp, phase):
    values = np.concatenate([
        np.asarray(left_q, dtype=float),
        [float(left_grasp)],
        np.asarray(right_q, dtype=float),
        [float(right_grasp)],
    ])
    return Action(values, phase)


class Selector:
    name = "selector"
    uses_privileged = False

    def select(self, obs, request):
        raise NotImplementedError


class ActionPolicy:
    name = "action-policy"
    uses_privileged = False

    def reset(self, task, selection):
        raise NotImplementedError

    def act(self, obs, selection):
        raise NotImplementedError

    def done(self):
        raise NotImplementedError


class JointPolicy:
    """Replaces the selector and the action policy together."""

    name = "joint-policy"
    uses_privileged = False

    def reset(self, task, request):
        raise NotImplementedError

    def act(self, obs, request):
        raise NotImplementedError

    def done(self):
        raise NotImplementedError
