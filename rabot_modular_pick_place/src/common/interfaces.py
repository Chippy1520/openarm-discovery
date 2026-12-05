"""Abstract plugin interfaces. Phase 4 plugs into BaseHighLevelPlanner."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .contracts import (
    BoxObstacle,
    ExecutionReport,
    FailureCode,
    GraspCandidate,
    MotionPlan,
    Observation29DOF,
    PerceptionOutput,
    RGBDFrame,
    Subtask,
)


class BasePerceptionBackend(ABC):
    name: str = "perception"
    requires_mesh: bool = False
    outputs_mesh: bool = False

    @abstractmethod
    def perceive(
        self, frames: List[RGBDFrame], prompt: str, desk_z: float
    ) -> PerceptionOutput: ...


class BaseGraspBackend(ABC):
    name: str = "grasp"
    requires_mesh: bool = False

    @abstractmethod
    def generate(
        self,
        perception: PerceptionOutput,
        arm_side: str,
        num_candidates: int = 32,
    ) -> List[GraspCandidate]: ...


class BaseMotionPlanner(ABC):
    name: str = "planner"

    @abstractmethod
    def update_world(self, desk_z: float, obstacle_boxes: List[BoxObstacle]) -> None: ...

    @abstractmethod
    def filter_ik_batch(
        self, candidates: List[GraspCandidate], q_current: np.ndarray
    ) -> List[Tuple[GraspCandidate, np.ndarray]]: ...

    @abstractmethod
    def plan_to_pose(
        self,
        arm_side: str,
        T_world_wrist: np.ndarray,
        q_current: np.ndarray,
        linear: bool = False,
    ) -> MotionPlan: ...


class BaseEpisodeRecorder(ABC):
    name: str = "recorder"

    @abstractmethod
    def start_episode(self, task_text: str, metadata: dict) -> None: ...

    @abstractmethod
    def record_step(self, obs: Observation29DOF, action: np.ndarray) -> None: ...

    @abstractmethod
    def finish_episode(self, success: bool, failure_code: FailureCode) -> None: ...

    def pause(self) -> None:
        return None

    def resume(self) -> None:
        return None


class BaseActionDecoder(ABC):
    name: str = "decoder"

    @abstractmethod
    def select_action_chunk(
        self,
        obs_history: Sequence[Observation29DOF],
        weak_policy,
        strong_policy,
        prev_chunk: Optional[np.ndarray],
    ) -> np.ndarray: ...


class BaseHighLevelPlanner(ABC):
    """Phase 4 hook. Do not call a VLM from Phases 0–3."""

    name: str = "vlm_stub"

    @abstractmethod
    def plan_subtasks(
        self,
        rgb: np.ndarray,
        user_goal: str,
        last_report: Optional[ExecutionReport],
    ) -> List[Subtask]: ...
