"""Phase 4 stub. The VLM is not implemented in Phases 0–3."""

from __future__ import annotations

from src.common.interfaces import BaseHighLevelPlanner


class PlannerStub(BaseHighLevelPlanner):
    name = "planner_stub"

    def plan_subtasks(self, rgb, user_goal: str, last_report=None):
        raise NotImplementedError(
            "Phase 4 only. Implement src/vlm/planner_vlm.py inheriting BaseHighLevelPlanner. "
            "Call it at task start and on ExecutionReport, never inside the 20 Hz loop."
        )
