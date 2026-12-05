"""Multi-step subtask queue. Phase 4's VLM writes this list; it does not live in the 20 Hz loop."""

from __future__ import annotations

from src.common.contracts import ExecutionReport, Subtask


class TaskSequencer:
    def __init__(self, subtasks: list[Subtask]):
        self.subtasks = list(subtasks)
        self.reports: list[ExecutionReport] = []
        self.index = 0

    def __iter__(self):
        return self

    def __next__(self) -> Subtask:
        if self.index >= len(self.subtasks):
            raise StopIteration
        item = self.subtasks[self.index]
        self.index += 1
        return item

    def add_report(self, report: ExecutionReport) -> None:
        self.reports.append(report)

    @property
    def done(self) -> bool:
        return self.index >= len(self.subtasks)
