"""Top-level modular expert."""

from __future__ import annotations

from pathlib import Path

from src.common.contracts import Subtask
from src.common.registry import build_pipeline, load_builtin_plugins
from src.data.benchmark_logger import BenchmarkLogger
from src.data.lerobot_recorder import LeRobotRecorder
from src.orchestrator.behavior_tree import BehaviorTree
from src.orchestrator.task_sequencer import TaskSequencer
from src.sim.rabot_env import RabotSimEnv


class ExpertRunner:
    def __init__(self, yaml_path: str | Path, scene_xml: str | Path | None = None, out_dir: str | Path = "outputs/expert"):
        load_builtin_plugins(include_gpu=False)
        built = build_pipeline(yaml_path, planner={})
        self.spec = built["spec"]
        self.env = RabotSimEnv(scene_xml=scene_xml, render=True)
        self.perception = built["perception"]
        self.grasp = built["grasp"]
        self.planner = built["planner"]
        self.planner.bind(self.env)
        out = Path(out_dir)
        self.recorder = LeRobotRecorder(out / "lerobot")
        self.benchmark = BenchmarkLogger(out / "benchmark.csv")
        self.tree = BehaviorTree(self.env, self.perception, self.grasp, self.planner, self.recorder)

    def run_subtasks(self, subtasks: list[Subtask]):
        seq = TaskSequencer(subtasks)
        reports = []
        for subtask in seq:
            report = self.tree.run(subtask)
            seq.add_report(report)
            reports.append(report)
            self.benchmark.log(
                subtask=subtask.id,
                success=report.success,
                failure=report.failure_code.value,
                arm=report.arm_side,
                notes=report.notes,
            )
        self.benchmark.flush()
        return reports
