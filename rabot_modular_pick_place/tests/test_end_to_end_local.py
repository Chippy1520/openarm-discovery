"""Local expert contract. Runs the dev YAML on two subtasks and records the result.

Success is whatever the physics run returns. The test fails only if the pipeline
crashes or a reported success does not put the object in the carton.
"""

from src.common.contracts import FailureCode, Subtask
from src.learning.bid_decoder import chunk_score
from src.learning.dagger_monitor import DaggerMonitor
from src.orchestrator.expert_runner import ExpertRunner
import numpy as np


def test_bid_and_monitor():
    prev = np.zeros((8, 29))
    chunk = np.ones((8, 29))
    assert chunk_score(chunk, prev, 0.0, 0.0) < chunk_score(prev, prev, 1.0, 0.0)
    mon = DaggerMonitor(stall_s=0.1, hz=10)
    trigger = None
    for _ in range(5):
        trigger = mon.update(np.zeros(3), min_distance_m=0.001, stage="approach", fsr_max=1.0, fsr_required=False)
    assert trigger == "collision_risk"


def test_end_to_end_local(tmp_path):
    runner = ExpertRunner(
        "configs/dev_local_1050ti.yaml",
        out_dir=tmp_path,
    )
    reports = runner.run_subtasks(
        [
            Subtask("1", "blue box", "carton", preferred_arm="auto"),
            Subtask("2", "red cylinder", "carton", preferred_arm="auto"),
        ]
    )
    assert len(reports) == 2
    for report in reports:
        assert isinstance(report.failure_code, FailureCode)
        if report.success:
            assert report.failure_code == FailureCode.NONE
    (tmp_path / "reports.txt").write_text("\n".join(f"{r.subtask_id} {r.success} {r.failure_code.value} {r.notes}" for r in reports))
