"""Recorder round-trip. Fifty dummy steps, pause drops thinking frames."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.common.contracts import FailureCode, Observation29DOF
from src.data.lerobot_recorder import LeRobotRecorder


def test_record_reload(tmp_path: Path):
    rec = LeRobotRecorder(tmp_path)
    rec.start_episode("pack the blue box into the carton", {"is_dagger_recovery": False})
    for i in range(50):
        obs = Observation29DOF(
            state=np.full(29, i, dtype=np.float32),
            tactile=np.zeros(10, dtype=np.float32),
            rgb=np.zeros((480, 640, 3), dtype=np.uint8),
            depth=np.zeros((480, 640), dtype=np.float32),
        )
        rec.record_step(obs, np.full(29, i + 1, dtype=np.float32))
    rec.pause()
    rec.record_step(obs, np.zeros(29))
    rec.resume()
    rec.finish_episode(True, FailureCode.NONE)
    table = pq.read_table(rec.last_episode / "data.parquet")
    assert table.num_rows == 50
    state = table.column("observation.state").to_pylist()
    assert len(state[0]) == 29
    assert len(table.column("observation.tactile").to_pylist()[0]) == 10
    assert (rec.last_episode / "d455.mp4").is_file()
