"""20 Hz LeRobot-style recorder. Thinking time is not recorded."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.common.config import CONTROL_HZ, IMG_H, IMG_W
from src.common.contracts import FailureCode, Observation29DOF
from src.common.interfaces import BaseEpisodeRecorder


class LeRobotRecorder(BaseEpisodeRecorder):
    name = "lerobot"

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._rows: list[dict] = []
        self._frames: list[np.ndarray] = []
        self._paused = False
        self._recording = False
        self.task_text = ""
        self.metadata: dict = {}
        self.is_dagger_recovery = False
        self.last_episode: Path | None = None

    def start_episode(self, task_text: str, metadata: dict) -> None:
        self.task_text = task_text
        self.metadata = dict(metadata or {})
        self.is_dagger_recovery = bool(self.metadata.get("is_dagger_recovery", False))
        self._rows = []
        self._frames = []
        self._paused = False
        self._recording = True

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def record_step(self, obs: Observation29DOF, action: np.ndarray) -> None:
        if not self._recording or self._paused:
            return
        action = np.asarray(action, dtype=np.float32).reshape(29)
        self._rows.append(
            {
                "observation.state": obs.state.astype(np.float32).tolist(),
                "observation.tactile": obs.tactile.astype(np.float32).tolist(),
                "action": action.tolist(),
                "task": self.task_text,
                "is_dagger_recovery": self.is_dagger_recovery,
                "timestamp": len(self._rows) / CONTROL_HZ,
            }
        )
        rgb = obs.rgb
        if rgb is None or rgb.size == 0:
            rgb = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        if rgb.shape[:2] != (IMG_H, IMG_W):
            rgb = np.resize(rgb, (IMG_H, IMG_W, 3))
        self._frames.append(np.asarray(rgb, dtype=np.uint8))

    def finish_episode(self, success: bool, failure_code: FailureCode) -> None:
        self._recording = False
        ep = self.root / f"episode_{len(list(self.root.glob('episode_*'))):04d}"
        ep.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pylist(self._rows) if self._rows else pa.table({"observation.state": pa.array([], type=pa.list_(pa.float32()))})
        pq.write_table(table, ep / "data.parquet")
        video = ep / "d455.mp4"
        self._write_video(video)
        meta = {
            "task": self.task_text,
            "success": bool(success),
            "failure_code": failure_code.value if isinstance(failure_code, FailureCode) else str(failure_code),
            "steps": len(self._rows),
            "fps": CONTROL_HZ,
            "metadata": self.metadata,
        }
        (ep / "meta.json").write_text(json.dumps(meta, indent=2))
        self.last_episode = ep

    def _write_video(self, path: Path) -> None:
        if not self._frames:
            return
        frame_dir = path.parent / "_frames"
        frame_dir.mkdir(exist_ok=True)
        # Write raw frames via ffmpeg rawvideo to avoid a PNG dependency.
        h, w = self._frames[0].shape[:2]
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(CONTROL_HZ),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None
        for frame in self._frames:
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
        proc.wait(timeout=60)
