"""Grasp and episode metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path


class BenchmarkLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows: list[dict] = []

    def log(self, **row) -> None:
        self.rows.append(row)

    def flush(self) -> None:
        if not self.rows:
            self.path.write_text("[]")
            return
        keys = []
        for row in self.rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        with self.path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.rows)
        self.path.with_suffix(".json").write_text(json.dumps(self.rows, indent=2, default=str))
