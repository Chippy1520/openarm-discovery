"""Command line for one seeded run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gt_pickplace.config import Config, load_config
from gt_pickplace.executor import execute


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Ground-truth pick and place")
    parser.add_argument("--object", default="cuboid", choices=("cuboid", "cylinder", "packet"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--carton", default="fixed", choices=("fixed", "free"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--max-resets", type=int, default=None)
    parser.add_argument("--wall-clock-limit", type=float, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config) if args.config else Config()
    cfg.carton = args.carton
    cfg.seed = args.seed
    if args.max_resets is not None:
        cfg.max_resets = args.max_resets
    if args.wall_clock_limit is not None:
        cfg.wall_clock_limit = args.wall_clock_limit
    result = execute(cfg, args.object, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    public = {k: result[k] for k in ("success", "status", "reason", "seed", "kind", "attempts", "resets", "reasons")}
    path = args.out / f"{args.object}-seed{args.seed}.json"
    path.write_text(json.dumps(public, indent=2) + "\n")
    print(json.dumps(public))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
