#!/usr/bin/env python3
"""Tiny resumable runner used by the local-runner tests.

Writes a progress JSON after each completed unit, optionally sleeps, and writes
one output row per unit.  `--sleep` simulates a slow fit; a sleeping process
consumes no CPU, which is exactly the stall signal the watchdog tests.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--progress", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--units", type=int, default=2)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--start-at", type=int, default=0)
    ap.add_argument("--stall-after", type=int, default=None)
    args = ap.parse_args()

    progress = Path(args.progress)
    progress.parent.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        out.write_text("unit\n")

    completed = args.start_at
    progress.write_text(
        json.dumps(
            {
                "status": "running",
                "completed": completed,
                "total": args.units,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        )
    )
    for unit in range(args.start_at, args.units):
        if args.stall_after is not None and unit >= args.stall_after:
            time.sleep(3600)
        time.sleep(args.sleep)
        with out.open("a") as fh:
            fh.write(f"unit-{unit}\n")
        completed = unit + 1
        progress.write_text(
            json.dumps(
                {
                    "status": "running",
                    "completed": completed,
                    "total": args.units,
                    "last_unit": f"unit-{unit}",
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
            )
        )
    progress.write_text(
        json.dumps(
            {
                "status": "finished",
                "completed": args.units,
                "total": args.units,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        )
    )


if __name__ == "__main__":
    main()
