#!/usr/bin/env python3
"""Run three disjoint Experiment 3 tail partitions without CSV write races."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
RUNNER = HERE / "run_resilience.py"
PARTITIONS = ((60, 40), (100, 40), (140, 33))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-full-grid", action="store_true")
    args = parser.parse_args()
    if not args.approved_full_grid:
        raise SystemExit(
            "parallel fault partitions require explicit --approved-full-grid"
        )
    processes = []
    environment = dict(os.environ)
    environment["TLOS2_RESILIENCE_PARALLEL_WORKER"] = "1"
    for start, count in PARTITIONS:
        log_path = (
            HERE / "logs/augmented_base_v3" /
            f"parallel_tail_{start}_{start + count}.out"
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handle = log_path.open("w", encoding="utf-8")
        command = [
            str(PYTHON), str(RUNNER), "run",
            "--start-fault-case", str(start),
            "--max-fault-cases", str(count),
            "--no-results",
        ]
        process = subprocess.Popen(
            command, cwd=REPO, env=environment,
            stdout=handle, stderr=subprocess.STDOUT,
        )
        processes.append((start, process, handle, log_path))
        print(f"started partition {start}:{start + count} pid={process.pid}")
    failed = False
    for start, process, handle, log_path in processes:
        return_code = process.wait()
        handle.close()
        print(f"partition {start} rc={return_code} log={log_path.relative_to(REPO)}")
        failed |= return_code != 0
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
