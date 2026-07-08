#!/usr/bin/env python3
"""Compare microbench meta.json files by wire-byte bottleneck.

Usage:
  python oric/microbench/tools/compare_meta.py out_a/meta.json out_b/meta.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def matrix_stats(matrix: list[list[int]]) -> dict[str, float]:
    arr = np.array(matrix, dtype=np.int64)
    nz = arr[arr > 0]
    avg = float(nz.mean()) if nz.size else 0.0
    max_link = int(arr.max()) if arr.size else 0
    return {
        "total_gb": float(arr.sum()) / 1e9,
        "max_link_mb": float(max_link) / 1e6,
        "avg_nonzero_mb": avg / 1e6,
        "max_avg": float(max_link) / avg if avg else 0.0,
    }


def load_row(path: Path) -> dict[str, object]:
    meta = json.loads(path.read_text(encoding="utf-8"))
    dispatch = meta["bytes"]["expander"]["dispatch"]
    stats = matrix_stats(dispatch["matrix"])
    return {
        "name": meta.get("name", path.parent.name),
        "mode": dispatch.get("mode", ""),
        "path_policy": meta.get("staged_path_policy", ""),
        "cases": meta.get("route_case_counts", {}),
        **stats,
    }


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2

    rows = [load_row(Path(arg)) for arg in sys.argv[1:]]
    print(
        f"{'name':<44} {'policy':<22} {'total_GB':>9} "
        f"{'max_MB':>9} {'avg_MB':>9} {'max/avg':>8}  cases"
    )
    print("-" * 120)
    for row in rows:
        cases = ",".join(f"{k}={v}" for k, v in sorted(row["cases"].items()))
        print(
            f"{row['name']:<44} {row['path_policy']:<22} "
            f"{row['total_gb']:>9.3f} {row['max_link_mb']:>9.3f} "
            f"{row['avg_nonzero_mb']:>9.3f} {row['max_avg']:>8.3f}  {cases}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
