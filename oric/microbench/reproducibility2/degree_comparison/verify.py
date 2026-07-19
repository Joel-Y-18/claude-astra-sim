#!/usr/bin/env python3
"""Verify degree-8/degree-16 inputs and the rebuilt paper figure."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


TOP_K = (8, 10, 12)


def read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"verification failed: missing {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    comparison = read(args.comparison)
    keys = {
        (int(row["degree"]), int(row["top_k"]))
        for row in comparison
        if row.get("weighted_tree_wall_time_ms")
    }
    expected = {(degree, top_k) for degree in (8, 16) for top_k in TOP_K}
    if not expected.issubset(keys):
        raise SystemExit(f"verification failed: missing degree rows {expected-keys}")
    plotted = read(args.figure_dir / "full_moe_size_64_degree_impact.csv")
    if len(plotted) != 9:
        raise SystemExit(f"verification failed: expected 9 plotted rows, found {len(plotted)}")
    for suffix in ("svg", "pdf"):
        path = args.figure_dir / f"full_moe_size_64_degree_impact_combined_spread_bw_aspect.{suffix}"
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"verification failed: missing or empty {path}")
    print("verified degree-comparison inputs and figure")


if __name__ == "__main__":
    main()
