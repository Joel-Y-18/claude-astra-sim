#!/usr/bin/env python3
"""Verify the k=8 routing-isolation data and paper artifacts."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"verification failed: missing {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = read(args.figure_dir / "full_moe_k8_policy_overhead_vs_switch.csv")
    expected = {
        (size, system)
        for size in (16, 32, 64)
        for system in ("baton", "direct", "bw_only")
    }
    actual = {(int(row["size"]), row["system"]) for row in rows}
    if actual != expected:
        raise SystemExit(f"verification failed: isolation matrix mismatch {actual}")
    for row in rows:
        ratio = float(row["ratio_to_switch"])
        overhead = float(row["overhead_percent_vs_switch"])
        if abs(overhead - 100.0 * (ratio - 1.0)) > 1e-9:
            raise SystemExit(f"verification failed: stale normalization in {row}")
    for suffix in ("svg", "pdf"):
        path = args.figure_dir / f"full_moe_k8_policy_overhead_vs_switch.{suffix}"
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"verification failed: missing or empty {path}")
    print("verified routing-isolation data and figure")


if __name__ == "__main__":
    main()
