#!/usr/bin/env python3
"""Assemble the minimal degree-comparison table from targeted ASTRA results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


TOP_K = (8, 10, 12)
CATEGORY = "expander_weighted_tree_load_balancer"
SEED = 0xDEADBEEF


def load(path: Path, degree: int) -> list[dict[str, object]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row for row in rows
        if row["engine"] == "astra"
        and row["category"] == CATEGORY
        and int(row["seed"]) == SEED
        and int(row["top_k"]) in TOP_K
    ]
    if len(selected) != len(TOP_K):
        raise SystemExit(f"expected three degree-{degree} rows in {path}, found {len(selected)}")
    return [
        {
            "degree": degree,
            "top_k": int(row["top_k"]),
            "traffic": "file",
            "expander_seed": f"0x{SEED:08x}",
            "weighted_tree_wall_time_ms": float(row["wall_time_ms"]),
            "link_costs_file": row["link_costs_file"],
        }
        for row in selected
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree8", type=Path, required=True)
    parser.add_argument("--degree16", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = load(args.degree8, 8) + load(args.degree16, 16)
    rows.sort(key=lambda row: (int(row["degree"]), int(row["top_k"])))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
