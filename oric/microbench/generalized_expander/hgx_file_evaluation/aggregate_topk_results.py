#!/usr/bin/env python3
"""Consolidate archived HGX output stores into local CSV artifacts.

The generated CSVs are intentionally ignored and are not current paper data.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
RESULTS = HERE / "results"
TOP_K = (8, 10, 12, 16)
CATEGORIES = (
    "switch",
    "expander_no_opt",
    "expander_bw_tax_only",
    "expander_tree_load_balancer",
)


def output_dir(top_k: int) -> Path:
    return OUTPUT if top_k == 8 else OUTPUT / f"k{top_k}"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["results"]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_fast() -> None:
    fields = [
        "nodes",
        "gpus",
        "top_k",
        "category",
        "bandwidth_tax_vs_switch",
        "maximum_over_average_directed_entry",
        "maximum_directed_entry_mb",
        "maximum_over_average_sender",
        "host_evaluation_seconds",
    ]
    rows = []
    for top_k in TOP_K:
        store = load(output_dir(top_k) / "fast_results.json")
        for nodes in (128, 256, 512, 1024):
            for category in CATEGORIES:
                row = store[f"nodes={nodes}:category={category}"]
                rows.append({field: row[field] for field in fields})
    write_csv(RESULTS / "fast_topk_results.csv", fields, rows)


def aggregate_astra() -> None:
    fields = [
        "nodes",
        "gpus",
        "top_k",
        "category",
        "wall_time_ms",
        "time_ratio_vs_switch",
        "slowdown_percent_vs_switch",
        "trace_generation_seconds",
        "simulation_process_seconds",
    ]
    rows = []
    for top_k in TOP_K:
        path = output_dir(top_k) / "astra_results.json"
        if not path.exists():
            continue
        store = load(path)
        for nodes in (128, 256, 512, 1024):
            for category in CATEGORIES:
                row = store.get(f"nodes={nodes}:category={category}")
                if row is not None:
                    rows.append({field: row[field] for field in fields})
    write_csv(RESULTS / "astra_topk_results.csv", fields, rows)


def main() -> None:
    aggregate_fast()
    aggregate_astra()
    print(f"Wrote consolidated results to {RESULTS}")


if __name__ == "__main__":
    main()
