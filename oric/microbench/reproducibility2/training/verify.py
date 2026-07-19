#!/usr/bin/env python3
"""Verify the main-training result matrix and rebuilt paper artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SIZES = (16, 32, 64)
TOP_K = (8, 10, 12)
CATEGORIES = (
    "switch",
    "expander_no_opt",
    "expander_bw_tax_only",
    "expander_weighted_tree_load_balancer",
)
REPO = Path(__file__).resolve().parents[4]


def fail(message: str) -> None:
    raise SystemExit(f"verification failed: {message}")


def rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"missing {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--expected-weights", type=Path)
    args = parser.parse_args()

    config_path = args.artifact_dir / "configuration.json"
    if not config_path.is_file():
        fail(f"missing {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_config = {
        "sizes": list(SIZES),
        "top_k": list(TOP_K),
        "phase": "both",
        "experts_compute": "sized",
        "intermediate_size": 2048,
        "packet_size_kib": 1000,
        "traffic": "file",
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            fail(f"configuration {key}: {config.get(key)!r} != {expected!r}")
    if args.expected_weights is not None:
        expected = str(args.expected_weights.resolve())
        actual = {
            str((Path(value) if Path(value).is_absolute() else REPO / value).resolve())
            for value in config.get("weights", {}).values()
        }
        if actual != {expected}:
            fail(f"result weights {sorted(actual)} != shared root {expected}")

    summary = rows(args.artifact_dir / "summary.csv")
    expected_keys = {
        (size, top_k, category)
        for size in SIZES
        for top_k in TOP_K
        for category in CATEGORIES
    }
    actual_keys = {
        (int(row["size"]), int(row["top_k"]), row["category"])
        for row in summary
    }
    if actual_keys != expected_keys:
        fail(f"summary matrix mismatch: missing={expected_keys-actual_keys}, extra={actual_keys-expected_keys}")

    plotted = rows(args.figure_dir / "full_moe_switch_normalized_breakdown.csv")
    if len(plotted) != 27:
        fail(f"expected 27 plotted bars, found {len(plotted)}")
    for row in plotted:
        ratio = float(row["ratio_to_switch"])
        if row["system"] == "switch" and abs(ratio - 1.0) > 1e-12:
            fail(f"Switch ratio is not one: {row}")
    for suffix in ("svg", "pdf"):
        path = args.figure_dir / f"full_moe_switch_normalized_breakdown_without_bar_values.{suffix}"
        if not path.is_file() or path.stat().st_size == 0:
            fail(f"missing or empty figure {path}")
    print("verified main-training results and figure")


if __name__ == "__main__":
    main()
