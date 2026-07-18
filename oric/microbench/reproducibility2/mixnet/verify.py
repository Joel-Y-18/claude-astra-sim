#!/usr/bin/env python3
"""Validate the exact matrix and figures for the current skew experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


SEED = 0xDEADBEEF
ALPHAS = (
    0.970115661621,
    1.48292541504,
    2.21420288086,
    3.04183959961,
    3.53311157227,
    4.21600341797,
)
DESIGNS = (
    "shared_switch",
    "expander_weighted_tree_uniform_train",
    "expander_naive_routing",
    "optimized_graph_8_naive",
    "topology_optimized_weighted_routing",
)
FIGURES = (
    "correlated_zipf_astra_full_moe_wall_time_vs_cv",
    "correlated_zipf_astra_full_moe_relative_to_switch_vs_cv",
)
DSV3_REFERENCE_DESIGNS = {
    "shared_switch",
    "expander_weighted_tree_uniform_train",
    "expander_naive_routing",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--no-et-root", type=Path)
    parser.add_argument("--wall-tolerance-ms", type=float, default=1e-6)
    return parser.parse_args()


def key(row: dict[str, str]) -> tuple[str, float, int, str]:
    return (
        row["workload_group"],
        float(row["skew_exponent"]),
        int(row["seed"]),
        row["design"],
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise RuntimeError(f"missing result table: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def expected_keys() -> set[tuple[str, float, int, str]]:
    expected = {
        ("synthetic", alpha, SEED, design)
        for alpha in ALPHAS
        for design in DESIGNS
    }
    expected.update(
        (workload, 0.0, SEED, design)
        for workload in ("DSv3", "Qwen3")
        for design in DESIGNS
    )
    return expected


def validate_provenance(rows: list[dict[str, str]]) -> None:
    if {row["phase"] for row in rows} != {"both"}:
        raise RuntimeError("result table contains a non-full-MoE phase")
    if {row["engine"] for row in rows} != {"astra_sim"}:
        raise RuntimeError("result table contains a non-ASTRA row")
    for row in rows:
        workload = row["workload_group"]
        design = row["design"]
        if design in {
            "expander_weighted_tree_uniform_train",
            "topology_optimized_weighted_routing",
        }:
            if row["training_distribution"] != "uniform":
                raise RuntimeError(f"{workload} BATON row is not uniform-trained")
            tokens = row.get("weight_training_tokens_per_rank") or row.get(
                "training_tokens_per_rank"
            )
            samples = row.get("weight_training_monte_carlo_samples") or row.get(
                "training_monte_carlo_samples"
            )
            if int(tokens) != 1000:
                raise RuntimeError(f"{workload} BATON training token count changed")
            if int(samples) != 1:
                raise RuntimeError(f"{workload} BATON Monte Carlo count changed")
        if workload == "DSv3":
            aggregation = row.get("aggregation", "")
            if design in DSV3_REFERENCE_DESIGNS:
                if aggregation != "three_seed_mean" or not row.get("source"):
                    raise RuntimeError(f"DSv3 reference provenance missing for {design}")
            elif aggregation:
                raise RuntimeError(f"new DSv3 row unexpectedly claims aggregation: {design}")


def main() -> int:
    args = parse_args()
    rows = read_rows(args.results)
    keys = [key(row) for row in rows]
    expected = expected_keys()
    if len(rows) != 40:
        raise RuntimeError(f"expected 40 rows, found {len(rows)}")
    if len(set(keys)) != len(keys):
        raise RuntimeError("result table contains duplicate workload keys")
    if set(keys) != expected:
        missing = sorted(expected - set(keys))
        extras = sorted(set(keys) - expected)
        raise RuntimeError(f"result-key mismatch; missing={missing[:3]}, extras={extras[:3]}")
    validate_provenance(rows)

    reference = {key(row): row for row in read_rows(args.reference)}
    for row in rows:
        result_key = key(row)
        if result_key not in reference:
            raise RuntimeError(f"reference table lacks {result_key}")
        observed = float(row["wall_time_ms"])
        frozen = float(reference[result_key]["wall_time_ms"])
        if abs(observed - frozen) > args.wall_tolerance_ms:
            raise RuntimeError(
                f"wall-time mismatch for {result_key}: {observed} vs {frozen} ms"
            )

    for stem in FIGURES:
        for suffix in ("svg", "pdf"):
            figure = args.figure_dir / f"{stem}.{suffix}"
            if not figure.is_file() or figure.stat().st_size == 0:
                raise RuntimeError(f"missing or empty figure: {figure}")

    if args.no_et_root is not None:
        payloads = list(args.no_et_root.rglob("*.et"))
        if payloads:
            raise RuntimeError(f"found {len(payloads)} stale Chakra payloads under {args.no_et_root}")

    print("Verified 40 full-MoE ASTRA rows, frozen provenance, and four figure files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
