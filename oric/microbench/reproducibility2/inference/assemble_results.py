#!/usr/bin/env python3
"""Promote the MC1 x 1,000 BATON rerun into complete inference tables."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OLD_SMALL = REPO / "oric/microbench/inference/artifacts/weighted_tree_rerun/raw_results.csv"
OLD_LARGE = REPO / (
    "oric/microbench/paper_evaluation/inference/artifacts/"
    "inference_full_moe_64_degree8/raw_results.csv"
)
NEW_SMALL = HERE / "output/mc1_t1000/astra_16_32/raw_results.csv"
NEW_LARGE = HERE / "output/mc1_t1000/astra_64/raw_results.csv"
DEFAULT_OUTPUT = HERE / "results/mc1_t1000"

SIZES = (16, 32, 64)
TOKENS = (64, 128, 256)
TOP_K = (8, 10, 12)
SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
POLICIES = (
    "switch",
    "expander_weighted_tree_load_balancer",
    "expander_no_opt",
)
BATON = "expander_weighted_tree_load_balancer"
WEIGHTS_DIR = "oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected"

RAW_FIELDS = (
    "size", "tokens_per_gpu", "phase", "category", "description", "engine",
    "experts_compute", "key", "packet_size_kib", "seed", "seed_hex",
    "simulation_process_seconds", "slowdown_percent_vs_switch",
    "slowdown_vs_switch", "time_ratio_vs_switch", "top_k",
    "trace_generation_seconds", "trace_root", "wall_time_ms", "link_costs_file",
)
SUMMARY_FIELDS = (
    "engine", "size", "tokens_per_gpu", "phase", "top_k", "category",
    "samples", "wall_time_ms_mean", "wall_time_ms_population_stdev",
    "time_ratio_vs_switch_mean", "time_ratio_vs_switch_population_stdev",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fields: Iterable[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def raw_key(row: dict[str, str]) -> tuple[int, int, int, str, int]:
    return (
        int(row["size"]), int(row["tokens_per_gpu"]), int(row["top_k"]),
        row["category"], int(row["seed"]),
    )


def select_old(rows: list[dict[str, str]]) -> dict[tuple[int, int, int, str, int], dict[str, str]]:
    selected = {}
    for row in rows:
        if (
            row["engine"] == "astra"
            and row["phase"] == "both"
            and row["category"] in POLICIES
            and int(row["size"]) in SIZES
            and int(row["tokens_per_gpu"]) in TOKENS
            and int(row["top_k"]) in TOP_K
            and int(row["seed"]) in SEEDS
        ):
            selected[raw_key(row)] = {field: row.get(field, "") for field in RAW_FIELDS}
    return selected


def select_new(rows: list[dict[str, str]]) -> dict[tuple[int, int, int, str, int], dict[str, str]]:
    selected = {}
    for row in rows:
        if row["engine"] != "astra" or row["phase"] != "both" or row["category"] != BATON:
            continue
        selected[raw_key(row)] = {field: row.get(field, "") for field in RAW_FIELDS}
    return selected


def expected_keys() -> set[tuple[int, int, int, str, int]]:
    return {
        (size, tokens, top_k, policy, seed)
        for size in SIZES for tokens in TOKENS for top_k in TOP_K
        for policy in POLICIES for seed in SEEDS
    }


def complete_rows(
    old: dict[tuple[int, int, int, str, int], dict[str, str]],
    new: dict[tuple[int, int, int, str, int], dict[str, str]],
) -> list[dict[str, str]]:
    result = dict(old)
    for key, row in new.items():
        switch_key = (key[0], key[1], key[2], "switch", key[4])
        switch_wall = float(old[switch_key]["wall_time_ms"])
        ratio = float(row["wall_time_ms"]) / switch_wall
        row["time_ratio_vs_switch"] = repr(ratio)
        row["slowdown_vs_switch"] = repr(ratio - 1.0)
        row["slowdown_percent_vs_switch"] = repr((ratio - 1.0) * 100.0)
        result[key] = row
    if set(result) != expected_keys():
        raise RuntimeError(
            f"assembled row mismatch: missing={expected_keys() - set(result)}, "
            f"extra={set(result) - expected_keys()}"
        )
    policy_order = {policy: index for index, policy in enumerate(POLICIES)}
    return [
        result[key]
        for key in sorted(
            result,
            key=lambda key: (key[0], key[1], key[2], policy_order[key[3]], key[4]),
        )
    ]


def summarize(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int, int, str], list[dict[str, str]]] = {}
    for row in rows:
        key = (
            int(row["size"]), int(row["tokens_per_gpu"]),
            int(row["top_k"]), row["category"],
        )
        groups.setdefault(key, []).append(row)
    policy_order = {policy: index for index, policy in enumerate(POLICIES)}
    output = []
    for key in sorted(groups, key=lambda key: (key[0], key[1], key[2], policy_order[key[3]])):
        size, tokens, top_k, category = key
        group = groups[key]
        walls = [float(row["wall_time_ms"]) for row in group]
        ratios = [float(row["time_ratio_vs_switch"]) for row in group]
        output.append({
            "engine": "astra",
            "size": size,
            "tokens_per_gpu": tokens,
            "phase": "both",
            "top_k": top_k,
            "category": category,
            "samples": len(group),
            "wall_time_ms_mean": statistics.fmean(walls),
            "wall_time_ms_population_stdev": statistics.pstdev(walls),
            "time_ratio_vs_switch_mean": statistics.fmean(ratios),
            "time_ratio_vs_switch_population_stdev": statistics.pstdev(ratios),
        })
    return output


def configuration(sizes: list[int]) -> dict[str, Any]:
    common = {
        "tokens_per_gpu": list(TOKENS),
        "top_k": list(TOP_K),
        "evaluation_seeds": list(SEEDS),
        "experts_per_gpu": 4,
        "traffic": "file",
        "packet_size_kib": 14,
        "categories": list(POLICIES),
        "weights_dir": WEIGHTS_DIR,
        "weight_training": "reused; no training performed",
        "weight_policy": {
            "distribution": "uniform",
            "tokens_per_gpu": 1000,
            "monte_carlo_samples": 1,
            "seed": 0x0BADF00D,
        },
    }
    if sizes == [64]:
        return {"size": 64, "degree": 8, "phase": "both", **common}
    return {"sizes": sizes, "phases": ["both"], **common}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    old = select_old(read_csv(OLD_SMALL) + read_csv(OLD_LARGE))
    new = select_new(read_csv(NEW_SMALL) + read_csv(NEW_LARGE))
    expected_new = {key for key in expected_keys() if key[3] == BATON}
    if set(new) != expected_new:
        raise RuntimeError(f"new BATON rows differ: missing={expected_new - set(new)}")
    combined = complete_rows(old, new)
    for directory, sizes in ((args.output_dir / "16_32", [16, 32]), (args.output_dir / "64", [64])):
        subset = [row for row in combined if int(row["size"]) in sizes]
        write_csv(directory / "raw_results.csv", RAW_FIELDS, subset)
        write_csv(directory / "summary.csv", SUMMARY_FIELDS, summarize(subset))
        (directory / "configuration.json").write_text(
            json.dumps(configuration(sizes), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    write_csv(args.output_dir / "raw_results.csv", RAW_FIELDS, combined)
    write_csv(args.output_dir / "summary.csv", SUMMARY_FIELDS, summarize(combined))
    print(f"saved {len(combined)} canonical rows in {args.output_dir}")


if __name__ == "__main__":
    main()
