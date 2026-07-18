#!/usr/bin/env python3
"""Verify MC1 x T1000 analytical inputs, outputs, and correlation figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


SIZES = (16, 32, 64)
TOP_KS = (8, 10, 12)
POLICIES = (
    "switch",
    "expander_no_opt",
    "expander_weighted_tree_load_balancer",
)
SEEDS = {
    16: (0xDEADBEEF, 0xCAFEBABE, 0x12345678, 0xA5A5A5A5, 0xFEEDFACE),
    32: (0xDEADBEEF, 0xCAFEBABE, 0x12345678, 0xA5A5A5A5, 0xFEEDFACE),
    64: (0xDEADBEEF, 0xCAFEBABE, 0x12345678),
}
ROUTES = {
    16: "oric/expander_switch_graph/expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json",
    32: "oric/expander_switch_graph/expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json",
    64: "oric/microbench/generalized_expander/generated/optimized_64n_8d_swaps50000_seed20260626/optimized_64n_8d_swaps50000_seed20260626_routes.json",
}
WEIGHTS = "oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected"


def fail(message: str) -> None:
    raise SystemExit(f"verification failed: {message}")


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail(f"missing {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        fail(f"expected JSON object in {path}")
    return value


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"missing {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        fail(f"{label}: {actual!r} != {expected!r}")


def matching_weight(repo: Path, size: int, top_k: int) -> Path:
    selected = repo / WEIGHTS
    matches = []
    for path in sorted(selected.glob("*.json")):
        config = read_json(path).get("configuration", {})
        if (
            config.get("ep_size") == size
            and config.get("top_k") == top_k
            and config.get("routes_file") == ROUTES[size]
        ):
            matches.append(path)
    if len(matches) != 1:
        fail(f"expected one weight for size={size}, k={top_k}; found {matches}")
    return matches[0]


def verify_weight(path: Path, size: int, top_k: int) -> None:
    payload = read_json(path)
    config = payload.get("configuration", {})
    require(payload.get("policy"), "source_local_weighted_edge_balance_lookahead", "weight policy")
    require(config.get("ep_size"), size, "weight EP size")
    require(config.get("num_experts"), size * 4, "weight expert count")
    require(config.get("top_k"), top_k, "weight top-k")
    require(config.get("routes_file"), ROUTES[size], "weight topology")
    require(config.get("distribution"), "uniform", "weight distribution")
    require(config.get("distribution_file"), None, "weight distribution file")
    require(config.get("tokens_per_rank"), 1000, "weight training tokens/GPU")
    require(config.get("monte_carlo_samples"), 1, "weight MC samples")
    require(config.get("monte_carlo_seed"), 0x0BADF00D, "weight MC seed")
    require(config.get("monte_carlo_sample_seeds"), [0x0BADF00D], "weight MC substreams")
    require(config.get("seed"), 0x0BADF00D, "weight seed")
    costs = payload.get("link_costs")
    if not isinstance(costs, dict) or len(costs) != size * 8:
        fail(f"wrong directed-edge table size in {path}")


def verify_results(repo: Path, root: Path, size: int) -> None:
    payload = read_json(root / str(size) / "results.json")
    config = payload.get("configuration", {})
    require(config.get("ep_size"), size, f"{size} result EP size")
    require(config.get("num_experts"), size * 4, f"{size} result experts")
    require(config.get("tokens_per_rank"), 5120, f"{size} result tokens/GPU")
    require(config.get("top_k"), list(TOP_KS), f"{size} result top-k")
    require(config.get("seeds"), list(SEEDS[size]), f"{size} result seeds")
    require(config.get("categories"), list(POLICIES), f"{size} result policies")
    require(config.get("traffic"), "file", f"{size} result traffic")
    require(config.get("phase"), "dispatch", f"{size} result phase")
    require(config.get("packet_size_kib"), 1000, f"{size} packet size")
    require(config.get("routes_file"), ROUTES[size], f"{size} result topology")
    require(config.get("pretrained_weights_dir"), WEIGHTS, f"{size} result weights")
    require(
        config.get("weight_training"),
        "reused pretrained tables; see each table's embedded configuration",
        f"{size} result weight-training mode",
    )
    for unused in ("weight_training_seeds", "weight_training_iterations", "weight_learning_rate"):
        if unused in config:
            fail(f"{size} pretrained result records unused field {unused!r}")

    rows = read_csv(root / str(size) / "results.csv")
    expected = {
        (seed, top_k, policy)
        for seed in SEEDS[size]
        for top_k in TOP_KS
        for policy in POLICIES
    }
    actual = {(int(row["seed"]), int(row["top_k"]), row["category"]) for row in rows}
    require(actual, expected, f"{size} analytical result matrix")
    require(len(rows), len(expected), f"{size} analytical row count")

    for row in rows:
        if row["category"] != "expander_weighted_tree_load_balancer":
            continue
        weight = matching_weight(repo, size, int(row["top_k"]))
        require(row["link_costs_file"], str(weight.relative_to(repo)), "result weight path")


def verify_figures(figure_dir: Path) -> None:
    required = (
        "dispatch_overhead_astra_vs_analytical_all_configurations.svg",
        "dispatch_overhead_astra_vs_analytical_all_configurations.pdf",
        "dispatch_overhead_astra_vs_analytical.csv",
        "full_moe_overhead_astra_vs_analytical_all_configurations.svg",
        "full_moe_overhead_astra_vs_analytical_all_configurations.pdf",
        "full_moe_overhead_astra_vs_analytical_all_configurations.csv",
    )
    for name in required:
        path = figure_dir / name
        if not path.is_file() or path.stat().st_size == 0:
            fail(f"missing or empty figure artifact: {path}")
    require(
        len(read_csv(figure_dir / "dispatch_overhead_astra_vs_analytical.csv")),
        36,
        "dispatch plotted-row count",
    )
    require(
        len(read_csv(figure_dir / "full_moe_overhead_astra_vs_analytical_all_configurations.csv")),
        36,
        "full-MoE plotted-row count",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--analytical-root", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    analytical_root = args.analytical_root.resolve()
    for size in SIZES:
        for top_k in TOP_KS:
            verify_weight(matching_weight(repo, size, top_k), size, top_k)
        verify_results(repo, analytical_root, size)
    verify_figures(args.figure_dir.resolve())
    print("verified MC1 x T1000 analytical correlation inputs, outputs, and figures")


if __name__ == "__main__":
    main()
