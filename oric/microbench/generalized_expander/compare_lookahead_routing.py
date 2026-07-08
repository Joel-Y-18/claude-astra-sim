#!/usr/bin/env python3
"""Compare round-robin and low-cost look-ahead routing on one expander."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from analyze_generalized_bw import matrix_stats, noopt_shortest_path_matrix  # noqa: E402
from gen_microbench_generalized import (  # noqa: E402
    bytes_matrix_dispatch_decomposed,
    bytes_matrix_dispatch_flat,
    compute_per_token_routing,
    load_adjacency,
)


POLICIES = (
    ("complete-path interleaved round-robin", "interleaved_rr"),
    ("look-ahead maximizing newly enabled one-hop deliveries", "lookahead_new_onehop"),
    ("look-ahead maximizing total remaining-hop reduction", "lookahead_distance_reduction"),
)

SCENARIO_LABELS = {
    "direct": "direct delivery",
    "free_1hop": "one-hop delivery from a reached relay",
    "free_2hop": "two-hop delivery starting from a reached relay",
    "residual_2hop": "two-hop delivery starting from the source",
    "residual_3hop": "three-hop delivery starting from the source",
}


def histogram_average(histogram: dict[str, int], prefix: str) -> float:
    weighted = 0
    count = 0
    for key, occurrences in histogram.items():
        if not key.startswith(prefix):
            continue
        value = int(key.removeprefix(prefix))
        weighted += value * occurrences
        count += occurrences
    return weighted / count if count else 0.0


def print_scenarios(name: str, result) -> None:
    total = sum(result.route_case_counts.values())
    print()
    print(f"=== Destination-Routing Scenarios: {name} ===")
    for scenario in ("direct", "free_1hop", "free_2hop", "residual_2hop", "residual_3hop"):
        count = result.route_case_counts.get(scenario, 0)
        print(
            f"{SCENARIO_LABELS[scenario]:<58} {count:>10} "
            f"{100.0 * count / total if total else 0.0:>8.2f}%"
        )

    runtime = result.route_case_option_counts.get("lookahead_runtime", {})
    if not runtime:
        return
    two_hop_decisions = (
        result.route_case_counts.get("free_2hop", 0)
        + result.route_case_counts.get("residual_2hop", 0)
    )
    one_hop_decisions = result.route_case_counts.get("free_1hop", 0)
    one_hop_scored = runtime.get("one_hop_destinations_scored", 0)
    two_hop_scored = runtime.get("two_hop_candidates_evaluated", 0)
    two_hop_histogram = result.route_case_option_counts.get("lookahead_two_hop", {})
    print("Look-ahead runtime work:")
    print(
        "  average one-hop destinations scored per one-hop decision: "
        f"{one_hop_scored / one_hop_decisions if one_hop_decisions else 0.0:.3f}"
    )
    print(
        "  average two-hop candidates scored per two-hop decision: "
        f"{two_hop_scored / two_hop_decisions if two_hop_decisions else 0.0:.3f}"
    )
    print(
        "  average newly enabled one-hop deliveries per selected two-hop route: "
        f"{histogram_average(two_hop_histogram, 'newly_enabled_one_hop='):.3f}"
    )
    print(
        "  average remaining-hop reduction per selected two-hop route: "
        f"{histogram_average(two_hop_histogram, 'distance_reduction='):.3f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--routes-file",
        default=str(
            ROOT
            / "generated/optimized_64n_8d_swaps50000_seed20260626"
            / "optimized_64n_8d_swaps50000_seed20260626_routes.json"
        ),
    )
    parser.add_argument("--ep-size", type=int, default=64)
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens-per-rank", type=int, default=5120)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--bytes-per-val", type=int, default=2)
    parser.add_argument("--dirichlet-alpha", type=float, default=1e6)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0xDEADBEEF)
    parser.add_argument("--max-hop-depth", type=int, default=3)
    args = parser.parse_args()

    adjacency = load_adjacency(args.routes_file, args.ep_size)
    common = dict(
        ep_size=args.ep_size,
        num_experts=args.num_experts,
        top_k=args.top_k,
        tokens_per_rank=args.tokens_per_rank,
        bytes_per_token=args.hidden_size * args.bytes_per_val,
        adjacency=adjacency,
        distribution="uniform",
        external_matrix=None,
        dirichlet_alpha=args.dirichlet_alpha,
        mid_policy="uniform",
        seed=args.seed,
        exp_dispatch_mode="piggyback_generalized",
        max_hops=args.max_hop_depth,
    )

    results = [
        (name, compute_per_token_routing(**common, staged_path_policy=policy))
        for name, policy in POLICIES
    ]
    switch_stats = matrix_stats(bytes_matrix_dispatch_flat(results[0][1]))
    unoptimized_stats = matrix_stats(
        noopt_shortest_path_matrix(results[0][1], adjacency, args.max_hop_depth)
    )

    rows = [
        ("single-switch baseline", switch_stats),
        ("unoptimized expander shortest-path routing", unoptimized_stats),
    ]
    rows.extend(
        (name, matrix_stats(bytes_matrix_dispatch_decomposed(result)))
        for name, result in results
    )
    print("=== Physical Bytes And Physical-Link Spread ===")
    print(
        f"{'routing method':<62} {'total physical bytes':>22} "
        f"{'bytes divided by switch':>25} {'maximum physical-link load':>31} "
        f"{'maximum divided by average':>30}"
    )
    print("-" * 178)
    for name, stats in rows:
        print(
            f"{name:<62} {stats['total_gb']:>18.3f} GB "
            f"{stats['total'] / switch_stats['total']:>25.3f} "
            f"{stats['maximum_entry_mb']:>27.3f} MB "
            f"{stats['entry_maximum_divided_by_average']:>30.3f}"
        )

    for name, result in results:
        print_scenarios(name, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
