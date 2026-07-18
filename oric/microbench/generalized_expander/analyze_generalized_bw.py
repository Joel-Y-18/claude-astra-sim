#!/usr/bin/env python3
"""Analytical bandwidth comparison for generalized staged microbench routing.

This does not run ASTRA-sim and does not write Chakra traces. It samples the
same token destinations as gen_microbench_generalized.py, then compares:

  * switch flat dispatch
  * expander no optimization: every destination independently uses a shortest
    physical path, no reached-set reuse
  * generalized staged policies
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent.parent
sys.path.insert(0, str(ROOT))

from gen_microbench_generalized import (  # noqa: E402
    LinkWeights,
    LpWeights,
    bytes_matrix_dispatch_decomposed,
    bytes_matrix_dispatch_flat,
    compute_per_token_routing,
    interleave_by_first_hop,
    load_adjacency,
    load_external_matrix,
    load_link_weights,
    load_lp_weights,
    shortest_paths_up_to,
)

CASE_LABELS = {
    "direct": "direct delivery",
    "free_1hop": "one-hop delivery through an already reached relay",
    "free_2hop": "two-hop delivery through an already reached relay",
    "residual_2hop": "unreached two-hop destination",
    "residual_3hop": "unreached three-hop destination",
}


def matrix_stats(matrix: np.ndarray) -> Dict[str, float]:
    nz = matrix[matrix > 0]
    entry_average = float(nz.mean()) if nz.size else 0.0
    maximum_entry = int(matrix.max()) if matrix.size else 0
    source_totals = matrix.sum(axis=1) if matrix.size else np.zeros(0, dtype=np.int64)
    nonzero_source_totals = source_totals[source_totals > 0]
    source_average = float(nonzero_source_totals.mean()) if nonzero_source_totals.size else 0.0
    maximum_source_total = int(source_totals.max()) if source_totals.size else 0
    destination_totals = (
        matrix.sum(axis=0) if matrix.size else np.zeros(0, dtype=np.int64)
    )
    nonzero_destination_totals = destination_totals[destination_totals > 0]
    destination_average = (
        float(nonzero_destination_totals.mean())
        if nonzero_destination_totals.size
        else 0.0
    )
    maximum_destination_total = (
        int(destination_totals.max()) if destination_totals.size else 0
    )
    return {
        "total": float(matrix.sum()),
        "total_gb": float(matrix.sum()) / 1e9,
        "maximum_entry_mb": float(maximum_entry) / 1e6,
        "entry_maximum_divided_by_average": float(maximum_entry) / entry_average
        if entry_average
        else 0.0,
        "maximum_source_total_mb": float(maximum_source_total) / 1e6,
        "source_total_maximum_divided_by_average": float(maximum_source_total) / source_average
        if source_average
        else 0.0,
        "maximum_destination_total_mb": float(maximum_destination_total) / 1e6,
        "destination_total_maximum_divided_by_average": (
            float(maximum_destination_total) / destination_average
            if destination_average
            else 0.0
        ),
        "nonzero_entries": int(nz.size),
    }


def noopt_shortest_path_matrix(R, adjacency, max_hops: int) -> np.ndarray:
    """Independent shortest-path routing: no piggyback/reuse optimization."""
    matrix = np.zeros((R.ep_size, R.ep_size), dtype=np.int64)
    rr_next: Dict[tuple[int, int], int] = {}
    for A in range(R.ep_size):
        for C, count in R.total_count[A].items():
            if A == C or count <= 0:
                continue
            paths = shortest_paths_up_to(adjacency, A, C, max_hops)
            if not paths:
                continue
            ordered = interleave_by_first_hop(paths)
            key = (A, C)
            for _ in range(count):
                idx = rr_next.get(key, 0) % len(ordered)
                rr_next[key] = rr_next.get(key, 0) + 1
                path = ordered[idx]
                for src, dst in zip(path, path[1:]):
                    matrix[src, dst] += R.bytes_per_token
    return matrix


def print_summary(rows: List[dict]) -> None:
    switch_total = rows[0]["stats"]["total"]
    noopt_total = rows[1]["stats"]["total"]
    switch_entries = rows[0]["stats"]["nonzero_entries"]
    switch_size = rows[0]["matrix_shape"][0]
    print("=== Byte Tax And Load Spread ===")
    print(
        f"Switch baseline uses {switch_size} nodes, with "
        f"{switch_entries} nonzero logical source-destination pairs."
    )
    print()
    print(
        f"{'routing method':<58} {'total bytes (GB)':>16} "
        f"{'bytes divided by switch':>25} "
        f"{'bytes divided by unoptimized expander':>38}"
    )
    print("-" * 141)
    for row in rows:
        stats = row["stats"]
        vs_switch = stats["total"] / switch_total if switch_total else 0.0
        vs_noopt = stats["total"] / noopt_total if noopt_total else 0.0
        print(
            f"{row['name']:<58} {stats['total_gb']:>16.3f} "
            f"{vs_switch:>25.3f} {vs_noopt:>38.3f}"
        )
    print()
    print(
        f"{'routing method':<58} {'entry meaning':<40} "
        f"{'maximum entry (MB)':>20} {'entry maximum divided by average':>35} "
        f"{'maximum source total (MB)':>27} "
        f"{'source total maximum divided by average':>41}"
    )
    print("-" * 229)
    for row in rows:
        stats = row["stats"]
        print(
            f"{row['name']:<58} {row['entry_meaning']:<40} "
            f"{stats['maximum_entry_mb']:>20.3f} "
            f"{stats['entry_maximum_divided_by_average']:>35.3f} "
            f"{stats['maximum_source_total_mb']:>27.3f} "
            f"{stats['source_total_maximum_divided_by_average']:>41.3f}"
        )


def print_cases(name: str, R) -> None:
    if not R.route_case_counts:
        return
    total = sum(R.route_case_counts.values())
    print()
    print(f"=== Route Scenario Distribution: {name} ===")
    for case, count in sorted(R.route_case_counts.items()):
        pct = 100.0 * count / total if total else 0.0
        print(f"{CASE_LABELS.get(case, case):<56} {count:>10}  {pct:>6.2f}%")
    if R.route_case_option_counts:
        print("Option / relay-quality histograms:")
        for case, hist in sorted(R.route_case_option_counts.items()):
            items = ", ".join(f"{k}:{v}" for k, v in sorted(hist.items()))
            print(f"  {case:<14} {items}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes-file", required=True)
    parser.add_argument("--ep-size", type=int, required=True)
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens-per-rank", type=int, default=5120)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--bytes-per-val", type=int, default=2)
    parser.add_argument("--token-distribution", choices=("file", "uniform"), default="uniform")
    parser.add_argument(
        "--distribution-file",
        default=str(
            REPO_ROOT
            / "extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
        ),
    )
    parser.add_argument("--dirichlet-alpha", type=float, default=1e6)
    parser.add_argument("--seed", type=lambda s: int(s, 0), default=0xDEADBEEF)
    parser.add_argument("--max-hop-depth", type=int, default=3)
    parser.add_argument("--source-2hop-before-relay-2hop", action="store_true")
    parser.add_argument("--lp-weights-file", default=None)
    args = parser.parse_args()

    adjacency = load_adjacency(args.routes_file, args.ep_size)
    external_matrix = None
    distribution = args.token_distribution
    if distribution == "file":
        external_matrix = load_external_matrix(args.distribution_file, args.num_experts)
        if external_matrix is None:
            print("[warn] distribution file unavailable/mismatched; using uniform", file=sys.stderr)
            distribution = "uniform"

    lp_weights: Optional[LpWeights] = None
    link_weights: Optional[LinkWeights] = None
    if args.lp_weights_file:
        lp_weights = load_lp_weights(args.lp_weights_file)
        link_weights = load_link_weights(args.lp_weights_file)

    common_kwargs = dict(
        ep_size=args.ep_size,
        num_experts=args.num_experts,
        top_k=args.top_k,
        tokens_per_rank=args.tokens_per_rank,
        bytes_per_token=args.hidden_size * args.bytes_per_val,
        adjacency=adjacency,
        distribution=distribution,
        external_matrix=external_matrix,
        dirichlet_alpha=args.dirichlet_alpha,
        mid_policy="uniform",
        seed=args.seed,
        exp_dispatch_mode="piggyback_generalized",
        max_hops=args.max_hop_depth,
        source_2hop_before_relay_2hop=args.source_2hop_before_relay_2hop,
    )

    staged_rr = compute_per_token_routing(
        **common_kwargs,
        staged_path_policy="interleaved_rr",
    )
    staged_weighted = compute_per_token_routing(
        **common_kwargs,
        staged_path_policy="interleaved_rr_onehop_weighted",
        lp_weights=lp_weights,
        link_weights=link_weights,
    )

    switch_matrix = bytes_matrix_dispatch_flat(staged_rr)
    noopt_matrix = noopt_shortest_path_matrix(staged_rr, adjacency, args.max_hop_depth)
    rr_matrix = bytes_matrix_dispatch_decomposed(staged_rr)
    weighted_matrix = bytes_matrix_dispatch_decomposed(staged_weighted)

    rows = [
        {
            "name": "single-switch baseline",
            "entry_meaning": "logical source-destination pair",
            "matrix_shape": switch_matrix.shape,
            "stats": matrix_stats(switch_matrix),
        },
        {
            "name": "unoptimized expander shortest-path routing",
            "entry_meaning": "directed physical expander edge",
            "matrix_shape": noopt_matrix.shape,
            "stats": matrix_stats(noopt_matrix),
        },
        {
            "name": "generalized staged routing, interleaved round-robin",
            "entry_meaning": "directed physical expander edge",
            "matrix_shape": rr_matrix.shape,
            "stats": matrix_stats(rr_matrix),
        },
        {
            "name": "generalized staged routing, weights among multiple one-hop relays",
            "entry_meaning": "directed physical expander edge",
            "matrix_shape": weighted_matrix.shape,
            "stats": matrix_stats(weighted_matrix),
        },
    ]
    print_summary(rows)
    print_cases("generalized staged routing, interleaved round-robin", staged_rr)
    print_cases(
        "generalized staged routing, weights among multiple one-hop relays",
        staged_weighted,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
