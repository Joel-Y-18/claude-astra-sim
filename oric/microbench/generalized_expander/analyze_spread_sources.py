#!/usr/bin/env python3
"""Attribute generalized-routing physical-link spread to routing stages."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent.parent
sys.path.insert(0, str(ROOT))

from gen_microbench_generalized import (  # noqa: E402
    LinkWeights,
    LpWeights,
    bytes_matrix_dispatch_decomposed,
    compute_per_token_routing,
    load_adjacency,
    load_external_matrix,
    load_link_weights,
    load_lp_weights,
)


CATEGORY_LABELS = {
    "direct_hop1": "direct source-to-destination link",
    "free_1hop_single_relay_hop1": "one-hop delivery with only one reached relay",
    "free_1hop_multiple_relays_hop1": "one-hop delivery with multiple reached relays",
    "free_2hop_hop1": "two-hop delivery through a reached relay: first link",
    "free_2hop_hop2": "two-hop delivery through a reached relay: second link",
    "residual_2hop_hop1": "source two-hop route: paid first link",
    "residual_2hop_hop2": "source two-hop route: second link",
    "residual_3hop_hop1": "source three-hop route: paid first link",
    "residual_3hop_hop2": "source three-hop route: second link",
    "residual_3hop_hop3": "source three-hop route: final link",
}

WEIGHT_CONTROLLED = {"free_1hop_multiple_relays_hop1"}


def category_vectors(result, edges: list[Tuple[int, int]]) -> Dict[str, np.ndarray]:
    vectors: Dict[str, np.ndarray] = {}
    for category, counts in result.route_case_edge_counts.items():
        vectors[category] = np.array(
            [counts.get(edge, 0) * result.bytes_per_token for edge in edges],
            dtype=np.float64,
        )
    return vectors


def print_attribution(name: str, result, edges: list[Tuple[int, int]]) -> None:
    vectors = category_vectors(result, edges)
    total = sum(vectors.values(), np.zeros(len(edges), dtype=np.float64))
    matrix = bytes_matrix_dispatch_decomposed(result)
    expected = np.array([matrix[src, dst] for src, dst in edges], dtype=np.float64)
    if not np.array_equal(total, expected):
        difference = float(np.abs(total - expected).sum())
        raise RuntimeError(f"stage attribution differs from wire matrix by {difference} bytes")

    average = float(total.mean())
    maximum = float(total.max())
    hot_index = int(total.argmax())
    hot_edge = edges[hot_index]
    variance = float(np.var(total))

    print()
    print(f"=== Physical-Link Spread Attribution: {name} ===")
    print(f"Directed physical links: {len(edges)}")
    print(f"Average load per directed physical link: {average / 1e6:.3f} MB")
    print(f"Maximum load: {maximum / 1e6:.3f} MB on {hot_edge[0]} -> {hot_edge[1]}")
    print(f"Maximum divided by average: {maximum / average:.3f}")
    print()
    print(
        f"{'traffic source':<62} {'total bytes':>14} {'all bytes':>11} "
        f"{'isolated maximum':>19} {'isolated maximum divided by average':>37} "
        f"{'spread contribution':>21} "
        f"{'bytes on maximum link':>24}"
    )
    print("-" * 196)
    for category, vector in sorted(vectors.items(), key=lambda item: -item[1].sum()):
        category_total = float(vector.sum())
        covariance_contribution = (
            float(np.mean((vector - vector.mean()) * (total - average))) / variance
            if variance
            else 0.0
        )
        controlled = " [weight-controlled]" if category in WEIGHT_CONTROLLED else ""
        label = CATEGORY_LABELS.get(category, category) + controlled
        category_average = category_total / len(edges)
        print(
            f"{label:<62} {category_total / 1e9:>11.3f} GB "
            f"{100.0 * category_total / total.sum():>10.2f}% "
            f"{vector.max() / 1e6:>16.3f} MB "
            f"{vector.max() / category_average:>36.3f} "
            f"{100.0 * covariance_contribution:>19.2f}% "
            f"{vector[hot_index] / 1e6:>20.3f} MB"
        )

    controlled = sum(
        (vector for category, vector in vectors.items() if category in WEIGHT_CONTROLLED),
        np.zeros(len(edges), dtype=np.float64),
    )
    fixed = total - controlled
    print()
    print(
        "Weight-controlled traffic: "
        f"{controlled.sum() / 1e9:.3f} GB ({100.0 * controlled.sum() / total.sum():.2f}% of bytes)"
    )
    print(
        "Fixed traffic in the current optimizer: "
        f"{fixed.sum() / 1e9:.3f} GB ({100.0 * fixed.sum() / total.sum():.2f}% of bytes)"
    )
    print(
        "Maximum-link composition: "
        f"{controlled[hot_index] / 1e6:.3f} MB weight-controlled, "
        f"{fixed[hot_index] / 1e6:.3f} MB fixed"
    )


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
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0xDEADBEEF)
    parser.add_argument("--max-hop-depth", type=int, default=3)
    parser.add_argument("--lp-weights-file", required=True)
    args = parser.parse_args()

    adjacency = load_adjacency(args.routes_file, args.ep_size)
    edges = sorted((source, destination) for source, neighbors in adjacency.items()
                   for destination in neighbors)
    distribution = args.token_distribution
    external_matrix = None
    if distribution == "file":
        external_matrix = load_external_matrix(args.distribution_file, args.num_experts)
        if external_matrix is None:
            print("[warn] distribution unavailable or mismatched; using uniform", file=sys.stderr)
            distribution = "uniform"

    lp_weights: LpWeights = load_lp_weights(args.lp_weights_file)
    link_weights: LinkWeights = load_link_weights(args.lp_weights_file)
    common = dict(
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
    )
    round_robin = compute_per_token_routing(
        **common,
        staged_path_policy="interleaved_rr",
    )
    weighted = compute_per_token_routing(
        **common,
        staged_path_policy="interleaved_rr_onehop_weighted",
        lp_weights=lp_weights,
        link_weights=link_weights,
    )
    print_attribution("interleaved round-robin", round_robin, edges)
    print_attribution(
        "interleaved round-robin with weights among multiple one-hop relays",
        weighted,
        edges,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
