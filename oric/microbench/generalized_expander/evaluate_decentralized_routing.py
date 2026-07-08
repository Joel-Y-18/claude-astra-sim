#!/usr/bin/env python3
"""Evaluate runtime-deployable decentralized multicast routing policies.

Every candidate in this script makes decisions from static topology/weights,
state owned by the originating GPU, and the current token's destination and
reached-holder sets.  No candidate reads a shared live link-load table.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyze_generalized_bw import matrix_stats  # noqa: E402
from gen_microbench_generalized import (  # noqa: E402
    bytes_matrix_dispatch_decomposed,
    bytes_matrix_dispatch_flat,
    compute_per_token_routing,
    load_adjacency,
    load_link_weights,
    load_lp_weights,
)


POLICIES: Dict[str, Tuple[str, bool]] = {
    "rr": ("interleaved_rr", False),
    "trained_static": ("interleaved_rr_onehop_weighted", True),
    "token_lookahead_coverage": ("lookahead_new_onehop", False),
    "token_lookahead_distance": ("lookahead_distance_reduction", False),
    "source_local_balance": ("source_local_edge_balance", False),
    "source_local_balance_lookahead": (
        "source_local_edge_balance_lookahead",
        False,
    ),
}


def maximum_tree_depth(root: int, edges: Iterable[Tuple[int, int]]) -> int:
    depth = {root: 0}
    pending = list(edges)
    while pending:
        progress = False
        deferred = []
        for parent, child in pending:
            if parent not in depth:
                deferred.append((parent, child))
                continue
            depth[child] = max(depth.get(child, 0), depth[parent] + 1)
            progress = True
        if not progress:
            break
        pending = deferred
    return max(depth.values(), default=0)


def summarize(result: Any, elapsed_s: float, tokens_per_rank: int) -> Dict[str, Any]:
    expander_matrix = bytes_matrix_dispatch_decomposed(result)
    switch_matrix = bytes_matrix_dispatch_flat(result)
    stats = matrix_stats(expander_matrix)
    switch_total = float(switch_matrix.sum())
    depths = []
    edge_counts = []
    for root, per_token in result.token_tree_edges.items():
        for edges in per_token.values():
            edge_counts.append(len(edges))
            depths.append(maximum_tree_depth(root, edges))
    routed_destinations = sum(result.route_case_counts.values())
    runtime = result.route_case_option_counts.get("lookahead_runtime", {})
    return {
        "total_physical_bytes_gb": stats["total_gb"],
        "bandwidth_tax_vs_switch": stats["total"] / switch_total,
        "max_link_mb": stats["maximum_entry_mb"],
        "max_over_average_link": stats["entry_maximum_divided_by_average"],
        "max_over_average_sender": stats["source_total_maximum_divided_by_average"],
        "mean_tree_edges": float(np.mean(edge_counts)) if edge_counts else 0.0,
        "mean_tree_depth": float(np.mean(depths)) if depths else 0.0,
        "maximum_tree_depth": max(depths, default=0),
        "route_case_counts": dict(result.route_case_counts),
        "simulation_seconds": elapsed_s,
        "simulation_us_per_source_token": (
            elapsed_s * 1e6 / (result.ep_size * tokens_per_rank)
        ),
        "average_onehop_destinations_scored": (
            runtime.get("one_hop_destinations_scored", 0)
            / max(result.route_case_counts.get("free_1hop", 0), 1)
        ),
        "average_twohop_candidates_scored": (
            runtime.get("two_hop_candidates_evaluated", 0)
            / max(
                result.route_case_counts.get("free_2hop", 0)
                + result.route_case_counts.get("residual_2hop", 0),
                1,
            )
        ),
        "routed_destinations": routed_destinations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--routes-file",
        default=str(
            HERE
            / "generated/optimized_64n_8d_swaps50000_seed20260626"
            / "optimized_64n_8d_swaps50000_seed20260626_routes.json"
        ),
    )
    parser.add_argument(
        "--weights-file",
        default=str(
            HERE
            / "weights"
            / "generalized_onehop_relay_link_weights_"
            "optimized_64n_8d_swaps50000_seed20260626_64n_topk20_"
            "T5120_seeddeadbeef.json"
        ),
    )
    parser.add_argument("--ep-size", type=int, default=64)
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--tokens-per-rank", type=int, default=512)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--bytes-per-val", type=int, default=2)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0xDEADBEEF)
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=tuple(POLICIES),
        default=tuple(POLICIES),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    adjacency = load_adjacency(args.routes_file, args.ep_size)
    weights_path = Path(args.weights_file)
    lp_weights = load_lp_weights(str(weights_path)) if weights_path.exists() else None
    link_weights = load_link_weights(str(weights_path)) if weights_path.exists() else None
    common = dict(
        ep_size=args.ep_size,
        num_experts=args.num_experts,
        top_k=args.top_k,
        tokens_per_rank=args.tokens_per_rank,
        bytes_per_token=args.hidden_size * args.bytes_per_val,
        adjacency=adjacency,
        distribution="uniform",
        external_matrix=None,
        dirichlet_alpha=1e6,
        mid_policy="round_robin",
        seed=args.seed,
        exp_dispatch_mode="piggyback_generalized",
        max_hops=3,
    )

    output: Dict[str, Any] = {
        "configuration": {
            "ep_size": args.ep_size,
            "num_experts": args.num_experts,
            "top_k": args.top_k,
            "tokens_per_rank": args.tokens_per_rank,
            "seed": args.seed,
            "routes_file": str(Path(args.routes_file)),
            "weights_file": str(weights_path) if weights_path.exists() else None,
            "runtime_constraint": (
                "static topology/weights + originating-GPU-owned counters + "
                "per-token state; no shared live load"
            ),
        },
        "policies": {},
    }
    for name in args.policies:
        path_policy, uses_weights = POLICIES[name]
        if uses_weights and not weights_path.exists():
            raise SystemExit(f"{name} requires missing weights file {weights_path}")
        start = time.perf_counter()
        result = compute_per_token_routing(
            **common,
            lp_weights=lp_weights if uses_weights else None,
            link_weights=link_weights if uses_weights else None,
            staged_path_policy=path_policy,
        )
        elapsed = time.perf_counter() - start
        summary = summarize(result, elapsed, args.tokens_per_rank)
        output["policies"][name] = summary
        print(
            f"{name:34s} tax={summary['bandwidth_tax_vs_switch']:.6f} "
            f"spread={summary['max_over_average_link']:.6f} "
            f"max={summary['max_link_mb']:.3f}MB "
            f"depth={summary['mean_tree_depth']:.3f}/{summary['maximum_tree_depth']} "
            f"time={elapsed:.2f}s",
            flush=True,
        )
        del result

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
