#!/usr/bin/env python3
"""Train and evaluate generalized 64-node expander routing for top-k sweeps."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent.parent
sys.path.insert(0, str(ROOT))

from analyze_generalized_bw import matrix_stats, noopt_shortest_path_matrix  # noqa: E402
from gen_microbench_generalized import (  # noqa: E402
    LinkWeights,
    bytes_matrix_dispatch_decomposed,
    bytes_matrix_dispatch_flat,
    compute_per_token_routing,
    load_adjacency,
    load_external_matrix,
    load_link_weights,
)
from train_generalized_link_weights import (  # noqa: E402
    collect_terms,
    loads_and_grad,
    optimize,
    sample_destinations,
)


TOPOLOGIES = {
    "random 64-node degree-8 topology": (
        ROOT / "generated/random_64n_8d/random_64n_8d_routes.json"
    ),
    "optimized 64-node degree-8 topology": (
        ROOT
        / "generated/optimized_64n_8d_swaps50000_seed20260626"
        / "optimized_64n_8d_swaps50000_seed20260626_routes.json"
    ),
}


def weight_path(routes_file: Path, ep_size: int, top_k: int, tokens_per_rank: int, seed: int) -> Path:
    route_id = routes_file.parent.name
    return (
        ROOT
        / "weights"
        / (
            f"generalized_onehop_relay_link_weights_{route_id}_{ep_size}n_"
            f"topk{top_k}_T{tokens_per_rank}_seed{seed:x}.json"
        )
    )


def train_weights_if_needed(
    *,
    routes_file: Path,
    ep_size: int,
    num_experts: int,
    top_k: int,
    tokens_per_rank: int,
    distribution: str,
    external_matrix: Optional[np.ndarray],
    dirichlet_alpha: float,
    seed: int,
    max_hops: int,
    tau: float,
    maxiter: int,
    force: bool,
) -> Path:
    out_path = weight_path(routes_file, ep_size, top_k, tokens_per_rank, seed)
    if out_path.exists() and not force:
        print(f"reusing trained weights: {out_path}", flush=True)
        return out_path

    print(f"training weights: {out_path}", flush=True)
    adjacency = load_adjacency(str(routes_file), ep_size)
    gpu_picks = sample_destinations(
        ep_size=ep_size,
        num_experts=num_experts,
        top_k=top_k,
        tokens_per_rank=tokens_per_rank,
        distribution=distribution,
        external_matrix=external_matrix,
        dirichlet_alpha=dirichlet_alpha,
        seed=seed,
    )
    edges, fixed, terms, train_stats = collect_terms(
        adjacency=adjacency,
        ep_size=ep_size,
        gpu_picks_by_source=gpu_picks,
        max_hops=max_hops,
    )
    result = optimize(fixed, terms, tau, maxiter)
    _objective, _grad, loads = loads_and_grad(result.x, fixed, terms, tau)
    weights = np.exp(result.x)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "topology": {
            "num_nodes": ep_size,
            "topk": top_k,
            "tokens_per_rank": tokens_per_rank,
            "routing_policy": (
                "generalized interleaved full-path round-robin with trained weights "
                "only among multiple one-hop relays"
            ),
            "max_hop_depth": max_hops,
            "routes_file": str(routes_file),
        },
        "optimizer": {
            "formulation": "sampled generalized staged routing one-hop relay weights",
            "trainable_weights": len(edges),
            "terms": len(terms),
            "fixed_load_min": float(fixed.min()),
            "fixed_load_max": float(fixed.max()),
            "expected_load_min": float(loads.min()),
            "expected_load_max": float(loads.max()),
            "smooth_tau": tau,
            "smooth_objective": float(result.fun),
            "maxiter": maxiter,
            "stats": train_stats,
        },
        "link_weights": {
            f"{src}->{dst}": round(float(weights[idx]), 12)
            for idx, (src, dst) in enumerate(edges)
        },
        "expected_link_loads": {
            f"{src}->{dst}": round(float(loads[idx]), 12)
            for idx, (src, dst) in enumerate(edges)
        },
    }
    out_path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    nz = loads[loads > 0]
    print(
        f"trained top-k={top_k}: terms={len(terms)} "
        f"expected spread={float(loads.max()) / float(nz.mean()):.6f}",
        flush=True,
    )
    return out_path


def add_summary_row(
    rows: list[dict[str, object]],
    *,
    topology: str,
    top_k: int,
    routing_method: str,
    entry_meaning: str,
    stats: Dict[str, float],
    switch_total: float,
    unoptimized_total: float,
) -> None:
    rows.append(
        {
            "topology": topology,
            "top_k": top_k,
            "routing_method": routing_method,
            "entry_meaning": entry_meaning,
            "total_bytes_gb": f"{stats['total_gb']:.6f}",
            "bytes_divided_by_switch": f"{stats['total'] / switch_total:.6f}",
            "bytes_divided_by_unoptimized_expander": f"{stats['total'] / unoptimized_total:.6f}",
            "maximum_entry_mb": f"{stats['maximum_entry_mb']:.6f}",
            "entry_maximum_divided_by_average": (
                f"{stats['entry_maximum_divided_by_average']:.6f}"
            ),
            "maximum_source_total_mb": f"{stats['maximum_source_total_mb']:.6f}",
            "source_total_maximum_divided_by_average": (
                f"{stats['source_total_maximum_divided_by_average']:.6f}"
            ),
        }
    )


def add_case_rows(
    rows: list[dict[str, object]],
    *,
    topology: str,
    top_k: int,
    routing_method: str,
    route_case_counts: Dict[str, int],
) -> None:
    total = sum(route_case_counts.values())
    for scenario, count in sorted(route_case_counts.items()):
        rows.append(
            {
                "topology": topology,
                "top_k": top_k,
                "routing_method": routing_method,
                "scenario": scenario,
                "count": count,
                "percent": f"{100.0 * count / total:.6f}" if total else "0.000000",
            }
        )


def evaluate_topology(
    *,
    topology: str,
    routes_file: Path,
    top_k: int,
    link_weights: LinkWeights,
    args: argparse.Namespace,
    summary_rows: list[dict[str, object]],
    scenario_rows: list[dict[str, object]],
) -> None:
    print(f"evaluating {topology}, top-k={top_k}", flush=True)
    adjacency = load_adjacency(str(routes_file), args.ep_size)
    external_matrix = None
    distribution = args.token_distribution
    if distribution == "file":
        external_matrix = load_external_matrix(args.distribution_file, args.num_experts)
        if external_matrix is None:
            print("[warn] distribution unavailable/mismatched; using uniform", file=sys.stderr)
            distribution = "uniform"

    common_kwargs = dict(
        ep_size=args.ep_size,
        num_experts=args.num_experts,
        top_k=top_k,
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
    staged_round_robin = compute_per_token_routing(
        **common_kwargs,
        staged_path_policy="interleaved_rr",
    )
    staged_weighted = compute_per_token_routing(
        **common_kwargs,
        staged_path_policy="interleaved_rr_onehop_weighted",
        link_weights=link_weights,
    )

    switch_stats = matrix_stats(bytes_matrix_dispatch_flat(staged_round_robin))
    unoptimized_stats = matrix_stats(
        noopt_shortest_path_matrix(staged_round_robin, adjacency, args.max_hop_depth)
    )
    round_robin_stats = matrix_stats(bytes_matrix_dispatch_decomposed(staged_round_robin))
    weighted_stats = matrix_stats(bytes_matrix_dispatch_decomposed(staged_weighted))
    switch_total = switch_stats["total"]
    unoptimized_total = unoptimized_stats["total"]

    add_summary_row(
        summary_rows,
        topology=topology,
        top_k=top_k,
        routing_method="single-switch baseline",
        entry_meaning="logical source-destination pair",
        stats=switch_stats,
        switch_total=switch_total,
        unoptimized_total=unoptimized_total,
    )
    add_summary_row(
        summary_rows,
        topology=topology,
        top_k=top_k,
        routing_method="unoptimized expander shortest-path routing",
        entry_meaning="directed physical expander edge",
        stats=unoptimized_stats,
        switch_total=switch_total,
        unoptimized_total=unoptimized_total,
    )
    add_summary_row(
        summary_rows,
        topology=topology,
        top_k=top_k,
        routing_method="generalized staged routing, interleaved round-robin",
        entry_meaning="directed physical expander edge",
        stats=round_robin_stats,
        switch_total=switch_total,
        unoptimized_total=unoptimized_total,
    )
    add_summary_row(
        summary_rows,
        topology=topology,
        top_k=top_k,
        routing_method="generalized staged routing, weights among multiple one-hop relays",
        entry_meaning="directed physical expander edge",
        stats=weighted_stats,
        switch_total=switch_total,
        unoptimized_total=unoptimized_total,
    )

    add_case_rows(
        scenario_rows,
        topology=topology,
        top_k=top_k,
        routing_method="generalized staged routing, interleaved round-robin",
        route_case_counts=staged_round_robin.route_case_counts,
    )
    add_case_rows(
        scenario_rows,
        topology=topology,
        top_k=top_k,
        routing_method="generalized staged routing, weights among multiple one-hop relays",
        route_case_counts=staged_weighted.route_case_counts,
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k-min", type=int, default=8)
    parser.add_argument("--top-k-max", type=int, default=16)
    parser.add_argument("--ep-size", type=int, default=64)
    parser.add_argument("--num-experts", type=int, default=256)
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
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--summary-out", default=str(ROOT / "results/topk_8_16_summary.csv"))
    parser.add_argument("--scenarios-out", default=str(ROOT / "results/topk_8_16_scenarios.csv"))
    args = parser.parse_args()

    external_matrix = None
    distribution = args.token_distribution
    if distribution == "file":
        external_matrix = load_external_matrix(args.distribution_file, args.num_experts)
        if external_matrix is None:
            print("[warn] distribution unavailable/mismatched; using uniform", file=sys.stderr)
            distribution = "uniform"

    summary_rows: list[dict[str, object]] = []
    scenario_rows: list[dict[str, object]] = []
    for top_k in range(args.top_k_min, args.top_k_max + 1):
        for topology, routes_file in TOPOLOGIES.items():
            trained_path = train_weights_if_needed(
                routes_file=routes_file,
                ep_size=args.ep_size,
                num_experts=args.num_experts,
                top_k=top_k,
                tokens_per_rank=args.tokens_per_rank,
                distribution=distribution,
                external_matrix=external_matrix,
                dirichlet_alpha=args.dirichlet_alpha,
                seed=args.seed,
                max_hops=args.max_hop_depth,
                tau=args.tau,
                maxiter=args.maxiter,
                force=args.force_retrain,
            )
            evaluate_topology(
                topology=topology,
                routes_file=routes_file,
                top_k=top_k,
                link_weights=load_link_weights(str(trained_path)),
                args=args,
                summary_rows=summary_rows,
                scenario_rows=scenario_rows,
            )
            write_csv(Path(args.summary_out), summary_rows)
            write_csv(Path(args.scenarios_out), scenario_rows)

    print(Path(args.summary_out))
    print(Path(args.scenarios_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
