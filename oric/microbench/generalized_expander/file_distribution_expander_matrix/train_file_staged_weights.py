#!/usr/bin/env python3
"""Train staged-middle relay weights for one exact workload."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GENERALIZED = HERE.parent
sys.path.insert(0, str(GENERALIZED))

from gen_microbench_generalized import load_adjacency, load_external_matrix  # noqa: E402
from train_generalized_link_weights import (  # noqa: E402
    directed_edges,
    loads_and_grad,
    optimize,
    sample_destinations,
)


def collect_terms(adjacency, ep_size, gpu_picks_by_source):
    edges = directed_edges(adjacency)
    edge_index = {edge: idx for idx, edge in enumerate(edges)}
    fixed = np.zeros(len(edges), dtype=np.float64)
    term_counts = defaultdict(float)
    route_rr_next = defaultdict(int)
    stats = defaultdict(int)

    for source in range(ep_size):
        source_neighbors = adjacency[source]
        for picks in gpu_picks_by_source[source]:
            destinations = {int(gpu) for gpu in picks}
            destinations.discard(source)
            reached = set()
            remaining = set()
            residual_seen = set()

            for destination in sorted(destinations):
                if destination in source_neighbors:
                    fixed[edge_index[(source, destination)]] += 1.0
                    reached.add(destination)
                    stats["direct"] += 1
                else:
                    remaining.add(destination)

            while remaining:
                best_destination = None
                best_candidates = []
                for destination in sorted(remaining):
                    candidates = sorted(reached & adjacency[destination])
                    if candidates and (
                        best_destination is None
                        or len(candidates) > len(best_candidates)
                    ):
                        best_destination = destination
                        best_candidates = candidates

                if best_destination is not None:
                    if len(best_candidates) == 1:
                        relay = best_candidates[0]
                        fixed[edge_index[(relay, best_destination)]] += 1.0
                        stats["one_relay_fixed"] += 1
                    else:
                        choices = tuple(
                            (
                                edge_index[(relay, best_destination)],
                                (edge_index[(relay, best_destination)],),
                            )
                            for relay in best_candidates
                        )
                        term_counts[choices] += 1.0
                        stats["multiple_relays_weighted"] += 1
                    reached.add(best_destination)
                    remaining.remove(best_destination)
                    continue

                scored = [
                    (len(source_neighbors & adjacency[destination]), -destination, destination)
                    for destination in remaining
                ]
                _score, _negative_destination, best_destination = max(scored)
                candidates = sorted(source_neighbors & adjacency[best_destination])
                if not candidates:
                    raise RuntimeError(
                        f"No two-hop route from {source} to {best_destination}"
                    )
                key = (source, best_destination)
                relay = candidates[route_rr_next[key] % len(candidates)]
                route_rr_next[key] += 1
                fixed[edge_index[(relay, best_destination)]] += 1.0
                if relay not in reached and relay not in residual_seen:
                    fixed[edge_index[(source, relay)]] += 1.0
                    residual_seen.add(relay)
                reached.add(relay)
                reached.add(best_destination)
                remaining.remove(best_destination)
                stats["source_two_hop_fixed"] += 1

    terms = [(count, choices) for choices, count in term_counts.items()]
    return edges, edge_index, fixed, terms, dict(stats)


def serialize_sources(adjacency, ep_size, edge_index, weights):
    sources = []
    for source in range(ep_size):
        destinations = []
        for destination in range(ep_size):
            if destination == source:
                continue
            subsets = []
            neighbors = sorted(adjacency[destination])
            for size in range(1, len(neighbors) + 1):
                for subset in itertools.combinations(neighbors, size):
                    denominator = sum(
                        weights[edge_index[(relay, destination)]] for relay in subset
                    )
                    subsets.append(
                        {
                            "candidate_subset": list(subset),
                            "candidate_probability": 0.0,
                            "relay_probabilities": {
                                str(relay): round(
                                    float(
                                        weights[edge_index[(relay, destination)]]
                                        / denominator
                                    ),
                                    12,
                                )
                                for relay in subset
                            },
                        }
                    )
            destinations.append(
                {
                    "destination": destination,
                    "common_relays": sorted(
                        adjacency[source] & adjacency[destination]
                    ),
                    "subsets": subsets,
                }
            )
        sources.append(
            {
                "source": source,
                "subset_rows": sum(len(item["subsets"]) for item in destinations),
                "destinations": destinations,
            }
        )
    return sources


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes-file", required=True)
    parser.add_argument("--ep-size", type=int, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--tokens-per-rank", type=int, default=5120)
    parser.add_argument(
        "--token-distribution", choices=("file", "uniform"), default="file"
    )
    parser.add_argument("--distribution-file")
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0xDEADBEEF)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument(
        "--initialization",
        choices=("all", "zero"),
        default="all",
        help="Use the historical three optimizer starts or only zero weights.",
    )
    parser.add_argument(
        "--compact-link-weights",
        action="store_true",
        help=(
            "Store only per-link weights. Runtime candidate-subset "
            "probabilities are normalized on demand, avoiding exponential "
            "subset serialization on high-degree graphs."
        ),
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    adjacency = load_adjacency(args.routes_file, args.ep_size)
    external_matrix = None
    if args.token_distribution == "file":
        if not args.distribution_file:
            raise SystemExit("--distribution-file is required for file traffic")
        external_matrix = load_external_matrix(
            args.distribution_file,
            args.num_experts,
            allow_expert_extrapolation=True,
        )
        if external_matrix is None:
            raise SystemExit("The requested file distribution could not be loaded")
    started = time.monotonic()
    gpu_picks = sample_destinations(
        ep_size=args.ep_size,
        num_experts=args.num_experts,
        top_k=args.top_k,
        tokens_per_rank=args.tokens_per_rank,
        distribution=args.token_distribution,
        external_matrix=external_matrix,
        dirichlet_alpha=1e6,
        seed=args.seed,
        extrapolate_external_experts=(
            args.token_distribution == "file"
            and external_matrix is not None
            and external_matrix.shape[1] < args.num_experts
        ),
    )
    print(
        f"sampled destinations in {time.monotonic() - started:.3f}s",
        flush=True,
    )
    started = time.monotonic()
    edges, edge_index, fixed, terms, stats = collect_terms(
        adjacency, args.ep_size, gpu_picks
    )
    print(
        f"collected {len(terms)} weighted subsets in "
        f"{time.monotonic() - started:.3f}s; optimizing",
        flush=True,
    )
    started = time.monotonic()
    result = optimize(
        fixed,
        terms,
        args.tau,
        args.maxiter,
        initialization=args.initialization,
    )
    print(f"optimized in {time.monotonic() - started:.3f}s", flush=True)
    _objective, _gradient, loads = loads_and_grad(
        result.x, fixed, terms, args.tau
    )
    weights = np.exp(result.x)

    artifact = {
        "topology": {
            "num_nodes": args.ep_size,
            "topk": args.top_k,
            "num_experts": args.num_experts,
            "tokens_per_rank": args.tokens_per_rank,
            "token_distribution": args.token_distribution,
            "distribution_file": args.distribution_file,
            "routes_file": args.routes_file,
            "routing_mode": "piggyback_staged_mid",
            "seed": args.seed,
        },
        "optimizer": {
            "formulation": "exact-workload staged-middle per-link weights",
            "trainable_weights": len(edges),
            "terms": len(terms),
            "fixed_load_min": float(fixed.min()),
            "fixed_load_max": float(fixed.max()),
            "expected_load_min": float(loads.min()),
            "expected_load_max": float(loads.max()),
            "maxiter": args.maxiter,
            "initialization": args.initialization,
            "stats": stats,
        },
        "link_weights": {
            f"{source}->{destination}": round(float(weights[index]), 12)
            for index, (source, destination) in enumerate(edges)
        },
        "expected_link_loads": {
            f"{source}->{destination}": round(float(loads[index]), 12)
            for index, (source, destination) in enumerate(edges)
        },
        "runtime_weight_format": (
            "compact_link_weights_normalized_within_runtime_subset"
            if args.compact_link_weights
            else "explicit_candidate_subsets"
        ),
        "sources": (
            []
            if args.compact_link_weights
            else serialize_sources(adjacency, args.ep_size, edge_index, weights)
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    positive = loads[loads > 0]
    print(output)
    print(f"expected_max_average={loads.max() / positive.mean():.6f}")
    print(f"stats={stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
