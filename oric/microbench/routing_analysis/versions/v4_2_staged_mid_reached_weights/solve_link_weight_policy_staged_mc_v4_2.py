#!/usr/bin/env python3
"""Monte Carlo per-link-weight optimizer for staged piggyback routing."""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np

from routing_common_v4_2 import destination_selected_probability, sample_destination_set
from solve_link_weight_policy_v4_2 import loads_from_log_weights, optimize_link_weights
from solve_link_weight_policy_mc_generic_v4_2 import (
    directed_edges,
    load_adjacency_from_routes,
    non_direct_destinations,
)


def choose_staged_destination(
    remaining: set[int],
    reached: set[int],
    adjacency: dict[int, set[int]],
    source_neighbors: set[int],
) -> tuple[int, tuple[int, ...], bool]:
    best_dest = None
    best_subset: tuple[int, ...] = ()
    for dest in sorted(remaining):
        subset = tuple(sorted(reached & adjacency[dest]))
        if subset and (best_dest is None or len(subset) > len(best_subset)):
            best_dest = dest
            best_subset = subset

    if best_dest is not None:
        return best_dest, best_subset, False

    scored = [
        (len(source_neighbors & adjacency[dest]), -dest, dest)
        for dest in remaining
    ]
    _score, _neg_dest, dest = max(scored)
    return dest, tuple(sorted(source_neighbors & adjacency[dest])), True


def collect_staged_terms(
    adjacency: dict[int, set[int]],
    num_nodes: int,
    topk: int,
    sampling_mode: str,
    experts_per_gpu: int,
    samples_per_source: int,
    seed: int,
    add_residual_relay_to_reached: bool,
):
    edges = directed_edges(adjacency)
    edge_index = {edge: idx for idx, edge in enumerate(edges)}
    fixed = np.zeros(len(edges), dtype=np.float64)
    term_accumulator: dict[tuple[int, int, tuple[int, ...]], float] = {}
    stats = {"handled": 0, "fallback": 0}

    for source in range(num_nodes):
        rng = random.Random(seed + source * 1009)
        all_dests = [node for node in range(num_nodes) if node != source]
        source_neighbors = adjacency[source]
        probability = 1.0 / samples_per_source
        for _sample in range(samples_per_source):
            dest_set = set(
                sample_destination_set(
                    all_dests, topk, sampling_mode, rng, experts_per_gpu
                )
            )
            reached = set(dest_set & source_neighbors)
            remaining = set(dest_set - reached)
            while remaining:
                dest, subset, pays_residual = choose_staged_destination(
                    remaining, reached, adjacency, source_neighbors
                )
                if not subset:
                    remaining.remove(dest)
                    reached.add(dest)
                    continue

                if pays_residual:
                    stats["fallback"] += 1
                    if add_residual_relay_to_reached:
                        relay = rng.choice(list(subset))
                        fixed[edge_index[(relay, dest)]] += probability
                        reached.add(relay)
                    else:
                        share = probability / len(subset)
                        for relay in subset:
                            fixed[edge_index[(relay, dest)]] += share
                else:
                    stats["handled"] += 1
                    key = (source, dest, subset)
                    term_accumulator[key] = term_accumulator.get(key, 0.0) + probability
                remaining.remove(dest)
                reached.add(dest)

    terms = [
        (
            source,
            dest,
            subset,
            probability,
            [edge_index[(relay, dest)] for relay in subset],
        )
        for (source, dest, subset), probability in sorted(term_accumulator.items())
    ]
    return edges, edge_index, fixed, terms, stats


def build_artifact(
    adjacency: dict[int, set[int]],
    topk: int,
    experts_per_gpu: int,
    samples_per_source: int,
    seed: int,
    tau: float,
    maxiter: int,
    add_residual_relay_to_reached: bool,
):
    num_nodes = len(adjacency)
    edges, edge_index, fixed, terms, stats = collect_staged_terms(
        adjacency=adjacency,
        num_nodes=num_nodes,
        topk=topk,
        sampling_mode="expert_deduplicated",
        experts_per_gpu=experts_per_gpu,
        samples_per_source=samples_per_source,
        seed=seed,
        add_residual_relay_to_reached=add_residual_relay_to_reached,
    )
    result = optimize_link_weights(fixed, terms, tau, maxiter)
    loads = loads_from_log_weights(result.x, fixed, terms)
    weights = np.exp(result.x)

    sources = []
    rows = 0
    serialized_weights = 0
    for source in range(num_nodes):
        destinations = []
        for dest in non_direct_destinations(source, adjacency, num_nodes):
            subsets = []
            neighbors = sorted(adjacency[dest])
            for size in range(1, len(neighbors) + 1):
                for subset in itertools.combinations(neighbors, size):
                    indices = [edge_index[(relay, dest)] for relay in subset]
                    denom = float(weights[indices].sum())
                    subsets.append(
                        {
                            "candidate_subset": list(subset),
                            "candidate_probability": 0.0,
                            "relay_probabilities": {
                                str(relay): round(
                                    float(weights[edge_index[(relay, dest)]] / denom),
                                    10,
                                )
                                for relay in subset
                            },
                        }
                    )
                    rows += 1
                    serialized_weights += len(subset)
            destinations.append(
                {
                    "destination": dest,
                    "common_relays": sorted(adjacency[source] & adjacency[dest]),
                    "subsets": subsets,
                }
            )
        sources.append(
            {
                "source": source,
                "subset_rows": sum(len(dest["subsets"]) for dest in destinations),
                "weights": sum(
                    len(subset["candidate_subset"])
                    for dest in destinations
                    for subset in dest["subsets"]
                ),
                "destinations": destinations,
            }
        )

    degree = len(next(iter(adjacency.values())))
    return {
        "topology": {
            "num_nodes": num_nodes,
            "degree": degree,
            "topk": topk,
            "sampling_mode": "expert_deduplicated",
            "experts_per_gpu": experts_per_gpu,
            "dest_selected_probability": destination_selected_probability(
                num_nodes, topk, "expert_deduplicated", experts_per_gpu
            ),
            "residual_background": True,
            "routing_mode": (
                "piggyback_staged_mid"
                if add_residual_relay_to_reached
                else "piggyback_staged"
            ),
            "add_residual_relay_to_reached": add_residual_relay_to_reached,
        },
        "lp": {
            "formulation": "staged piggyback per-link weights from Monte Carlo samples",
            "trainable_weights": len(edges),
            "serialized_weights": serialized_weights,
            "subset_groups": rows,
            "sampled_terms": len(terms),
            "samples_per_source": samples_per_source,
            "smooth_tau": tau,
            "smooth_objective": round(float(result.fun), 12),
            "expected_load_min": round(float(loads.min()), 12),
            "expected_load_max": round(float(loads.max()), 12),
            "fixed_load_min": round(float(fixed.min()), 12),
            "fixed_load_max": round(float(fixed.max()), 12),
            **stats,
        },
        "link_weights": {
            f"{relay}->{dest}": round(float(weights[idx]), 12)
            for idx, (relay, dest) in enumerate(edges)
        },
        "expected_link_loads": {
            f"{relay}->{dest}": round(float(loads[idx]), 12)
            for idx, (relay, dest) in enumerate(edges)
        },
        "sources": sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes-file", type=Path, required=True)
    parser.add_argument("--num-nodes", type=int, required=True)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--experts-per-gpu", type=int, default=4)
    parser.add_argument("--samples-per-source", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument(
        "--add-residual-relay-to-reached",
        action="store_true",
        help="When staged fallback uses A->D->C, let D relay later destinations too.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/private/tmp/astra_staged_link_policy"))
    args = parser.parse_args()

    artifact = build_artifact(
        adjacency=load_adjacency_from_routes(args.routes_file, args.num_nodes),
        topk=args.topk,
        experts_per_gpu=args.experts_per_gpu,
        samples_per_source=args.samples_per_source,
        seed=args.seed,
        tau=args.tau,
        maxiter=args.maxiter,
        add_residual_relay_to_reached=args.add_residual_relay_to_reached,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / (
        f"staged{'_mid' if args.add_residual_relay_to_reached else ''}_"
        f"link_weight_policy_{args.num_nodes}n_topk{args.topk}_"
        f"{artifact['lp']['trainable_weights']}w_s{args.samples_per_source}.json"
    )
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    avg = args.num_nodes * (args.num_nodes - 1 - artifact["topology"]["degree"]) / len(
        artifact["link_weights"]
    )
    print(path)
    print(f"trainable_weights={artifact['lp']['trainable_weights']}")
    print(f"sampled_terms={artifact['lp']['sampled_terms']}")
    print(f"expected_load_max_avg={artifact['lp']['expected_load_max'] / avg:.6f}")


if __name__ == "__main__":
    main()
