#!/usr/bin/env python3
"""Monte Carlo optimizer for compact second-hop link-weight routing.

This is the scalable counterpart to solve_link_weight_policy.py. It does not
enumerate every free-relay candidate subset during optimization. Instead, for
each non-direct (source, destination) pair, it samples token destination sets
conditioned on that destination being present, estimates the residual
round-robin background and free-relay terms, and optimizes one weight per
physical second-hop link:

    p(relay | dest, S) = w[relay, dest] / sum_{r in S} w[r, dest]

The output is expanded to the existing JSON verifier format for 16-node
experiments only; a larger-runtime implementation would store just w[relay,dest].
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from routing_common_v2_1 import (
    NEIGHBORS,
    candidate_case_distribution,
    destination_selected_probability,
    directed_edges,
    neighbor_sets,
    non_direct_destinations,
    sample_destination_set,
)
from solve_link_weight_policy_v2_1 import optimize_link_weights, loads_from_log_weights


def sample_conditioned_dest_set(
    all_dests: list[int],
    dest: int,
    topk: int,
    sampling_mode: str,
    rng: random.Random,
    experts_per_gpu: int,
):
    while True:
        sampled = sample_destination_set(
            all_dests, topk, sampling_mode, rng, experts_per_gpu
        )
        if dest in sampled:
            return sampled


def collect_sampled_terms(
    num_nodes: int,
    topk: int,
    sampling_mode: str,
    experts_per_gpu: int,
    samples_per_pair: int,
    seed: int,
):
    neighbors = neighbor_sets()
    edges = directed_edges()
    edge_index = {edge: idx for idx, edge in enumerate(edges)}
    fixed = np.zeros(len(edges), dtype=np.float64)
    term_accumulator: dict[tuple[int, int, tuple[int, ...]], float] = {}

    for source in range(num_nodes):
        all_dests = [node for node in range(num_nodes) if node != source]
        direct = neighbors[source]
        for dest in non_direct_destinations(source, neighbors):
            rng = random.Random(seed + source * 1009 + dest * 9176)
            common = tuple(sorted(direct & neighbors[dest]))
            for _sample in range(samples_per_pair):
                dests = sample_conditioned_dest_set(
                    all_dests, dest, topk, sampling_mode, rng, experts_per_gpu
                )
                free = tuple(sorted(set(common) & (set(dests) & direct)))
                probability = 1.0 / samples_per_pair
                if free:
                    key = (source, dest, free)
                    term_accumulator[key] = term_accumulator.get(key, 0.0) + probability
                else:
                    share = probability / len(common)
                    for relay in common:
                        fixed[edge_index[(relay, dest)]] += share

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
    return edges, edge_index, fixed, terms


def exact_loads_for_weights(
    log_weights: np.ndarray,
    num_nodes: int,
    topk: int,
    sampling_mode: str,
    experts_per_gpu: int,
):
    neighbors = neighbor_sets()
    edges = directed_edges()
    edge_index = {edge: idx for idx, edge in enumerate(edges)}
    fixed = np.zeros(len(edges), dtype=np.float64)
    terms = []
    for source in range(num_nodes):
        for dest in non_direct_destinations(source, neighbors):
            case_dist, common = candidate_case_distribution(
                neighbors, source, dest, topk, sampling_mode, experts_per_gpu
            )
            for (subset, pays_residual), probability in sorted(case_dist.items()):
                if pays_residual:
                    share = probability / len(common)
                    for relay in common:
                        fixed[edge_index[(relay, dest)]] += share
                else:
                    terms.append(
                        (
                            source,
                            dest,
                            subset,
                            probability,
                            [edge_index[(relay, dest)] for relay in subset],
                        )
                    )
    return loads_from_log_weights(log_weights, fixed, terms)


def build_expanded_artifact(
    log_weights: np.ndarray,
    sampled_loads: np.ndarray,
    exact_loads: np.ndarray,
    num_nodes: int,
    topk: int,
    tokens_per_source: int,
    sampling_mode: str,
    experts_per_gpu: int,
    samples_per_pair: int,
    seed: int,
    tau: float,
    objective: float,
):
    neighbors = neighbor_sets()
    edges = directed_edges()
    edge_index = {edge: idx for idx, edge in enumerate(edges)}
    weights = np.exp(log_weights)
    sources = []
    serialized_rows = 0
    serialized_weights = 0

    for source in range(num_nodes):
        destinations = []
        for dest in non_direct_destinations(source, neighbors):
            case_dist, common = candidate_case_distribution(
                neighbors, source, dest, topk, sampling_mode, experts_per_gpu
            )
            subsets = []
            for (subset, pays_residual), probability in sorted(case_dist.items()):
                if pays_residual:
                    continue
                local_indices = [edge_index[(relay, dest)] for relay in subset]
                denom = float(weights[local_indices].sum())
                relay_probs = {
                    str(relay): round(float(weights[edge_index[(relay, dest)]] / denom), 10)
                    for relay in subset
                }
                subsets.append(
                    {
                        "candidate_subset": list(subset),
                        "candidate_probability": round(float(probability), 10),
                        "relay_probabilities": relay_probs,
                    }
                )
                serialized_rows += 1
                serialized_weights += len(subset)
            destinations.append(
                {"destination": dest, "common_relays": list(common), "subsets": subsets}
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

    dest_probability = destination_selected_probability(
        num_nodes, topk, sampling_mode, experts_per_gpu
    )
    return {
        "topology": {
            "num_nodes": num_nodes,
            "degree": 8,
            "topk": topk,
            "sampling_mode": sampling_mode,
            "experts_per_gpu": experts_per_gpu,
            "dest_selected_probability": dest_probability,
            "residual_background": True,
        },
        "lp": {
            "formulation": "monte-carlo second-hop link weights",
            "trainable_weights": len(edges),
            "serialized_weights": serialized_weights,
            "subset_groups": serialized_rows,
            "directed_edges": len(edges),
            "samples_per_pair": samples_per_pair,
            "sampling_seed": seed,
            "smooth_tau": tau,
            "smooth_objective_sampled": round(float(objective), 12),
            "sampled_load_min": round(float(sampled_loads.min()), 12),
            "sampled_load_max": round(float(sampled_loads.max()), 12),
            "exact_load_min": round(float(exact_loads.min()), 12),
            "exact_load_max": round(float(exact_loads.max()), 12),
        },
        "simulation_reference": {
            "tokens_per_source": tokens_per_source,
            "target_tokens_per_link": tokens_per_source * 7 * dest_probability / 8,
        },
        "table_size": {
            "total_subset_rows": serialized_rows,
            "total_weights": serialized_weights,
            "trainable_weights": len(edges),
        },
        "link_weights": {
            f"{relay}->{dest}": round(float(weights[idx]), 12)
            for idx, (relay, dest) in enumerate(edges)
        },
        "sampled_link_loads": {
            f"{relay}->{dest}": round(float(sampled_loads[idx]), 12)
            for idx, (relay, dest) in enumerate(edges)
        },
        "expected_link_loads": {
            f"{relay}->{dest}": round(float(exact_loads[idx]), 12)
            for idx, (relay, dest) in enumerate(edges)
        },
        "sources": sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument(
        "--sampling-mode",
        choices=("distinct", "expert_deduplicated"),
        default="expert_deduplicated",
    )
    parser.add_argument("--experts-per-gpu", type=int, default=4)
    parser.add_argument("--tokens-per-source", type=int, default=5120)
    parser.add_argument("--samples-per-pair", type=int, required=True)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument("--out-dir", type=Path, default=Path("/private/tmp/astra_link_policy_mc"))
    args = parser.parse_args()

    edges, _edge_index, sampled_fixed, sampled_terms = collect_sampled_terms(
        num_nodes=len(NEIGHBORS),
        topk=args.topk,
        sampling_mode=args.sampling_mode,
        experts_per_gpu=args.experts_per_gpu,
        samples_per_pair=args.samples_per_pair,
        seed=args.seed,
    )
    result = optimize_link_weights(sampled_fixed, sampled_terms, args.tau, args.maxiter)
    sampled_loads = loads_from_log_weights(result.x, sampled_fixed, sampled_terms)
    exact_loads = exact_loads_for_weights(
        result.x,
        num_nodes=len(NEIGHBORS),
        topk=args.topk,
        sampling_mode=args.sampling_mode,
        experts_per_gpu=args.experts_per_gpu,
    )
    artifact = build_expanded_artifact(
        log_weights=result.x,
        sampled_loads=sampled_loads,
        exact_loads=exact_loads,
        num_nodes=len(NEIGHBORS),
        topk=args.topk,
        tokens_per_source=args.tokens_per_source,
        sampling_mode=args.sampling_mode,
        experts_per_gpu=args.experts_per_gpu,
        samples_per_pair=args.samples_per_pair,
        seed=args.seed,
        tau=args.tau,
        objective=float(result.fun),
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / (
        f"link_weight_policy_mc_{args.sampling_mode}_topk{args.topk}_"
        f"{len(edges)}w_{args.samples_per_pair}s_seed{args.seed}.json"
    )
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    print(path)
    print(f"trainable_weights={len(edges)}")
    print(f"sampled_terms={len(sampled_terms)}")
    print(f"sampled_load_max={artifact['lp']['sampled_load_max']}")
    print(f"exact_load_max={artifact['lp']['exact_load_max']}")


if __name__ == "__main__":
    main()
