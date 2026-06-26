#!/usr/bin/env python3
"""Solve subset-aware LP variants that tie probability rows together."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from routing_common_v1_2 import (
    NEIGHBORS,
    candidate_case_distribution,
    destination_selected_probability,
    directed_edges,
    neighbor_sets,
    non_direct_destinations,
)


def compressed_key(mode: str, source: int, dest: int, subset: tuple[int, ...], relay: int):
    if mode == "exact":
        return source, dest, subset, relay
    if mode == "tie_source":
        return dest, subset, relay
    if mode == "tie_source_dest":
        return subset, relay
    raise ValueError(f"unknown tie mode: {mode}")


def row_key(mode: str, source: int, dest: int, subset: tuple[int, ...]):
    if mode == "exact":
        return source, dest, subset
    if mode == "tie_source":
        return dest, subset
    if mode == "tie_source_dest":
        return subset
    raise ValueError(f"unknown tie mode: {mode}")


def collect_groups(num_nodes: int, topk: int, sampling_mode: str, experts_per_gpu: int):
    neighbors = neighbor_sets()
    groups = []
    fixed_loads = {edge: 0.0 for edge in directed_edges()}
    for source in range(num_nodes):
        for dest in non_direct_destinations(source, neighbors):
            case_dist, common = candidate_case_distribution(
                neighbors, source, dest, topk, sampling_mode, experts_per_gpu
            )
            for (subset, pays_residual), probability in sorted(case_dist.items()):
                if pays_residual:
                    share = probability / len(common)
                    for relay in common:
                        fixed_loads[(relay, dest)] += share
                else:
                    groups.append((source, dest, subset, probability))
    return groups, fixed_loads


def solve_tied_lp(
    num_nodes: int,
    topk: int,
    sampling_mode: str,
    experts_per_gpu: int,
    mode: str,
):
    groups, fixed_loads = collect_groups(num_nodes, topk, sampling_mode, experts_per_gpu)
    edges = directed_edges()

    variable_keys = []
    for source, dest, subset, _probability in groups:
        for relay in subset:
            variable_keys.append(compressed_key(mode, source, dest, subset, relay))
    variable_keys = sorted(set(variable_keys), key=repr)
    variable_index = {key: idx for idx, key in enumerate(variable_keys)}
    max_load_index = len(variable_keys)
    num_vars = max_load_index + 1

    objective = np.zeros(num_vars)
    objective[max_load_index] = 1.0

    seen_rows = set()
    equalities = []
    equality_rhs = []
    for source, dest, subset, _probability in groups:
        decision = row_key(mode, source, dest, subset)
        if decision in seen_rows:
            continue
        seen_rows.add(decision)
        row = np.zeros(num_vars)
        for relay in subset:
            row[variable_index[compressed_key(mode, source, dest, subset, relay)]] = 1.0
        equalities.append(row)
        equality_rhs.append(1.0)

    inequalities = []
    inequality_rhs = []
    for relay, dest in edges:
        row = np.zeros(num_vars)
        for source, group_dest, subset, probability in groups:
            if group_dest != dest or relay not in subset:
                continue
            key = compressed_key(mode, source, group_dest, subset, relay)
            row[variable_index[key]] += probability
        row[max_load_index] = -1.0
        inequalities.append(row)
        inequality_rhs.append(-fixed_loads[(relay, dest)])

    result = linprog(
        c=objective,
        A_ub=np.array(inequalities),
        b_ub=np.array(inequality_rhs),
        A_eq=np.array(equalities),
        b_eq=np.array(equality_rhs),
        bounds=[(0.0, None)] * len(variable_keys) + [(0.0, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result, variable_keys, groups, fixed_loads


def build_artifact(
    num_nodes: int,
    topk: int,
    tokens_per_source: int,
    sampling_mode: str,
    experts_per_gpu: int,
    mode: str,
):
    result, variable_keys, groups, fixed_loads = solve_tied_lp(
        num_nodes, topk, sampling_mode, experts_per_gpu, mode
    )
    values = result.x[: len(variable_keys)]
    variable_index = {key: idx for idx, key in enumerate(variable_keys)}
    groups_by_pair: dict[tuple[int, int], list[tuple[tuple[int, ...], float]]] = defaultdict(list)
    for source, dest, subset, probability in groups:
        groups_by_pair[(source, dest)].append((subset, probability))

    expected_link_loads = {f"{relay}->{dest}": fixed_loads[(relay, dest)] for relay, dest in directed_edges()}
    for source, dest, subset, probability in groups:
        for relay in subset:
            key = compressed_key(mode, source, dest, subset, relay)
            expected_link_loads[f"{relay}->{dest}"] += probability * float(values[variable_index[key]])

    neighbors = neighbor_sets()
    sources = []
    serialized_weights = 0
    for source in range(num_nodes):
        destinations = []
        source_rows = 0
        source_weights = 0
        for dest in non_direct_destinations(source, neighbors):
            _case_dist, common = candidate_case_distribution(
                neighbors, source, dest, topk, sampling_mode, experts_per_gpu
            )
            subsets = []
            for subset, probability in sorted(groups_by_pair[(source, dest)]):
                relay_probs = {}
                for relay in subset:
                    key = compressed_key(mode, source, dest, subset, relay)
                    relay_probs[str(relay)] = round(float(values[variable_index[key]]), 10)
                subsets.append(
                    {
                        "candidate_subset": list(subset),
                        "candidate_probability": round(float(probability), 10),
                        "relay_probabilities": relay_probs,
                    }
                )
                source_rows += 1
                source_weights += len(subset)
                serialized_weights += len(subset)
            destinations.append(
                {"destination": dest, "common_relays": list(common), "subsets": subsets}
            )
        sources.append(
            {
                "source": source,
                "subset_rows": source_rows,
                "weights": source_weights,
                "destinations": destinations,
            }
        )

    dest_probability = destination_selected_probability(
        num_nodes, topk, sampling_mode, experts_per_gpu
    )
    artifact = {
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
            "formulation": "tied subset-aware relay probabilities",
            "tie_mode": mode,
            "trainable_weights": len(variable_keys),
            "subset_groups": len(groups),
            "variables": len(variable_keys),
            "directed_edges": len(directed_edges()),
            "optimal_normalized_max_load": round(float(result.x[len(variable_keys)]), 12),
            "expected_load_min": round(min(expected_link_loads.values()), 12),
            "expected_load_max": round(max(expected_link_loads.values()), 12),
            "fixed_load_min": round(min(fixed_loads.values()), 12),
            "fixed_load_max": round(max(fixed_loads.values()), 12),
        },
        "simulation_reference": {
            "tokens_per_source": tokens_per_source,
            "target_tokens_per_link": tokens_per_source * 7 * dest_probability / 8,
        },
        "table_size": {
            "total_subset_rows": sum(len(rows) for rows in groups_by_pair.values()),
            "total_weights": serialized_weights,
            "trainable_weights": len(variable_keys),
        },
        "expected_link_loads": expected_link_loads,
        "sources": sources,
    }
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("exact", "tie_source", "tie_source_dest"), required=True)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument(
        "--sampling-mode",
        choices=("distinct", "expert_deduplicated"),
        default="expert_deduplicated",
    )
    parser.add_argument("--experts-per-gpu", type=int, default=4)
    parser.add_argument("--tokens-per-source", type=int, default=5120)
    parser.add_argument("--out-dir", type=Path, default=Path("/private/tmp/astra_tied_subset"))
    args = parser.parse_args()

    artifact = build_artifact(
        num_nodes=len(NEIGHBORS),
        topk=args.topk,
        tokens_per_source=args.tokens_per_source,
        sampling_mode=args.sampling_mode,
        experts_per_gpu=args.experts_per_gpu,
        mode=args.mode,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"tied_{args.mode}_{artifact['lp']['trainable_weights']}.json"
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    print(path)
    print(f"trainable_weights={artifact['lp']['trainable_weights']}")
    print(f"lp_expected_max={artifact['lp']['expected_load_max']}")


if __name__ == "__main__":
    main()
