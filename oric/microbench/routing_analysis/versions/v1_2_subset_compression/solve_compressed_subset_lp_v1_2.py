#!/usr/bin/env python3
"""Solve budgeted compressed subset-aware relay routing weights.

This experiment keeps only the most important free-relay candidate rows as LP
variables. All other free-relay rows are fixed to uniform routing, and the
residual branch can still be modeled as round-robin background. The output is
compatible with verify_subset_aware_lp.py: every runtime row gets probabilities,
but only the selected rows consumed trainable parameters.
"""

from __future__ import annotations

import argparse
import json
import random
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


def collect_groups(num_nodes: int, topk: int, sampling_mode: str, experts_per_gpu: int):
    neighbors = neighbor_sets()
    groups = []
    residual_fixed = {edge: 0.0 for edge in directed_edges()}
    for source in range(num_nodes):
        for dest in non_direct_destinations(source, neighbors):
            case_dist, common = candidate_case_distribution(
                neighbors, source, dest, topk, sampling_mode, experts_per_gpu
            )
            for (subset, pays_residual), probability in sorted(case_dist.items()):
                if pays_residual:
                    share = probability / len(common)
                    for relay in common:
                        residual_fixed[(relay, dest)] += share
                else:
                    groups.append((source, dest, subset, probability))
    return groups, residual_fixed


def choose_trainable_groups(groups, budget: int, selection: str, seed: int):
    """Choose rows until their relay weights hit budget."""
    if selection == "top_probability":
        ordered = sorted(groups, key=lambda item: (item[3], len(item[2])), reverse=True)
    elif selection == "random":
        ordered = list(groups)
        random.Random(seed).shuffle(ordered)
    else:
        raise ValueError(f"unknown selection: {selection}")
    selected = set()
    used = 0
    for group in ordered:
        cost = len(group[2])
        if used + cost > budget:
            continue
        selected.add((group[0], group[1], group[2]))
        used += cost
    return selected, used


def solve_budgeted_lp(
    num_nodes: int,
    topk: int,
    sampling_mode: str,
    experts_per_gpu: int,
    budget: int,
    selection: str,
    selection_seed: int,
):
    groups, fixed_loads = collect_groups(num_nodes, topk, sampling_mode, experts_per_gpu)
    selected, used_budget = choose_trainable_groups(groups, budget, selection, selection_seed)
    edges = directed_edges()

    variables = []
    fixed_free_rows = 0
    for source, dest, subset, probability in groups:
        key = (source, dest, subset)
        if key in selected:
            for relay in subset:
                variables.append((source, dest, subset, relay))
        else:
            fixed_free_rows += 1
            share = probability / len(subset)
            for relay in subset:
                fixed_loads[(relay, dest)] += share

    variable_index = {variable: idx for idx, variable in enumerate(variables)}
    max_load_index = len(variables)
    num_vars = max_load_index + 1

    objective = np.zeros(num_vars)
    objective[max_load_index] = 1.0

    equalities = []
    equality_rhs = []
    subset_probability = {}
    for source, dest, subset, probability in groups:
        key = (source, dest, subset)
        if key not in selected:
            continue
        subset_probability[key] = probability
        row = np.zeros(num_vars)
        for relay in subset:
            row[variable_index[(source, dest, subset, relay)]] = 1.0
        equalities.append(row)
        equality_rhs.append(1.0)

    inequalities = []
    inequality_rhs = []
    for relay, dest in edges:
        row = np.zeros(num_vars)
        for idx, (source, variable_dest, subset, variable_relay) in enumerate(variables):
            if variable_relay == relay and variable_dest == dest:
                row[idx] = subset_probability[(source, variable_dest, subset)]
        row[max_load_index] = -1.0
        inequalities.append(row)
        inequality_rhs.append(-fixed_loads[(relay, dest)])

    result = linprog(
        c=objective,
        A_ub=np.array(inequalities),
        b_ub=np.array(inequality_rhs),
        A_eq=np.array(equalities) if equalities else None,
        b_eq=np.array(equality_rhs) if equality_rhs else None,
        bounds=[(0.0, None)] * len(variables) + [(0.0, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)

    return result, variables, groups, fixed_loads, selected, used_budget, fixed_free_rows


def build_artifact(
    num_nodes: int,
    topk: int,
    tokens_per_source: int,
    sampling_mode: str,
    experts_per_gpu: int,
    budget: int,
    selection: str,
    selection_seed: int,
):
    result, variables, groups, fixed_loads, selected, used_budget, fixed_free_rows = (
        solve_budgeted_lp(
            num_nodes, topk, sampling_mode, experts_per_gpu, budget, selection, selection_seed
        )
    )
    values = result.x[: len(variables)]
    variable_index = {variable: idx for idx, variable in enumerate(variables)}
    groups_by_pair: dict[tuple[int, int], list[tuple[tuple[int, ...], float]]] = defaultdict(list)
    for source, dest, subset, probability in groups:
        groups_by_pair[(source, dest)].append((subset, probability))

    expected_link_loads = {f"{relay}->{dest}": fixed_loads[(relay, dest)] for relay, dest in directed_edges()}
    for value, (source, dest, subset, relay) in zip(values, variables):
        probability = dict(groups_by_pair[(source, dest)])[subset]
        expected_link_loads[f"{relay}->{dest}"] += probability * float(value)

    neighbors = neighbor_sets()
    sources = []
    serialized_weights = 0
    serialized_rows = 0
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
                key = (source, dest, subset)
                if key in selected:
                    relay_probs = {
                        str(relay): round(
                            float(values[variable_index[(source, dest, subset, relay)]]), 10
                        )
                        for relay in subset
                    }
                    source_weights += len(subset)
                else:
                    relay_probs = {
                        str(relay): round(1.0 / len(subset), 10)
                        for relay in subset
                    }
                subsets.append(
                    {
                        "candidate_subset": list(subset),
                        "candidate_probability": round(float(probability), 10),
                        "relay_probabilities": relay_probs,
                    }
                )
                source_rows += 1
                serialized_weights += len(subset)
            destinations.append(
                {"destination": dest, "common_relays": list(common), "subsets": subsets}
            )
        serialized_rows += source_rows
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
            "formulation": "budgeted exact subset rows plus uniform fallback",
            "compression": selection,
            "selection_seed": selection_seed,
            "budget_requested": budget,
            "trainable_weights": used_budget,
            "fixed_free_rows": fixed_free_rows,
            "subset_groups": len(groups),
            "variables": len(variables),
            "directed_edges": len(directed_edges()),
            "optimal_normalized_max_load": round(float(result.x[len(variables)]), 12),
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
            "total_subset_rows": serialized_rows,
            "total_weights": serialized_weights,
            "trainable_weights": used_budget,
            "avg_trainable_weights_per_source": used_budget / num_nodes,
            "max_trainable_weights_per_source": max(source["weights"] for source in sources),
            "min_trainable_weights_per_source": min(source["weights"] for source in sources),
        },
        "expected_link_loads": expected_link_loads,
        "sources": sources,
    }
    return artifact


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
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument(
        "--selection",
        choices=("top_probability", "random"),
        default="top_probability",
    )
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
    )
    args = parser.parse_args()

    artifact = build_artifact(
        num_nodes=len(NEIGHBORS),
        topk=args.topk,
        tokens_per_source=args.tokens_per_source,
        sampling_mode=args.sampling_mode,
        experts_per_gpu=args.experts_per_gpu,
        budget=args.budget,
        selection=args.selection,
        selection_seed=args.selection_seed,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / (
        f"compressed_subset_weights_{artifact['lp']['compression']}_"
        f"{args.sampling_mode}_topk{args.topk}_"
        f"budget{artifact['lp']['trainable_weights']}_seed{args.selection_seed}.json"
    )
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    print(path)
    print(f"trainable_weights={artifact['lp']['trainable_weights']}")
    print(f"lp_expected_max={artifact['lp']['expected_load_max']}")


if __name__ == "__main__":
    main()
