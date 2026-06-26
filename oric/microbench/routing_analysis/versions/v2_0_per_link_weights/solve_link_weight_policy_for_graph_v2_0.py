#!/usr/bin/env python3
"""Optimize compact link weights for an arbitrary expander graph JSON."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from solve_link_weight_policy_v2_0 import optimize_link_weights, loads_from_log_weights


def load_adjacency(path: Path) -> dict[int, set[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    adjacency = data["adjacency"]
    return {
        int(node): {int(neighbor) for neighbor in neighbors}
        for node, neighbors in enumerate(adjacency)
    }


def directed_edges(adjacency: dict[int, set[int]]) -> list[tuple[int, int]]:
    return sorted((src, dst) for src, neighbors in adjacency.items() for dst in neighbors)


def non_direct_destinations(source: int, adjacency: dict[int, set[int]], num_nodes: int):
    return sorted(set(range(num_nodes)) - {source} - adjacency[source])


def required_expert_group_count(required_groups: int, optional_experts: int, topk: int, experts_per_gpu: int) -> int:
    return sum(
        (-1) ** missing
        * comb(required_groups, missing)
        * comb(optional_experts + (required_groups - missing) * experts_per_gpu, topk)
        for missing in range(required_groups + 1)
    )


def candidate_case_distribution(
    adjacency: dict[int, set[int]],
    source: int,
    dest: int,
    topk: int,
    experts_per_gpu: int,
):
    num_nodes = len(adjacency)
    all_dests = [node for node in range(num_nodes) if node != source]
    common = tuple(sorted(adjacency[source] & adjacency[dest]))
    other_count = len(all_dests) - 1 - len(common)
    total_experts = len(all_dests) * experts_per_gpu
    total = comb(total_experts, topk) - comb(total_experts - experts_per_gpu, topk)

    counts: Counter[tuple[tuple[int, ...], bool]] = Counter()
    for subset_size in range(len(common) + 1):
        for subset in __import__("itertools").combinations(common, subset_size):
            count = required_expert_group_count(
                required_groups=1 + subset_size,
                optional_experts=other_count * experts_per_gpu,
                topk=topk,
                experts_per_gpu=experts_per_gpu,
            )
            free = tuple(subset)
            counts[(free if free else common, not free)] += count
    return {key: count / total for key, count in counts.items()}, common


def collect_terms(adjacency: dict[int, set[int]], topk: int, experts_per_gpu: int):
    num_nodes = len(adjacency)
    edges = directed_edges(adjacency)
    edge_index = {edge: idx for idx, edge in enumerate(edges)}
    fixed = np.zeros(len(edges), dtype=np.float64)
    terms = []
    for source in range(num_nodes):
        for dest in non_direct_destinations(source, adjacency, num_nodes):
            case_dist, common = candidate_case_distribution(
                adjacency, source, dest, topk, experts_per_gpu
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
    return edges, edge_index, fixed, terms


def destination_selected_probability(num_nodes: int, topk: int, experts_per_gpu: int) -> float:
    total_experts = (num_nodes - 1) * experts_per_gpu
    return 1 - comb(total_experts - experts_per_gpu, topk) / comb(total_experts, topk)


def build_artifact(adjacency: dict[int, set[int]], topk: int, experts_per_gpu: int, tokens_per_source: int, tau: float, maxiter: int):
    num_nodes = len(adjacency)
    edges, edge_index, fixed, terms = collect_terms(adjacency, topk, experts_per_gpu)
    result = optimize_link_weights(fixed, terms, tau, maxiter)
    loads = loads_from_log_weights(result.x, fixed, terms)
    weights = np.exp(result.x)
    sources = []
    rows = 0
    serialized_weights = 0
    for source in range(num_nodes):
        destinations = []
        for dest in non_direct_destinations(source, adjacency, num_nodes):
            case_dist, common = candidate_case_distribution(adjacency, source, dest, topk, experts_per_gpu)
            subsets = []
            for (subset, pays_residual), probability in sorted(case_dist.items()):
                if pays_residual:
                    continue
                indices = [edge_index[(relay, dest)] for relay in subset]
                denom = float(weights[indices].sum())
                subsets.append(
                    {
                        "candidate_subset": list(subset),
                        "candidate_probability": round(float(probability), 10),
                        "relay_probabilities": {
                            str(relay): round(float(weights[edge_index[(relay, dest)]] / denom), 10)
                            for relay in subset
                        },
                    }
                )
                rows += 1
                serialized_weights += len(subset)
            destinations.append({"destination": dest, "common_relays": list(common), "subsets": subsets})
        sources.append(
            {
                "source": source,
                "subset_rows": sum(len(dest["subsets"]) for dest in destinations),
                "weights": sum(len(s["candidate_subset"]) for d in destinations for s in d["subsets"]),
                "destinations": destinations,
            }
        )

    degree = len(next(iter(adjacency.values())))
    dest_probability = destination_selected_probability(num_nodes, topk, experts_per_gpu)
    return {
        "topology": {
            "num_nodes": num_nodes,
            "degree": degree,
            "topk": topk,
            "sampling_mode": "expert_deduplicated",
            "experts_per_gpu": experts_per_gpu,
            "dest_selected_probability": dest_probability,
            "residual_background": True,
        },
        "lp": {
            "formulation": "second-hop link weights normalized over runtime subset",
            "trainable_weights": len(edges),
            "serialized_weights": serialized_weights,
            "subset_groups": rows,
            "directed_edges": len(edges),
            "smooth_tau": tau,
            "smooth_objective": round(float(result.fun), 12),
            "expected_load_min": round(float(loads.min()), 12),
            "expected_load_max": round(float(loads.max()), 12),
            "fixed_load_min": round(float(fixed.min()), 12),
            "fixed_load_max": round(float(fixed.max()), 12),
        },
        "simulation_reference": {
            "tokens_per_source": tokens_per_source,
            "target_tokens_per_link": tokens_per_source * (num_nodes - 1 - degree) * dest_probability / degree,
        },
        "table_size": {
            "total_subset_rows": rows,
            "total_weights": serialized_weights,
            "trainable_weights": len(edges),
        },
        "expected_link_loads": {
            f"{relay}->{dest}": round(float(loads[idx]), 12)
            for idx, (relay, dest) in enumerate(edges)
        },
        "link_weights": {
            f"{relay}->{dest}": round(float(weights[idx]), 12)
            for idx, (relay, dest) in enumerate(edges)
        },
        "sources": sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expander-json", type=Path, required=True)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--experts-per-gpu", type=int, default=4)
    parser.add_argument("--tokens-per-source", type=int, default=5120)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument("--out-dir", type=Path, default=Path("/private/tmp/astra_link_policy_graph"))
    args = parser.parse_args()

    artifact = build_artifact(
        load_adjacency(args.expander_json),
        topk=args.topk,
        experts_per_gpu=args.experts_per_gpu,
        tokens_per_source=args.tokens_per_source,
        tau=args.tau,
        maxiter=args.maxiter,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"link_weight_policy_graph_{artifact['topology']['num_nodes']}n_{artifact['lp']['trainable_weights']}w.json"
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    print(path)
    print(f"trainable_weights={artifact['lp']['trainable_weights']}")
    print(f"expected_load_max={artifact['lp']['expected_load_max']}")


if __name__ == "__main__":
    main()
