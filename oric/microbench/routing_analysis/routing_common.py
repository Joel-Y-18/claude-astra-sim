"""Shared helpers for subset-aware EP routing analysis."""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from math import comb
from pathlib import Path


NEIGHBORS: dict[int, list[int]] = {
    0: [1, 3, 4, 5, 6, 7, 13, 15],
    1: [0, 2, 3, 7, 8, 10, 14, 15],
    2: [1, 3, 6, 8, 9, 11, 12, 14],
    3: [0, 1, 2, 8, 9, 11, 12, 15],
    4: [0, 5, 6, 9, 10, 12, 13, 14],
    5: [0, 4, 6, 7, 12, 13, 14, 15],
    6: [0, 2, 4, 5, 7, 8, 9, 11],
    7: [0, 1, 5, 6, 9, 12, 13, 14],
    8: [1, 2, 3, 6, 10, 11, 13, 14],
    9: [2, 3, 4, 6, 7, 10, 11, 13],
    10: [1, 4, 8, 9, 11, 12, 13, 15],
    11: [2, 3, 6, 8, 9, 10, 12, 15],
    12: [2, 3, 4, 5, 7, 10, 11, 15],
    13: [0, 4, 5, 7, 8, 9, 10, 14],
    14: [1, 2, 4, 5, 7, 8, 13, 15],
    15: [0, 1, 3, 5, 10, 11, 12, 14],
}


def neighbor_sets() -> dict[int, set[int]]:
    return {node: set(neighbors) for node, neighbors in NEIGHBORS.items()}


def directed_edges() -> list[tuple[int, int]]:
    return [(relay, dest) for relay, dests in NEIGHBORS.items() for dest in dests]


def non_direct_destinations(source: int, neighbors: dict[int, set[int]]) -> list[int]:
    return sorted(set(neighbors) - {source} - neighbors[source])


def _comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return comb(n, k)


def _required_expert_group_count(
    required_groups: int,
    optional_experts: int,
    topk: int,
    experts_per_gpu: int,
) -> int:
    """Count expert subsets where every required GPU group is represented."""
    return sum(
        (-1) ** missing
        * comb(required_groups, missing)
        * _comb(optional_experts + (required_groups - missing) * experts_per_gpu, topk)
        for missing in range(required_groups + 1)
    )


def candidate_distribution(
    neighbors: dict[int, set[int]],
    source: int,
    dest: int,
    topk: int,
    sampling_mode: str,
    experts_per_gpu: int = 4,
) -> tuple[dict[tuple[int, ...], float], tuple[int, ...]]:
    """Return P(candidate_subset | source,dest selected)."""
    case_dist, common = candidate_case_distribution(
        neighbors, source, dest, topk, sampling_mode, experts_per_gpu
    )
    merged: Counter[tuple[int, ...]] = Counter()
    for (subset, _pays_residual), probability in case_dist.items():
        merged[subset] += probability
    return dict(merged), common


def candidate_case_distribution(
    neighbors: dict[int, set[int]],
    source: int,
    dest: int,
    topk: int,
    sampling_mode: str,
    experts_per_gpu: int = 4,
) -> tuple[dict[tuple[tuple[int, ...], bool], float], tuple[int, ...]]:
    """Return P((candidate_subset, pays_residual) | source,dest selected).

    `pays_residual` is true when no common relay is already in the token's
    destination set, so runtime falls back to the full common set and pays the
    residual A->D hop.
    """
    all_dests = [node for node in neighbors if node != source]
    common = tuple(sorted(neighbors[source] & neighbors[dest]))
    others = [node for node in all_dests if node != dest]

    counts: Counter[tuple[tuple[int, ...], bool]] = Counter()
    if sampling_mode == "distinct":
        total = 0
        for rest in itertools.combinations(others, topk - 1):
            token_dests = set(rest) | {dest}
            free = tuple(sorted(set(common) & token_dests))
            counts[(free if free else common, not free)] += 1
            total += 1
    elif sampling_mode == "expert_deduplicated":
        total_experts = len(all_dests) * experts_per_gpu
        total = _comb(total_experts, topk) - _comb(total_experts - experts_per_gpu, topk)
        other_count = len(all_dests) - 1 - len(common)
        for subset_size in range(len(common) + 1):
            for subset in itertools.combinations(common, subset_size):
                free = tuple(subset)
                count = _required_expert_group_count(
                    required_groups=1 + subset_size,
                    optional_experts=other_count * experts_per_gpu,
                    topk=topk,
                    experts_per_gpu=experts_per_gpu,
                )
                counts[(free if free else common, not free)] += count
    else:
        raise ValueError(f"unknown sampling mode: {sampling_mode}")

    return {subset: count / total for subset, count in counts.items()}, common


def destination_selected_probability(
    num_nodes: int,
    topk: int,
    sampling_mode: str,
    experts_per_gpu: int = 4,
) -> float:
    if sampling_mode == "distinct":
        return topk / (num_nodes - 1)
    if sampling_mode == "expert_deduplicated":
        total_experts = (num_nodes - 1) * experts_per_gpu
        return 1 - _comb(total_experts - experts_per_gpu, topk) / _comb(total_experts, topk)
    raise ValueError(f"unknown sampling mode: {sampling_mode}")


def sample_destination_set(
    all_dests: list[int],
    topk: int,
    sampling_mode: str,
    rng: random.Random,
    experts_per_gpu: int = 4,
) -> list[int]:
    if sampling_mode == "distinct":
        return sorted(rng.sample(all_dests, topk))
    if sampling_mode == "expert_deduplicated":
        expert_to_gpu = [
            gpu
            for gpu in all_dests
            for _expert in range(experts_per_gpu)
        ]
        expert_indices = rng.sample(range(len(expert_to_gpu)), topk)
        return sorted({expert_to_gpu[index] for index in expert_indices})
    raise ValueError(f"unknown sampling mode: {sampling_mode}")


def load_weight_table(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    table = {}
    for source_entry in data["sources"]:
        source = int(source_entry["source"])
        for dest_entry in source_entry["destinations"]:
            dest = int(dest_entry["destination"])
            for subset_entry in dest_entry["subsets"]:
                subset = tuple(int(node) for node in subset_entry["candidate_subset"])
                table[(source, dest, subset)] = {
                    int(relay): float(prob)
                    for relay, prob in subset_entry["relay_probabilities"].items()
                }
    return data, table
