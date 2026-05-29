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


def _required_seen_count(allowed_size: int, required_size: int, draws: int) -> int:
    """Count draw sequences where all required labels appear at least once."""
    return sum(
        (-1) ** missing * comb(required_size, missing) * (allowed_size - missing) ** draws
        for missing in range(required_size + 1)
    )


def candidate_distribution(
    neighbors: dict[int, set[int]],
    source: int,
    dest: int,
    topk: int,
    sampling_mode: str,
) -> tuple[dict[tuple[int, ...], float], tuple[int, ...]]:
    """Return P(candidate_subset | source,dest selected)."""
    case_dist, common = candidate_case_distribution(neighbors, source, dest, topk, sampling_mode)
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
    elif sampling_mode == "replacement_dedup":
        total = len(all_dests) ** topk - (len(all_dests) - 1) ** topk
        other_count = len(all_dests) - 1 - len(common)
        for subset_size in range(len(common) + 1):
            for subset in itertools.combinations(common, subset_size):
                allowed_size = 1 + subset_size + other_count
                required_size = 1 + subset_size
                count = _required_seen_count(allowed_size, required_size, topk)
                free = tuple(subset)
                counts[(free if free else common, not free)] += count
    else:
        raise ValueError(f"unknown sampling mode: {sampling_mode}")

    return {subset: count / total for subset, count in counts.items()}, common


def destination_selected_probability(num_nodes: int, topk: int, sampling_mode: str) -> float:
    if sampling_mode == "distinct":
        return topk / (num_nodes - 1)
    if sampling_mode == "replacement_dedup":
        return 1 - ((num_nodes - 2) / (num_nodes - 1)) ** topk
    raise ValueError(f"unknown sampling mode: {sampling_mode}")


def sample_destination_set(
    all_dests: list[int],
    topk: int,
    sampling_mode: str,
    rng: random.Random,
) -> list[int]:
    if sampling_mode == "distinct":
        return sorted(rng.sample(all_dests, topk))
    if sampling_mode == "replacement_dedup":
        return sorted({rng.choice(all_dests) for _ in range(topk)})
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
