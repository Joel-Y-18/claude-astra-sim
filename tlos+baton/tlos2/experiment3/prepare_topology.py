#!/usr/bin/env python3
"""Select the fixed 18-node normal expander for TLOS2 resilience.

The healthy workload has sixteen compute ranks and two forwarding-only ranks.
The construction starts from the proven 16-node degree-eight BATON expander,
removes one perfect matching, and replaces each removed edge with a two-hop
path through one of the two forwarding-only ranks. Every active rank keeps
seven original active neighbours plus one idle neighbour; all 18 ranks remain
degree eight. Thus the 18-node network is a minimal augmentation of the
actual 16-node baseline rather than an unrelated random graph.

Selection is deterministic and topology-only. It never consults DeepSeek
evaluation traffic.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from collections import deque
from pathlib import Path

import networkx as nx
import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
BASE_GRAPH_PATH = REPO / (
    "oric/expander_switch_graph/"
    "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
    "connected_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
)
NODE_COUNT = 18
DEGREE = 8
ACTIVE_COUNT = 16
ACTIVE_DEGREE = 7
SEED_START = 1
SEED_END = 1000
SHORTLIST_SIZE = 64
TOPOLOGY_DIR = HERE / "topology"
GRAPH_PATH = TOPOLOGY_DIR / "connected_18n_8d_augmented_base.json"
ROUTES_PATH = TOPOLOGY_DIR / "routes_18n_8d_augmented_base_direct.json"
SELECTION_PATH = TOPOLOGY_DIR / "augmented_base_selection.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_base_graph() -> nx.Graph:
    payload = json.loads(BASE_GRAPH_PATH.read_text(encoding="utf-8"))
    adjacency = payload["adjacency"]
    if len(adjacency) != ACTIVE_COUNT:
        raise RuntimeError("baseline graph does not have sixteen nodes")
    graph = nx.Graph()
    graph.add_nodes_from(range(ACTIVE_COUNT))
    for source, neighbors in enumerate(adjacency):
        for destination in neighbors:
            graph.add_edge(source, int(destination))
    if any(graph.degree(node) != DEGREE for node in graph):
        raise RuntimeError("baseline graph is not degree eight")
    return graph


def surviving_adjacency(
    adjacency: list[list[int]], failed: tuple[int, ...]
) -> dict[int, set[int]]:
    failed_set = set(failed)
    return {
        node: set(adjacency[node]) - failed_set
        for node in range(len(adjacency))
        if node not in failed_set
    }


def diameter(adjacency: dict[int, set[int]]) -> int | None:
    maximum = 0
    for start in adjacency:
        distances = {start: 0}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for neighbor in adjacency[node]:
                if neighbor not in distances:
                    distances[neighbor] = distances[node] + 1
                    queue.append(neighbor)
        if len(distances) != len(adjacency):
            return None
        maximum = max(maximum, max(distances.values(), default=0))
    return maximum


def algebraic_connectivity(adjacency: dict[int, set[int]]) -> float:
    nodes = sorted(adjacency)
    index = {node: position for position, node in enumerate(nodes)}
    matrix = np.zeros((len(nodes), len(nodes)), dtype=np.float64)
    for node, neighbors in adjacency.items():
        row = index[node]
        for neighbor in neighbors:
            matrix[row, index[neighbor]] = 1.0
    laplacian = np.diag(matrix.sum(axis=1)) - matrix
    return float(np.linalg.eigvalsh(laplacian)[1])


def candidate_metrics(adjacency: list[list[int]]) -> dict[str, float | int] | None:
    healthy = surviving_adjacency(adjacency, ())
    healthy_diameter = diameter(healthy)
    one_fault_gaps: list[float] = []
    two_fault_gaps: list[float] = []
    worst_diameter = healthy_diameter or NODE_COUNT
    for count, target in ((1, one_fault_gaps), (2, two_fault_gaps)):
        for failed in itertools.combinations(range(NODE_COUNT), count):
            degraded = surviving_adjacency(adjacency, failed)
            degraded_diameter = diameter(degraded)
            if degraded_diameter is None or degraded_diameter > 3:
                return None
            worst_diameter = max(worst_diameter, degraded_diameter)
            target.append(algebraic_connectivity(degraded))
    return {
        "healthy_algebraic_connectivity": algebraic_connectivity(healthy),
        "healthy_diameter": healthy_diameter,
        "minimum_one_fault_algebraic_connectivity": min(one_fault_gaps),
        "minimum_two_fault_algebraic_connectivity": min(two_fault_gaps),
        "worst_diameter_through_two_faults": worst_diameter,
    }


def random_perfect_matching(base: nx.Graph, seed: int) -> tuple[tuple[int, int], ...]:
    weighted = base.copy()
    rng = random.Random(seed)
    for left, right in weighted.edges:
        weighted[left][right]["search_weight"] = rng.random()
    matching = nx.max_weight_matching(
        weighted, maxcardinality=True, weight="search_weight"
    )
    normalized = tuple(sorted(tuple(sorted(edge)) for edge in matching))
    if len(normalized) != ACTIVE_COUNT // 2:
        raise RuntimeError("failed to find a perfect matching in baseline graph")
    return normalized


def augment_base(
    base: nx.Graph,
    matching: tuple[tuple[int, int], ...],
    first_idle_edge_indices: tuple[int, ...],
) -> list[list[int]]:
    graph = base.copy()
    graph.add_nodes_from((ACTIVE_COUNT, ACTIVE_COUNT + 1))
    first = set(first_idle_edge_indices)
    for index, (left, right) in enumerate(matching):
        graph.remove_edge(left, right)
        idle = ACTIVE_COUNT if index in first else ACTIVE_COUNT + 1
        graph.add_edge(left, idle)
        graph.add_edge(right, idle)
    adjacency = [
        sorted(int(neighbor) for neighbor in graph.neighbors(node))
        for node in range(NODE_COUNT)
    ]
    if any(len(neighbors) != DEGREE for neighbors in adjacency):
        raise RuntimeError("augmentation did not preserve degree eight")
    return adjacency


def route_payload(adjacency: list[list[int]]) -> dict:
    routes = {}
    for source, neighbors in enumerate(adjacency):
        routes[str(source)] = {
            str(destination): [{
                "path": [source, destination],
                "hops": 1,
                "weight": 1.0,
            }]
            for destination in sorted(neighbors)
        }
    return {
        "routes": routes,
        "metadata": {
            "node_count": NODE_COUNT,
            "degree": DEGREE,
            "routing_strategy": "direct_edges_only_for_runtime_adjacency",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if all(path.is_file() for path in (GRAPH_PATH, ROUTES_PATH, SELECTION_PATH)):
        if not args.force:
            print(f"reuse {GRAPH_PATH.relative_to(REPO)}")
            return 0

    base = load_base_graph()
    unique_matchings = {
        random_perfect_matching(base, seed)
        for seed in range(SEED_START, SEED_END + 1)
    }
    # Each idle replaces four matching edges. Requiring matching edge zero in
    # the first group removes the otherwise identical 16<->17 label swap.
    partitions = [
        (0,) + rest
        for rest in itertools.combinations(range(1, ACTIVE_COUNT // 2), 3)
    ]
    candidates: list[
        tuple[float, tuple[tuple[int, int], ...], tuple[int, ...], list[list[int]]]
    ] = []
    for matching in sorted(unique_matchings):
        for partition in partitions:
            adjacency = augment_base(base, matching, partition)
            healthy = surviving_adjacency(adjacency, ())
            healthy_diameter = diameter(healthy)
            if healthy_diameter is None or healthy_diameter > 3:
                continue
            candidates.append((
                algebraic_connectivity(healthy), matching, partition, adjacency
            ))
    candidates.sort(reverse=True, key=lambda item: item[0])

    best = None
    valid = 0
    for _healthy_gap, matching, partition, adjacency in candidates[:SHORTLIST_SIZE]:
        metrics = candidate_metrics(adjacency)
        if metrics is None:
            continue
        valid += 1
        score = (
            float(metrics["minimum_two_fault_algebraic_connectivity"]),
            -int(metrics["worst_diameter_through_two_faults"]),
            float(metrics["minimum_one_fault_algebraic_connectivity"]),
            float(metrics["healthy_algebraic_connectivity"]),
        )
        if best is None or score > best[0]:
            best = (score, matching, partition, adjacency, metrics)
    if best is None:
        raise RuntimeError("no augmented candidate survives the fault checks")

    _, matching, partition, adjacency, metrics = best
    first = set(partition)
    idle_groups = {
        "16": [list(matching[index]) for index in range(len(matching)) if index in first],
        "17": [list(matching[index]) for index in range(len(matching)) if index not in first],
    }
    TOPOLOGY_DIR.mkdir(parents=True, exist_ok=True)
    graph = {
        "format": "tlos2_augmented_base_expander_v2",
        "node_count": NODE_COUNT,
        "degree": DEGREE,
        "active_compute_ranks": list(range(ACTIVE_COUNT)),
        "forwarding_only_ranks": [ACTIVE_COUNT, ACTIVE_COUNT + 1],
        "active_subgraph_degree": ACTIVE_DEGREE,
        "base_graph": str(BASE_GRAPH_PATH.relative_to(REPO)),
        "base_graph_sha256": sha256(BASE_GRAPH_PATH),
        "removed_perfect_matching": [list(edge) for edge in matching],
        "idle_replacement_edge_groups": idle_groups,
        "connected_graph_adjacency": adjacency,
        "selection_metrics": metrics,
    }
    GRAPH_PATH.write_text(json.dumps(graph, indent=2, sort_keys=True) + "\n")
    ROUTES_PATH.write_text(
        json.dumps(route_payload(adjacency), indent=2, sort_keys=True) + "\n"
    )
    selection = {
        "selection_uses_evaluation_traffic": False,
        "construction": (
            "remove one perfect matching from the proven 16-node expander "
            "and replace four matching edges through each idle rank"
        ),
        "base_graph": str(BASE_GRAPH_PATH.relative_to(REPO)),
        "base_graph_sha256": sha256(BASE_GRAPH_PATH),
        "random_matching_seed_range_inclusive": [SEED_START, SEED_END],
        "unique_perfect_matchings": len(unique_matchings),
        "matching_partitions_per_candidate": len(partitions),
        "candidate_count": len(candidates),
        "healthy_spectral_shortlist_size": SHORTLIST_SIZE,
        "valid_shortlisted_candidates": valid,
        "objective": [
            "preserve all baseline edges except one perfect matching",
            "replace every removed edge with a two-hop idle path",
            "maximize minimum algebraic connectivity over all two-node faults",
            "minimize worst diameter through two-node faults",
            "maximize minimum algebraic connectivity over all one-node faults",
            "maximize healthy algebraic connectivity",
        ],
        "selected_removed_perfect_matching": [list(edge) for edge in matching],
        "selected_idle_replacement_edge_groups": idle_groups,
        "selected_metrics": metrics,
        "graph": str(GRAPH_PATH.relative_to(REPO)),
        "routes": str(ROUTES_PATH.relative_to(REPO)),
    }
    SELECTION_PATH.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")
    selection["graph_sha256"] = sha256(GRAPH_PATH)
    selection["routes_sha256"] = sha256(ROUTES_PATH)
    SELECTION_PATH.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n")
    print(
        f"selected from {len(unique_matchings)} matchings / {len(candidates)} candidates; "
        f"worst_two_fault_gap={metrics['minimum_two_fault_algebraic_connectivity']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
