#!/usr/bin/env python3
"""Generate a regular expander graph with a maximum diameter constraint.

This is intentionally simpler than generate_expander_switch_graph.py: it does
not create split groups or optical switch pairings. It just searches random
regular graphs until it finds a connected graph whose diameter is at most the
requested value, then writes the connected graph and a min-hop route table.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import networkx as nx
import numpy as np

from compute_ep_routes_min_hops_v3_0 import compute_routes_min_hops


def adjacency_list(graph: nx.Graph) -> list[list[int]]:
    return [sorted(int(neighbor) for neighbor in graph.neighbors(node)) for node in range(graph.number_of_nodes())]


def spectral_gap(graph: nx.Graph) -> float:
    adjacency = nx.to_numpy_array(graph, nodelist=range(graph.number_of_nodes()))
    degree_matrix = np.diag(adjacency.sum(axis=1))
    eigenvalues = sorted(float(value) for value in np.linalg.eigvalsh(degree_matrix - adjacency))
    return eigenvalues[1] if len(eigenvalues) > 1 else 0.0


def common_neighbor_stats(graph: nx.Graph) -> dict[str, float | int]:
    counts = []
    for src in graph.nodes:
        src_neighbors = set(graph.neighbors(src))
        for dst in graph.nodes:
            if src == dst or graph.has_edge(src, dst):
                continue
            counts.append(len(src_neighbors & set(graph.neighbors(dst))))
    return {
        "non_direct_pairs": len(counts),
        "min_common_neighbors": min(counts) if counts else 0,
        "max_common_neighbors": max(counts) if counts else 0,
        "avg_common_neighbors": sum(counts) / len(counts) if counts else 0.0,
    }


def build_circulant_graph(node_count: int, generators: tuple[int, ...]) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(node_count))
    for node in range(node_count):
        for generator in generators:
            graph.add_edge(node, (node + generator) % node_count)
            graph.add_edge(node, (node - generator) % node_count)
    return graph


def find_circulant_graph(
    node_count: int,
    degree: int,
    max_diameter: int,
) -> tuple[str, nx.Graph, dict]:
    if degree % 2 != 0:
        raise ValueError("circulant search currently requires even degree")
    generator_count = degree // 2
    for generators in itertools.combinations(range(1, node_count // 2), generator_count):
        graph = build_circulant_graph(node_count, generators)
        if set(dict(graph.degree()).values()) != {degree}:
            continue
        if not nx.is_connected(graph):
            continue
        diameter = nx.diameter(graph)
        if diameter <= max_diameter:
            label = "circulant_" + "_".join(str(generator) for generator in generators)
            return label, graph, {"circulant_generators": list(generators)}
    raise RuntimeError(
        f"no circulant {node_count}-node degree-{degree} graph with "
        f"diameter <= {max_diameter} found"
    )


def randomize_diameter_graph(
    graph: nx.Graph,
    max_diameter: int,
    iterations: int,
    seed: int,
) -> tuple[nx.Graph, dict]:
    rng = random.Random(seed)
    current = graph.copy()
    current_gap = spectral_gap(current)
    best = current.copy()
    best_gap = current_gap
    accepted = 0
    tried = 0

    for iteration in range(iterations):
        edges = list(current.edges())
        (a, b), (c, d) = rng.sample(edges, 2)
        if len({a, b, c, d}) < 4:
            continue
        if rng.random() < 0.5:
            edge_1, edge_2 = (a, c), (b, d)
        else:
            edge_1, edge_2 = (a, d), (b, c)
        if edge_1[0] == edge_1[1] or edge_2[0] == edge_2[1]:
            continue
        if current.has_edge(*edge_1) or current.has_edge(*edge_2):
            continue

        tried += 1
        candidate = current.copy()
        candidate.remove_edge(a, b)
        candidate.remove_edge(c, d)
        candidate.add_edge(*edge_1)
        candidate.add_edge(*edge_2)
        if not nx.is_connected(candidate):
            continue
        if nx.diameter(candidate) > max_diameter:
            continue

        candidate_gap = spectral_gap(candidate)
        temperature = max(0.001, 0.05 * (1 - iteration / max(iterations, 1)))
        if candidate_gap >= current_gap or rng.random() < float(np.exp((candidate_gap - current_gap) / temperature)):
            current = candidate
            current_gap = candidate_gap
            accepted += 1
            if candidate_gap > best_gap:
                best = candidate.copy()
                best_gap = candidate_gap

    return best, {
        "randomization_seed": seed,
        "randomization_iterations": iterations,
        "randomization_tried_swaps": tried,
        "randomization_accepted_swaps": accepted,
        "base_spectral_gap": spectral_gap(graph),
        "best_spectral_gap": best_gap,
    }


def find_randomized_circulant_graph(
    node_count: int,
    degree: int,
    max_diameter: int,
    iterations: int,
    seed: int,
) -> tuple[str, nx.Graph, dict]:
    label, graph, extra = find_circulant_graph(node_count, degree, max_diameter)
    graph, randomization = randomize_diameter_graph(graph, max_diameter, iterations, seed)
    extra.update(randomization)
    return f"{label}_swap{iterations}_seed{seed}", graph, extra


def find_random_graph(
    node_count: int,
    degree: int,
    max_diameter: int,
    seed_start: int,
    seed_end: int,
) -> tuple[str, nx.Graph, dict]:
    for seed in range(seed_start, seed_end + 1):
        graph = nx.random_regular_graph(degree, node_count, seed=seed)
        if not nx.is_connected(graph):
            continue
        diameter = nx.diameter(graph)
        if diameter <= max_diameter:
            return f"seed{seed}", graph, {"seed": seed}
    raise RuntimeError(
        f"no connected {node_count}-node degree-{degree} graph with "
        f"diameter <= {max_diameter} found in seeds [{seed_start}, {seed_end}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--node-count", type=int, default=32)
    parser.add_argument("--degree", type=int, default=8)
    parser.add_argument("--max-diameter", type=int, default=2)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--seed-end", type=int, default=100000)
    parser.add_argument("--top-k-routes", type=int, default=8)
    parser.add_argument(
        "--strategy",
        choices=("random", "circulant", "randomized_circulant"),
        default="circulant",
        help="Graph search strategy. Circulant is deterministic and fast.",
    )
    parser.add_argument("--randomization-iterations", type=int, default=250000)
    parser.add_argument("--randomization-seed", type=int, default=20260621)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.strategy == "circulant":
        label, graph, graph_extra = find_circulant_graph(
            node_count=args.node_count,
            degree=args.degree,
            max_diameter=args.max_diameter,
        )
    elif args.strategy == "randomized_circulant":
        label, graph, graph_extra = find_randomized_circulant_graph(
            node_count=args.node_count,
            degree=args.degree,
            max_diameter=args.max_diameter,
            iterations=args.randomization_iterations,
            seed=args.randomization_seed,
        )
    else:
        label, graph, graph_extra = find_random_graph(
            node_count=args.node_count,
            degree=args.degree,
            max_diameter=args.max_diameter,
            seed_start=args.seed_start,
            seed_end=args.seed_end,
        )
    diameter = nx.diameter(graph)
    gap = spectral_gap(graph)
    common_stats = common_neighbor_stats(graph)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = Path(
            f"oric/expander_switch_graph/expander_{args.node_count}n_"
            f"{args.degree}d_diam{diameter}_{label}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    graph_path = output_dir / f"connected_{args.node_count}n_{args.degree}d_diam{diameter}_{label}.json"
    graph_data = {
        "node_count": args.node_count,
        "degree": args.degree,
        "diameter": diameter,
        "spectral_gap": gap,
        "adjacency": adjacency_list(graph),
        "common_neighbor_stats": common_stats,
        **graph_extra,
        "description": (
            f"Regular expander: {args.node_count} nodes, degree {args.degree}, "
            f"diameter {diameter}, {label}"
        ),
    }
    graph_path.write_text(json.dumps(graph_data, indent=2), encoding="utf-8")

    routes = compute_routes_min_hops(graph, top_k=args.top_k_routes)
    routes["metadata"].update(graph_extra)
    routes["metadata"]["diameter"] = diameter
    routes["metadata"]["spectral_gap"] = gap
    routes["metadata"]["common_neighbor_stats"] = common_stats
    routes_path = output_dir / f"routes_{args.node_count}n_{args.degree}d_diam{diameter}_{label}.json"
    routes_path.write_text(json.dumps(routes, indent=2), encoding="utf-8")

    print(f"selected={label}")
    print(f"diameter={diameter}")
    print(f"spectral_gap={gap:.6f}")
    print(f"min_common_neighbors={common_stats['min_common_neighbors']}")
    print(f"avg_common_neighbors={common_stats['avg_common_neighbors']:.3f}")
    print(f"max_common_neighbors={common_stats['max_common_neighbors']}")
    print(f"graph={graph_path}")
    print(f"routes={routes_path}")
    print(f"route_hop_distribution={routes['metadata']['statistics']['hop_distribution']}")


if __name__ == "__main__":
    main()
