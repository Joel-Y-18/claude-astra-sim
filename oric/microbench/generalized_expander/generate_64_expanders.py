#!/usr/bin/env python3
"""Generate random and edge-swap optimized regular expanders.

Outputs live under this generalized_expander directory and use the route JSON
shape consumed by the generalized microbench tools.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np


def graph_metrics(graph: nx.Graph) -> dict[str, float | int | bool]:
    connected = nx.is_connected(graph)
    diameter = nx.diameter(graph) if connected else -1
    laplacian = nx.laplacian_matrix(graph).astype(float).toarray()
    eigvals = np.linalg.eigvalsh(laplacian)
    algebraic_connectivity = float(eigvals[1]) if len(eigvals) > 1 else 0.0
    degrees = [degree for _node, degree in graph.degree()]
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "degree_min": min(degrees),
        "degree_max": max(degrees),
        "connected": connected,
        "diameter": diameter,
        "algebraic_connectivity": algebraic_connectivity,
    }


def find_random_regular(node_count: int, degree: int, max_diameter: int, seed: int) -> nx.Graph:
    for offset in range(10000):
        graph = nx.random_regular_graph(degree, node_count, seed + offset)
        metrics = graph_metrics(graph)
        if metrics["connected"] and metrics["diameter"] <= max_diameter:
            return graph
    raise RuntimeError("failed to find a connected bounded-diameter regular graph")


def try_edge_swap(graph: nx.Graph, rng: random.Random) -> Optional[nx.Graph]:
    edges = list(graph.edges())
    (a, b) = rng.choice(edges)
    (c, d) = rng.choice(edges)
    if len({a, b, c, d}) < 4:
        return None
    if rng.random() < 0.5:
        new_edges = ((a, c), (b, d))
    else:
        new_edges = ((a, d), (b, c))
    if any(x == y for x, y in new_edges):
        return None
    if graph.has_edge(*new_edges[0]) or graph.has_edge(*new_edges[1]):
        return None
    candidate = graph.copy()
    candidate.remove_edge(a, b)
    candidate.remove_edge(c, d)
    candidate.add_edges_from(new_edges)
    return candidate


def optimize_by_swaps(
    graph: nx.Graph,
    max_diameter: int,
    iterations: int,
    seed: int,
) -> nx.Graph:
    rng = random.Random(seed)
    current = graph.copy()
    best = graph.copy()
    best_score = graph_metrics(best)["algebraic_connectivity"]
    current_score = best_score

    for _iteration in range(iterations):
        candidate = try_edge_swap(current, rng)
        if candidate is None:
            continue
        metrics = graph_metrics(candidate)
        if not metrics["connected"] or metrics["diameter"] > max_diameter:
            continue
        score = float(metrics["algebraic_connectivity"])
        # Mostly climb, with a tiny chance to move sideways/downhill so the
        # local search does not freeze immediately.
        if score >= current_score or rng.random() < 0.002:
            current = candidate
            current_score = score
        if score > best_score:
            best = candidate
            best_score = score
    return best


def shortest_route_table(graph: nx.Graph, max_hops: int) -> dict:
    routes: dict[str, dict[str, list[dict]]] = {}
    all_paths = dict(nx.all_pairs_shortest_path(graph, cutoff=max_hops))
    for src in sorted(graph.nodes()):
        routes[str(src)] = {}
        for dst in sorted(graph.nodes()):
            if src == dst:
                continue
            try:
                paths = list(nx.all_shortest_paths(graph, src, dst))
            except nx.NetworkXNoPath:
                paths = []
            paths = [path for path in paths if len(path) - 1 <= max_hops]
            if not paths and dst in all_paths.get(src, {}):
                paths = [all_paths[src][dst]]
            weight = 1.0 / len(paths) if paths else 0.0
            routes[str(src)][str(dst)] = [
                {
                    "path": [int(node) for node in path],
                    "hops": len(path) - 1,
                    "weight": weight,
                }
                for path in paths
            ]
    return routes


def write_artifacts(graph: nx.Graph, name: str, out_dir: Path, max_hops: int) -> Path:
    graph_dir = out_dir / name
    graph_dir.mkdir(parents=True, exist_ok=True)
    metrics = graph_metrics(graph)
    adjacency = {str(node): sorted(int(nbr) for nbr in graph.neighbors(node)) for node in sorted(graph.nodes())}
    (graph_dir / f"{name}_graph.json").write_text(
        json.dumps({"metadata": metrics, "adjacency": adjacency}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    route_path = graph_dir / f"{name}_routes.json"
    route_path.write_text(
        json.dumps(
            {
                "metadata": {
                    **metrics,
                    "node_count": graph.number_of_nodes(),
                    "degree": metrics["degree_min"],
                    "max_hops": max_hops,
                    "name": name,
                },
                "routes": shortest_route_table(graph, max_hops),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return route_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-count", type=int, default=64)
    parser.add_argument("--degree", type=int, default=8)
    parser.add_argument("--max-diameter", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=6408)
    parser.add_argument("--swap-seed", type=int, default=20260626)
    parser.add_argument("--swap-iterations", type=int, default=50000)
    parser.add_argument("--out-dir", default="oric/microbench/generalized_expander/generated")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    random_graph = find_random_regular(
        args.node_count, args.degree, args.max_diameter, args.random_seed
    )
    optimized_graph = optimize_by_swaps(
        random_graph, args.max_diameter, args.swap_iterations, args.swap_seed
    )

    prefix = f"{args.node_count}n_{args.degree}d"
    random_route = write_artifacts(
        random_graph, f"random_{prefix}", out_dir, args.max_diameter
    )
    optimized_route = write_artifacts(
        optimized_graph,
        f"optimized_{prefix}_swaps{args.swap_iterations}_seed{args.swap_seed}",
        out_dir,
        args.max_diameter,
    )
    print(f"random_route={random_route}")
    print(f"random_metrics={graph_metrics(random_graph)}")
    print(f"optimized_route={optimized_route}")
    print(f"optimized_metrics={graph_metrics(optimized_graph)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
