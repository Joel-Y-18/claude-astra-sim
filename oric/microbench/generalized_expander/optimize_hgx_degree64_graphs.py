#!/usr/bin/env python3
"""Build and optimize degree-64 HGX-server graphs.

For sizes where a degree-64 diameter-2 rook supergraph is available, start
from that construction and apply degree-preserving edge swaps that retain
diameter 2.  For larger sizes, start from a random regular graph and use
targeted swaps to reduce the exact number of node pairs at distance three.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.sparse import csgraph
from scipy.sparse.linalg import eigsh


Pair = Tuple[int, int]
Swap = Tuple[Pair, Pair, Pair, Pair]


def canonical_pair(u: int, v: int) -> Pair:
    return (u, v) if u < v else (v, u)


def rook_dimensions(node_count: int, degree: int) -> Optional[Tuple[int, int]]:
    """Return dimensions whose rook graph can be augmented to the degree."""
    candidates = []
    for rows in range(2, int(math.sqrt(node_count)) + 1):
        if node_count % rows:
            continue
        columns = node_count // rows
        base_degree = rows + columns - 2
        if base_degree <= degree:
            candidates.append((abs(rows - columns), degree - base_degree, rows, columns))
    if not candidates:
        return None
    _aspect, _extra, rows, columns = min(candidates)
    return rows, columns


def inverse_generator(generator: Tuple[int, int], rows: int, columns: int) -> Tuple[int, int]:
    return (-generator[0] % rows, -generator[1] % columns)


def added_cayley_generators(
    rows: int,
    columns: int,
    extra_degree: int,
    seed: int,
) -> list[Tuple[int, int]]:
    """Choose off-axis generators closed under inverse."""
    rng = random.Random(seed)
    self_inverse = []
    inverse_pairs = []
    seen = set()
    for row_delta in range(1, rows):
        for column_delta in range(1, columns):
            generator = (row_delta, column_delta)
            if generator in seen:
                continue
            inverse = inverse_generator(generator, rows, columns)
            seen.add(generator)
            seen.add(inverse)
            if generator == inverse:
                self_inverse.append(generator)
            else:
                inverse_pairs.append((generator, inverse))
    rng.shuffle(self_inverse)
    rng.shuffle(inverse_pairs)

    selected: list[Tuple[int, int]] = []
    if extra_degree % 2:
        if not self_inverse:
            raise RuntimeError("odd extra degree requires an off-axis self-inverse generator")
        selected.append(self_inverse.pop())
    pair_count = (extra_degree - len(selected)) // 2
    if pair_count > len(inverse_pairs):
        raise RuntimeError("not enough off-axis generators to reach requested degree")
    for generator, inverse in inverse_pairs[:pair_count]:
        selected.extend((generator, inverse))
    if len(selected) != extra_degree:
        raise AssertionError("generator count does not match extra degree")
    return selected


def build_rook_supergraph(node_count: int, degree: int, seed: int) -> Tuple[nx.Graph, dict]:
    dimensions = rook_dimensions(node_count, degree)
    if dimensions is None:
        raise ValueError(f"no rook supergraph construction for {node_count} nodes at degree {degree}")
    rows, columns = dimensions
    base_degree = rows + columns - 2
    generators = added_cayley_generators(rows, columns, degree - base_degree, seed)

    graph = nx.Graph()
    graph.add_nodes_from(range(node_count))
    for row in range(rows):
        for column in range(columns):
            node = row * columns + column
            for other_column in range(columns):
                if other_column != column:
                    graph.add_edge(node, row * columns + other_column)
            for other_row in range(rows):
                if other_row != row:
                    graph.add_edge(node, other_row * columns + column)
            for row_delta, column_delta in generators:
                other = ((row + row_delta) % rows) * columns + (column + column_delta) % columns
                graph.add_edge(node, other)

    degrees = set(dict(graph.degree()).values())
    if degrees != {degree}:
        raise RuntimeError(f"rook construction produced degrees {sorted(degrees)}, expected {degree}")
    if nx.diameter(graph) != 2:
        raise RuntimeError("rook supergraph unexpectedly lost diameter 2")
    return graph, {
        "construction": "diameter-2 rook graph plus off-axis Cayley generators",
        "rook_rows": rows,
        "rook_columns": columns,
        "rook_base_degree": base_degree,
        "added_generators": [list(generator) for generator in generators],
    }


def gf32_multiply(left: int, right: int) -> int:
    """Multiply in GF(2^5) using x^5 + x^2 + 1."""
    result = 0
    value = left
    multiplier = right
    while multiplier:
        if multiplier & 1:
            result ^= value
        multiplier >>= 1
        carry = value & 0x10
        value = (value << 1) & 0x1F
        if carry:
            value ^= 0x05
    return result


def build_biaffine_2048_graph(degree: int) -> Tuple[nx.Graph, dict]:
    """Construct a 2,048-node, degree-64, diameter-2 graph over GF(32)."""
    if degree != 64:
        raise ValueError("the GF(32) biaffine construction is exactly degree 64")
    field_order = 32
    partition_size = field_order * field_order
    graph = nx.Graph()
    graph.add_nodes_from(range(2 * partition_size))

    # Point (x, y) is incident to line [m, b] when y = m*x + b.
    for x in range(field_order):
        for y in range(field_order):
            point = x * field_order + y
            for slope in range(field_order):
                intercept = y ^ gf32_multiply(slope, x)
                line = partition_size + slope * field_order + intercept
                graph.add_edge(point, line)

    # Same-x point cliques and same-slope line cliques close all remaining
    # same-partition pairs in one or two hops.
    for coordinate in range(field_order):
        points = [coordinate * field_order + value for value in range(field_order)]
        lines = [partition_size + coordinate * field_order + value for value in range(field_order)]
        for index, node in enumerate(points):
            graph.add_edges_from((node, other) for other in points[index + 1:])
        for index, node in enumerate(lines):
            graph.add_edges_from((node, other) for other in lines[index + 1:])

    # The incidence and clique edges give degree 63. Pair coordinate groups
    # across the high bit to add one nonduplicate edge per node.
    for x in range(field_order // 2):
        for y in range(field_order):
            graph.add_edge(x * field_order + y, (x ^ 0x10) * field_order + y)
    for slope in range(field_order // 2):
        for intercept in range(field_order):
            graph.add_edge(
                partition_size + slope * field_order + intercept,
                partition_size + (slope ^ 0x10) * field_order + intercept,
            )

    degrees = set(dict(graph.degree()).values())
    if degrees != {degree}:
        raise RuntimeError(f"biaffine construction produced degrees {sorted(degrees)}")
    state = RegularGraphState(graph)
    if state.missing_pairs:
        raise RuntimeError(
            f"biaffine construction has {len(state.missing_pairs)} pairs beyond two hops"
        )
    return graph, {
        "construction": (
            "GF(32) biaffine incidence graph plus same-coordinate cliques "
            "and perfect matchings"
        ),
        "finite_field_order": field_order,
        "finite_field_polynomial": "x^5 + x^2 + 1",
        "incidence_degree": field_order,
        "same_coordinate_clique_degree": field_order - 1,
        "matching_degree": 1,
    }


class RegularGraphState:
    """Mutable regular graph with exact two-hop reachability bookkeeping."""

    def __init__(self, graph: nx.Graph):
        self.node_count = graph.number_of_nodes()
        self.adjacency = [set(int(v) for v in graph.neighbors(u)) for u in range(self.node_count)]
        self.common = np.zeros((self.node_count, self.node_count), dtype=np.uint8)
        for center in range(self.node_count):
            neighbors = np.fromiter(self.adjacency[center], dtype=np.int32)
            for node in neighbors:
                self.common[node, neighbors] += 1
        self.missing_pairs: set[Pair] = set()
        for u in range(self.node_count):
            for v in range(u + 1, self.node_count):
                if v not in self.adjacency[u] and self.common[u, v] == 0:
                    self.missing_pairs.add((u, v))

    def graph(self) -> nx.Graph:
        graph = nx.Graph()
        graph.add_nodes_from(range(self.node_count))
        graph.add_edges_from(
            (u, v) for u in range(self.node_count) for v in self.adjacency[u] if u < v
        )
        return graph

    def _change_common(self, u: int, v: int, delta: int) -> None:
        if u == v:
            return
        pair = canonical_pair(u, v)
        old = int(self.common[u, v])
        new = old + delta
        if new < 0 or new > 255:
            raise AssertionError("common-neighbor count overflow")
        if v not in self.adjacency[u]:
            if old == 0 and new > 0:
                self.missing_pairs.discard(pair)
            elif old > 0 and new == 0:
                self.missing_pairs.add(pair)
        self.common[u, v] = new
        self.common[v, u] = new

    def remove_edge(self, u: int, v: int) -> None:
        if v not in self.adjacency[u]:
            raise AssertionError("cannot remove absent edge")
        neighbors_u = tuple(self.adjacency[u] - {v})
        neighbors_v = tuple(self.adjacency[v] - {u})
        self.adjacency[u].remove(v)
        self.adjacency[v].remove(u)
        if self.common[u, v] == 0:
            self.missing_pairs.add(canonical_pair(u, v))
        for other in neighbors_u:
            self._change_common(v, other, -1)
        for other in neighbors_v:
            self._change_common(u, other, -1)

    def add_edge(self, u: int, v: int) -> None:
        if u == v or v in self.adjacency[u]:
            raise AssertionError("cannot add loop or existing edge")
        neighbors_u = tuple(self.adjacency[u])
        neighbors_v = tuple(self.adjacency[v])
        self.missing_pairs.discard(canonical_pair(u, v))
        self.adjacency[u].add(v)
        self.adjacency[v].add(u)
        for other in neighbors_u:
            self._change_common(v, other, 1)
        for other in neighbors_v:
            self._change_common(u, other, 1)

    def apply_swap(self, swap: Swap) -> None:
        old_1, old_2, new_1, new_2 = swap
        self.remove_edge(*old_1)
        self.remove_edge(*old_2)
        self.add_edge(*new_1)
        self.add_edge(*new_2)

    def undo_swap(self, swap: Swap) -> None:
        old_1, old_2, new_1, new_2 = swap
        self.remove_edge(*new_1)
        self.remove_edge(*new_2)
        self.add_edge(*old_1)
        self.add_edge(*old_2)


def random_swap(state: RegularGraphState, rng: random.Random) -> Optional[Swap]:
    a = rng.randrange(state.node_count)
    b = rng.choice(tuple(state.adjacency[a]))
    c = rng.randrange(state.node_count)
    d = rng.choice(tuple(state.adjacency[c]))
    if len({a, b, c, d}) < 4:
        return None
    old_1 = canonical_pair(a, b)
    old_2 = canonical_pair(c, d)
    if rng.random() < 0.5:
        new_1, new_2 = canonical_pair(a, c), canonical_pair(b, d)
    else:
        new_1, new_2 = canonical_pair(a, d), canonical_pair(b, c)
    if new_1[1] in state.adjacency[new_1[0]] or new_2[1] in state.adjacency[new_2[0]]:
        return None
    return old_1, old_2, new_1, new_2


def targeted_missing_pair_swap(
    state: RegularGraphState,
    rng: random.Random,
    missing_pair: Optional[Pair] = None,
) -> Optional[Swap]:
    if not state.missing_pairs:
        return random_swap(state, rng)
    if missing_pair is None or missing_pair not in state.missing_pairs:
        return None
    u, v = missing_pair
    if rng.random() < 0.5:
        u, v = v, u
    possible_common = tuple(state.adjacency[v] - state.adjacency[u] - {u})
    if not possible_common:
        return None
    middle = rng.choice(possible_common)
    old_u_choices = tuple(state.adjacency[u] - {v, middle})
    old_middle_choices = tuple(state.adjacency[middle] - {u, v})
    if not old_u_choices or not old_middle_choices:
        return None
    for _attempt in range(16):
        old_u = rng.choice(old_u_choices)
        old_middle = rng.choice(old_middle_choices)
        if len({u, middle, old_u, old_middle}) < 4:
            continue
        if old_middle in state.adjacency[old_u]:
            continue
        return (
            canonical_pair(u, old_u),
            canonical_pair(middle, old_middle),
            canonical_pair(u, middle),
            canonical_pair(old_u, old_middle),
        )
    return None


def spectral_gap(graph: nx.Graph) -> float:
    adjacency = nx.to_scipy_sparse_array(
        graph, nodelist=range(graph.number_of_nodes()), dtype=np.float64, format="csr"
    )
    laplacian = csgraph.laplacian(adjacency, normed=False)
    values = eigsh(laplacian, k=2, which="SM", return_eigenvectors=False, tol=1e-5)
    return float(sorted(values)[1])


def pair_distance_counts(state: RegularGraphState) -> dict[str, int | float]:
    node_count = state.node_count
    degree = len(state.adjacency[0])
    unordered_pairs = node_count * (node_count - 1) // 2
    one_hop = node_count * degree // 2
    three_hops = len(state.missing_pairs)
    two_hops = unordered_pairs - one_hop - three_hops
    return {
        "unordered_pair_count": unordered_pairs,
        "one_hop_pair_count": one_hop,
        "two_hop_pair_count": two_hops,
        "three_hop_pair_count": three_hops,
        "one_hop_pair_fraction": one_hop / unordered_pairs,
        "two_hop_pair_fraction": two_hops / unordered_pairs,
        "three_hop_pair_fraction": three_hops / unordered_pairs,
    }


def randomize_diameter_two(
    graph: nx.Graph,
    iterations: int,
    seed: int,
    spectral_sample_interval: int,
) -> Tuple[nx.Graph, dict]:
    rng = random.Random(seed)
    state = RegularGraphState(graph)
    if state.missing_pairs:
        raise ValueError("diameter-2 randomization requires a diameter-2 starting graph")
    best_graph = graph.copy()
    base_gap = spectral_gap(graph)
    best_gap = base_gap
    accepted = 0
    tried = 0
    spectral_samples = 1

    for iteration in range(1, iterations + 1):
        swap = random_swap(state, rng)
        if swap is None:
            continue
        tried += 1
        state.apply_swap(swap)
        if state.missing_pairs:
            state.undo_swap(swap)
            continue
        accepted += 1
        if accepted % spectral_sample_interval == 0 or iteration == iterations:
            candidate = state.graph()
            gap = spectral_gap(candidate)
            spectral_samples += 1
            if gap > best_gap:
                best_gap = gap
                best_graph = candidate
    final_graph = state.graph()
    final_gap = spectral_gap(final_graph)
    spectral_samples += 1
    if final_gap > best_gap:
        best_gap = final_gap
        best_graph = final_graph
    return best_graph, {
        "optimization": "degree-preserving random swaps constrained to diameter 2; best sampled spectral gap",
        "optimization_seed": seed,
        "optimization_iterations": iterations,
        "optimization_tried_swaps": tried,
        "optimization_accepted_swaps": accepted,
        "spectral_samples": spectral_samples,
        "base_spectral_gap": base_gap,
        "final_spectral_gap": final_gap,
        "best_spectral_gap": best_gap,
    }


def minimize_three_hop_pairs(
    graph: nx.Graph,
    iterations: int,
    seed: int,
    random_proposal_probability: float,
) -> Tuple[nx.Graph, dict]:
    rng = random.Random(seed)
    state = RegularGraphState(graph)
    initial_missing = len(state.missing_pairs)
    best_missing = initial_missing
    accepted = 0
    improving = 0
    neutral = 0
    tried = 0
    missing_candidates = list(state.missing_pairs)

    for iteration in range(iterations):
        if not state.missing_pairs:
            break
        if iteration % 1000 == 0 or not missing_candidates:
            missing_candidates = list(state.missing_pairs)
        if rng.random() < random_proposal_probability:
            swap = random_swap(state, rng)
        else:
            missing_pair = rng.choice(missing_candidates)
            if missing_pair not in state.missing_pairs:
                continue
            swap = targeted_missing_pair_swap(state, rng, missing_pair)
        if swap is None:
            continue
        tried += 1
        old_missing = len(state.missing_pairs)
        state.apply_swap(swap)
        new_missing = len(state.missing_pairs)
        if new_missing > old_missing:
            state.undo_swap(swap)
            continue
        accepted += 1
        if new_missing < old_missing:
            improving += 1
        else:
            neutral += 1
        best_missing = min(best_missing, new_missing)
        if iteration % 10000 == 0:
            print(
                f"  iteration={iteration} missing_pairs={new_missing} accepted={accepted}",
                flush=True,
            )

    optimized = state.graph()
    return optimized, {
        "optimization": "targeted degree-preserving swaps minimizing exact distance-three pair count",
        "optimization_seed": seed,
        "optimization_iterations_requested": iterations,
        "optimization_tried_swaps": tried,
        "optimization_accepted_swaps": accepted,
        "optimization_improving_swaps": improving,
        "optimization_neutral_swaps": neutral,
        "initial_three_hop_pair_count": initial_missing,
        "best_three_hop_pair_count": best_missing,
        "reached_diameter_two": best_missing == 0,
        "random_proposal_probability": random_proposal_probability,
    }


def validate_graph(graph: nx.Graph, node_count: int, degree: int) -> None:
    if graph.number_of_nodes() != node_count:
        raise RuntimeError("node count changed during optimization")
    degrees = set(dict(graph.degree()).values())
    if degrees != {degree}:
        raise RuntimeError(f"optimized graph degrees are {sorted(degrees)}, expected {degree}")
    if not nx.is_connected(graph):
        raise RuntimeError("optimized graph is disconnected")


def write_graph(
    path: Path,
    graph: nx.Graph,
    node_count: int,
    degree: int,
    graph_seed: int,
    construction: dict,
    optimization: dict,
) -> dict:
    validate_graph(graph, node_count, degree)
    state = RegularGraphState(graph)
    distances = pair_distance_counts(state)
    diameter = 2 if not state.missing_pairs else nx.diameter(graph)
    gap = spectral_gap(graph)
    payload = {
        "node_count": node_count,
        "degree": degree,
        "graph_seed": graph_seed,
        "diameter": diameter,
        "spectral_gap": gap,
        **distances,
        **construction,
        **optimization,
        "adjacency": [sorted(neighbors) for neighbors in state.adjacency],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-counts", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    parser.add_argument("--degree", type=int, default=64)
    parser.add_argument("--graph-seeds", type=int, nargs="+", default=[64001, 64002, 64003])
    parser.add_argument("--diameter-two-swap-iterations", type=int, default=50000)
    parser.add_argument("--large-diameter-two-swap-iterations", type=int, default=200000)
    parser.add_argument("--spectral-sample-interval", type=int, default=2500)
    parser.add_argument("--distance-three-swap-iterations", type=int, default=500000)
    parser.add_argument("--random-proposal-probability", type=float, default=0.05)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("oric/microbench/generalized_expander/generated/hgx_degree64_optimized"),
    )
    args = parser.parse_args()

    manifest = []
    for node_count in args.node_counts:
        dimensions = rook_dimensions(node_count, args.degree)
        for graph_seed in args.graph_seeds:
            print(f"nodes={node_count} seed={graph_seed}", flush=True)
            if node_count == 2048 and args.degree == 64:
                graph, construction = build_biaffine_2048_graph(args.degree)
                graph, optimization = randomize_diameter_two(
                    graph,
                    iterations=args.large_diameter_two_swap_iterations,
                    seed=graph_seed,
                    spectral_sample_interval=min(args.spectral_sample_interval, 500),
                )
            elif node_count == 1024 and args.degree == 64:
                graph = nx.random_regular_graph(args.degree, node_count, seed=graph_seed)
                graph, repair = minimize_three_hop_pairs(
                    graph,
                    iterations=args.distance_three_swap_iterations,
                    seed=graph_seed,
                    random_proposal_probability=args.random_proposal_probability,
                )
                if RegularGraphState(graph).missing_pairs:
                    raise RuntimeError(
                        "failed to repair the 1,024-node random regular graph to diameter 2"
                    )
                graph, randomization = randomize_diameter_two(
                    graph,
                    iterations=args.diameter_two_swap_iterations,
                    seed=graph_seed ^ 0x9E3779B9,
                    spectral_sample_interval=args.spectral_sample_interval,
                )
                construction = {
                    "construction": (
                        "random regular graph repaired to diameter 2 with targeted "
                        "degree-preserving swaps"
                    ),
                    "random_regular_seed": graph_seed,
                }
                optimization = {
                    **{f"repair_{key}": value for key, value in repair.items()},
                    **randomization,
                }
            elif dimensions is not None:
                graph, construction = build_rook_supergraph(node_count, args.degree, graph_seed)
                graph, optimization = randomize_diameter_two(
                    graph,
                    iterations=args.diameter_two_swap_iterations,
                    seed=graph_seed,
                    spectral_sample_interval=args.spectral_sample_interval,
                )
            else:
                graph = nx.random_regular_graph(args.degree, node_count, seed=graph_seed)
                construction = {
                    "construction": "NetworkX random regular graph",
                    "random_regular_seed": graph_seed,
                }
                graph, optimization = minimize_three_hop_pairs(
                    graph,
                    iterations=args.distance_three_swap_iterations,
                    seed=graph_seed,
                    random_proposal_probability=args.random_proposal_probability,
                )
            path = args.output_dir / f"optimized_{node_count}n_{args.degree}d_seed{graph_seed}.json"
            payload = write_graph(
                path, graph, node_count, args.degree, graph_seed, construction, optimization
            )
            manifest.append({key: value for key, value in payload.items() if key != "adjacency"} | {
                "path": str(path)
            })
            print(
                f"  diameter={payload['diameter']} three_hop_pairs={payload['three_hop_pair_count']} "
                f"spectral_gap={payload['spectral_gap']:.6f}",
                flush=True,
            )

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
