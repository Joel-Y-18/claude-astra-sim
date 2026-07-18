#!/usr/bin/env python3
"""Evaluate traffic-specialized 16-node MixNet-style topologies.

The experiment holds the 100 GB/s endpoint budget used by the existing
16-GPU microbench constant:

* ``expander_8``: the canonical degree-8 expander, with 8 x 12.5 GB/s ports;
* ``optimized_8``: a degree-8 graph selected for the sampled traffic, also
  with 8 x 12.5 GB/s ports and independent shortest-path routing;
* ``mixnet_6_plus_switch``: a traffic-selected degree-6 graph with 6 x
  12.5 GB/s graph ports and one 25 GB/s switch port.  Neighbours use the
  graph directly; every other pair uses the switch, never a graph relay.

The optimizer is a multi-start degree-preserving edge-swap search.  It
maximizes bidirectional logical traffic placed on direct graph edges.  It is
therefore a reproducible traffic-specialized heuristic, rather than a claim
of a globally optimal b-matching.

``--skew-exponents`` applies p_i -> p_i**s / sum(p_i**s) to each row of the
measured expert distribution: s=0 is uniform, s=1 is the measured file
distribution, and s>1 adds skew while preserving each row's ranking.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import networkx as nx
import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_DISTRIBUTION = (
    REPO / "extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
)
DEFAULT_EXPANDER = (
    REPO
    / "oric/expander_switch_graph/expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621"
    / "connected_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
)

GRAPH_PORT_GBPS = 12.5
SWITCH_BASELINE_GBPS = 100.0
MIXNET_SWITCH_GBPS = 25.0


def canonical_edge(left: int, right: int) -> Tuple[int, int]:
    return (left, right) if left < right else (right, left)


def parse_float_list(value: str) -> Tuple[float, ...]:
    result = tuple(float(part) for part in value.split(",") if part.strip())
    if not result or any(part < 0 for part in result):
        raise argparse.ArgumentTypeError("expected one or more non-negative comma-separated values")
    return result


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_file_distribution(path: Path, experts: int) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("num_experts", -1)) != experts:
        raise ValueError(f"{path} has {payload.get('num_experts')} experts; expected {experts}")
    matrices = payload.get("traffic_matrices", {})
    raw = matrices.get("all_iterations")
    if raw is None:
        per_iteration = [
            np.asarray(value, dtype=np.float64)
            for key, value in matrices.items()
            if key.startswith("iteration_")
        ]
        if not per_iteration:
            raise ValueError(f"{path} does not contain an expert traffic matrix")
        matrix = np.mean(per_iteration, axis=0)
    else:
        matrix = np.asarray(raw, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != experts:
        raise ValueError(f"expected a N x {experts} matrix in {path}, got {matrix.shape}")
    row_sums = matrix.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError(f"{path} contains an empty source row")
    return matrix / row_sums


def skew_row(probabilities: np.ndarray, exponent: float) -> np.ndarray:
    if exponent == 0:
        return np.full(probabilities.size, 1.0 / probabilities.size)
    result = np.power(probabilities, exponent)
    total = result.sum()
    if total <= 0:
        raise ValueError("skew transformation produced an empty distribution")
    return result / total


def sample_endpoint_traffic(
    distribution: np.ndarray,
    nodes: int,
    experts: int,
    top_k: int,
    tokens_per_rank: int,
    skew_exponent: float,
    seed: int,
    placement_seed: int | None = None,
) -> np.ndarray:
    """Sample the same K-distinct-expert token semantics as the microbench.

    The file's expert columns are shuffled once per sampled layer, matching
    ``gen_microbench_generalized.py``.  The returned matrix contains remote
    logical token copies, before multiplying by hidden-state bytes.
    """
    if experts % nodes:
        raise ValueError("experts must be divisible by node count")
    if top_k > experts:
        raise ValueError("top-k cannot exceed expert count")
    # Keep the expert placement separately controllable from token sampling.
    # This lets a study deliberately decorrelate an expert-level workload from
    # the four-experts-per-GPU grouping without changing the sampled tokens.
    rng = np.random.default_rng(seed)
    # Preserve the historical seed-only stream exactly when no independent
    # placement is requested.
    permutation = (
        rng.permutation(experts)
        if placement_seed is None
        else np.random.default_rng(placement_seed).permutation(experts)
    )
    expert_to_node = np.repeat(np.arange(nodes), experts // nodes)
    traffic = np.zeros((nodes, nodes), dtype=np.int64)

    for source in range(nodes):
        base = distribution[source % distribution.shape[0]][permutation]
        probabilities = skew_row(base, skew_exponent)
        # Top-K Gumbel-Max samples K distinct experts without replacement.
        gumbel = -np.log(-np.log(rng.uniform(1e-30, 1.0, size=(tokens_per_rank, experts))))
        scores = np.log(probabilities + 1e-30)[None, :] + gumbel
        picked_experts = np.argpartition(-scores, top_k - 1, axis=1)[:, :top_k]
        destinations = expert_to_node[picked_experts]
        for token_destinations in destinations:
            for destination in np.unique(token_destinations):
                if int(destination) != source:
                    traffic[source, int(destination)] += 1
    return traffic


def graph_from_adjacency(path: Path, nodes: int, degree: int) -> nx.Graph:
    payload = json.loads(path.read_text(encoding="utf-8"))
    adjacency = payload.get("adjacency")
    if adjacency is None or len(adjacency) != nodes:
        raise ValueError(f"{path} is not a {nodes}-node adjacency graph")
    graph = nx.Graph()
    graph.add_nodes_from(range(nodes))
    for node, neighbours in enumerate(adjacency):
        graph.add_edges_from((node, int(neighbour)) for neighbour in neighbours)
    if set(dict(graph.degree()).values()) != {degree}:
        raise ValueError(f"{path} is not degree {degree}")
    if not nx.is_connected(graph):
        raise ValueError(f"{path} is disconnected")
    return graph


def direct_score(graph: nx.Graph, traffic: np.ndarray) -> float:
    return float(sum(traffic[left, right] + traffic[right, left] for left, right in graph.edges()))


def random_regular_connected(nodes: int, degree: int, seed: int) -> nx.Graph:
    for offset in range(100):
        graph = nx.random_regular_graph(degree, nodes, seed=seed + offset)
        if nx.is_connected(graph):
            return graph
    raise RuntimeError(f"could not generate a connected {nodes}-node degree-{degree} graph")


def optimize_direct_graph(
    traffic: np.ndarray,
    degree: int,
    seed: int,
    iterations: int,
    restarts: int,
    initial_graph: nx.Graph | None = None,
) -> nx.Graph:
    """Return the strongest degree-regular graph found by edge-swap search."""
    nodes = traffic.shape[0]
    total = float(traffic.sum())
    if total <= 0:
        raise ValueError("traffic has no remote bytes")
    rng = np.random.default_rng(seed)
    best: nx.Graph | None = None
    best_score = -1.0

    candidates: List[nx.Graph] = []
    if initial_graph is not None:
        candidates.append(initial_graph.copy())
    candidates.extend(
        random_regular_connected(nodes, degree, seed + 10_000 * restart)
        for restart in range(restarts)
    )

    for restart, graph in enumerate(candidates):
        score = direct_score(graph, traffic)
        restart_best = score
        if score > best_score:
            best, best_score = graph.copy(), score
        edges = {canonical_edge(int(left), int(right)) for left, right in graph.edges()}
        edge_list = list(edges)
        for step in range(iterations):
            first_index, second_index = rng.choice(len(edge_list), size=2, replace=False)
            a, b = edge_list[int(first_index)]
            c, d = edge_list[int(second_index)]
            if len({a, b, c, d}) != 4:
                continue
            candidates_swap = [(a, c, b, d), (a, d, b, c)]
            rng.shuffle(candidates_swap)
            chosen = None
            for left, right, other_left, other_right in candidates_swap:
                new_one = canonical_edge(left, right)
                new_two = canonical_edge(other_left, other_right)
                if new_one == new_two or new_one in edges or new_two in edges:
                    continue
                delta = (
                    traffic[new_one[0], new_one[1]] + traffic[new_one[1], new_one[0]]
                    + traffic[new_two[0], new_two[1]] + traffic[new_two[1], new_two[0]]
                    - traffic[a, b] - traffic[b, a] - traffic[c, d] - traffic[d, c]
                )
                chosen = (new_one, new_two, float(delta))
                break
            if chosen is None:
                continue
            new_one, new_two, delta = chosen
            # A short annealing phase avoids poor degree-preserving local optima;
            # later steps only admit increasingly small downhill moves.
            progress = step / max(iterations - 1, 1)
            temperature = 0.02 * (1.0 - progress) ** 2 + 1e-5
            if delta < 0 and rng.random() >= math.exp((delta / total) / temperature):
                continue
            graph.remove_edge(a, b)
            graph.remove_edge(c, d)
            graph.add_edge(*new_one)
            graph.add_edge(*new_two)
            if not nx.is_connected(graph):
                graph.remove_edge(*new_one)
                graph.remove_edge(*new_two)
                graph.add_edge(a, b)
                graph.add_edge(c, d)
                continue
            edges.remove((a, b))
            edges.remove((c, d))
            edges.add(new_one)
            edges.add(new_two)
            edge_list = list(edges)
            score += delta
            if score > best_score:
                best, best_score = graph.copy(), score
            restart_best = max(restart_best, score)
        print(
            f"[optimizer] degree={degree} restart={restart} direct_fraction={restart_best / total:.5f}",
            flush=True,
        )
    assert best is not None
    return best


def _undirected_demand(traffic: np.ndarray, left: int, right: int) -> float:
    return float(traffic[left, right] + traffic[right, left])


def _direct_pair_priority(traffic: np.ndarray, left: int, right: int) -> float:
    """Priority for one full-duplex direct link.

    Hybrid completion is limited by a directed switch port.  A physical graph
    link carries both directions, so score the pair by its more-loaded matrix
    direction rather than by the bidirectional sum.  This makes the largest
    actual switch flows receive direct links first.
    """
    return float(max(traffic[left, right], traffic[right, left]))


def mixnet_bottleneck_graph(traffic: np.ndarray, degree: int, seed: int = 0) -> nx.Graph:
    """Allocate direct ports to pairs in descending directional demand.

    This is the hybrid's intended policy: inspect all physical pairs from the
    largest directed matrix entry to the smallest and directly connect a pair
    whenever each endpoint still has a free graph port. It prioritizes the
    switch bottleneck rather than maximizing aggregate covered bytes, so a
    heavy pair is never displaced merely to make every node's graph degree
    exactly ``degree``. Some ports can remain unused when the only nodes with
    spare ports are already paired; that is preferable to replacing a selected
    heavy direct pair.

    The ASTRA specialization permits at most one fixed-bandwidth direct link
    per GPU pair. ``seed`` remains only for call-site compatibility.
    """
    nodes = traffic.shape[0]
    if degree >= nodes or (nodes * degree) % 2:
        raise ValueError(f"cannot build a {degree}-regular graph on {nodes} nodes")
    pairs = [(left, right) for left in range(nodes) for right in range(left + 1, nodes)]
    graph = nx.Graph()
    graph.add_nodes_from(range(nodes))
    for _demand, left, right in sorted(
        ((_direct_pair_priority(traffic, left, right), left, right) for left, right in pairs),
        reverse=True,
    ):
        if graph.degree(left) < degree and graph.degree(right) < degree:
            graph.add_edge(left, right)
    if max(dict(graph.degree()).values(), default=0) > degree:
        raise RuntimeError("hybrid direct-port allocation exceeded a node's graph-port budget")
    return graph


def noopt_ordered_shortest_paths(
    graph: nx.Graph, source: int, destination: int, max_hops: int = 3,
) -> List[List[int]]:
    """Mirror the generator's shortest-path enumeration and first-hop order."""
    frontier: List[List[int]] = [[source]]
    shortest: List[List[int]] = []
    for _depth in range(max_hops):
        next_frontier: List[List[int]] = []
        for path in frontier:
            for neighbour in sorted(graph.neighbors(path[-1])):
                if neighbour in path:
                    continue
                candidate = path + [neighbour]
                if neighbour == destination:
                    shortest.append(candidate)
                else:
                    next_frontier.append(candidate)
        if shortest:
            break
        frontier = next_frontier
    if not shortest:
        return []
    by_first_hop: Dict[int, List[List[int]]] = {}
    for path in sorted(shortest):
        by_first_hop.setdefault(path[1], []).append(path)
    ordered: List[List[int]] = []
    offset = 0
    while True:
        added = False
        for first_hop in sorted(by_first_hop):
            paths = by_first_hop[first_hop]
            if offset < len(paths):
                ordered.append(paths[offset])
                added = True
        if not added:
            return ordered
        offset += 1


def generator_noopt_link_loads(
    graph: nx.Graph, traffic: np.ndarray, max_hops: int = 3,
) -> Tuple[np.ndarray, float]:
    """Reproduce the generator's ``regular_generalized`` byte matrix.

    For a fixed ``(source, destination)`` the trace generator round-robins
    successive token copies over its ordered set of all shortest paths.  The
    aggregate endpoint count is sufficient to recreate that exact directed
    link matrix; no token-level state from another destination affects it.
    ``unrouted`` is nonzero only when a candidate graph exceeds the generator's
    ``--max-hop-depth``.
    """
    loads = np.zeros_like(traffic, dtype=np.float64)
    unrouted = 0.0
    for source in range(traffic.shape[0]):
        for destination in range(traffic.shape[1]):
            amount = float(traffic[source, destination])
            if source == destination or amount == 0:
                continue
            paths = noopt_ordered_shortest_paths(graph, source, destination, max_hops)
            if not paths:
                unrouted += amount
                continue
            whole, remainder = divmod(int(amount), len(paths))
            for index, path in enumerate(paths):
                copies = whole + (1 if index < remainder else 0)
                for left, right in zip(path, path[1:]):
                    loads[left, right] += copies
    return loads, unrouted


def routed_load_objective(graph: nx.Graph, traffic: np.ndarray) -> Tuple[float, float, float]:
    """Minimize the exact generated no-opt link matrix's bottleneck first."""
    loads, unrouted = generator_noopt_link_loads(graph, traffic)
    if unrouted:
        return (float("inf"), float("inf"), float("inf"))
    active = loads[loads > 0]
    if not active.size:
        return (0.0, 0.0, 0.0)
    return (float(active.max()), float(active.sum()), float(np.square(active).sum()))


def optimize_routed_load_graph(
    traffic: np.ndarray,
    seed: int,
    iterations: int,
    initial_graph: nx.Graph,
) -> nx.Graph:
    """Improve an initial graph using the load created by its naive routing.

    Unlike ``optimize_direct_graph``, every accepted edge swap is scored after
    routing the *entire* traffic matrix on the candidate graph.  This is the
    required objective for the non-hybrid experiment, where all non-neighbour
    demand really traverses graph links.
    """
    rng = np.random.default_rng(seed)
    graph = initial_graph.copy()
    current = routed_load_objective(graph, traffic)
    best = graph.copy()
    best_objective = current
    for _step in range(iterations):
        edges = list(graph.edges())
        first_index, second_index = rng.choice(len(edges), size=2, replace=False)
        a, b = canonical_edge(*edges[int(first_index)])
        c, d = canonical_edge(*edges[int(second_index)])
        if len({a, b, c, d}) != 4:
            continue
        candidates = ((a, c, b, d), (a, d, b, c))
        chosen_graph = None
        chosen_objective = None
        for left, right, other_left, other_right in candidates:
            first_new, second_new = canonical_edge(left, right), canonical_edge(other_left, other_right)
            if first_new == second_new or graph.has_edge(*first_new) or graph.has_edge(*second_new):
                continue
            candidate = graph.copy()
            candidate.remove_edge(a, b)
            candidate.remove_edge(c, d)
            candidate.add_edge(*first_new)
            candidate.add_edge(*second_new)
            if not nx.is_connected(candidate):
                continue
            objective = routed_load_objective(candidate, traffic)
            if chosen_objective is None or objective < chosen_objective:
                chosen_graph, chosen_objective = candidate, objective
        if chosen_graph is not None and chosen_objective < current:
            graph, current = chosen_graph, chosen_objective
            if current < best_objective:
                best, best_objective = graph.copy(), current
    print(
        f"[routed-load optimizer] max_link_tokens={best_objective[0]:.0f} "
        f"wire_tokens={best_objective[1]:.0f}",
        flush=True,
    )
    return best


def lexicographic_shortest_path(graph: nx.Graph, source: int, destination: int) -> List[int]:
    """A deterministic, intentionally naive shortest path selection."""
    parents: Dict[int, int | None] = {source: None}
    queue: deque[int] = deque([source])
    while queue:
        node = queue.popleft()
        if node == destination:
            break
        for neighbour in sorted(graph.neighbors(node)):
            if neighbour not in parents:
                parents[neighbour] = node
                queue.append(neighbour)
    if destination not in parents:
        raise ValueError(f"no path from {source} to {destination}")
    path: List[int] = []
    current: int | None = destination
    while current is not None:
        path.append(current)
        current = parents[current]
    return list(reversed(path))


def ms_for_bytes(byte_count: float, gbps: float) -> float:
    return byte_count / (gbps * 1e6)


def graph_metrics(graph: nx.Graph, traffic_bytes: np.ndarray, label: str) -> Dict[str, object]:
    loads: Dict[Tuple[int, int], float] = {}
    direct_bytes = 0.0
    physical_bytes = 0.0
    for source in range(traffic_bytes.shape[0]):
        for destination in range(traffic_bytes.shape[1]):
            amount = float(traffic_bytes[source, destination])
            if source == destination or amount == 0:
                continue
            path = lexicographic_shortest_path(graph, source, destination)
            if len(path) == 2:
                direct_bytes += amount
            physical_bytes += amount * (len(path) - 1)
            for left, right in zip(path, path[1:]):
                loads[(left, right)] = loads.get((left, right), 0.0) + amount
    max_load = max(loads.values(), default=0.0)
    total = float(traffic_bytes.sum())
    return {
        "topology": label,
        "degree": int(next(iter(dict(graph.degree()).values()))),
        "routing": "independent deterministic shortest path",
        "direct_fraction": direct_bytes / total if total else 0.0,
        "physical_byte_tax": physical_bytes / total if total else 0.0,
        "max_graph_link_bytes": max_load,
        "graph_bottleneck_ms": ms_for_bytes(max_load, GRAPH_PORT_GBPS),
        "bottleneck_ms": ms_for_bytes(max_load, GRAPH_PORT_GBPS),
        "switch_port_bytes": 0.0,
    }


def mixnet_metrics(graph: nx.Graph, traffic_bytes: np.ndarray) -> Dict[str, object]:
    graph_loads: Dict[Tuple[int, int], float] = {}
    switch_send = np.zeros(traffic_bytes.shape[0], dtype=np.float64)
    switch_recv = np.zeros(traffic_bytes.shape[0], dtype=np.float64)
    direct_bytes = 0.0
    for source in range(traffic_bytes.shape[0]):
        for destination in range(traffic_bytes.shape[1]):
            amount = float(traffic_bytes[source, destination])
            if source == destination or amount == 0:
                continue
            if graph.has_edge(source, destination):
                graph_loads[(source, destination)] = graph_loads.get((source, destination), 0.0) + amount
                direct_bytes += amount
            else:
                switch_send[source] += amount
                switch_recv[destination] += amount
    graph_max = max(graph_loads.values(), default=0.0)
    switch_max = float(max(switch_send.max(initial=0.0), switch_recv.max(initial=0.0)))
    graph_ms = ms_for_bytes(graph_max, GRAPH_PORT_GBPS)
    switch_ms = ms_for_bytes(switch_max, MIXNET_SWITCH_GBPS)
    total = float(traffic_bytes.sum())
    return {
        "topology": "mixnet_6_plus_switch",
        "degree": int(next(iter(dict(graph.degree()).values()))),
        "routing": "direct graph neighbour else switch",
        "direct_fraction": direct_bytes / total if total else 0.0,
        "physical_byte_tax": 1.0,
        "max_graph_link_bytes": graph_max,
        "graph_bottleneck_ms": graph_ms,
        "switch_port_bytes": switch_max,
        "switch_bottleneck_ms": switch_ms,
        "bottleneck_ms": max(graph_ms, switch_ms),
    }


def switch_metrics(traffic_bytes: np.ndarray) -> Dict[str, object]:
    outbound = traffic_bytes.sum(axis=1)
    inbound = traffic_bytes.sum(axis=0)
    bottleneck_bytes = float(max(outbound.max(initial=0.0), inbound.max(initial=0.0)))
    return {
        "topology": "switch_100Gbps",
        "degree": 0,
        "routing": "flat shared switch",
        "direct_fraction": 1.0,
        "physical_byte_tax": 1.0,
        "max_graph_link_bytes": 0.0,
        "graph_bottleneck_ms": 0.0,
        "switch_port_bytes": bottleneck_bytes,
        "switch_bottleneck_ms": ms_for_bytes(bottleneck_bytes, SWITCH_BASELINE_GBPS),
        "bottleneck_ms": ms_for_bytes(bottleneck_bytes, SWITCH_BASELINE_GBPS),
    }


def graph_payload(graph: nx.Graph, metadata: Dict[str, object]) -> Dict[str, object]:
    return {
        "adjacency": [sorted(int(neighbour) for neighbour in graph.neighbors(node)) for node in graph.nodes()],
        "metadata": metadata,
    }


def run(args: argparse.Namespace) -> None:
    output = args.output_dir
    distribution = load_file_distribution(args.distribution_file, args.experts)
    expander = graph_from_adjacency(args.expander_graph, args.nodes, degree=8)
    rows: List[Dict[str, object]] = []
    threshold: Dict[str, float | None] = {"optimized_8": None, "mixnet_6_plus_switch": None}

    for index, exponent in enumerate(args.skew_exponents):
        print(f"[traffic] skew_exponent={exponent:g}", flush=True)
        traffic_tokens = sample_endpoint_traffic(
            distribution, args.nodes, args.experts, args.top_k,
            args.tokens_per_rank, exponent, args.seed,
        )
        traffic_bytes = traffic_tokens.astype(np.float64) * args.hidden_size * args.bytes_per_value
        optimized_8 = optimize_routed_load_graph(
            traffic_tokens, args.seed + index * 1009, args.optimizer_iterations, expander,
        )
        optimized_6 = mixnet_bottleneck_graph(traffic_tokens, 6, args.seed + index * 1009 + 503)
        graph_dir = output / "graphs"
        suffix = f"skew_{exponent:g}".replace(".", "p")
        write_json(
            graph_dir / f"optimized_8_{suffix}.json",
            graph_payload(optimized_8, {
                "nodes": args.nodes, "degree": 8, "skew_exponent": exponent,
                "objective": "minimize naive routed-link bottleneck, then wire bytes",
                "direct_fraction": direct_score(optimized_8, traffic_tokens) / float(traffic_tokens.sum()),
            }),
        )
        write_json(
            graph_dir / f"mixnet_6_{suffix}.json",
            graph_payload(optimized_6, {
                "nodes": args.nodes, "degree": 6, "switch_port_gbps": MIXNET_SWITCH_GBPS,
                "skew_exponent": exponent,
                "routing": "direct graph neighbour else switch",
                "objective": "descending directed-demand greedy selection, at most six graph ports per node",
                "direct_fraction": direct_score(optimized_6, traffic_tokens) / float(traffic_tokens.sum()),
            }),
        )
        metrics = [
            switch_metrics(traffic_bytes),
            graph_metrics(expander, traffic_bytes, "expander_8"),
            graph_metrics(optimized_8, traffic_bytes, "optimized_8"),
            mixnet_metrics(optimized_6, traffic_bytes),
        ]
        switch_ms = float(metrics[0]["bottleneck_ms"])
        for metric in metrics:
            name = str(metric["topology"])
            ratio = float(metric["bottleneck_ms"]) / switch_ms if switch_ms else math.inf
            row = {
                "skew_exponent": exponent,
                "topology": name,
                "routing": metric["routing"],
                "degree": metric["degree"],
                "traffic_bytes": int(traffic_bytes.sum()),
                "direct_fraction": float(metric["direct_fraction"]),
                "physical_byte_tax": float(metric["physical_byte_tax"]),
                "max_graph_link_bytes": int(metric["max_graph_link_bytes"]),
                "switch_port_bytes": int(metric["switch_port_bytes"]),
                "graph_bottleneck_ms": float(metric["graph_bottleneck_ms"]),
                "switch_bottleneck_ms": float(metric.get("switch_bottleneck_ms", 0.0)),
                "bottleneck_ms": float(metric["bottleneck_ms"]),
                "bottleneck_vs_switch": ratio,
            }
            rows.append(row)
            if name in threshold and threshold[name] is None and ratio <= args.well_within:
                threshold[name] = exponent
        print(
            "[result] " + " ".join(
                f"{item['topology']}={item['bottleneck_ms']:.4f}ms "
                f"({item['bottleneck_ms'] / switch_ms:.3f}x switch)"
                for item in metrics
            ),
            flush=True,
        )

    write_csv(output / "results.csv", rows)
    summary = {
        "configuration": {
            "nodes": args.nodes,
            "experts": args.experts,
            "top_k": args.top_k,
            "tokens_per_rank": args.tokens_per_rank,
            "hidden_size": args.hidden_size,
            "bytes_per_value": args.bytes_per_value,
            "skew_exponents": list(args.skew_exponents),
            "graph_port_gbps": GRAPH_PORT_GBPS,
            "switch_baseline_port_gbps": SWITCH_BASELINE_GBPS,
            "mixnet_switch_port_gbps": MIXNET_SWITCH_GBPS,
            "well_within_switch": args.well_within,
            "optimizer_iterations": args.optimizer_iterations,
            "optimizer_restarts": args.optimizer_restarts,
        },
        "first_skew_within_target": threshold,
        "rows": rows,
    }
    write_json(output / "summary.json", summary)
    print(f"wrote {output / 'results.csv'}", flush=True)
    for topology, exponent in threshold.items():
        rendered = "not reached" if exponent is None else f"skew exponent {exponent:g}"
        print(f"[threshold] {topology}: {rendered} (<= {args.well_within:.3f}x switch)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distribution-file", type=Path, default=DEFAULT_DISTRIBUTION)
    parser.add_argument("--expander-graph", type=Path, default=DEFAULT_EXPANDER)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens-per-rank", type=int, default=5120)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--bytes-per-value", type=int, default=2)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0xDEADBEEF)
    parser.add_argument(
        "--skew-exponents", type=parse_float_list,
        default=parse_float_list("0,0.25,0.5,0.75,1,1.5,2,3,4,6,8,12,16,32,64,128"),
        help="comma-separated p^s skew sweep: 0=uniform, 1=file distribution, >1=added skew",
    )
    parser.add_argument("--optimizer-iterations", type=int, default=20_000)
    parser.add_argument("--optimizer-restarts", type=int, default=4)
    parser.add_argument(
        "--well-within", type=float, default=1.05,
        help="report the first skew whose bottleneck is at most this multiple of the switch",
    )
    args = parser.parse_args()
    if args.nodes != 16:
        parser.error("this initial MixNet comparison is intentionally fixed to 16 nodes")
    if args.experts <= 0 or args.top_k <= 0 or args.tokens_per_rank <= 0:
        parser.error("experts, top-k, and tokens-per-rank must be positive")
    if args.optimizer_iterations <= 0 or args.optimizer_restarts <= 0:
        parser.error("optimizer iterations and restarts must be positive")
    if args.well_within <= 0:
        parser.error("--well-within must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
