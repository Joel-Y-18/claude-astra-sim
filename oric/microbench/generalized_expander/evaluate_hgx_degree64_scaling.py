#!/usr/bin/env python3
"""Estimate byte tax for degree-64 graphs of 8-GPU HGX supernodes.

The evaluator is intentionally external-byte focused. Each logical token send
is one byte unit on a switch and one unit per traversed direct-connect edge.
Traffic is sampled at expert granularity with 32 experts per HGX node, matching
four experts per GPU and eight GPUs per HGX server.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import networkx as nx
import numpy as np


POLICY_ROUND_ROBIN = "complete-path interleaved round-robin"
POLICY_LOOKAHEAD = "newly-enabled-one-hop look-ahead"


def load_graph(path: Path, node_count: int, degree: int) -> Tuple[nx.Graph, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    adjacency = payload["adjacency"]
    if len(adjacency) != node_count:
        raise RuntimeError(f"{path} has {len(adjacency)} nodes, expected {node_count}")
    graph = nx.Graph()
    graph.add_nodes_from(range(node_count))
    for node, neighbors in enumerate(adjacency):
        graph.add_edges_from((node, int(neighbor)) for neighbor in neighbors)
    degrees = set(dict(graph.degree()).values())
    if degrees != {degree}:
        raise RuntimeError(f"{path} has degrees {sorted(degrees)}, expected {degree}")
    if not nx.is_connected(graph):
        raise RuntimeError(f"{path} is disconnected")
    return graph, payload


def iter_bits(mask: int) -> Iterable[int]:
    while mask:
        least = mask & -mask
        yield least.bit_length() - 1
        mask ^= least


def choose_cyclic(counters: Dict[Tuple[object, ...], int],
                  key: Tuple[object, ...], choices: Sequence):
    index = counters[key] % len(choices)
    counters[key] += 1
    return choices[index]


def graph_masks(graph: nx.Graph) -> Tuple[List[set[int]], List[int], List[int]]:
    node_count = graph.number_of_nodes()
    adjacency = [set(int(neighbor) for neighbor in graph.neighbors(node))
                 for node in range(node_count)]
    neighbor_masks = [sum(1 << neighbor for neighbor in neighbors)
                      for neighbors in adjacency]
    within_two_masks: List[int] = []
    for node in range(node_count):
        mask = (1 << node) | neighbor_masks[node]
        for neighbor in adjacency[node]:
            mask |= neighbor_masks[neighbor]
        within_two_masks.append(mask)
    return adjacency, neighbor_masks, within_two_masks


def topology_metrics(neighbor_masks: Sequence[int],
                     within_two_masks: Sequence[int]) -> dict[str, float | int]:
    node_count = len(neighbor_masks)
    all_nodes = (1 << node_count) - 1
    distance_one = sum(mask.bit_count() for mask in neighbor_masks)
    distance_two = 0
    diameter = 2
    for node in range(node_count):
        self_mask = 1 << node
        distance_two += (
            within_two_masks[node] & ~neighbor_masks[node] & ~self_mask
        ).bit_count()
        if within_two_masks[node] != all_nodes:
            diameter = 3
            within_three = within_two_masks[node]
            for nearby in iter_bits(within_two_masks[node]):
                within_three |= neighbor_masks[nearby]
            if within_three != all_nodes:
                raise RuntimeError("degree-64 graph has diameter greater than three")
    ordered_pairs = node_count * (node_count - 1)
    distance_three = ordered_pairs - distance_one - distance_two
    return {
        "diameter": diameter,
        "pair_fraction_one_hop": distance_one / ordered_pairs,
        "pair_fraction_two_hops": distance_two / ordered_pairs,
        "pair_fraction_three_hops": distance_three / ordered_pairs,
    }


def sample_workload(
    node_count: int,
    source_count: int,
    tokens_per_source: int,
    top_k: int,
    experts_per_node: int,
    seed: int,
) -> Dict[int, List[set[int]]]:
    rng = np.random.default_rng(seed ^ node_count ^ (top_k << 20))
    sources = sorted(int(source) for source in rng.choice(
        node_count, size=min(source_count, node_count), replace=False
    ))
    expert_count = node_count * experts_per_node
    workload: Dict[int, List[set[int]]] = {}
    for source in sources:
        tokens: List[set[int]] = []
        for _token in range(tokens_per_source):
            picked_experts: set[int] = set()
            while len(picked_experts) < top_k:
                picked_experts.add(int(rng.integers(expert_count)))
            destinations = {expert // experts_per_node for expert in picked_experts}
            destinations.discard(source)
            tokens.append(destinations)
        workload[source] = tokens
    return workload


def holder_masks(holders: set[int], neighbor_masks: Sequence[int],
                 within_two_masks: Sequence[int]) -> Tuple[int, int, int]:
    holder_mask = 0
    one_hop = 0
    within_two = 0
    for holder in holders:
        holder_mask |= 1 << holder
        one_hop |= neighbor_masks[holder]
        within_two |= within_two_masks[holder]
    return holder_mask, one_hop, within_two


def interleave_paths_by_start(paths: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    groups: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for path in sorted(paths):
        groups[path[0]].append(path)
    ordered: List[Tuple[int, int]] = []
    offset = 0
    starts = sorted(groups)
    while True:
        progressed = False
        for start in starts:
            if offset < len(groups[start]):
                ordered.append(groups[start][offset])
                progressed = True
        if not progressed:
            return ordered
        offset += 1


def source_shortest_options(source: int, destination: int,
                            adjacency: Sequence[set[int]]) -> Tuple[int, List[Tuple[int, ...]]]:
    mids = sorted(adjacency[source] & adjacency[destination])
    if mids:
        return 2, [(source, mid, destination) for mid in mids]
    paths: List[Tuple[int, ...]] = []
    for first in sorted(adjacency[source]):
        for second in sorted(adjacency[first] & adjacency[destination]):
            paths.append((source, first, second, destination))
    return (3, paths) if paths else (0, [])


def route_token_round_robin(
    source: int,
    destinations: set[int],
    adjacency: Sequence[set[int]],
    counters: Dict[Tuple[object, ...], int],
    relay_choice_counts: Dict[int, int],
) -> Tuple[int, Dict[str, int]]:
    reached = set(destinations & adjacency[source])
    remaining = set(destinations - reached)
    scenarios: Dict[str, int] = defaultdict(int)
    scenarios["direct"] += len(reached)
    physical_hops = len(reached)

    while remaining:
        best_destination = None
        best_relays: List[int] = []
        for destination in sorted(remaining):
            relays = sorted(reached & adjacency[destination])
            if relays and (best_destination is None or len(relays) > len(best_relays)):
                best_destination = destination
                best_relays = relays
        if best_destination is not None:
            relay_choice_counts[len(best_relays)] += 1
            reached.add(best_destination)
            remaining.remove(best_destination)
            physical_hops += 1
            scenarios["one_hop_relay"] += 1
            continue

        best_destination = None
        best_paths: List[Tuple[int, int]] = []
        for destination in sorted(remaining):
            paths = [
                (start, middle)
                for start in sorted(reached)
                for middle in sorted(adjacency[start] & adjacency[destination])
            ]
            if paths and (best_destination is None or len(paths) > len(best_paths)):
                best_destination = destination
                best_paths = paths
        if best_destination is not None:
            relay_choice_counts[0] += 1
            ordered = interleave_paths_by_start(best_paths)
            start, middle = choose_cyclic(
                counters, ("free_two_hop", source, best_destination), ordered
            )
            reached.update((middle, best_destination))
            remaining.remove(best_destination)
            physical_hops += 2
            scenarios["two_hop_relay"] += 1
            continue

        options: List[Tuple[int, int, int, List[Tuple[int, ...]]]] = []
        for destination in sorted(remaining):
            hops, paths = source_shortest_options(source, destination, adjacency)
            if paths:
                options.append((hops, -len(paths), destination, paths))
        if not options:
            raise RuntimeError("connected degree-64 graph produced an unresolved destination")
        hops, _negative_path_count, destination, paths = min(options)
        relay_choice_counts[0] += 1
        path = choose_cyclic(counters, ("source_path", source, destination, hops), paths)
        reached.update(path[1:])
        remaining.remove(destination)
        physical_hops += hops
        scenarios[f"source_{hops}_hop"] += 1
    return physical_hops, scenarios


def route_token_lookahead(
    source: int,
    destinations: set[int],
    adjacency: Sequence[set[int]],
    neighbor_masks: Sequence[int],
    within_two_masks: Sequence[int],
    counters: Dict[Tuple[object, ...], int],
    relay_choice_counts: Dict[int, int],
) -> Tuple[int, Dict[str, int], int]:
    reached = set(destinations & adjacency[source])
    remaining = set(destinations - reached)
    scenarios: Dict[str, int] = defaultdict(int)
    scenarios["direct"] += len(reached)
    physical_hops = len(reached)
    candidates_scored = 0

    while remaining:
        holders = reached | {source}
        holder_mask, current_one_hop, _current_within_two = holder_masks(
            holders, neighbor_masks, within_two_masks
        )
        remaining_mask = sum(1 << destination for destination in remaining)

        one_hop_options: List[Tuple[int, int, Tuple[int, ...]]] = []
        for destination in sorted(remaining):
            relays_mask = holder_mask & neighbor_masks[destination]
            if not relays_mask:
                continue
            future_mask = remaining_mask & ~(1 << destination)
            score = (neighbor_masks[destination] & future_mask & ~current_one_hop).bit_count()
            one_hop_options.append((score, destination, tuple(iter_bits(relays_mask))))
        candidates_scored += len(one_hop_options)
        if one_hop_options:
            best_score = max(option[0] for option in one_hop_options)
            tied = [option for option in one_hop_options if option[0] == best_score]
            _score, destination, relays = choose_cyclic(
                counters, ("lookahead_one_hop", source), tied
            )
            relay_choice_counts[len(relays)] += 1
            reached.add(destination)
            remaining.remove(destination)
            physical_hops += 1
            scenarios["one_hop_relay"] += 1
            continue

        frontier_mask = 0
        for holder in holders:
            frontier_mask |= neighbor_masks[holder]
        actions: List[Tuple[int, int, int, Tuple[int, ...]]] = []
        for destination in sorted(remaining):
            future_mask = remaining_mask & ~(1 << destination)
            middle_mask = neighbor_masks[destination] & frontier_mask & ~holder_mask
            for middle in iter_bits(middle_mask):
                starts = tuple(iter_bits(holder_mask & neighbor_masks[middle]))
                score = (
                    (neighbor_masks[middle] | neighbor_masks[destination])
                    & future_mask
                    & ~current_one_hop
                ).bit_count()
                actions.append((score, destination, middle, starts))
        candidates_scored += len(actions)
        if actions:
            best_score = max(action[0] for action in actions)
            tied = [action for action in actions if action[0] == best_score]
            _score, destination, middle, starts = choose_cyclic(
                counters, ("lookahead_two_hop", source), tied
            )
            relay_choice_counts[0] += 1
            start = choose_cyclic(
                counters, ("lookahead_start", source, destination, middle, starts), starts
            )
            reached.update((middle, destination))
            remaining.remove(destination)
            physical_hops += 2
            scenarios["source_2_hop" if start == source else "two_hop_relay"] += 1
            continue

        options: List[Tuple[int, int, List[Tuple[int, ...]]]] = []
        for destination in sorted(remaining):
            hops, paths = source_shortest_options(source, destination, adjacency)
            if paths:
                options.append((hops, destination, paths))
        if not options:
            raise RuntimeError("connected degree-64 graph produced an unresolved destination")
        hops, destination, paths = min(options)
        relay_choice_counts[0] += 1
        path = choose_cyclic(counters, ("lookahead_source", source, destination, hops), paths)
        reached.update(path[1:])
        remaining.remove(destination)
        physical_hops += hops
        scenarios[f"source_{hops}_hop"] += 1
    return physical_hops, scenarios, candidates_scored


def evaluate_graph(
    graph: nx.Graph,
    workload: Dict[int, List[set[int]]],
    policy: str,
) -> dict[str, float | int | dict[str, int]]:
    adjacency, neighbor_masks, within_two_masks = graph_masks(graph)
    counters: Dict[Tuple[object, ...], int] = defaultdict(int)
    switch_hops = 0
    physical_hops = 0
    unoptimized_hops = 0
    candidates_scored = 0
    scenario_counts: Dict[str, int] = defaultdict(int)
    relay_choice_counts: Dict[int, int] = defaultdict(int)

    for source, tokens in workload.items():
        for destinations in tokens:
            switch_hops += len(destinations)
            for destination in destinations:
                if destination in adjacency[source]:
                    unoptimized_hops += 1
                elif within_two_masks[source] & (1 << destination):
                    unoptimized_hops += 2
                else:
                    unoptimized_hops += 3
            if policy == POLICY_ROUND_ROBIN:
                hops, scenarios = route_token_round_robin(
                    source, destinations, adjacency, counters, relay_choice_counts
                )
            elif policy == POLICY_LOOKAHEAD:
                hops, scenarios, scored = route_token_lookahead(
                    source, destinations, adjacency, neighbor_masks,
                    within_two_masks, counters, relay_choice_counts,
                )
                candidates_scored += scored
            else:
                raise ValueError(policy)
            physical_hops += hops
            for scenario, count in scenarios.items():
                scenario_counts[scenario] += count

    token_count = sum(len(tokens) for tokens in workload.values())
    return {
        "switch_hops": switch_hops,
        "physical_hops": physical_hops,
        "unoptimized_hops": unoptimized_hops,
        "byte_tax": physical_hops / switch_hops,
        "unoptimized_byte_tax": unoptimized_hops / switch_hops,
        "excess_bytes_percent": 100.0 * (physical_hops / switch_hops - 1.0),
        "candidates_scored_per_token": candidates_scored / token_count,
        "scenario_counts": dict(scenario_counts),
        "relay_choice_counts": dict(relay_choice_counts),
    }


def write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-counts", type=int, nargs="+",
                        default=[128, 256, 512, 1024, 2048])
    parser.add_argument("--degree", type=int, default=64)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--experts-per-gpu", type=int, default=4)
    parser.add_argument("--top-k", type=int, nargs="+", default=[8, 10])
    parser.add_argument("--graph-seeds", type=int, nargs="+", default=[64001, 64002, 64003])
    parser.add_argument("--traffic-seed", type=int, default=0xDEADBEEF)
    parser.add_argument("--tokens-per-source", type=int, nargs="+", default=[64])
    parser.add_argument("--max-sources", type=int, default=128)
    parser.add_argument(
        "--graph-dir",
        type=Path,
        default=None,
        help=(
            "Load optimized_<nodes>n_<degree>d_seed<seed>.json files instead "
            "of generating random regular graphs."
        ),
    )
    parser.add_argument(
        "--output-prefix",
        default="oric/microbench/generalized_expander/results/hgx_degree64_scaling",
    )
    args = parser.parse_args()

    experts_per_node = args.gpus_per_node * args.experts_per_gpu
    detailed_rows: List[dict] = []
    topology_rows: List[dict] = []

    for node_count in args.node_counts:
        graphs: List[Tuple[int, nx.Graph, dict]] = []
        for graph_seed in args.graph_seeds:
            if args.graph_dir is None:
                graph = nx.random_regular_graph(args.degree, node_count, seed=graph_seed)
                graph_metadata = {
                    "topology_kind": "random regular graph",
                    "topology_path": "",
                }
            else:
                graph_path = (
                    args.graph_dir
                    / f"optimized_{node_count}n_{args.degree}d_seed{graph_seed}.json"
                )
                graph, stored_metadata = load_graph(
                    graph_path, node_count=node_count, degree=args.degree
                )
                graph_metadata = {
                    "topology_kind": "optimized graph",
                    "topology_path": str(graph_path),
                    "stored_diameter": stored_metadata.get("diameter", ""),
                    "stored_spectral_gap": stored_metadata.get("spectral_gap", ""),
                    "stored_three_hop_pair_count": stored_metadata.get(
                        "three_hop_pair_count", ""
                    ),
                }
            graphs.append((graph_seed, graph, graph_metadata))
            adjacency, neighbor_masks, within_two_masks = graph_masks(graph)
            metrics = topology_metrics(neighbor_masks, within_two_masks)
            topology_rows.append({
                "node_count": node_count,
                "gpu_count": node_count * args.gpus_per_node,
                "degree": args.degree,
                "graph_seed": graph_seed,
                "relay_richness_degree_squared_divided_by_nodes": args.degree ** 2 / node_count,
                **graph_metadata,
                **metrics,
            })

        # Materialize only one traffic workload at a time. Dense inference
        # workloads contain hundreds of thousands of small destination sets;
        # retaining every requested token count simultaneously wastes memory
        # without changing any deterministic samples or routing decisions.
        for tokens_per_source in args.tokens_per_source:
            for top_k in args.top_k:
                workload = sample_workload(
                    node_count=node_count,
                    source_count=args.max_sources,
                    tokens_per_source=tokens_per_source,
                    top_k=top_k,
                    experts_per_node=experts_per_node,
                    seed=args.traffic_seed,
                )
                for graph_seed, graph, graph_metadata in graphs:
                    for policy in (POLICY_ROUND_ROBIN, POLICY_LOOKAHEAD):
                        result = evaluate_graph(graph, workload, policy)
                        scenarios = result.pop("scenario_counts")
                        relay_choices = result.pop("relay_choice_counts")
                        detailed_rows.append({
                            "node_count": node_count,
                            "gpu_count": node_count * args.gpus_per_node,
                            "degree": args.degree,
                            "tokens_per_source": tokens_per_source,
                            "top_k": top_k,
                            "graph_seed": graph_seed,
                            "policy": policy,
                            **graph_metadata,
                            **result,
                            **{f"scenario_{name}": count for name, count in scenarios.items()},
                            **{
                                f"selected_non_direct_relay_choices_{count}": occurrences
                                for count, occurrences in sorted(relay_choices.items())
                            },
                        })
                        print(
                            f"nodes={node_count} gpus={node_count * args.gpus_per_node} "
                            f"seed={graph_seed} tokens={tokens_per_source} "
                            f"top_k={top_k} policy={policy} "
                            f"byte_tax={result['byte_tax']:.6f}",
                            flush=True,
                        )

    summary_rows: List[dict] = []
    for node_count in args.node_counts:
        for tokens_per_source in args.tokens_per_source:
            for top_k in args.top_k:
                for policy in (POLICY_ROUND_ROBIN, POLICY_LOOKAHEAD):
                    selected = [
                        row for row in detailed_rows
                        if row["node_count"] == node_count
                        and row["tokens_per_source"] == tokens_per_source
                        and row["top_k"] == top_k
                        and row["policy"] == policy
                    ]
                    taxes = [float(row["byte_tax"]) for row in selected]
                    unoptimized = [float(row["unoptimized_byte_tax"]) for row in selected]
                    candidate_work = [float(row["candidates_scored_per_token"]) for row in selected]
                    summary_rows.append({
                        "node_count": node_count,
                        "gpu_count": node_count * args.gpus_per_node,
                        "degree": args.degree,
                        "relay_richness_degree_squared_divided_by_nodes": args.degree ** 2 / node_count,
                        "tokens_per_source": tokens_per_source,
                        "top_k": top_k,
                        "policy": policy,
                        "byte_tax_mean": float(np.mean(taxes)),
                        "byte_tax_min": min(taxes),
                        "byte_tax_max": max(taxes),
                        "excess_bytes_percent_mean": 100.0 * (float(np.mean(taxes)) - 1.0),
                        "unoptimized_byte_tax_mean": float(np.mean(unoptimized)),
                        "candidates_scored_per_token_mean": float(np.mean(candidate_work)),
                    })

    prefix = Path(args.output_prefix)
    write_csv(prefix.with_name(prefix.name + "_detailed.csv"), detailed_rows)
    write_csv(prefix.with_name(prefix.name + "_summary.csv"), summary_rows)
    write_csv(prefix.with_name(prefix.name + "_topologies.csv"), topology_rows)
    metadata = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    prefix.with_name(prefix.name + "_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(prefix.with_name(prefix.name + "_summary.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
