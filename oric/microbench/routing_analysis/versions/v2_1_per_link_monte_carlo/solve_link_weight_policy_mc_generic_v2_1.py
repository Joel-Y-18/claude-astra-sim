#!/usr/bin/env python3
"""Generic Monte Carlo link-weight optimizer for larger expanders."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from routing_common_v2_1 import sample_destination_set
from solve_link_weight_policy_v2_1 import optimize_link_weights, loads_from_log_weights


def load_adjacency_from_routes(path: Path, num_nodes: int) -> dict[int, set[int]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    routes = data.get("routes", {})
    adjacency = {node: set() for node in range(num_nodes)}
    for src_str, dst_map in routes.items():
        src = int(src_str)
        if src >= num_nodes:
            continue
        for dst_str, route_list in dst_map.items():
            dst = int(dst_str)
            if dst >= num_nodes:
                continue
            if route_list and route_list[0].get("hops") == 1:
                adjacency[src].add(dst)
                adjacency[dst].add(src)
    return adjacency


def directed_edges(adjacency: dict[int, set[int]]) -> list[tuple[int, int]]:
    return sorted((src, dst) for src, dests in adjacency.items() for dst in dests)


def non_direct_destinations(source: int, adjacency: dict[int, set[int]], num_nodes: int):
    return sorted(set(range(num_nodes)) - {source} - adjacency[source])


def sample_conditioned_dest_set(
    all_dests: list[int],
    dest: int,
    topk: int,
    sampling_mode: str,
    rng: random.Random,
    experts_per_gpu: int,
):
    while True:
        sampled = sample_destination_set(
            all_dests, topk, sampling_mode, rng, experts_per_gpu
        )
        if dest in sampled:
            return sampled


def collect_sampled_terms(
    adjacency: dict[int, set[int]],
    num_nodes: int,
    topk: int,
    sampling_mode: str,
    experts_per_gpu: int,
    samples_per_pair: int,
    seed: int,
):
    edges = directed_edges(adjacency)
    edge_index = {edge: idx for idx, edge in enumerate(edges)}
    fixed = np.zeros(len(edges), dtype=np.float64)
    term_accumulator: dict[tuple[int, int, tuple[int, ...]], float] = {}

    for source in range(num_nodes):
        all_dests = [node for node in range(num_nodes) if node != source]
        direct = adjacency[source]
        for dest in non_direct_destinations(source, adjacency, num_nodes):
            common = tuple(sorted(direct & adjacency[dest]))
            if not common:
                continue
            rng = random.Random(seed + source * 1009 + dest * 9176)
            for _sample in range(samples_per_pair):
                dests = sample_conditioned_dest_set(
                    all_dests, dest, topk, sampling_mode, rng, experts_per_gpu
                )
                free = tuple(sorted(set(common) & (set(dests) & direct)))
                probability = 1.0 / samples_per_pair
                if free:
                    key = (source, dest, free)
                    term_accumulator[key] = term_accumulator.get(key, 0.0) + probability
                else:
                    share = probability / len(common)
                    for relay in common:
                        fixed[edge_index[(relay, dest)]] += share

    terms = [
        (
            source,
            dest,
            subset,
            probability,
            [edge_index[(relay, dest)] for relay in subset],
        )
        for (source, dest, subset), probability in sorted(term_accumulator.items())
    ]
    return edges, fixed, terms


def evaluate_holdout(
    log_weights: np.ndarray,
    adjacency: dict[int, set[int]],
    num_nodes: int,
    topk: int,
    sampling_mode: str,
    experts_per_gpu: int,
    samples_per_pair: int,
    seed: int,
):
    edges, fixed, terms = collect_sampled_terms(
        adjacency=adjacency,
        num_nodes=num_nodes,
        topk=topk,
        sampling_mode=sampling_mode,
        experts_per_gpu=experts_per_gpu,
        samples_per_pair=samples_per_pair,
        seed=seed,
    )
    loads = loads_from_log_weights(log_weights, fixed, terms)
    avg = num_nodes * (num_nodes - 1 - len(next(iter(adjacency.values())))) / len(edges)
    return {
        "holdout_terms": len(terms),
        "holdout_min": float(loads.min()),
        "holdout_max": float(loads.max()),
        "holdout_avg": float(avg),
        "holdout_max_avg": float(loads.max()) / float(avg),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--routes-file", type=Path, required=True)
    parser.add_argument("--num-nodes", type=int, required=True)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--sampling-mode", choices=("expert_deduplicated",), default="expert_deduplicated")
    parser.add_argument("--experts-per-gpu", type=int, default=4)
    parser.add_argument("--samples-per-pair", type=int, required=True)
    parser.add_argument("--holdout-samples-per-pair", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--holdout-seed", type=int, default=54321)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--maxiter", type=int, default=50)
    args = parser.parse_args()

    adjacency = load_adjacency_from_routes(args.routes_file, args.num_nodes)
    edges, fixed, terms = collect_sampled_terms(
        adjacency=adjacency,
        num_nodes=args.num_nodes,
        topk=args.topk,
        sampling_mode=args.sampling_mode,
        experts_per_gpu=args.experts_per_gpu,
        samples_per_pair=args.samples_per_pair,
        seed=args.seed,
    )
    result = optimize_link_weights(fixed, terms, args.tau, args.maxiter)
    train_loads = loads_from_log_weights(result.x, fixed, terms)
    train_avg = args.num_nodes * (args.num_nodes - 1 - len(next(iter(adjacency.values())))) / len(edges)
    holdout = evaluate_holdout(
        log_weights=result.x,
        adjacency=adjacency,
        num_nodes=args.num_nodes,
        topk=args.topk,
        sampling_mode=args.sampling_mode,
        experts_per_gpu=args.experts_per_gpu,
        samples_per_pair=args.holdout_samples_per_pair,
        seed=args.holdout_seed,
    )

    print(f"nodes={args.num_nodes}")
    print(f"degree={len(next(iter(adjacency.values())))}")
    print(f"trainable_weights={len(edges)}")
    print(f"train_samples_per_pair={args.samples_per_pair}")
    print(f"train_terms={len(terms)}")
    print(f"train_max_avg={float(train_loads.max()) / float(train_avg):.6f}")
    print(f"holdout_samples_per_pair={args.holdout_samples_per_pair}")
    print(f"holdout_terms={holdout['holdout_terms']}")
    print(f"holdout_min={holdout['holdout_min']:.6f}")
    print(f"holdout_max={holdout['holdout_max']:.6f}")
    print(f"holdout_avg={holdout['holdout_avg']:.6f}")
    print(f"holdout_max_avg={holdout['holdout_max_avg']:.6f}")


if __name__ == "__main__":
    main()
