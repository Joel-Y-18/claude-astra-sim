#!/usr/bin/env python3
"""Verify runtime spread using generated subset-aware LP weights."""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from routing_common_v1_1 import (
    load_weight_table,
    directed_edges,
    neighbor_sets,
    non_direct_destinations,
    sample_destination_set,
)


def simulate(weights_path: Path, tokens_per_source: int, token_seed_base: int, tie_seed_base: int):
    data, table = load_weight_table(weights_path)
    topk = data["topology"]["topk"]
    num_nodes = data["topology"]["num_nodes"]
    sampling_mode = data["topology"].get("sampling_mode", "distinct")
    experts_per_gpu = data["topology"].get("experts_per_gpu", 4)
    residual_background = data["topology"].get("residual_background", False)
    neighbors = neighbor_sets()
    edges = directed_edges()

    matrix = [[0 for _ in range(num_nodes)] for _ in range(num_nodes)]
    local_count = defaultdict(int)
    residual_count = defaultdict(int)
    stats = defaultdict(int)

    for source in range(num_nodes):
        all_dests = [node for node in range(num_nodes) if node != source]
        direct = neighbors[source]
        indirect = non_direct_destinations(source, neighbors)
        common = {
            dest: tuple(sorted(direct & neighbors[dest]))
            for dest in indirect
        }

        token_rng = random.Random(token_seed_base + source)
        tie_rng = random.Random(tie_seed_base + source)

        for _ in range(tokens_per_source):
            dests = sample_destination_set(
                all_dests, topk, sampling_mode, token_rng, experts_per_gpu
            )
            direct_dests = set(dests) & direct
            for dest in [node for node in dests if node in indirect]:
                free = tuple(sorted(set(common[dest]) & direct_dests))
                if free:
                    candidate_subset = free
                    stats["case1"] += 1
                else:
                    candidate_subset = common[dest]
                    stats["case2"] += 1

                if residual_background and not free:
                    min_count = min(residual_count[(source, dest, relay)] for relay in candidate_subset)
                    tied = [
                        relay
                        for relay in candidate_subset
                        if residual_count[(source, dest, relay)] == min_count
                    ]
                    relay = tie_rng.choice(tied)
                    residual_count[(source, dest, relay)] += 1
                    matrix[relay][dest] += 1
                    continue

                relay_probs = table[(source, dest, candidate_subset)]
                positive_relays = [
                    relay for relay, prob in relay_probs.items() if prob > 1e-12
                ]
                scores = {
                    relay: local_count[(source, dest, candidate_subset, relay)]
                    / relay_probs[relay]
                    for relay in positive_relays
                }
                best_score = min(scores.values())
                tied = [
                    relay
                    for relay in positive_relays
                    if abs(scores[relay] - best_score) < 1e-12
                ]
                relay = tie_rng.choice(tied)
                local_count[(source, dest, candidate_subset, relay)] += 1
                matrix[relay][dest] += 1

    link_loads = [matrix[relay][dest] for relay, dest in edges]
    top_links = sorted(
        [(matrix[relay][dest], relay, dest) for relay, dest in edges],
        reverse=True,
    )
    bottom_links = sorted((matrix[relay][dest], relay, dest) for relay, dest in edges)

    return {
        "case1": stats["case1"],
        "case2": stats["case2"],
        "total": stats["case1"] + stats["case2"],
        "target_tokens_per_link": tokens_per_source
        * 7
        * data["topology"].get("dest_selected_probability", topk / 15)
        / 8,
        "min": min(link_loads),
        "max": max(link_loads),
        "spread": max(link_loads) - min(link_loads),
        "top_links": top_links[:10],
        "bottom_links": bottom_links[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path(__file__).resolve().parent
        / "subset_aware_lp_weights_expert_deduplicated_topk8_residual_bg.json",
    )
    parser.add_argument("--tokens-per-source", type=int, default=1000)
    parser.add_argument("--token-seed-base", type=int, default=9000)
    parser.add_argument("--tie-seed-base", type=int, default=19000)
    args = parser.parse_args()

    result = simulate(
        args.weights,
        args.tokens_per_source,
        args.token_seed_base,
        args.tie_seed_base,
    )

    print(f"case1={result['case1']}")
    print(f"case2={result['case2']}")
    print(f"total={result['total']}")
    print(f"target_tokens_per_link={result['target_tokens_per_link']:.6f}")
    print(f"min={result['min']}")
    print(f"max={result['max']}")
    print(f"spread={result['spread']}")
    print("top10:")
    for load, relay, dest in result["top_links"]:
        print(f"  {load:4d} {relay:2d}->{dest:2d}")
    print("bottom10:")
    for load, relay, dest in result["bottom_links"]:
        print(f"  {load:4d} {relay:2d}->{dest:2d}")


if __name__ == "__main__":
    main()
