#!/usr/bin/env python3
"""Verify runtime spread using generated subset-aware LP weights."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


NEIGHBORS = {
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


def load_weight_table(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    table = {}
    for source_entry in data["sources"]:
        source = source_entry["source"]
        for dest_entry in source_entry["destinations"]:
            dest = dest_entry["destination"]
            for subset_entry in dest_entry["subsets"]:
                subset = tuple(subset_entry["candidate_subset"])
                probs = {
                    int(relay): float(prob)
                    for relay, prob in subset_entry["relay_probabilities"].items()
                }
                table[(source, dest, subset)] = probs
    return data, table


def simulate(weights_path: Path, tokens_per_source: int, token_seed_base: int, tie_seed_base: int):
    data, table = load_weight_table(weights_path)
    topk = data["topology"]["topk"]
    num_nodes = data["topology"]["num_nodes"]
    sampling_mode = data["topology"].get("sampling_mode", "distinct")
    neighbor_sets = {node: set(neighbors) for node, neighbors in NEIGHBORS.items()}
    edges = [(relay, dest) for relay in range(num_nodes) for dest in NEIGHBORS[relay]]

    matrix = [[0 for _ in range(num_nodes)] for _ in range(num_nodes)]
    local_count = defaultdict(int)
    stats = defaultdict(int)

    for source in range(num_nodes):
        all_dests = [node for node in range(num_nodes) if node != source]
        direct = neighbor_sets[source]
        indirect = sorted(set(all_dests) - direct)
        common = {
            dest: tuple(sorted(direct & neighbor_sets[dest]))
            for dest in indirect
        }

        token_rng = random.Random(token_seed_base + source)
        tie_rng = random.Random(tie_seed_base + source)

        for _ in range(tokens_per_source):
            if sampling_mode == "distinct":
                dests = sorted(token_rng.sample(all_dests, topk))
            elif sampling_mode == "replacement_dedup":
                dests = sorted({token_rng.choice(all_dests) for _ in range(topk)})
            else:
                raise ValueError(f"unknown sampling mode: {sampling_mode}")
            direct_dests = set(dests) & direct
            for dest in [node for node in dests if node in indirect]:
                free = tuple(sorted(set(common[dest]) & direct_dests))
                if free:
                    candidate_subset = free
                    stats["case1"] += 1
                else:
                    candidate_subset = common[dest]
                    stats["case2"] += 1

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
        default=Path(__file__).resolve().parent / "subset_aware_lp_weights_topk8.json",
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
