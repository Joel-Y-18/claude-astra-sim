#!/usr/bin/env python3
"""Solve subset-aware relay routing weights for the 16-node expander.

The LP variable is x[source, destination, candidate_subset, relay].  For each
runtime candidate subset, relay probabilities sum to 1.  The objective
minimizes the maximum expected physical second-hop link load.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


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


def _required_seen_count(allowed_size: int, required_size: int, draws: int) -> int:
    """Count draw sequences where all required labels appear at least once."""
    return sum(
        (-1) ** missing * comb(required_size, missing) * (allowed_size - missing) ** draws
        for missing in range(required_size + 1)
    )


def candidate_distribution(
    neighbor_sets: dict[int, set[int]],
    source: int,
    dest: int,
    topk: int,
    sampling_mode: str,
):
    """Return P(candidate_subset | source,dest selected)."""
    all_dests = [node for node in neighbor_sets if node != source]
    common = tuple(sorted(neighbor_sets[source] & neighbor_sets[dest]))
    others = [node for node in all_dests if node != dest]

    counts: Counter[tuple[int, ...]] = Counter()
    if sampling_mode == "distinct":
        total = 0
        for rest in itertools.combinations(others, topk - 1):
            token_dests = set(rest) | {dest}
            free = tuple(sorted(set(common) & token_dests))
            candidate_subset = free if free else common
            counts[candidate_subset] += 1
            total += 1
    elif sampling_mode == "replacement_dedup":
        # Condition on dest appearing in topk draws with replacement.  For each
        # exact subset of common relays that appears, count sequences by
        # inclusion-exclusion.  If no common relay appears, runtime falls back
        # to the full common set, so that mass is added to `common`.
        total = len(all_dests) ** topk - (len(all_dests) - 1) ** topk
        other_count = len(all_dests) - 1 - len(common)
        for subset_size in range(len(common) + 1):
            for subset in itertools.combinations(common, subset_size):
                allowed_size = 1 + subset_size + other_count
                required_size = 1 + subset_size
                count = _required_seen_count(allowed_size, required_size, topk)
                candidate_subset = tuple(subset) if subset else common
                counts[candidate_subset] += count
    else:
        raise ValueError(f"unknown sampling mode: {sampling_mode}")

    return {subset: count / total for subset, count in counts.items()}, common


def solve_subset_lp(num_nodes: int, topk: int, sampling_mode: str):
    neighbor_sets = {node: set(neighbors) for node, neighbors in NEIGHBORS.items()}
    edges = [(relay, dest) for relay in range(num_nodes) for dest in NEIGHBORS[relay]]

    groups = []
    for source in range(num_nodes):
        for dest in range(num_nodes):
            if dest != source and dest not in neighbor_sets[source]:
                dist, _common = candidate_distribution(
                    neighbor_sets, source, dest, topk, sampling_mode
                )
                for subset, probability in sorted(dist.items()):
                    groups.append((source, dest, subset, probability))

    variables = []
    for source, dest, subset, _probability in groups:
        for relay in subset:
            variables.append((source, dest, subset, relay))

    variable_index = {variable: idx for idx, variable in enumerate(variables)}
    max_load_index = len(variables)
    num_vars = max_load_index + 1

    objective = np.zeros(num_vars)
    objective[max_load_index] = 1.0

    # Each candidate subset chooses exactly one unit of routing probability.
    equalities = []
    equality_rhs = []
    for source, dest, subset, _probability in groups:
        row = np.zeros(num_vars)
        for relay in subset:
            row[variable_index[(source, dest, subset, relay)]] = 1.0
        equalities.append(row)
        equality_rhs.append(1.0)

    subset_probability = {
        (source, dest, subset): probability for source, dest, subset, probability in groups
    }

    # Physical link load must be <= max_load.
    inequalities = []
    inequality_rhs = []
    for relay, dest in edges:
        row = np.zeros(num_vars)
        for idx, (source, variable_dest, subset, variable_relay) in enumerate(variables):
            if variable_relay == relay and variable_dest == dest:
                row[idx] = subset_probability[(source, variable_dest, subset)]
        row[max_load_index] = -1.0
        inequalities.append(row)
        inequality_rhs.append(0.0)

    result = linprog(
        c=objective,
        A_ub=np.array(inequalities),
        b_ub=np.array(inequality_rhs),
        A_eq=np.array(equalities),
        b_eq=np.array(equality_rhs),
        bounds=[(0.0, None)] * len(variables) + [(0.0, None)],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)

    return result, variables, groups, edges, subset_probability, neighbor_sets


def build_artifact(num_nodes: int, topk: int, tokens_per_source: int, sampling_mode: str):
    result, variables, groups, edges, subset_probability, neighbor_sets = solve_subset_lp(
        num_nodes, topk, sampling_mode
    )
    values = result.x[: len(variables)]

    expected_link_loads = {f"{relay}->{dest}": 0.0 for relay, dest in edges}
    for value, (source, dest, subset, relay) in zip(values, variables):
        expected_link_loads[f"{relay}->{dest}"] += (
            subset_probability[(source, dest, subset)] * float(value)
        )

    variable_index = {variable: idx for idx, variable in enumerate(variables)}
    sources = []
    total_weights = 0
    total_rows = 0
    for source in range(num_nodes):
        source_rows = 0
        source_weights = 0
        destinations = []
        non_direct_dests = sorted(set(range(num_nodes)) - {source} - neighbor_sets[source])
        for dest in non_direct_dests:
            dist, common = candidate_distribution(
                neighbor_sets, source, dest, topk, sampling_mode
            )
            subsets = []
            for subset, probability in sorted(dist.items()):
                relay_probs = {
                    str(relay): round(
                        float(values[variable_index[(source, dest, subset, relay)]]), 10
                    )
                    for relay in subset
                }
                subsets.append(
                    {
                        "candidate_subset": list(subset),
                        "candidate_probability": round(float(probability), 10),
                        "relay_probabilities": relay_probs,
                    }
                )
                source_rows += 1
                source_weights += len(subset)
            destinations.append(
                {"destination": dest, "common_relays": list(common), "subsets": subsets}
            )

        total_rows += source_rows
        total_weights += source_weights
        sources.append(
            {
                "source": source,
                "subset_rows": source_rows,
                "weights": source_weights,
                "destinations": destinations,
            }
        )

    non_direct = num_nodes - 1 - 8
    if sampling_mode == "distinct":
        dest_selected_probability = topk / (num_nodes - 1)
    else:
        dest_selected_probability = 1 - ((num_nodes - 2) / (num_nodes - 1)) ** topk
    target_tokens_per_link = tokens_per_source * non_direct * dest_selected_probability / 8

    return {
        "topology": {
            "num_nodes": num_nodes,
            "degree": 8,
            "topk": topk,
            "sampling_mode": sampling_mode,
            "dest_selected_probability": dest_selected_probability,
        },
        "lp": {
            "formulation": "subset-aware per-source routing probabilities x[source,destination,candidate_subset,relay]",
            "subset_groups": len(groups),
            "variables": len(variables),
            "directed_edges": len(edges),
            "optimal_normalized_max_load": round(float(result.x[len(variables)]), 12),
            "theoretical_normalized_average": (num_nodes * (num_nodes - 1 - 8))
            / len(edges),
            "expected_load_min": round(min(expected_link_loads.values()), 12),
            "expected_load_max": round(max(expected_link_loads.values()), 12),
        },
        "simulation_reference": {
            "tokens_per_source": tokens_per_source,
            "target_tokens_per_link": target_tokens_per_link,
        },
        "table_size": {
            "total_subset_rows": total_rows,
            "total_weights": total_weights,
            "avg_weights_per_source": total_weights / num_nodes,
            "max_weights_per_source": max(source["weights"] for source in sources),
            "min_weights_per_source": min(source["weights"] for source in sources),
        },
        "expected_link_loads": expected_link_loads,
        "sources": sources,
    }


def write_summary(path: Path) -> None:
    path.write_text(
        """# Subset-Aware EP Routing Weights Summary

We studied routing one source GPU's MoE tokens over the 16-node degree-8 expander. The original local least-used-link rule balanced each source independently, but global physical links still straggled because several sources shared the same second-hop links.

The first structural link-weight approach improved the worst link from `780` to `578` tokens, but a single global weight per physical link cannot fully model the runtime candidate set. The exact global `W[r,d]` group-normalization formulation is infeasible.

The best formulation found here is subset-aware:

```text
x[source, destination, candidate_subset, relay]
```

For every runtime candidate subset, the relay probabilities sum to `1`. The LP minimizes the maximum expected physical-link load and reaches the theoretical normalized optimum `0.875`, equivalent to about `466.67` tokens/link for `1000` tokens/source and `topk=8`.

Runtime simulation with the subset-aware table produced:

```text
plain local least-used:      max 780, spread 601
structural link weights:     max 578, spread 229
subset-aware LP weights:     max 517, spread 89
```

The full weight table is in `subset_aware_lp_weights_topk8.json`. Regenerate it with:

```bash
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py
```

Regenerate weights for simulator-style sampling, i.e. 8 draws with replacement
followed by dedup, with:

```bash
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py --sampling-mode replacement_dedup
```

Verify the runtime spread from the generated weights with:

```bash
python3 oric/microbench/routing_analysis/verify_subset_aware_lp.py
```

Verify the replacement-dedup weights with:

```bash
python3 oric/microbench/routing_analysis/verify_subset_aware_lp.py --weights oric/microbench/routing_analysis/subset_aware_lp_weights_replacement_dedup_topk8.json --tokens-per-source 5120
```

Each GPU only needs its own source entry. Table size is small: max `716` probabilities for one source GPU, `6952` probabilities total.
""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument(
        "--sampling-mode",
        choices=("distinct", "replacement_dedup"),
        default="distinct",
    )
    parser.add_argument("--tokens-per-source", type=int, default=1000)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory for JSON and summary outputs.",
    )
    args = parser.parse_args()

    artifact = build_artifact(
        num_nodes=len(NEIGHBORS),
        topk=args.topk,
        tokens_per_source=args.tokens_per_source,
        sampling_mode=args.sampling_mode,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"topk{args.topk}" if args.sampling_mode == "distinct" else f"{args.sampling_mode}_topk{args.topk}"
    json_path = args.out_dir / f"subset_aware_lp_weights_{suffix}.json"
    json_path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")

    summary_path = args.out_dir / "subset_aware_lp_summary.md"
    write_summary(summary_path)

    print(json_path)
    print(summary_path)
    print(f"total_weights={artifact['table_size']['total_weights']}")
    print(f"max_weights_per_source={artifact['table_size']['max_weights_per_source']}")


if __name__ == "__main__":
    main()
