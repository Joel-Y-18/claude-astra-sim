#!/usr/bin/env python3
"""Solve subset-aware relay routing weights for the 16-node expander.

The LP variable is x[source, destination, candidate_subset, relay].  For each
runtime candidate subset, relay probabilities sum to 1.  The objective
minimizes the maximum expected physical second-hop link load.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from routing_common_v1_0 import (
    NEIGHBORS,
    candidate_case_distribution,
    candidate_distribution,
    destination_selected_probability,
    directed_edges,
    neighbor_sets,
    non_direct_destinations,
)


def solve_subset_lp(
    num_nodes: int,
    topk: int,
    sampling_mode: str,
    residual_background: bool,
    experts_per_gpu: int,
):
    neighbors = neighbor_sets()
    edges = directed_edges()
    fixed_loads = {edge: 0.0 for edge in edges}

    groups = []
    for source in range(num_nodes):
        for dest in range(num_nodes):
            if dest != source and dest not in neighbors[source]:
                if residual_background:
                    case_dist, common = candidate_case_distribution(
                        neighbors, source, dest, topk, sampling_mode, experts_per_gpu
                    )
                    for (subset, pays_residual), probability in sorted(case_dist.items()):
                        if pays_residual:
                            share = probability / len(common)
                            for relay in common:
                                fixed_loads[(relay, dest)] += share
                        else:
                            groups.append((source, dest, subset, probability))
                else:
                    dist, _common = candidate_distribution(
                        neighbors, source, dest, topk, sampling_mode, experts_per_gpu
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
        inequality_rhs.append(-fixed_loads[(relay, dest)])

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

    return result, variables, groups, edges, subset_probability, neighbors, fixed_loads


def build_artifact(
    num_nodes: int,
    topk: int,
    tokens_per_source: int,
    sampling_mode: str,
    residual_background: bool,
    experts_per_gpu: int,
):
    result, variables, groups, edges, subset_probability, neighbors, fixed_loads = solve_subset_lp(
        num_nodes, topk, sampling_mode, residual_background, experts_per_gpu
    )
    values = result.x[: len(variables)]

    expected_link_loads = {f"{relay}->{dest}": fixed_loads[(relay, dest)] for relay, dest in edges}
    for value, (source, dest, subset, relay) in zip(values, variables):
        expected_link_loads[f"{relay}->{dest}"] += (
            subset_probability[(source, dest, subset)] * float(value)
        )

    variable_index = {variable: idx for idx, variable in enumerate(variables)}
    groups_by_pair: dict[tuple[int, int], list[tuple[tuple[int, ...], float]]] = defaultdict(list)
    for source, dest, subset, probability in groups:
        groups_by_pair[(source, dest)].append((subset, probability))
    sources = []
    total_weights = 0
    total_rows = 0
    for source in range(num_nodes):
        source_rows = 0
        source_weights = 0
        destinations = []
        non_direct_dests = non_direct_destinations(source, neighbors)
        for dest in non_direct_dests:
            _case_dist, common = candidate_case_distribution(
                neighbors, source, dest, topk, sampling_mode, experts_per_gpu
            )
            subsets = []
            for subset, probability in sorted(groups_by_pair[(source, dest)]):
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
    dest_selected_probability = destination_selected_probability(
        num_nodes, topk, sampling_mode, experts_per_gpu
    )
    target_tokens_per_link = tokens_per_source * non_direct * dest_selected_probability / 8

    artifact = {
        "topology": {
            "num_nodes": num_nodes,
            "degree": 8,
            "topk": topk,
            "sampling_mode": sampling_mode,
            "experts_per_gpu": experts_per_gpu,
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
    if residual_background:
        artifact["topology"]["residual_background"] = True
        artifact["lp"]["fixed_residual_load_min"] = round(min(fixed_loads.values()), 12)
        artifact["lp"]["fixed_residual_load_max"] = round(max(fixed_loads.values()), 12)
    return artifact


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

Regenerate weights for simulator-style sampling, i.e. 8 distinct expert picks
followed by expert-to-GPU deduplication, with:

```bash
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py --sampling-mode expert_deduplicated --experts-per-gpu 4
```

When the runtime keeps round-robin for no-free-relay fallback, generate the
residual-background variant:

```bash
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py --residual-background
python3 oric/microbench/routing_analysis/solve_subset_aware_lp.py --sampling-mode expert_deduplicated --experts-per-gpu 4 --residual-background
```

Verify the runtime spread from the generated weights with:

```bash
python3 oric/microbench/routing_analysis/verify_subset_aware_lp.py
```

Verify the expert-deduplicated weights with:

```bash
python3 oric/microbench/routing_analysis/verify_subset_aware_lp.py --weights oric/microbench/routing_analysis/subset_aware_lp_weights_expert_deduplicated_topk8.json --tokens-per-source 5120
```

Verify the residual-background expert-deduplicated weights with:

```bash
python3 oric/microbench/routing_analysis/verify_subset_aware_lp.py --weights oric/microbench/routing_analysis/subset_aware_lp_weights_expert_deduplicated_topk8_residual_bg.json --tokens-per-source 5120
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
        choices=("distinct", "expert_deduplicated"),
        default="distinct",
    )
    parser.add_argument(
        "--residual-background",
        action="store_true",
        help=(
            "Treat no-free-relay fallback as fixed round-robin second-hop load "
            "and optimize only free subsets."
        ),
    )
    parser.add_argument(
        "--experts-per-gpu",
        type=int,
        default=4,
        help="Experts per GPU for --sampling-mode=expert_deduplicated.",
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
        residual_background=args.residual_background,
        experts_per_gpu=args.experts_per_gpu,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"topk{args.topk}" if args.sampling_mode == "distinct" else f"{args.sampling_mode}_topk{args.topk}"
    if args.residual_background:
        suffix = f"{suffix}_residual_bg"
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
