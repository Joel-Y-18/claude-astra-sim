#!/usr/bin/env python3
"""Diagnose the physical-cable bottleneck in a completed dispatch case."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from run_dispatch_evaluation import (
    HERE,
    REPO_ROOT,
    bytes_matrix_dispatch_decomposed,
    bytes_matrix_dispatch_flat,
    load_external_matrix,
    load_topology,
    noopt_matrix,
    route,
)


def load_costs(path: Path) -> dict[tuple[int, int], float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        tuple(int(value) for value in key.split("->")): float(cost)
        for key, cost in payload["link_costs"].items()
    }


def summarize(
    matrix: np.ndarray,
    direct: np.ndarray,
    topology: dict,
) -> dict:
    edge_rows = []
    class_loads: dict[str, list[float]] = {
        "intra_group": [],
        "inter_group": [],
        "multiplicity_1": [],
        "multiplicity_2": [],
    }
    for edge in topology["edges"]:
        u, v = int(edge["u"]), int(edge["v"])
        multiplicity = int(edge["multiplicity"])
        for source, destination in ((u, v), (v, u)):
            per_cable = float(matrix[source, destination]) / multiplicity
            class_loads[edge["scope"]].extend([per_cable] * multiplicity)
            class_loads[f"multiplicity_{multiplicity}"].extend(
                [per_cable] * multiplicity
            )
            edge_rows.append({
                "source": source,
                "destination": destination,
                "source_group": source // 8,
                "destination_group": destination // 8,
                "scope": edge["scope"],
                "multiplicity": multiplicity,
                "aggregate_load": float(matrix[source, destination]),
                "per_cable_load": per_cable,
            })

    all_loads = np.concatenate([
        np.asarray(class_loads["intra_group"]),
        np.asarray(class_loads["inter_group"]),
    ])
    overall_average = float(all_loads.mean())
    direct_in = direct.sum(axis=0).astype(np.float64)
    direct_out = direct.sum(axis=1).astype(np.float64)

    group_in = np.zeros(32, dtype=np.float64)
    group_out = np.zeros(32, dtype=np.float64)
    for source in range(256):
        for destination in range(256):
            if source // 8 == destination // 8:
                continue
            group_out[source // 8] += direct[source, destination]
            group_in[destination // 8] += direct[source, destination]

    class_summary = {}
    for name, values in class_loads.items():
        loads = np.asarray(values, dtype=np.float64)
        class_summary[name] = {
            "physical_directed_cables": int(loads.size),
            "average_load": float(loads.mean()),
            "maximum_load": float(loads.max()),
            "maximum_over_overall_average": float(loads.max()) / overall_average,
        }

    edge_rows.sort(key=lambda row: row["per_cable_load"], reverse=True)
    return {
        "overall_average_per_cable_load": overall_average,
        "overall_maximum_per_cable_load": float(all_loads.max()),
        "overall_maximum_over_average": float(all_loads.max()) / overall_average,
        "classes": class_summary,
        # Flat direct demand is useful context, but is not a strict lower bound
        # for multicast trees: one external copy may serve several destination
        # boards in the same group.
        "flat_direct_demand_reference_over_overall_average": {
            "maximum_destination_board_ingress_divided_by_16_cables": (
                float(direct_in.max()) / 16.0 / overall_average
            ),
            "maximum_source_board_egress_divided_by_16_cables": (
                float(direct_out.max()) / 16.0 / overall_average
            ),
            "maximum_destination_group_ingress_divided_by_40_cables": (
                float(group_in.max()) / 40.0 / overall_average
            ),
            "maximum_source_group_egress_divided_by_40_cables": (
                float(group_out.max()) / 40.0 / overall_average
            ),
        },
        "top_10_directed_board_edges": edge_rows[:10],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens-per-node", type=int, default=5120)
    parser.add_argument("--nodes", type=int, default=256)
    parser.add_argument("--num-experts", type=int, default=1024)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0xDEADBEEF)
    parser.add_argument(
        "--topology", type=Path,
        default=HERE / "generated/boardfly_256b_32g_seedb04df17.json",
    )
    parser.add_argument(
        "--distribution-file", type=Path,
        default=REPO_ROOT / "extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json",
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-weighted", action="store_true")
    args = parser.parse_args()
    args.topology = args.topology.resolve()
    args.distribution_file = args.distribution_file.resolve()
    if args.weights is None:
        args.weights = (
            HERE / f"results/dispatch_5k/k{args.top_k}/weights/weighted_tree_k{args.top_k}.json"
        )
    if args.output is None:
        args.output = HERE / f"results/dispatch_5k/k{args.top_k}/bottleneck_diagnosis.json"

    adjacency, _multiplicity, topology = load_topology(args.topology)
    external = load_external_matrix(
        str(args.distribution_file), args.num_experts,
        allow_expert_extrapolation=True,
    )
    costs = load_costs(args.weights)

    piggyback = route(
        args, adjacency, external, top_k=args.top_k,
        tokens=args.tokens_per_node, seed=args.seed,
        policy="lookahead_distance_reduction",
    )
    direct = bytes_matrix_dispatch_flat(piggyback)
    no_optimization = noopt_matrix(
        piggyback.total_count, adjacency, args.nodes
    )
    piggyback_matrix = bytes_matrix_dispatch_decomposed(piggyback)
    payload = json.loads(args.output.read_text()) if args.output.exists() else {}
    payload.update({
        "configuration": {
            "top_k": args.top_k,
            "tokens_per_node": args.tokens_per_node,
            "seed": args.seed,
            "weights": str(args.weights),
        },
        "no_optimization": summarize(no_optimization, direct, topology),
        "piggyback_only": summarize(piggyback_matrix, direct, topology),
    })
    if not args.skip_weighted:
        weighted = route(
            args, adjacency, external, top_k=args.top_k,
            tokens=args.tokens_per_node, seed=args.seed,
            policy="source_local_weighted_edge_balance_lookahead",
            link_costs=costs,
        )
        weighted_matrix = bytes_matrix_dispatch_decomposed(weighted)
        payload["piggyback_weighted_tree"] = summarize(
            weighted_matrix, direct, topology
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
