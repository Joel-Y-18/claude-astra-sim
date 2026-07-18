#!/usr/bin/env python3
"""Run the 256-token Boardfly dispatch study with existing trained weights."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from run_dispatch_evaluation import (
    HERE,
    REPO_ROOT,
    bytes_matrix_dispatch_decomposed,
    bytes_matrix_dispatch_flat,
    display_path,
    load_external_matrix,
    load_topology,
    noopt_matrix,
    physical_metrics,
    route,
    write_outputs,
)


def parse_int(value: str) -> int:
    return int(value, 0)


def load_costs(path: Path) -> dict[tuple[int, int], float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        tuple(int(value) for value in key.split("->")): float(cost)
        for key, cost in payload["link_costs"].items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--topology", type=Path,
        default=HERE / "generated/boardfly_256b_32g_seedb04df17.json",
    )
    parser.add_argument(
        "--distribution-file", type=Path,
        default=(
            REPO_ROOT
            / "extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
        ),
    )
    parser.add_argument(
        "--weights-root", type=Path,
        default=HERE / "results/dispatch_5k",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=HERE / "results/inference_256",
    )
    parser.add_argument("--nodes", type=int, default=256)
    parser.add_argument("--num-experts", type=int, default=1024)
    parser.add_argument("--tokens-per-node", type=int, default=256)
    parser.add_argument("--name", default="inference")
    parser.add_argument("--top-k", type=int, nargs="+", default=[8, 10, 12])
    parser.add_argument("--seed", type=parse_int, default=0xDEADBEEF)
    args = parser.parse_args()

    args.topology = args.topology.resolve()
    args.distribution_file = args.distribution_file.resolve()
    args.weights_root = args.weights_root.resolve()
    args.output_dir = args.output_dir.resolve()
    adjacency, multiplicity, _topology = load_topology(args.topology)
    if len(adjacency) != args.nodes:
        parser.error("topology node count does not match --nodes")
    external = load_external_matrix(
        str(args.distribution_file),
        args.num_experts,
        allow_expert_extrapolation=True,
    )
    if external is None:
        raise RuntimeError("failed to load file traffic distribution")

    for top_k in args.top_k:
        weights_path = (
            args.weights_root
            / f"k{top_k}/weights/weighted_tree_k{top_k}.json"
        )
        costs = load_costs(weights_path)

        started = time.monotonic()
        piggyback = route(
            args,
            adjacency,
            external,
            top_k=top_k,
            tokens=args.tokens_per_node,
            seed=args.seed,
            policy="lookahead_distance_reduction",
        )
        direct = bytes_matrix_dispatch_flat(piggyback)
        direct_total = float(direct.sum())
        noopt = noopt_matrix(piggyback.total_count, adjacency, args.nodes)
        piggyback_matrix = bytes_matrix_dispatch_decomposed(piggyback)
        base_seconds = time.monotonic() - started

        rows = []
        for category, matrix in (
            ("no_optimization", noopt),
            ("piggyback_only", piggyback_matrix),
        ):
            rows.append({
                "seed": args.seed,
                "seed_hex": f"0x{args.seed:08x}",
                "top_k": top_k,
                "category": category,
                "tokens_per_node": args.tokens_per_node,
                "num_experts": args.num_experts,
                **physical_metrics(matrix, multiplicity, direct_total),
                "evaluation_seconds": base_seconds,
            })

        started = time.monotonic()
        weighted = route(
            args,
            adjacency,
            external,
            top_k=top_k,
            tokens=args.tokens_per_node,
            seed=args.seed,
            policy="source_local_weighted_edge_balance_lookahead",
            link_costs=costs,
        )
        weighted_matrix = bytes_matrix_dispatch_decomposed(weighted)
        rows.append({
            "seed": args.seed,
            "seed_hex": f"0x{args.seed:08x}",
            "top_k": top_k,
            "category": "piggyback_weighted_tree",
            "tokens_per_node": args.tokens_per_node,
            "num_experts": args.num_experts,
            **physical_metrics(weighted_matrix, multiplicity, direct_total),
            "evaluation_seconds": time.monotonic() - started,
        })

        output = args.output_dir / f"k{top_k}"
        write_outputs(output, {
            "configuration": {
                "name": args.name,
                "topology": display_path(args.topology),
                "distribution_file": display_path(args.distribution_file),
                "traffic": "file distribution tiled from 256 to 1024 experts",
                "nodes": args.nodes,
                "num_experts": args.num_experts,
                "tokens_per_node": args.tokens_per_node,
                "top_k": [top_k],
                "evaluation_seeds": [args.seed],
                "weights_reused_from": display_path(weights_path),
                "link_model": "perfect striping over parallel physical cables",
                "metrics": ["bandwidth_tax", "per_cable_load_spread"],
            },
            "weight_files": {str(top_k): display_path(weights_path)},
            "results": rows,
        })
        print(output / "results.csv", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
