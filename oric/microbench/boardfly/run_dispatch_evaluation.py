#!/usr/bin/env python3
"""Train and evaluate Boardfly dispatch routing without ASTRA-sim."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
GENERALIZED = HERE.parent / "generalized_expander"
sys.path.insert(0, str(GENERALIZED))

from gen_microbench_generalized import (  # noqa: E402
    bytes_matrix_dispatch_decomposed,
    bytes_matrix_dispatch_flat,
    compute_per_token_routing,
    interleave_by_first_hop,
    load_external_matrix,
    shortest_paths_up_to,
)


Edge = tuple[int, int]


def parse_int(value: str) -> int:
    return int(value, 0)


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def load_topology(path: Path) -> tuple[dict[int, set[int]], dict[Edge, int], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    node_count = int(payload["metadata"]["board_count"])
    adjacency = {node: set() for node in range(node_count)}
    multiplicity: dict[Edge, int] = {}
    for edge in payload["edges"]:
        u, v, count = int(edge["u"]), int(edge["v"]), int(edge["multiplicity"])
        adjacency[u].add(v)
        adjacency[v].add(u)
        multiplicity[(u, v)] = count
        multiplicity[(v, u)] = count
    return adjacency, multiplicity, payload


def route(
    args: argparse.Namespace,
    adjacency: dict[int, set[int]],
    external: np.ndarray,
    *,
    top_k: int,
    tokens: int,
    seed: int,
    policy: str,
    link_costs: dict[Edge, float] | None = None,
) -> Any:
    return compute_per_token_routing(
        ep_size=args.nodes,
        num_experts=args.num_experts,
        top_k=top_k,
        tokens_per_rank=tokens,
        bytes_per_token=1,
        adjacency=adjacency,
        distribution="file",
        external_matrix=external,
        dirichlet_alpha=1e6,
        mid_policy="round_robin",
        seed=seed,
        exp_dispatch_mode="piggyback_generalized",
        staged_path_policy=policy,
        max_hops=3,
        extrapolate_external_experts=True,
        link_costs=link_costs,
        retain_token_routes=False,
    )


def noopt_matrix(
    total_count: dict[int, dict[int, int]],
    adjacency: dict[int, set[int]],
    nodes: int,
) -> np.ndarray:
    """Aggregate independent round-robin shortest paths exactly."""
    matrix = np.zeros((nodes, nodes), dtype=np.int64)
    for source, destinations in total_count.items():
        for destination, count in destinations.items():
            if source == destination or count <= 0:
                continue
            paths = shortest_paths_up_to(adjacency, source, destination, 3)
            if not paths:
                raise RuntimeError(f"no <=3-hop path: {source}->{destination}")
            ordered = interleave_by_first_hop(paths)
            quotient, remainder = divmod(int(count), len(ordered))
            for index, path in enumerate(ordered):
                path_count = quotient + (1 if index < remainder else 0)
                for u, v in zip(path, path[1:]):
                    matrix[u, v] += path_count
    return matrix


def physical_metrics(
    matrix: np.ndarray,
    multiplicity: dict[Edge, int],
    direct_total: float,
) -> dict[str, float | int]:
    topology_mask = np.zeros_like(matrix, dtype=bool)
    for edge in multiplicity:
        topology_mask[edge] = True
    if np.any(matrix[~topology_mask]):
        source, destination = map(int, np.argwhere((matrix > 0) & ~topology_mask)[0])
        raise ValueError(f"traffic used non-topology edge {source}->{destination}")
    per_cable_loads: list[float] = []
    for edge, count in multiplicity.items():
        per_cable = float(matrix[edge]) / count
        per_cable_loads.extend([per_cable] * count)
    loads = np.asarray(per_cable_loads, dtype=np.float64)
    average = float(loads.mean())
    maximum = float(loads.max())
    return {
        "physical_hop_bytes_in_token_units": int(matrix.sum()),
        "bandwidth_tax": float(matrix.sum()) / direct_total,
        "physical_directed_cables": int(loads.size),
        "average_per_cable_load": average,
        "maximum_per_cable_load": maximum,
        "maximum_over_average_per_cable_load": maximum / average,
        "p99_over_average_per_cable_load": float(np.percentile(loads, 99)) / average,
    }


def train_weights(
    args: argparse.Namespace,
    adjacency: dict[int, set[int]],
    multiplicity: dict[Edge, int],
    external: np.ndarray,
    top_k: int,
) -> tuple[dict[Edge, float], dict]:
    edges = sorted(multiplicity)
    # Parallel cables behave as one board edge with proportionally larger
    # capacity, so their initial routing cost is inversely proportional to
    # multiplicity.
    log_costs = {edge: -math.log(multiplicity[edge]) for edge in edges}
    history = []
    best_costs: dict[Edge, float] = {}
    best_maximum = math.inf
    best_iteration = -1
    physical_cable_count = sum(multiplicity.values())

    for iteration in range(args.training_iterations + 1):
        costs = {edge: math.exp(value) for edge, value in log_costs.items()}
        matrices = []
        started = time.monotonic()
        for seed in args.training_seeds:
            result = route(
                args,
                adjacency,
                external,
                top_k=top_k,
                tokens=args.training_tokens,
                seed=seed,
                policy="source_local_weighted_edge_balance_lookahead",
                link_costs=costs,
            )
            matrices.append(bytes_matrix_dispatch_decomposed(result).astype(np.float64))
        matrix = np.mean(matrices, axis=0)
        average = float(matrix.sum()) / physical_cable_count
        normalized = {
            edge: float(matrix[edge]) / multiplicity[edge] for edge in edges
        }
        maximum = max(normalized.values())
        row = {
            "iteration": iteration,
            "maximum_over_average_per_cable_load": maximum / average,
            "maximum_per_cable_load": maximum,
            "seconds": time.monotonic() - started,
        }
        history.append(row)
        print(
            f"[train k={top_k}] iteration={iteration} "
            f"max/avg={row['maximum_over_average_per_cable_load']:.6f} "
            f"seconds={row['seconds']:.1f}",
            flush=True,
        )
        if maximum < best_maximum:
            best_maximum = maximum
            best_costs = dict(costs)
            best_iteration = iteration
        if iteration == args.training_iterations:
            break
        for edge in edges:
            relative_excess = normalized[edge] / average - 1.0
            log_costs[edge] += args.learning_rate * relative_excess
        # Center with cable multiplicity so a double-capacity edge contributes
        # twice, matching the physical-cable spread objective.
        center = sum(
            log_costs[edge] * multiplicity[edge] for edge in edges
        ) / physical_cable_count
        lower, upper = math.log(0.05), math.log(20.0)
        for edge in edges:
            log_costs[edge] = min(upper, max(lower, log_costs[edge] - center))

    artifact = {
        "format": "boardfly_capacity_weighted_lookahead_costs_v1",
        "configuration": {
            "nodes": args.nodes,
            "num_experts": args.num_experts,
            "top_k": top_k,
            "training_tokens_per_node": args.training_tokens,
            "training_seeds": list(args.training_seeds),
            "iterations": args.training_iterations,
            "learning_rate": args.learning_rate,
            "topology": display_path(args.topology),
            "distribution_file": display_path(args.distribution_file),
        },
        "best_iteration": best_iteration,
        "best_maximum_per_cable_load": best_maximum,
        "history": history,
        "link_costs": {
            f"{u}->{v}": best_costs[(u, v)] for u, v in edges
        },
    }
    return best_costs, artifact


def write_outputs(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    rows = payload["results"]
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--topology", type=Path,
        default=HERE / "generated/boardfly_256b_32g_seedb04df17.json",
    )
    parser.add_argument(
        "--distribution-file", type=Path,
        default=REPO_ROOT / "extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json",
    )
    parser.add_argument("--nodes", type=int, default=256)
    parser.add_argument("--num-experts", type=int, default=1024)
    parser.add_argument("--tokens-per-node", type=int, default=5120)
    parser.add_argument("--top-k", type=int, nargs="+", default=[8, 10, 12])
    parser.add_argument("--evaluation-seeds", type=parse_int, nargs="+", default=[0xDEADBEEF])
    parser.add_argument("--training-seeds", type=parse_int, nargs="+", default=[0x0BADF00D])
    parser.add_argument("--training-tokens", type=int, default=512)
    parser.add_argument("--training-iterations", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/dispatch_5k")
    args = parser.parse_args()
    args.topology = args.topology.resolve()
    args.distribution_file = args.distribution_file.resolve()
    args.output_dir = args.output_dir.resolve()
    args.evaluation_seeds = tuple(args.evaluation_seeds)
    args.training_seeds = tuple(args.training_seeds)
    if set(args.evaluation_seeds) & set(args.training_seeds):
        parser.error("training and evaluation seeds must be disjoint")

    adjacency, multiplicity, topology = load_topology(args.topology)
    if len(adjacency) != args.nodes:
        parser.error("topology node count does not match --nodes")
    external = load_external_matrix(
        str(args.distribution_file), args.num_experts,
        allow_expert_extrapolation=True,
    )
    if external is None:
        raise RuntimeError("failed to load file traffic distribution")

    all_rows = []
    weight_files = {}
    for top_k in args.top_k:
        costs, artifact = train_weights(
            args, adjacency, multiplicity, external, top_k
        )
        weight_path = args.output_dir / "weights" / f"weighted_tree_k{top_k}.json"
        weight_path.parent.mkdir(parents=True, exist_ok=True)
        weight_path.write_text(
            json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        weight_files[str(top_k)] = display_path(weight_path)

        for seed in args.evaluation_seeds:
            print(f"[evaluate] seed=0x{seed:x} k={top_k} piggyback", flush=True)
            started = time.monotonic()
            piggyback = route(
                args,
                adjacency,
                external,
                top_k=top_k,
                tokens=args.tokens_per_node,
                seed=seed,
                policy="lookahead_distance_reduction",
            )
            direct = bytes_matrix_dispatch_flat(piggyback)
            direct_total = float(direct.sum())
            noopt = noopt_matrix(piggyback.total_count, adjacency, args.nodes)
            piggyback_matrix = bytes_matrix_dispatch_decomposed(piggyback)
            elapsed = time.monotonic() - started
            for category, matrix in (
                ("no_optimization", noopt),
                ("piggyback_only", piggyback_matrix),
            ):
                all_rows.append({
                    "seed": seed,
                    "seed_hex": f"0x{seed:08x}",
                    "top_k": top_k,
                    "category": category,
                    "tokens_per_node": args.tokens_per_node,
                    "num_experts": args.num_experts,
                    **physical_metrics(matrix, multiplicity, direct_total),
                    "evaluation_seconds": elapsed,
                })

            print(f"[evaluate] seed=0x{seed:x} k={top_k} weighted", flush=True)
            started = time.monotonic()
            weighted = route(
                args,
                adjacency,
                external,
                top_k=top_k,
                tokens=args.tokens_per_node,
                seed=seed,
                policy="source_local_weighted_edge_balance_lookahead",
                link_costs=costs,
            )
            weighted_matrix = bytes_matrix_dispatch_decomposed(weighted)
            all_rows.append({
                "seed": seed,
                "seed_hex": f"0x{seed:08x}",
                "top_k": top_k,
                "category": "piggyback_weighted_tree",
                "tokens_per_node": args.tokens_per_node,
                "num_experts": args.num_experts,
                **physical_metrics(weighted_matrix, multiplicity, direct_total),
                "evaluation_seconds": time.monotonic() - started,
            })
            write_outputs(args.output_dir, {
                "configuration": {
                    "topology": display_path(args.topology),
                    "traffic": "file distribution tiled from 256 to 1024 experts",
                    "distribution_file": display_path(args.distribution_file),
                    "nodes": args.nodes,
                    "num_experts": args.num_experts,
                    "tokens_per_node": args.tokens_per_node,
                    "top_k": args.top_k,
                    "evaluation_seeds": list(args.evaluation_seeds),
                    "training_tokens_per_node": args.training_tokens,
                    "training_seeds": list(args.training_seeds),
                    "weight_training_iterations": args.training_iterations,
                    "link_model": "perfect striping over parallel physical cables",
                    "metrics": ["bandwidth_tax", "per_cable_load_spread"],
                },
                "weight_files": weight_files,
                "results": all_rows,
            })

    print(args.output_dir / "results.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
