#!/usr/bin/env python3
"""Train static directed-edge costs for source-local weighted lookahead.

The runtime policy remains decentralized: every source uses the same fixed
cost table plus counters for only its own dissemination trees. Training may
inspect aggregate link load offline and raises the cost of overloaded edges.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from gen_microbench_generalized import (  # noqa: E402
    bytes_matrix_dispatch_generalized_tree,
    compute_per_token_routing,
    load_adjacency,
    load_external_matrix,
    load_link_costs,
)


Edge = Tuple[int, int]


def parse_int(value: str) -> int:
    return int(value, 0)


def display_path(value: str) -> str:
    path = Path(value).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes-file", required=True)
    parser.add_argument("--distribution", choices=("uniform", "file"), default="file")
    parser.add_argument("--distribution-file")
    parser.add_argument("--output", required=True)
    parser.add_argument("--ep-size", type=int, default=128)
    parser.add_argument(
        "--active-ranks",
        nargs="+",
        type=int,
        default=None,
        help="physical ranks that source tokens and host experts",
    )
    parser.add_argument("--num-experts", type=int, default=4096)
    parser.add_argument("--tokens-per-rank", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--staged-path-policy",
        choices=(
            "source_local_weighted_edge_balance_lookahead",
            "source_local_weighted_edge_balance_direct_aware",
            "source_local_weighted_edge_balance_direct_first",
            "source_local_weighted_edge_balance_direct_first_fixed_background",
            "source_local_weighted_edge_balance_forwarding_aware",
            "source_local_weighted_edge_balance_optional_forwarding",
        ),
        default="source_local_weighted_edge_balance_lookahead",
        help="uniform-training routing policy for the emitted link-cost table",
    )
    parser.add_argument("--seed", type=parse_int, default=0xDEADBEEF)
    parser.add_argument(
        "--monte-carlo-samples",
        type=int,
        default=1,
        help=(
            "Number of independent workload realizations drawn from the "
            "single reproducible --seed stream for every optimizer update."
        ),
    )
    parser.add_argument(
        "--training-seeds",
        nargs="+",
        type=parse_int,
        help=(
            "Train one static cost table against several sampled workloads. "
            "When omitted, --seed is used for backward compatibility."
        ),
    )
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--minimum-cost", type=float, default=0.1)
    parser.add_argument("--maximum-cost", type=float, default=10.0)
    parser.add_argument(
        "--initial-costs-file",
        help="Continue training from a previously emitted link-cost artifact.",
    )
    return parser.parse_args()


def monte_carlo_sample_seeds(seed: int, samples: int) -> Tuple[int, ...]:
    """Derive deterministic independent substreams from one experiment seed."""
    if samples < 1:
        raise ValueError("Monte Carlo sample count must be positive")
    if samples == 1:
        return (seed,)
    sequence = np.random.SeedSequence(seed)
    derived = tuple(
        int(child.generate_state(1, dtype=np.uint32)[0])
        for child in sequence.spawn(samples - 1)
    )
    sample_seeds = (seed, *derived)
    if len(set(sample_seeds)) != len(sample_seeds):
        raise RuntimeError("derived duplicate Monte Carlo substream seeds")
    return sample_seeds


def route(
    args: argparse.Namespace,
    adjacency: Dict[int, set[int]],
    external: np.ndarray | None,
    costs: Dict[Edge, float],
    seed: int,
    staged_path_policy: str | None = None,
    link_load_offsets: Dict[Edge, float] | None = None,
) -> np.ndarray:
    routing = compute_per_token_routing(
        ep_size=args.ep_size,
        num_experts=args.num_experts,
        top_k=args.top_k,
        tokens_per_rank=args.tokens_per_rank,
        bytes_per_token=1,
        adjacency=adjacency,
        distribution=args.distribution,
        external_matrix=external,
        dirichlet_alpha=1e6,
        mid_policy="round_robin",
        seed=seed,
        exp_dispatch_mode="piggyback_generalized",
        staged_path_policy=staged_path_policy or args.staged_path_policy,
        max_hops=3,
        extrapolate_external_experts=args.distribution == "file",
        link_costs=costs,
        link_load_offsets=link_load_offsets,
        active_ranks=args.active_ranks,
    )
    return bytes_matrix_dispatch_generalized_tree(routing).astype(np.float64)


def metrics(matrix: np.ndarray, edge_mask: np.ndarray) -> dict[str, float]:
    loads = matrix[edge_mask]
    mean = float(loads.mean())
    maximum = float(loads.max())
    return {
        "total_edge_load": float(loads.sum()),
        "mean_edge_load": mean,
        "maximum_edge_load": maximum,
        "maximum_over_average_edge_load": maximum / mean,
    }


def main() -> int:
    args = parse_args()
    args.active_ranks = tuple(
        range(args.ep_size) if args.active_ranks is None else args.active_ranks
    )
    if not args.active_ranks or len(set(args.active_ranks)) != len(args.active_ranks):
        raise SystemExit("--active-ranks must be nonempty and unique")
    if any(rank < 0 or rank >= args.ep_size for rank in args.active_ranks):
        raise SystemExit("--active-ranks contains a rank outside [0, ep_size)")
    if args.num_experts % len(args.active_ranks) != 0:
        raise SystemExit(
            "--num-experts must be divisible by the number of active ranks"
        )
    if args.training_seeds and args.monte_carlo_samples != 1:
        raise SystemExit(
            "--training-seeds is the legacy explicit-workload interface and "
            "cannot be combined with --monte-carlo-samples"
        )
    sampling_mode = (
        "explicit_seeds" if args.training_seeds else "seeded_monte_carlo_substreams"
    )
    training_seeds: Sequence[int] = (
        tuple(args.training_seeds)
        if args.training_seeds
        else monte_carlo_sample_seeds(args.seed, args.monte_carlo_samples)
    )
    if len(set(training_seeds)) != len(training_seeds):
        raise SystemExit("--training-seeds must not contain duplicates")
    adjacency = load_adjacency(args.routes_file, args.ep_size)
    external = None
    if args.distribution == "file":
        if not args.distribution_file:
            raise SystemExit("--distribution=file requires --distribution-file")
        external = load_external_matrix(
            args.distribution_file,
            args.num_experts,
            allow_expert_extrapolation=True,
        )
        if external is None:
            raise SystemExit("failed to load/extrapolate the file distribution")

    edges = sorted(
        (source, destination)
        for source, destinations in adjacency.items()
        for destination in destinations
    )
    edge_mask = np.zeros((args.ep_size, args.ep_size), dtype=bool)
    for edge in edges:
        edge_mask[edge] = True

    fixed_background_policy = (
        args.staged_path_policy in {
            "source_local_weighted_edge_balance_direct_first_fixed_background",
            "source_local_weighted_edge_balance_forwarding_aware",
            "source_local_weighted_edge_balance_optional_forwarding",
        }
    )
    if fixed_background_policy and args.distribution != "uniform":
        raise SystemExit("fixed-background tables must be trained on uniform traffic")

    offset_rates: Dict[Edge, float] = {}
    if fixed_background_policy:
        if args.initial_costs_file:
            initial_payload = json.loads(
                Path(args.initial_costs_file).read_text(encoding="utf-8")
            )
            if initial_payload.get("policy") != args.staged_path_policy:
                raise SystemExit("initial fixed-background artifact has the wrong policy")
            serialized_rates = initial_payload.get("link_load_offset_rates", {})
            offset_rates = {
                tuple(int(part) for part in key.split("->", 1)): float(value)
                for key, value in serialized_rates.items()
            }
            if set(offset_rates) != set(edges):
                raise SystemExit("initial fixed-background artifact has incomplete offsets")
        else:
            # The background is the expected full physical load of the
            # uniform-trained forced-direct BATON policy. It is computed from
            # the same MC substreams but never from a held-out runtime file.
            unit_costs = {edge: 1.0 for edge in edges}
            background_samples = [
                route(
                    args, adjacency, external, unit_costs, seed,
                    staged_path_policy="source_local_weighted_edge_balance_lookahead",
                )
                for seed in training_seeds
            ]
            background = np.mean(background_samples, axis=0)
            offset_rates = {
                edge: float(background[edge]) / args.tokens_per_rank
                for edge in edges
            }
        link_load_offsets = {
            edge: offset_rates[edge] * args.tokens_per_rank
            for edge in edges
        }
    else:
        link_load_offsets = {}

    initial_costs = (
        load_link_costs(args.initial_costs_file)
        if args.initial_costs_file else {}
    )
    missing = set(edges) - set(initial_costs) if initial_costs else set()
    if missing:
        raise SystemExit(
            f"initial cost table is missing {len(missing)} topology edges"
        )
    log_costs = {
        edge: math.log(initial_costs.get(edge, 1.0))
        for edge in edges
    }
    best_costs: Dict[Edge, float] = {}
    best_metrics: dict[str, float] | None = None
    best_iteration = -1
    history = []

    for iteration in range(args.iterations + 1):
        costs = {edge: math.exp(value) for edge, value in log_costs.items()}
        started = time.monotonic()
        seed_matrices = [
            route(
                args, adjacency, external, costs, seed,
                link_load_offsets=link_load_offsets,
            )
            for seed in training_seeds
        ]
        matrix = np.mean(seed_matrices, axis=0)
        row = metrics(matrix, edge_mask)
        row["worst_sample_maximum_over_average_edge_load"] = max(
            metrics(seed_matrix, edge_mask)["maximum_over_average_edge_load"]
            for seed_matrix in seed_matrices
        )
        # Backward-compatible field name for existing result builders.
        row["worst_seed_maximum_over_average_edge_load"] = row[
            "worst_sample_maximum_over_average_edge_load"
        ]
        row["iteration"] = iteration
        row["seconds"] = time.monotonic() - started
        history.append(row)
        if (best_metrics is None
                or row["maximum_edge_load"] < best_metrics["maximum_edge_load"]
                or (
                    row["maximum_edge_load"] == best_metrics["maximum_edge_load"]
                    and row["maximum_over_average_edge_load"]
                    < best_metrics["maximum_over_average_edge_load"]
                )):
            best_metrics = dict(row)
            best_costs = dict(costs)
            best_iteration = iteration
        print(
            f"iteration={iteration:02d} "
            f"max/avg={row['maximum_over_average_edge_load']:.6f} "
            f"max={row['maximum_edge_load']:.0f} "
            f"total={row['total_edge_load']:.0f} "
            f"samples={len(training_seeds)} "
            f"seconds={row['seconds']:.3f}",
            flush=True,
        )
        if iteration == args.iterations:
            break

        loads = matrix[edge_mask]
        average = float(loads.mean())
        for edge in edges:
            relative_excess = matrix[edge] / average - 1.0
            log_costs[edge] += args.learning_rate * relative_excess

        # Only relative costs matter. Keep their geometric mean at one and
        # bound the controller so one noisy iteration cannot freeze an edge.
        center = sum(log_costs.values()) / len(log_costs)
        lower = math.log(args.minimum_cost)
        upper = math.log(args.maximum_cost)
        for edge in edges:
            log_costs[edge] = min(upper, max(lower, log_costs[edge] - center))

    assert best_metrics is not None
    payload = {
        "format": (
            "source_local_weighted_lookahead_link_costs_v2_fixed_background"
            if fixed_background_policy
            else "source_local_weighted_lookahead_link_costs_v1"
        ),
        "policy": args.staged_path_policy,
        "semantics": (
            "runtime tie score is expected uniform physical-edge background "
            "plus projected source-local edge load, multiplied by static "
            "directed-edge cost; larger score is less desirable"
            if fixed_background_policy else
            "runtime tie score is projected source-local edge load multiplied "
            "by static directed-edge cost; larger cost is less desirable"
        ),
        "configuration": {
            "ep_size": args.ep_size,
            "active_ranks": list(args.active_ranks),
            "active_rank_count": len(args.active_ranks),
            "num_experts": args.num_experts,
            "tokens_per_rank": args.tokens_per_rank,
            "top_k": args.top_k,
            "staged_path_policy": args.staged_path_policy,
            "seed": args.seed,
            "sampling_mode": sampling_mode,
            "monte_carlo_seed": args.seed,
            "monte_carlo_samples": (
                args.monte_carlo_samples if not args.training_seeds
                else len(training_seeds)
            ),
            "monte_carlo_sample_seeds": list(training_seeds),
            "training_seeds": list(training_seeds),
            "routes_file": display_path(args.routes_file),
            "distribution": args.distribution,
            "distribution_file": (
                display_path(args.distribution_file)
                if args.distribution_file else None
            ),
            "iterations": args.iterations,
            "learning_rate": args.learning_rate,
            "minimum_cost": args.minimum_cost,
            "maximum_cost": args.maximum_cost,
            "fixed_background": (
                {
                    "enabled": True,
                    "reference_policy": (
                        "source_local_weighted_edge_balance_lookahead"
                    ),
                    "reference_costs": "unit",
                    "distribution": "uniform",
                    "normalization": "global physical-edge tokens per token/rank",
                    "monte_carlo_sample_seeds": list(training_seeds),
                }
                if fixed_background_policy else {"enabled": False}
            ),
            "initial_costs_file": (
                str(Path(args.initial_costs_file).resolve().relative_to(REPO_ROOT))
                if args.initial_costs_file
                and Path(args.initial_costs_file).resolve().is_relative_to(REPO_ROOT)
                else args.initial_costs_file
            ),
        },
        "best_iteration": best_iteration,
        "best_metrics": best_metrics,
        "history": history,
        "link_costs": {
            f"{source}->{destination}": best_costs[(source, destination)]
            for source, destination in edges
        },
        "link_load_offset_rates": {
            f"{source}->{destination}": offset_rates[(source, destination)]
            for source, destination in edges
        } if fixed_background_policy else {},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"best_iteration={best_iteration}")
    print(f"output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
