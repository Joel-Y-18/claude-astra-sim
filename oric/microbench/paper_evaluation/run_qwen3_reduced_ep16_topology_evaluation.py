#!/usr/bin/env python3
"""Evaluate reduced Qwen3 EP128 traffic on the common 16-GPU EP topology.

The recorded 128x128 source/expert marginal matrix is reduced reproducibly to
64 virtual experts.  A fixed random pairing merges two original experts into
each virtual expert, and a second fixed permutation places four virtual experts
on every GPU.  Each resident source expert contributes exactly 1,280 tokens,
so every GPU originates 5,120 tokens.  Each token samples eight distinct
destination experts from that source expert's reduced recorded distribution.

All five policies consume the exact same realized token picks. BATON link
costs are trained only on independent uniform traffic (one 1,000-token/GPU
Monte Carlo workload), never on the recorded Qwen3 distribution.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import networkx as nx
import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MIXNET = REPO / "oric/microbench/mixnet"
GENERALIZED = REPO / "oric/microbench/generalized_expander"
sys.path.insert(0, str(MIXNET))
sys.path.insert(0, str(GENERALIZED))

from analyze_generalized_bw import matrix_stats  # noqa: E402
from run_astra_comparison import (  # noqa: E402
    astra,
    generator_command,
    graph_routes,
    matrix_from_meta,
    optimize_topology_graph,
    overlay_trace,
    row,
    train_uniform_weights,
    weighted_generator_command,
)
from run_mixnet_comparison import graph_from_adjacency  # noqa: E402


ORIGINAL_EXPERTS = 128
NODES = 16
EXPERTS = 64
EXPERTS_PER_GPU = 4
DEGREE = 8
TOP_K = 8
TOKENS_PER_GPU = 5_120
TOKENS_PER_SOURCE_EXPERT = TOKENS_PER_GPU // EXPERTS_PER_GPU
HIDDEN_SIZE = 7_168
BYTES_PER_VALUE = 2
BYTES_PER_TOKEN = HIDDEN_SIZE * BYTES_PER_VALUE
PAIRING_SEED = 0x128064
PLACEMENT_SEED = 0xC0FFEE
WEIGHT_TRAINING_SEED = 0x0BADF00D
DEFAULT_SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
DEFAULT_INPUT = Path("/Users/oric/Downloads/traffic_matrix_ep128_8k_layer00.txt")
DEFAULT_OUTPUT = HERE / "artifacts/correlated_zipf_topology/16n/qwen3_reduced_dispatch"
BASELINE_GRAPH = REPO / (
    "oric/expander_switch_graph/"
    "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
    "connected_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
)
BASELINE_ROUTES = REPO / (
    "oric/expander_switch_graph/"
    "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
    "routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
)

CATEGORY_ORDER = (
    "shared_switch",
    "expander_naive_routing",
    "expander_weighted_tree_uniform_train",
    "optimized_graph_8_naive",
    "topology_optimized_weighted_routing",
)


def parse_ints(value: str) -> tuple[int, ...]:
    values = tuple(int(item, 0) for item in value.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return values


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    materialized = list(rows)
    fields: list[str] = []
    for item in materialized:
        fields.extend(field for field in item if field not in fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)


def load_full_counts(path: Path) -> tuple[np.ndarray, str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    matrix = np.asarray(json.loads(raw), dtype=np.int64)
    if matrix.shape != (ORIGINAL_EXPERTS, ORIGINAL_EXPERTS):
        raise ValueError(f"{path} has shape {matrix.shape}; expected (128, 128)")
    original_bytes_per_pick = 4_096 * BYTES_PER_VALUE
    if np.any(matrix < 0) or np.any(matrix % original_bytes_per_pick):
        raise ValueError("Qwen3 matrix entries must be nonnegative multiples of 8,192 bytes")
    if np.any(np.diag(matrix)):
        raise ValueError("the recorded file must omit local traffic on its diagonal")
    counts = matrix // original_bytes_per_pick
    local = 8_000 * TOP_K - counts.sum(axis=1)
    if np.any(local < 0) or np.any(local > 8_000):
        raise ValueError("inferred local expert counts are outside [0, 8000]")
    counts[np.arange(ORIGINAL_EXPERTS), np.arange(ORIGINAL_EXPERTS)] = local
    if not np.all(counts.sum(axis=1) == 8_000 * TOP_K):
        raise AssertionError("original source marginals do not total 8,000 x top-8")
    return counts, digest


def reduce_and_place(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair 128 identities into 64, then permute those identities onto GPUs."""
    pairing = np.random.default_rng(PAIRING_SEED).permutation(ORIGINAL_EXPERTS).reshape(EXPERTS, 2)
    flat = pairing.ravel()
    paired = counts[np.ix_(flat, flat)].reshape(EXPERTS, 2, EXPERTS, 2).sum(axis=(1, 3))
    placement = np.random.default_rng(PLACEMENT_SEED).permutation(EXPERTS)
    placed = paired[np.ix_(placement, placement)]
    if np.any(placed.sum(axis=1) <= 0):
        raise ValueError("reduction produced an empty source-expert distribution")
    return placed, pairing, placement


def sample_fixed_picks(distribution: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample exactly 1,280 tokens from each of four source experts per GPU."""
    picks = np.empty((NODES, TOKENS_PER_GPU, TOP_K), dtype=np.uint8)
    source_expert = np.empty((NODES, TOKENS_PER_GPU), dtype=np.uint8)
    children = np.random.SeedSequence(seed).spawn(EXPERTS)
    for gpu in range(NODES):
        blocks: list[np.ndarray] = []
        source_blocks: list[np.ndarray] = []
        for expert in range(gpu * EXPERTS_PER_GPU, (gpu + 1) * EXPERTS_PER_GPU):
            probabilities = distribution[expert].astype(np.float64)
            probabilities /= probabilities.sum()
            rng = np.random.default_rng(children[expert])
            gumbel = -np.log(-np.log(rng.uniform(1e-30, 1.0, (TOKENS_PER_SOURCE_EXPERT, EXPERTS))))
            scores = np.log(probabilities + 1e-30)[None, :] + gumbel
            block = np.argpartition(-scores, TOP_K - 1, axis=1)[:, :TOP_K].astype(np.uint8)
            blocks.append(block)
            source_blocks.append(np.full(TOKENS_PER_SOURCE_EXPERT, expert, dtype=np.uint8))
        combined = np.concatenate(blocks)
        combined_sources = np.concatenate(source_blocks)
        order = np.random.default_rng(seed ^ 0x51A00000 ^ gpu).permutation(TOKENS_PER_GPU)
        picks[gpu] = combined[order]
        source_expert[gpu] = combined_sources[order]
    if np.any(np.diff(np.sort(picks, axis=2), axis=2) == 0):
        raise AssertionError("sampled token contains a repeated destination expert")
    for gpu in range(NODES):
        observed = np.bincount(source_expert[gpu], minlength=EXPERTS)
        expected = np.zeros(EXPERTS, dtype=np.int64)
        expected[gpu * EXPERTS_PER_GPU:(gpu + 1) * EXPERTS_PER_GPU] = TOKENS_PER_SOURCE_EXPERT
        if not np.array_equal(observed, expected):
            raise AssertionError("source-expert token quota changed during sampling")
    return picks, source_expert


def endpoint_token_matrix(picks: np.ndarray) -> np.ndarray:
    matrix = np.zeros((NODES, NODES), dtype=np.int64)
    destination_gpus = picks.astype(np.int64) // EXPERTS_PER_GPU
    for source in range(NODES):
        for row_picks in destination_gpus[source]:
            destinations = np.unique(row_picks)
            destinations = destinations[destinations != source]
            matrix[source, destinations] += 1
    return matrix


def prepare_seed_inputs(
    output: Path, reduced: np.ndarray, seed: int, force: bool,
) -> tuple[Path, Path, np.ndarray]:
    seed_dir = output / "inputs" / f"seed{seed:08x}"
    picks_path = seed_dir / "expert_picks.npz"
    if force or not picks_path.is_file():
        picks, source_expert = sample_fixed_picks(reduced, seed)
        seed_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(picks_path, expert_picks=picks, source_expert_by_token=source_expert)
    else:
        with np.load(picks_path, allow_pickle=False) as archive:
            picks = np.asarray(archive["expert_picks"], dtype=np.uint8)
            source_expert = np.asarray(archive["source_expert_by_token"], dtype=np.uint8)
        if picks.shape != (NODES, TOKENS_PER_GPU, TOP_K):
            raise ValueError(f"cached picks have shape {picks.shape}")
        for gpu in range(NODES):
            local = source_expert[gpu]
            for expert in range(gpu * 4, (gpu + 1) * 4):
                if int(np.count_nonzero(local == expert)) != TOKENS_PER_SOURCE_EXPERT:
                    raise ValueError("cached source-expert token quotas are incompatible")
    endpoint_tokens = endpoint_token_matrix(picks)
    distribution_path = seed_dir / "distribution.json"
    gpu_distribution = reduced.reshape(NODES, EXPERTS_PER_GPU, EXPERTS).sum(axis=1).astype(np.float64)
    gpu_distribution /= gpu_distribution.sum(axis=1, keepdims=True)
    write_json(distribution_path, {
        "num_ranks": NODES,
        "num_experts": EXPERTS,
        "traffic_matrices": {"all_iterations": gpu_distribution.tolist()},
        "note": "fixed expert_picks are authoritative; this matrix is the aggregate per-GPU marginal",
    })
    write_json(seed_dir / "endpoint_traffic.json", {
        "seed": f"0x{seed:08x}",
        "matrix_tokens": endpoint_tokens.tolist(),
        "matrix_bytes": (endpoint_tokens * BYTES_PER_TOKEN).tolist(),
        "off_diagonal_mean_tokens": float(endpoint_tokens.sum() / (NODES * (NODES - 1))),
        "off_diagonal_stddev_tokens": float(endpoint_tokens[~np.eye(NODES, dtype=bool)].std()),
        "off_diagonal_cv": float(
            endpoint_tokens[~np.eye(NODES, dtype=bool)].std()
            / endpoint_tokens[~np.eye(NODES, dtype=bool)].mean()
        ),
    })
    return picks_path, distribution_path, endpoint_tokens


def checkpoint(path: Path, rows: dict[tuple[int, str], dict[str, Any]], seeds: tuple[int, ...]) -> None:
    ordered = [rows[(seed, category)] for seed in seeds for category in CATEGORY_ORDER if (seed, category) in rows]
    write_csv(path, ordered)


def run(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    original_counts, digest = load_full_counts(args.input)
    reduced, pairing, placement = reduce_and_place(original_counts)
    write_json(args.output_dir / "inputs/reduction.json", {
        "source_file": str(args.input.resolve()),
        "source_sha256": digest,
        "method": "seeded random 2-to-1 identity pairing; sum each 2x2 source/destination block; seeded random balanced placement",
        "pairing_seed": f"0x{PAIRING_SEED:08x}",
        "placement_seed": f"0x{PLACEMENT_SEED:08x}",
        "virtual_expert_to_original_experts_before_placement": pairing.tolist(),
        "placed_expert_to_virtual_expert": placement.tolist(),
        "placed_expert_to_original_experts": pairing[placement].tolist(),
        "gpu_to_placed_experts": np.arange(EXPERTS).reshape(NODES, EXPERTS_PER_GPU).tolist(),
        "reduced_counts": reduced.tolist(),
    })

    baseline = graph_from_adjacency(BASELINE_GRAPH, NODES, DEGREE)
    results_path = args.output_dir / "results.csv"
    rows: dict[tuple[int, str], dict[str, Any]] = {}
    if results_path.is_file() and not args.force:
        for item in csv.DictReader(results_path.open(encoding="utf-8")):
            item["engine"] = "astra_sim"
            rows[(int(item["seed"]), item["design"])] = dict(item)

    system = REPO / "oric/microbench/configs/system/1D_16npus.json"
    graph_network = REPO / "oric/microbench/configs/network/1D_16npus_fc.yml"
    switch_network = REPO / "oric/microbench/configs/network/1D_16npus_shared_switch.yml"
    baseline_costs: Path | None = None

    for seed in args.seeds:
        picks_path, distribution_path, endpoint_tokens = prepare_seed_inputs(
            args.output_dir, reduced, seed, args.force,
        )
        endpoint_bytes = endpoint_tokens * BYTES_PER_TOKEN
        switch_bytes = float(endpoint_bytes.sum())
        seed_dir = args.output_dir / f"seed{seed:08x}"
        runtime = SimpleNamespace(
            output_dir=seed_dir,
            nodes=NODES,
            experts=EXPERTS,
            top_k=TOP_K,
            tokens_per_rank=TOKENS_PER_GPU,
            token_coalescing_factor=1,
            hidden_size=HIDDEN_SIZE,
            runtime_hidden_size=HIDDEN_SIZE,
            bytes_per_value=BYTES_PER_VALUE,
            packet_kib=args.packet_kib,
            phase=args.phase,
            experts_compute=args.experts_compute,
            intermediate_size=args.intermediate_size,
            seed=seed,
            endpoint_placement_seed=None,
            expert_picks_file=picks_path,
            system=system,
            graph_network=graph_network,
            docker_bin=args.docker_bin,
            astra_image=args.astra_image,
            cleanup_traces=not args.keep_traces,
            force=args.force,
            weight_training_tokens_per_rank=1_000,
            weight_training_seed=WEIGHT_TRAINING_SEED,
            weight_training_monte_carlo_samples=1,
            weight_training_iterations=3,
            weight_training_maximum_refinements=1,
            weight_training_learning_rate=0.05,
            weighted_staged_path_policy="source_local_weighted_edge_balance_lookahead",
            optimizer_iterations=args.optimizer_iterations,
            topology_search_trials=args.topology_search_trials,
            topology_direct_seed_iterations=args.topology_direct_seed_iterations,
            topology_direct_seed_restarts=args.topology_direct_seed_restarts,
            topology_random_routed_restarts=0,
            topology_objective="naive",
            topology_baton_random_restarts=0,
            topology_baton_refine_iterations=0,
            topology_baton_sample_tokens=0,
        )

        def save(item: dict[str, Any]) -> None:
            item.update({
                "workload": "qwen3_reduced_128_to_64",
                "engine": "astra_sim",
                "phase": args.phase,
                "experts_compute": args.experts_compute if args.phase == "both" else "not_applicable",
                "intermediate_size": args.intermediate_size if args.phase == "both" else "",
                "tokens_per_source_expert": TOKENS_PER_SOURCE_EXPERT,
                "expert_pairing_seed": PAIRING_SEED,
                "expert_placement_seed": PLACEMENT_SEED,
                "endpoint_stddev_tokens": float(endpoint_tokens[~np.eye(NODES, dtype=bool)].std()),
                "endpoint_cv": float(
                    endpoint_tokens[~np.eye(NODES, dtype=bool)].std()
                    / endpoint_tokens[~np.eye(NODES, dtype=bool)].mean()
                ),
            })
            rows[(seed, item["design"])] = item
            checkpoint(results_path, rows, args.seeds)

        if (seed, "shared_switch") not in rows:
            if args.phase == "both":
                root = generator_command(
                    runtime, f"shared_switch_seed{seed:08x}", distribution_path,
                    BASELINE_ROUTES, variant="switch",
                )
                wall = astra(runtime, root, "switch", switch_network, "switch", switch=True)
            else:
                root = overlay_trace(
                    seed_dir / "traces", f"shared_switch_seed{seed:08x}", endpoint_bytes,
                    lambda source, destination: source != destination, force=args.force,
                )
                wall = astra(runtime, root, "overlay", switch_network, "switch", switch=True)
            item = row(0.0, seed, "shared_switch", wall, endpoint_bytes, switch_bytes)
            item["link_spread_max_over_avg"] = matrix_stats(endpoint_bytes / 100.0)["entry_maximum_divided_by_average"]
            item["spread_units"] = "bytes_per_GBps (100-GBps switch links)"
            save(item)

        if (seed, "expander_naive_routing") not in rows:
            root = generator_command(runtime, f"expander_naive_seed{seed:08x}", distribution_path, BASELINE_ROUTES)
            routed = matrix_from_meta(root)
            wall = astra(runtime, root, "expander", graph_network, "expander_naive")
            save(row(0.0, seed, "expander_naive_routing", wall, routed, switch_bytes))

        if baseline_costs is None and args.baseline_link_costs_file is not None:
            baseline_costs = args.baseline_link_costs_file
        if baseline_costs is None:
            # Store one traffic-independent artifact outside per-seed directories.
            weight_runtime = SimpleNamespace(**vars(runtime))
            weight_runtime.output_dir = args.output_dir / "baseline_uniform_training"
            baseline_costs = train_uniform_weights(weight_runtime, BASELINE_ROUTES, "baseline_qwen3_reduced")
        if (seed, "expander_weighted_tree_uniform_train") not in rows:
            root = weighted_generator_command(
                runtime, f"baton_seed{seed:08x}", distribution_path, BASELINE_ROUTES, baseline_costs,
            )
            routed = matrix_from_meta(root)
            wall = astra(runtime, root, "expander", graph_network, "baton")
            item = row(0.0, seed, "expander_weighted_tree_uniform_train", wall, routed, switch_bytes)
            item.update({
                "training_distribution": "uniform",
                "training_tokens_per_rank": 1_000,
                "training_monte_carlo_samples": 1,
                "link_costs_file": str(baseline_costs.relative_to(REPO)),
            })
            save(item)

        optimized_routes = seed_dir / "topologies/optimized_routes_16n_8d.json"
        if args.force or not optimized_routes.is_file():
            runtime_distribution = endpoint_tokens.astype(np.float64)
            row_sums = runtime_distribution.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            runtime_distribution /= row_sums
            optimized, objective = optimize_topology_graph(
                runtime, endpoint_tokens, runtime_distribution, args.topology_seed ^ seed, baseline,
            )
            graph_routes(optimized, optimized_routes, {
                "nodes": NODES,
                "degree": DEGREE,
                "diameter": nx.diameter(optimized),
                "traffic_aware": True,
                "runtime_seed": f"0x{seed:08x}",
                "source_sha256": digest,
                "optimization": "current multi-start direct seeding plus exact naive routed-load refinement",
                "objective": {
                    "peak_link_tokens": objective[0],
                    "wire_tokens": objective[1],
                    "squared_link_tokens": objective[2],
                },
            })

        if (seed, "optimized_graph_8_naive") not in rows:
            root = generator_command(
                runtime, f"topology_optimized_seed{seed:08x}", distribution_path, optimized_routes,
            )
            routed = matrix_from_meta(root)
            wall = astra(runtime, root, "expander", graph_network, "topology_optimized")
            save(row(0.0, seed, "optimized_graph_8_naive", wall, routed, switch_bytes))

        if (seed, "topology_optimized_weighted_routing") not in rows:
            costs = train_uniform_weights(runtime, optimized_routes, f"optimized_qwen3_reduced_seed{seed:08x}")
            root = weighted_generator_command(
                runtime, f"topology_optimized_baton_seed{seed:08x}", distribution_path, optimized_routes, costs,
            )
            routed = matrix_from_meta(root)
            wall = astra(runtime, root, "expander", graph_network, "topology_optimized_baton")
            item = row(0.0, seed, "topology_optimized_weighted_routing", wall, routed, switch_bytes)
            item.update({
                "training_distribution": "uniform",
                "training_tokens_per_rank": 1_000,
                "training_monte_carlo_samples": 1,
                "link_costs_file": str(costs.relative_to(REPO)),
            })
            save(item)

        switch_wall = float(rows[(seed, "shared_switch")]["wall_time_ms"])
        for category in CATEGORY_ORDER:
            rows[(seed, category)]["wall_time_vs_switch"] = (
                float(rows[(seed, category)]["wall_time_ms"]) / switch_wall
            )
        checkpoint(results_path, rows, args.seeds)

    configuration = {
        "workload": "Qwen3 layer-0 EP128 marginal matrix reduced to 64 experts on 16 GPUs",
        "input_file": str(args.input.resolve()),
        "input_sha256": digest,
        "nodes": NODES,
        "experts": EXPERTS,
        "experts_per_gpu": EXPERTS_PER_GPU,
        "tokens_per_gpu": TOKENS_PER_GPU,
        "tokens_per_source_expert": TOKENS_PER_SOURCE_EXPERT,
        "top_k": TOP_K,
        "hidden_size": HIDDEN_SIZE,
        "bytes_per_value": BYTES_PER_VALUE,
        "phase": args.phase,
        "experts_compute": args.experts_compute if args.phase == "both" else "not_applicable",
        "intermediate_size": args.intermediate_size if args.phase == "both" else None,
        "seeds": [f"0x{seed:08x}" for seed in args.seeds],
        "reduction": {
            "method": "seeded random 2-to-1 identity pairing and 2x2 block aggregation",
            "pairing_seed": f"0x{PAIRING_SEED:08x}",
            "placement_seed": f"0x{PLACEMENT_SEED:08x}",
            "mapping_file": "inputs/reduction.json",
        },
        "sampling": "for each GPU, independently sample 1,280 top-8 tokens without replacement from each of its four resident source-expert rows",
        "weight_training": {
            "distribution": "uniform",
            "tokens_per_rank": 1_000,
            "monte_carlo_samples": 1,
            "seed": f"0x{WEIGHT_TRAINING_SEED:08x}",
            "iterations": 3,
            "maximum_refinements": 1,
            "learning_rate": 0.05,
            "routing_policy": "source_local_weighted_edge_balance_lookahead",
        },
        "topology_optimization": {
            "objective": "exact naive routed-load bottleneck",
            "iterations_per_start": args.optimizer_iterations,
            "direct_seed_trials": args.topology_search_trials,
            "direct_seed_iterations": args.topology_direct_seed_iterations,
            "direct_seed_restarts": args.topology_direct_seed_restarts,
            "base_seed": f"0x{args.topology_seed:08x}",
        },
        "categories": list(CATEGORY_ORDER),
    }
    write_json(args.output_dir / "configuration.json", configuration)
    write_json(args.output_dir / "summary.json", {
        "configuration": configuration,
        "rows": [rows[(seed, category)] for seed in args.seeds for category in CATEGORY_ORDER],
    })
    print(results_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seeds", type=parse_ints, default=DEFAULT_SEEDS)
    parser.add_argument("--docker-bin", type=Path, default=Path(shutil.which("docker") or "/opt/homebrew/bin/docker"))
    parser.add_argument("--astra-image", default="astra-sim:latest")
    parser.add_argument("--packet-kib", type=int, default=1_000)
    parser.add_argument("--phase", choices=("dispatch", "both"), default="dispatch")
    parser.add_argument("--experts-compute", choices=("none", "sized"), default="sized")
    parser.add_argument("--intermediate-size", type=int, default=2_048)
    parser.add_argument(
        "--baseline-link-costs-file", type=Path,
        help="pre-trained MC1 x 1,000 V5.5 table for the fixed 16-node expander",
    )
    parser.add_argument("--topology-seed", type=lambda value: int(value, 0), default=0x70A0109)
    parser.add_argument("--optimizer-iterations", type=int, default=20_000)
    parser.add_argument("--topology-search-trials", type=int, default=6)
    parser.add_argument("--topology-direct-seed-iterations", type=int, default=6_000)
    parser.add_argument("--topology-direct-seed-restarts", type=int, default=3)
    parser.add_argument("--keep-traces", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"input matrix does not exist: {args.input}")
    if args.baseline_link_costs_file is not None and not args.baseline_link_costs_file.is_file():
        parser.error(f"baseline link-cost table does not exist: {args.baseline_link_costs_file}")
    if not args.docker_bin.is_file():
        parser.error(f"Docker client does not exist: {args.docker_bin}")
    try:
        args.output_dir.resolve().relative_to(REPO)
    except ValueError:
        parser.error("--output-dir must be inside the repository")
    return args


if __name__ == "__main__":
    run(parse_args())
