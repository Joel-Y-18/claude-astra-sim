#!/usr/bin/env python3
"""Run the topology-optimized portion of the 16-/32-node dispatch comparison.

This runner deliberately does *not* generate a switch or canonical BATON
baseline trace except when explicitly invoked with ``--designs switch``.  The
``weighted`` mode instead trains the current BATON
source-local weighted routing policy on uniform traffic for each generated
direct graph, then evaluates it on the requested runtime distribution.

For every requested file-distribution skew and seed it evaluates only:

* ``optimized_graph_8_naive``: a degree-8 graph obtained by minimizing the
  bottleneck of the exact no-reuse matrix emitted by the ASTRA trace generator;
* ``topology_optimized_6_plus_switch``: a degree-6 direct graph whose ports
  are assigned to the largest directed endpoint demands first, plus a parallel
  25 GB/s switch fallback
  for every non-neighbour pair.
* ``topology_optimized_weighted_routing``: the degree-8 direct graph above,
  with current BATON relay/tree routing and uniform-trained link costs.
* ``expander_naive_routing``: the original degree-8 expander with regular
  shortest-path routing and no load balancing.
* ``shared_switch``: the standalone 100-GB/s-per-GPU shared-switch baseline
  for the same sampled endpoint traffic.

The graph and switch portions of the hybrid use independent resources, so its
dispatch wall is ``max(graph_wall, switch_wall)``.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import networkx as nx
import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GENERALIZED = REPO / "oric/microbench/generalized_expander"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GENERALIZED))

from run_mixnet_comparison import (  # noqa: E402
    GRAPH_PORT_GBPS,
    MIXNET_SWITCH_GBPS,
    canonical_edge,
    graph_from_adjacency,
    load_file_distribution,
    mixnet_bottleneck_graph,
    optimize_direct_graph,
    optimize_routed_load_graph,
    random_regular_connected,
    routed_load_objective,
    sample_endpoint_traffic,
    skew_row,
)
from analyze_generalized_bw import matrix_stats  # noqa: E402
from gen_microbench_generalized import (  # noqa: E402
    compute_per_token_routing,
    make_compute,
    make_recv,
    make_send,
    write_comm_groups,
    write_variant,
)


PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
GENERATOR = GENERALIZED / "gen_microbench_generalized.py"
REMOTE_MEMORY = REPO / "examples/remote_memory/analytical/no_memory_expansion.json"
WEIGHT_TRAINER = GENERALIZED / "train_weighted_lookahead_costs.py"
DEFAULT_SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678, 0xFEEDFACE, 0xA5A5A5A5)
FAST_ZIPF_MAX_ELEMENT = 10_000
TOPOLOGY = {
    16: {
        "graph": REPO / "oric/expander_switch_graph/expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/connected_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json",
        "routes": REPO / "oric/expander_switch_graph/expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json",
        "distribution": REPO / "extern/MLSynth/distribution_files/traffic_matrix_16ranks_64experts_per_iteration.json",
        "experts": 64,
    },
    32: {
        "graph": REPO / "oric/expander_switch_graph/expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/connected_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json",
        "routes": REPO / "oric/expander_switch_graph/expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json",
        "distribution": REPO / "extern/MLSynth/distribution_files/traffic_matrix_32ranks_128experts_per_iteration.json",
        "experts": 128,
    },
}


def parse_float_list(value: str) -> Tuple[float, ...]:
    result = tuple(float(item) for item in value.split(",") if item.strip())
    if not result or any(item < 0.0 for item in result):
        raise argparse.ArgumentTypeError("skew parameters must be comma-separated non-negative values")
    return result


def parse_int_list(value: str) -> Tuple[int, ...]:
    result = tuple(int(item, 0) for item in value.split(",") if item.strip())
    if not result:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return result


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        fields.extend(field for field in row if field not in fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def suffix(exponent: float) -> str:
    return f"s{exponent:g}".replace(".", "p")


def seed_label(seed: int) -> str:
    return f"seed{seed:08x}"


def distribution_grouping_seed(args: argparse.Namespace, seed: int) -> int | None:
    """Return the seed used to group experts while constructing skew.

    ``evaluation`` reproduces the historical shuffled-placement study: the
    synthetic popularity groups come from the evaluation seed while runtime
    expert placement uses a separate fixed permutation.
    """
    if args.distribution_grouping == "evaluation":
        return None
    return args.endpoint_placement_seed


def fast_zipf_inverse_cdf(probability: float, support: int, skew: float) -> int:
    """Port FAST's bounded-Zipf inverse CDF from ``simulation/test.cpp``.

    FAST defines its synthetic pair sizes over integer support 1..10,000 and
    uses a skew parameter strictly between zero and one.  Keeping this formula
    avoids silently substituting NumPy's unbounded Zipf law, which has a
    different parameter domain and distribution.
    """
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    if not 0.0 < skew < 1.0:
        raise ValueError("FAST bounded-Zipf skew must be strictly between zero and one")
    tolerance = 0.01
    value = float(support) / 2.0
    target = probability * (
        12.0 * (support ** (1.0 - skew) - 1.0) / (1.0 - skew)
        + 6.0 - 6.0 * support ** (-skew)
        + skew - support ** (-1.0 - skew) * skew
    )
    for _iteration in range(100):
        power = value ** (-2.0 - skew)
        power_x = power * value
        power_x2 = power_x * value
        power_x3 = power_x2 * value
        numerator = (
            12.0 * (power_x3 - 1.0) / (1.0 - skew)
            + 6.0 * (1.0 - power_x2)
            + skew - power_x * skew
            - target
        )
        denominator = (
            12.0 * power_x2
            + 6.0 * skew * power_x
            + power * skew * (skew + 1.0)
        )
        updated = max(1.0, value - numerator / denominator)
        if abs(updated - value) <= tolerance:
            return min(support, int(updated))
        value = updated
    raise RuntimeError("FAST bounded-Zipf inverse CDF did not converge")


def fast_pair_weights(nodes: int, skew: float, seed: int) -> np.ndarray:
    """Independently sample every ordered GPU-pair weight as FAST does."""
    rng = np.random.default_rng(seed)
    probabilities = rng.random((nodes, nodes))
    weights = np.empty((nodes, nodes), dtype=np.int64)
    for source in range(nodes):
        for destination in range(nodes):
            weights[source, destination] = fast_zipf_inverse_cdf(
                float(probabilities[source, destination]), FAST_ZIPF_MAX_ELEMENT, skew,
            )
    np.fill_diagonal(weights, 0)
    return weights


def make_skewed_distribution(
    source: Path,
    output: Path,
    experts: int,
    exponent: float,
    *,
    nodes: int,
    seed: int,
    mode: str,
    zipf_offset: float = 1.0,
    placement_seed: int | None = None,
    correlated_global_mixture: float = 0.85,
    correlated_head_plateau: int = 4,
    correlated_global_rank_seed: int = 0xC011AB1E,
    correlated_local_rank_seed: int = 0x0010CA1,
) -> Path:
    """Transform a recorded expert distribution into a reproducible traffic file.

    ``link_bell`` is retained solely to reproduce the previous study.
    ``zipf_mandelbrot`` is a pairwise, seeded construction: it applies a
    Zipf--Mandelbrot weight to a deterministic ranking of each source's
    destination nodes, then uses iterative proportional fitting (IPF) to
    preserve the recorded off-diagonal source and destination marginals.
    """
    if ((mode == "link_bell" and exponent == 1.0)
            or (mode in ("zipf_mandelbrot", "fast_bounded_zipf") and exponent == 0.0)):
        return source
    raw = json.loads(source.read_text(encoding="utf-8"))
    normalized = load_file_distribution(source, experts)
    if mode not in (
        "link_bell", "zipf_mandelbrot", "correlated_zipf_mandelbrot",
        "fast_bounded_zipf",
    ):
        raise ValueError(f"unsupported skew mode: {mode}")
    if experts % nodes:
        raise ValueError("link-bell skew requires an integral experts-per-node mapping")
    # This is deliberately the same expert-to-node permutation used by
    # ``sample_endpoint_traffic``.  A distribution file therefore has one
    # unambiguous endpoint interpretation for a given seed.
    effective_placement_seed = seed if placement_seed is None else placement_seed
    permutation = np.random.default_rng(effective_placement_seed).permutation(experts)
    experts_per_node = experts // nodes
    groups = [permutation[target * experts_per_node:(target + 1) * experts_per_node] for target in range(nodes)]
    base_link_mass = np.stack([normalized[:, columns].sum(axis=1) for columns in groups], axis=1)
    if mode == "correlated_zipf_mandelbrot":
        if exponent < 0.0:
            raise ValueError("correlated Zipf--Mandelbrot alpha must be non-negative")
        if zipf_offset < 0.0:
            raise ValueError("correlated Zipf--Mandelbrot offset q must be non-negative")
        if not 0.0 <= correlated_global_mixture <= 1.0:
            raise ValueError("correlated global mixture must be in [0, 1]")
        if not 1 <= correlated_head_plateau <= experts:
            raise ValueError("correlated head plateau must be in [1, experts]")

        global_rng = np.random.default_rng(correlated_global_rank_seed)
        expert_pools = permutation.reshape(nodes, experts_per_node).copy()
        for destination in range(nodes):
            global_rng.shuffle(expert_pools[destination])
        global_order = np.asarray([
            expert_pools[destination, round_index]
            for round_index in range(experts_per_node)
            for destination in global_rng.permutation(nodes)
        ], dtype=np.int64)
        global_ranks = np.empty(experts, dtype=np.int64)
        global_ranks[global_order] = np.arange(1, experts + 1)
        global_distribution = np.power(
            np.maximum(global_ranks, correlated_head_plateau) + zipf_offset,
            -exponent,
        )
        global_distribution /= global_distribution.sum()

        local_rng = np.random.default_rng(correlated_local_rank_seed)
        local_distribution = np.empty((nodes, experts), dtype=np.float64)
        local_orders = []
        for source_node in range(nodes):
            local_order = local_rng.permutation(experts)
            local_orders.append(local_order.tolist())
            local_ranks = np.empty(experts, dtype=np.int64)
            local_ranks[local_order] = np.arange(1, experts + 1)
            weights = np.power(
                np.maximum(local_ranks, correlated_head_plateau) + zipf_offset,
                -exponent,
            )
            local_distribution[source_node] = weights / weights.sum()

        transformed = (
            correlated_global_mixture * global_distribution[None, :]
            + (1.0 - correlated_global_mixture) * local_distribution
        )
        transformed /= transformed.sum(axis=1, keepdims=True)
        raw["traffic_matrices"] = {"all_iterations": transformed.tolist()}
        raw["skew_transform"] = {
            "mode": mode,
            "formula": "p(source, expert) = rho * normalized((max(global_rank(expert),h)+q)^(-alpha)) + (1-rho) * normalized((max(source_local_rank(source,expert),h)+q)^(-alpha))",
            "alpha": exponent,
            "q": zipf_offset,
            "global_mixture_rho": correlated_global_mixture,
            "head_plateau_experts_h": correlated_head_plateau,
            "global_rank_seed": f"0x{correlated_global_rank_seed:08x}",
            "local_rank_seed": f"0x{correlated_local_rank_seed:08x}",
            "global_expert_order_hottest_first": global_order.tolist(),
            "global_rank_assignment": "placement-stratified: each block of N ranks contains one expert from every destination GPU",
            "local_expert_orders_hottest_first": local_orders,
            "expert_placement_seed": f"0x{effective_placement_seed:08x}",
            "source_file": str(source),
            "purpose": "retain persistent globally hot experts while preserving reproducible source-specific routing preferences",
        }
        write_json(output, raw)
        return output
    if mode == "fast_bounded_zipf":
        pair_weights = fast_pair_weights(nodes, exponent, seed)
        transformed = np.zeros((nodes, experts), dtype=np.float64)
        for destination, columns in enumerate(groups):
            transformed[:, columns] = pair_weights[:, destination, None] / experts_per_node
        transformed /= transformed.sum(axis=1, keepdims=True)
        raw["traffic_matrices"] = {"all_iterations": transformed.tolist()}
        raw["skew_transform"] = {
            "mode": mode,
            "formula": "Each ordered off-diagonal GPU pair is independently sampled with FAST's bounded-Zipf inverse CDF over integer support 1..10000; diagonal entries are zeroed. Each pair weight is divided equally among the destination GPU's experts, then each source row is normalized for fixed-token MoE sampling.",
            "fast_zipf_s": exponent,
            "support": [1, FAST_ZIPF_MAX_ELEMENT],
            "nodes": nodes,
            "seed": f"0x{seed:08x}",
            "rng": "NumPy PCG64 (the distribution and inverse-CDF formula match FAST; the seeded RNG makes the workload reproducible)",
            "expert_placement_seed": f"0x{effective_placement_seed:08x}",
            "source_file": str(source),
            "adaptation": "FAST samples GPU-pair sizes directly. BATON requires token-level top-k expert sets, so sampled pair weights are mapped uniformly to the four experts at each destination and source-normalized.",
            "citation": "FAST: An Efficient Scheduler for All-to-All GPU Communication, arXiv:2505.09764v3; released generator simulation/test.cpp",
        }
        raw["fast_pair_weights"] = pair_weights.tolist()
        write_json(output, raw)
        return output
    if mode == "zipf_mandelbrot":
        if exponent < 0.0:
            raise ValueError("Zipf--Mandelbrot alpha must be non-negative")
        if zipf_offset < 0.0:
            raise ValueError("Zipf--Mandelbrot offset q must be non-negative")
        mask = ~np.eye(nodes, dtype=bool)
        perturbed_mass = base_link_mass.copy()
        rank_rng = np.random.default_rng(seed ^ 0x5A1F0B1D)
        for source_node in range(nodes):
            destinations = np.flatnonzero(mask[source_node])
            ranked_destinations = rank_rng.permutation(destinations)
            ranks = np.empty(nodes, dtype=np.int64)
            ranks[ranked_destinations] = np.arange(1, nodes)
            weights = np.ones(nodes, dtype=np.float64)
            weights[destinations] = np.power(ranks[destinations] + zipf_offset, -exponent)
            # Mean-one scaling changes concentration, not total row demand.
            weights[destinations] /= weights[destinations].mean()
            perturbed_mass[source_node, destinations] *= weights[destinations]

        # IPF preserves the recorded source and destination marginal demand.
        # The diagonal is untouched because it does not enter remote dispatch.
        target_rows = (base_link_mass * mask).sum(axis=1)
        target_columns = (base_link_mass * mask).sum(axis=0)
        for _ in range(1_000):
            for source_node in range(nodes):
                destinations = np.flatnonzero(mask[source_node])
                perturbed_mass[source_node, destinations] *= target_rows[source_node] / perturbed_mass[source_node, destinations].sum()
            for destination in range(nodes):
                sources = np.flatnonzero(mask[:, destination])
                perturbed_mass[sources, destination] *= target_columns[destination] / perturbed_mass[sources, destination].sum()
        transformed = normalized.copy()
        for target, columns in enumerate(groups):
            ratio = np.divide(
                perturbed_mass[:, target], base_link_mass[:, target],
                out=np.ones(nodes, dtype=np.float64), where=base_link_mass[:, target] > 0,
            )
            transformed[:, columns] *= ratio[:, None]
        transformed /= transformed.sum(axis=1, keepdims=True)
        metadata = {
            "mode": mode,
            "formula": "For every source, seed-derived destination ranks r=1..N-1 receive mean-one weights (r+q)^(-alpha). IPF then restores the recorded off-diagonal source and destination marginals.",
            "alpha": exponent,
            "q": zipf_offset,
            "nodes": nodes,
            "seed": f"0x{seed:08x}",
            "rank_seed": f"0x{(seed ^ 0x5A1F0B1D):08x}",
            "marginals": "recorded off-diagonal source and destination link marginals preserved; self traffic untouched",
        }
        raw["traffic_matrices"] = {"all_iterations": transformed.tolist()}
        raw["skew_transform"] = {**metadata, "source_file": str(source)}
        write_json(output, raw)
        return output

    noise = np.random.default_rng(seed ^ 0xB311C0DE).normal(size=(nodes, nodes))
    mask = ~np.eye(nodes, dtype=bool)
    for _ in range(4):
        noise -= (noise * mask).sum(axis=1, keepdims=True) / mask.sum(axis=1, keepdims=True)
        noise -= (noise * mask).sum(axis=0, keepdims=True) / mask.sum(axis=0, keepdims=True)
        noise[~mask] = 0.0
    # Keep the bell a perturbation of the file distribution; a wider field
    # would make top-k sampling erase the original hotter-expert marginals.
    perturbed_mass = base_link_mass * np.exp(0.15 * np.log(exponent) * np.clip(noise, -1.5, 1.5))
    base_column_mass = base_link_mass.sum(axis=0)
    prior_power = 1.0 + 0.75 * np.log(exponent)
    target_column_mass = np.power(base_column_mass, prior_power)
    target_column_mass *= base_column_mass.sum() / target_column_mass.sum()
    # Iterative proportional fitting keeps every source row while retaining a
    # gradually sharpened version of the file's original destination prior.
    for _ in range(200):
        perturbed_mass /= perturbed_mass.sum(axis=1, keepdims=True)
        perturbed_mass *= target_column_mass / perturbed_mass.sum(axis=0, keepdims=True)
    perturbed_mass /= perturbed_mass.sum(axis=1, keepdims=True)
    transformed = normalized.copy()
    for target, columns in enumerate(groups):
        transformed[:, columns] *= (perturbed_mass[:, target] / base_link_mass[:, target])[:, None]
    transformed /= transformed.sum(axis=1, keepdims=True)
    metadata = {
        "mode": mode,
        "formula": "apply exp(0.15 * log(exponent) * z) link multipliers, then iterative proportional fitting preserves source rows and sharpens the original destination marginal by power 1 + 0.75*log(exponent)",
        "nodes": nodes,
        "seed": f"0x{seed:08x}",
        "noise": "standard Gaussian, centered across source rows and destination columns, clipped to [-1.5, 1.5]",
    }
    raw["traffic_matrices"] = {"all_iterations": transformed.tolist()}
    raw["skew_transform"] = {**metadata, "exponent": exponent, "source_file": str(source)}
    write_json(output, raw)
    return output


def graph_routes(graph, path: Path, metadata: Dict[str, Any]) -> Path:
    routes = {
        str(source): {
            str(destination): [{"path": [source, destination], "hops": 1, "weight": 1.0}]
            for destination in sorted(graph.neighbors(source))
        }
        for source in graph.nodes()
    }
    write_json(path, {"routes": routes, "metadata": metadata})
    return path


def graph_from_direct_routes(path: Path, nodes: int, degree: int):
    """Reconstruct a regular direct graph previously emitted by graph_routes."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    routes = payload.get("routes", {})
    graph = nx.Graph()
    graph.add_nodes_from(range(nodes))
    for source_text, destinations in routes.items():
        source = int(source_text)
        for destination_text, entries in destinations.items():
            destination = int(destination_text)
            if any(item.get("path") == [source, destination] for item in entries):
                graph.add_edge(source, destination)
    if set(dict(graph.degree()).values()) != {degree}:
        raise ValueError(f"{path} does not encode a {degree}-regular direct graph")
    return graph


def optimize_topology_graph(
    args: argparse.Namespace, traffic_tokens: np.ndarray, runtime_distribution: np.ndarray,
    seed: int, initial_graph,
):
    """Use multi-start direct-pair seeding before exact routed-load refinement.

    A single strict edge-swap walk from the original expander can be trapped
    even when a graph with much better direct coverage exists.  Each candidate
    is still selected solely by the exact direct-routing objective used by the
    trace generator: peak link load, then wire load, then squared load.
    """
    baseline = optimize_routed_load_graph(
        traffic_tokens, seed, args.optimizer_iterations, initial_graph,
    )
    best = baseline
    best_objective = routed_load_objective(best, traffic_tokens)
    for trial in range(args.topology_search_trials):
        trial_seed = seed ^ 0xDECAF_BAD ^ (trial * 0x9E3779B1)
        direct_seed = optimize_direct_graph(
            traffic_tokens, 8, trial_seed, args.topology_direct_seed_iterations,
            args.topology_direct_seed_restarts, initial_graph,
        )
        candidate = optimize_routed_load_graph(
            traffic_tokens, trial_seed ^ 0x1F123BB5, args.optimizer_iterations, direct_seed,
        )
        objective = routed_load_objective(candidate, traffic_tokens)
        print(f"[topology multi-start] trial={trial} objective={objective}", flush=True)
        if objective < best_objective:
            best, best_objective = candidate, objective
    for restart in range(args.topology_random_routed_restarts):
        random_seed = seed ^ 0x71C0FFEE ^ (restart * 0x9E3779B1)
        candidate = optimize_routed_load_graph(
            traffic_tokens, random_seed, args.optimizer_iterations,
            random_regular_connected(args.nodes, 8, random_seed),
        )
        objective = routed_load_objective(candidate, traffic_tokens)
        print(f"[topology routed random] restart={restart} objective={objective}", flush=True)
        if objective < best_objective:
            best, best_objective = candidate, objective
    if args.topology_objective == "baton_sampled":
        # The direct/no-opt objective is a useful initializer, but it ignores
        # token destination-set coalescing and BATON's source-local relay
        # choices. Refine both it and the original expander with the latter.
        candidates = [("direct-initializer", best), ("expander", initial_graph)]
        candidates.extend(
            (
                f"random-{restart}",
                random_regular_connected(args.nodes, 8, seed ^ 0xA11CE001 ^ (restart * 0x9E3779B1)),
            )
            for restart in range(args.topology_baton_random_restarts)
        )
        baton_candidates = []
        for label, candidate in candidates:
            refined, objective = optimize_baton_sampled_graph(
                args, runtime_distribution, seed ^ (0xB4700A11 if label == "direct-initializer" else 0xE0A0D00D),
                candidate, args.topology_baton_refine_iterations,
            )
            print(f"[BATON-aware topology] {label} objective={objective}", flush=True)
            baton_candidates.append((refined, objective))
        best, best_objective = min(baton_candidates, key=lambda item: item[1])
        print(f"[BATON-aware topology] selected={best_objective}", flush=True)
    else:
        print(f"[topology multi-start] selected={best_objective}", flush=True)
    return best, best_objective


def baton_sampled_load_objective(
    graph: nx.Graph, runtime_distribution: np.ndarray, args: argparse.Namespace, seed: int,
) -> Tuple[float, float, float]:
    """Score a graph with BATON's actual staged, coalesced token routing.

    Candidate screening deliberately uses unit static link costs, while final
    accepted graphs are still trained on uniform traffic. This keeps the
    topology evaluation traffic-aware without leaking the runtime file into
    weight training.
    """
    adjacency = {node: set(graph.neighbors(node)) for node in graph.nodes()}
    unit_costs = {
        (source, destination): 1.0
        for source, destination in graph.edges()
    }
    unit_costs.update({(destination, source): 1.0 for source, destination in graph.edges()})
    routed = compute_per_token_routing(
        ep_size=args.nodes,
        num_experts=args.experts,
        top_k=args.top_k,
        tokens_per_rank=args.topology_baton_sample_tokens,
        bytes_per_token=1,
        adjacency=adjacency,
        distribution="file",
        external_matrix=runtime_distribution,
        dirichlet_alpha=1.0,
        mid_policy="round_robin",
        seed=seed,
        exp_dispatch_mode="piggyback_generalized",
        staged_path_policy=args.weighted_staged_path_policy,
        max_hops=3,
        link_costs=unit_costs,
        retain_token_routes=False,
        expert_placement_seed=args.endpoint_placement_seed,
    )
    loads = [count for destinations in routed.total_count.values() for count in destinations.values()]
    if not loads:
        return (0.0, 0.0, 0.0)
    return float(max(loads)), float(sum(loads)), float(sum(count * count for count in loads))


def optimize_baton_sampled_graph(
    args: argparse.Namespace, runtime_distribution: np.ndarray, seed: int,
    initial_graph: nx.Graph, iterations: int,
) -> Tuple[nx.Graph, Tuple[float, float, float]]:
    """Degree-preserving edge-swap search using the BATON sampled objective."""
    rng = np.random.default_rng(seed)
    graph = initial_graph.copy()
    current = baton_sampled_load_objective(graph, runtime_distribution, args, seed)
    best, best_objective = graph.copy(), current
    for _step in range(iterations):
        edges = list(graph.edges())
        first_index, second_index = rng.choice(len(edges), size=2, replace=False)
        a, b = canonical_edge(*edges[int(first_index)])
        c, d = canonical_edge(*edges[int(second_index)])
        if len({a, b, c, d}) != 4:
            continue
        candidate_graph = None
        candidate_objective = None
        for left, right, other_left, other_right in ((a, c, b, d), (a, d, b, c)):
            first_new = canonical_edge(left, right)
            second_new = canonical_edge(other_left, other_right)
            if first_new == second_new or graph.has_edge(*first_new) or graph.has_edge(*second_new):
                continue
            candidate = graph.copy()
            candidate.remove_edge(a, b)
            candidate.remove_edge(c, d)
            candidate.add_edge(*first_new)
            candidate.add_edge(*second_new)
            if not nx.is_connected(candidate):
                continue
            objective = baton_sampled_load_objective(candidate, runtime_distribution, args, seed)
            if candidate_objective is None or objective < candidate_objective:
                candidate_graph, candidate_objective = candidate, objective
        if candidate_graph is not None and candidate_objective < current:
            graph, current = candidate_graph, candidate_objective
            if current < best_objective:
                best, best_objective = graph.copy(), current
    return best, best_objective


def overlay_trace(root: Path, name: str, matrix: np.ndarray, predicate, force: bool = False) -> Path:
    """Emit a dispatch trace containing only endpoint pairs selected by predicate."""
    output = root / name
    marker = output / "done.json"
    if marker.is_file() and not force:
        return output
    nodes = matrix.shape[0]

    def emit(rank: int):
        idgen = itertools.count()
        starter = make_compute(idgen, f"{name}_starter")
        emitted = [starter]
        for destination in range(nodes):
            size = int(matrix[rank, destination])
            if rank != destination and size and predicate(rank, destination):
                emitted.append(make_send(idgen, rank, destination, size, f"{name}_send_{destination}", parents=[starter], tag=rank))
        for source in range(nodes):
            size = int(matrix[source, rank])
            if source != rank and size and predicate(source, rank):
                emitted.append(make_recv(idgen, source, rank, size, f"{name}_recv_{source}", parents=[starter], tag=source))
        return emitted

    write_variant(str(output / "overlay"), name, nodes, emit)
    write_comm_groups(str(output / "overlay"), nodes)
    write_json(marker, {"matrix_bytes": int(matrix.sum())})
    return output


def parse_wall_ms(log: Path, nodes: int) -> float:
    values = [int(value) for value in re.findall(r"Wall time: ([0-9]+)", log.read_text(errors="replace"))]
    if len(values) != nodes:
        raise RuntimeError(f"{log} has {len(values)} wall times; expected {nodes}")
    return max(values) / 1e6


def repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError as exc:
        raise RuntimeError(f"ASTRA Docker runs can only use paths inside the repository; got {path}") from exc


def astra(args: argparse.Namespace, root: Path, variant: str, network: Path, label: str, switch: bool = False) -> float:
    log = root / "logs" / f"{label}.log"
    if log.is_file() and not args.force:
        try:
            wall = parse_wall_ms(log, args.nodes)
            cleanup_trace_payload(args, root / variant)
            return wall
        except RuntimeError:
            pass
    workload_root = root / variant
    command = [
        str(args.docker_bin), "run", "--rm", "--shm-size=2g", "-v", f"{REPO}:/workspace", "-w", "/workspace", args.astra_image,
        "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware",
        f"--workload-configuration={repo_relative(workload_root / root.name)}",
        f"--system-configuration={repo_relative(args.system)}", f"--network-configuration={repo_relative(network)}",
        f"--remote-memory-configuration={repo_relative(REMOTE_MEMORY)}",
        f"--comm-group-configuration={repo_relative(workload_root / 'comm_groups.json')}",
        "--no-bw-recording=true", "--enable-reconfiguration=false", f"--ep-packet-size={args.packet_kib}",
        "--suppress-schedule-log=true", "--suppress-reconfig-log=true", "--suppress-issue-queue-log=true", "--suppress-ep-network-log=true",
    ]
    if switch:
        command += ["--ep-main-topo-split=true", "--link-random-queue=true"]
    log.parent.mkdir(parents=True, exist_ok=True)
    print("+ " + " ".join(command), flush=True)
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(command, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT, check=True)
    wall = parse_wall_ms(log, args.nodes)
    cleanup_trace_payload(args, workload_root)
    return wall


def cleanup_trace_payload(args: argparse.Namespace, workload_root: Path) -> None:
    """Delete only reproducible Chakra rank payloads after a successful run."""
    if not args.cleanup_traces:
        return
    for trace in workload_root.glob("*.et"):
        trace.unlink(missing_ok=True)


def generator_command(
    args: argparse.Namespace, name: str, distribution: Path, routes: Path,
    *, variant: str = "expander",
) -> Path:
    root = args.output_dir / "traces" / name
    # A timeout can leave rank-0's trace behind before the generator writes
    # meta.json.  Require both so a later invocation regenerates that partial
    # cache instead of failing when it reads the matrix.
    if (root / variant / f"{name}.0.et").is_file() and (root / "meta.json").is_file() and not args.force:
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        if meta.get("phase") == args.phase:
            return root
    command = [
        str(PYTHON), str(GENERATOR), "--out-dir", str(args.output_dir / "traces"), "--emit-variants", variant, "--name", name,
        "--phase", args.phase, "--experts-compute", args.experts_compute,
        "--intermediate-size", str(args.intermediate_size),
        "--ep-size", str(args.nodes), "--num-experts", str(args.experts), "--top-k", str(args.top_k),
        "--tokens-per-rank", str(args.tokens_per_rank), "--hidden-size", str(args.runtime_hidden_size), "--bytes-per-val", str(args.bytes_per_value),
        "--token-distribution", "file", "--distribution-file", str(distribution), "--routes-file", str(routes),
        "--exp-dispatch-mode", "regular_generalized", "--exp-combine-mode", "regular", "--staged-path-policy", "interleaved_rr",
        "--max-hop-depth", "3", "--mid-policy", "round_robin", "--seed", hex(args.seed),
    ]
    if args.endpoint_placement_seed is not None:
        command.extend(("--expert-placement-seed", hex(args.endpoint_placement_seed)))
    if getattr(args, "expert_picks_file", None) is not None:
        command.extend(("--expert-picks-file", str(args.expert_picks_file)))
    if getattr(args, "token_coalescing_factor", 1) != 1:
        command.extend(("--token-coalescing-factor", str(args.token_coalescing_factor)))
    print("+ " + " ".join(command), flush=True)
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex_pycache"
    subprocess.run(command, cwd=REPO, env=env, check=True)
    return root


def weighted_generator_command(
    args: argparse.Namespace, name: str, distribution: Path, routes: Path, costs: Path,
) -> Path:
    """Emit a dispatch trace using the current BATON weighted-tree policy."""
    root = args.output_dir / "traces" / name
    if (root / "expander" / f"{name}.0.et").is_file() and (root / "meta.json").is_file() and not args.force:
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        cached_costs = meta.get("link_costs_file")
        cached_costs_path = (REPO / cached_costs).resolve() if cached_costs else None
        if (
            meta.get("phase") == args.phase
            and
            meta.get("staged_path_policy") == args.weighted_staged_path_policy
            and cached_costs_path == costs.resolve()
        ):
            return root
        raise RuntimeError(
            f"incompatible cached trace at {root}: policy/cost artifact does "
            "not match this run; use a policy-specific output directory or --force"
        )
    command = [
        str(PYTHON), str(GENERATOR), "--out-dir", str(args.output_dir / "traces"), "--emit-variants", "expander", "--name", name,
        "--phase", args.phase, "--experts-compute", args.experts_compute,
        "--intermediate-size", str(args.intermediate_size),
        "--ep-size", str(args.nodes), "--num-experts", str(args.experts), "--top-k", str(args.top_k),
        "--tokens-per-rank", str(args.tokens_per_rank), "--hidden-size", str(args.runtime_hidden_size), "--bytes-per-val", str(args.bytes_per_value),
        "--token-distribution", "file", "--distribution-file", str(distribution), "--routes-file", str(routes),
        "--exp-dispatch-mode", "piggyback_generalized", "--exp-combine-mode", "pbfr",
        "--staged-path-policy", "source_local_weighted_edge_balance_lookahead", "--max-hop-depth", "3",
        "--mid-policy", "round_robin", "--link-costs-file", str(costs), "--seed", hex(args.seed),
    ]
    command[command.index("--staged-path-policy") + 1] = args.weighted_staged_path_policy
    if args.endpoint_placement_seed is not None:
        command.extend(("--expert-placement-seed", hex(args.endpoint_placement_seed)))
    if getattr(args, "expert_picks_file", None) is not None:
        command.extend(("--expert-picks-file", str(args.expert_picks_file)))
    if getattr(args, "token_coalescing_factor", 1) != 1:
        command.extend(("--token-coalescing-factor", str(args.token_coalescing_factor)))
    print("+ " + " ".join(command), flush=True)
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex_pycache"
    subprocess.run(command, cwd=REPO, env=env, check=True)
    return root


def weight_artifact_key(artifact: Dict[str, Any]) -> Tuple[float, float]:
    metrics = artifact["best_metrics"]
    return float(metrics["maximum_edge_load"]), float(metrics["maximum_over_average_edge_load"])


def train_uniform_weights(args: argparse.Namespace, routes: Path, label: str) -> Path:
    """Train current BATON link costs on uniform traffic for one direct graph.

    The optimized graph may depend on the measured distribution, but weight
    training intentionally does not. This is the canonical V5.5 MC1 x 1,000
    procedure used by the distribution-agnostic BATON baseline.
    """
    base = args.output_dir / "weights" / (
        f"topology_optimized_{args.nodes}n_uniform_trainT{args.weight_training_tokens_per_rank}_"
        f"K{args.top_k}_{args.weighted_staged_path_policy}_seed{args.weight_training_seed:08x}_"
        f"mc{args.weight_training_monte_carlo_samples}_{label}.json"
    )

    def train(output: Path, initial: Path | None = None) -> Dict[str, Any]:
        if not output.is_file() or args.force:
            command = [
                str(PYTHON), str(WEIGHT_TRAINER), "--routes-file", str(routes), "--distribution", "uniform", "--output", str(output),
                "--ep-size", str(args.nodes), "--num-experts", str(args.experts),
                "--tokens-per-rank", str(args.weight_training_tokens_per_rank), "--top-k", str(args.top_k),
                "--seed", hex(args.weight_training_seed),
                "--monte-carlo-samples", str(args.weight_training_monte_carlo_samples),
                "--iterations", str(args.weight_training_iterations), "--learning-rate", str(args.weight_training_learning_rate),
                "--staged-path-policy", args.weighted_staged_path_policy,
            ]
            if initial is not None:
                command.extend(("--initial-costs-file", str(initial)))
            print("+ " + " ".join(command), flush=True)
            env = os.environ.copy()
            env["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex_pycache"
            subprocess.run(command, cwd=REPO, env=env, check=True)
        return json.loads(output.read_text(encoding="utf-8"))

    candidates = [(base, train(base))]
    current_path, current = candidates[-1]
    for refinement in range(1, args.weight_training_maximum_refinements + 1):
        if int(current["best_iteration"]) != args.weight_training_iterations:
            break
        refined = base.with_name(f"{base.stem}_refine{refinement}x{args.weight_training_iterations}{base.suffix}")
        current = train(refined, current_path)
        current_path = refined
        candidates.append((refined, current))
    selected, _artifact = min(candidates, key=lambda item: weight_artifact_key(item[1]))
    return selected


def matrix_from_meta(root: Path) -> np.ndarray:
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    return np.asarray(meta["bytes"]["expander"]["dispatch"]["matrix"], dtype=np.int64)


def globally_normalized_hidden_size(
    args: argparse.Namespace, runtime_tokens: np.ndarray, seed: int,
) -> Tuple[int, float, int]:
    """Return one payload scale matching the recorded anchor's total bytes.

    FAST's synthetic pair sizes are globally scaled in a controlled benchmark.
    Token-level MoE sampling can otherwise reduce total network traffic at high
    skew because several selected experts coalesce on one destination GPU.  A
    single payload multiplier preserves every pair ratio and token destination
    set while holding total logical endpoint bytes approximately constant.
    """
    recorded_distribution = load_file_distribution(args.distribution_file, args.experts)
    recorded_tokens = sample_endpoint_traffic(
        recorded_distribution, args.nodes, args.experts, args.top_k,
        args.tokens_per_rank, 1.0, seed, args.endpoint_placement_seed,
    )
    target_token_copies = int(recorded_tokens.sum())
    runtime_token_copies = int(runtime_tokens.sum())
    if runtime_token_copies <= 0:
        raise ValueError("runtime distribution produced no remote token copies")
    scale = target_token_copies / runtime_token_copies
    effective_hidden_size = max(1, int(round(args.hidden_size * scale)))
    return effective_hidden_size, scale, target_token_copies


def row(exponent: float, seed: int, name: str, wall_ms: float, matrix: np.ndarray, switch_bytes: float, component_walls: Dict[str, float] | None = None) -> Dict[str, Any]:
    stats = matrix_stats(matrix)
    result = {
        "nodes": matrix.shape[0], "skew_exponent": exponent, "seed": seed, "seed_hex": f"0x{seed:08x}", "design": name,
        "wall_time_ms": wall_ms, "bw_tax_vs_switch": float(matrix.sum()) / switch_bytes,
        "link_spread_max_over_avg": stats["entry_maximum_divided_by_average"],
        "max_link_bytes": int(stats["maximum_entry_mb"] * 1e6), "total_wire_bytes": int(matrix.sum()),
    }
    if component_walls:
        result.update({f"{key}_wall_ms": value for key, value in component_walls.items()})
    return result


def analytical_wall_ms(matrix: np.ndarray, bandwidth_gbps: float, *, switch: bool = False) -> float:
    """Ideal bandwidth-only completion time for a routed-load matrix.

    Graph matrices contain directed physical-link bytes, so their bottleneck is
    the maximum entry.  A switch endpoint has one full-bandwidth port, so its
    bottleneck is the largest aggregate sender or receiver port load.
    """
    load = np.asarray(matrix, dtype=np.float64)
    bottleneck_bytes = (
        max(float(load.sum(axis=0).max()), float(load.sum(axis=1).max()))
        if switch
        else float(load.max())
    )
    return bottleneck_bytes / (bandwidth_gbps * 1e6)


def run_one(args: argparse.Namespace, exponent: float, seed: int) -> List[Dict[str, Any]]:
    args.seed = seed
    label = f"{suffix(exponent)}_{seed_label(seed)}"
    distribution = make_skewed_distribution(
        args.distribution_file, args.output_dir / "distributions" / f"file_{label}.json",
        args.experts, exponent, nodes=args.nodes, seed=seed, mode=args.skew_mode,
        zipf_offset=args.zipf_offset, placement_seed=distribution_grouping_seed(args, seed),
        correlated_global_mixture=args.zipf_global_mixture,
        correlated_head_plateau=args.zipf_head_plateau,
        correlated_global_rank_seed=args.zipf_global_rank_seed,
        correlated_local_rank_seed=args.zipf_local_rank_seed,
    )
    runtime_distribution = load_file_distribution(distribution, args.experts)
    traffic_tokens = sample_endpoint_traffic(
        runtime_distribution, args.nodes, args.experts,
        args.top_k, args.tokens_per_rank, 1.0, seed, args.endpoint_placement_seed,
    )
    effective_hidden_size, payload_scale, target_token_copies = globally_normalized_hidden_size(
        args, traffic_tokens, seed,
    )
    args.runtime_hidden_size = effective_hidden_size
    traffic = traffic_tokens * effective_hidden_size * args.bytes_per_value
    write_json(args.output_dir / "traffic" / f"endpoint_matrix_{label}.json", {
        "nodes": args.nodes, "skew_exponent": exponent, "seed": seed,
        "endpoint_placement_seed": args.endpoint_placement_seed,
        "distribution_grouping": args.distribution_grouping,
        "base_hidden_size": args.hidden_size,
        "effective_hidden_size": effective_hidden_size,
        "global_payload_scale": payload_scale,
        "recorded_target_remote_token_copies": target_token_copies,
        "matrix_bytes": traffic.tolist(),
    })

    switch_bytes = float(traffic.sum())
    results: List[Dict[str, Any]] = []
    if args.designs == "switch":
        switch_network = REPO / f"oric/microbench/configs/network/1D_{args.nodes}npus_shared_switch.yml"
        if args.analytical_only:
            switch_wall = analytical_wall_ms(traffic, 100.0, switch=True)
        elif args.phase == "both":
            switch_root = generator_command(
                args, f"shared_switch_{label}", distribution,
                args.expander_routes, variant="switch",
            )
            switch_wall = astra(
                args, switch_root, "switch", switch_network, "switch", switch=True,
            )
        else:
            switch_overlay = overlay_trace(
                args.output_dir / "overlays", f"shared_switch_{label}", traffic,
                lambda source, destination: source != destination, force=args.force,
            )
            switch_wall = astra(args, switch_overlay, "overlay", switch_network, "switch", switch=True)
        standalone_switch = row(exponent, seed, "shared_switch", switch_wall, traffic, switch_bytes)
        standalone_switch["network_configuration"] = str(switch_network.relative_to(REPO))
        standalone_switch["link_spread_max_over_avg"] = matrix_stats(traffic / 100.0)["entry_maximum_divided_by_average"]
        standalone_switch["spread_units"] = "bytes_per_GBps (100-GBps switch links)"
        results.append(standalone_switch)
    if args.designs == "expander_naive":
        naive_expander_root = generator_command(
            args, f"naive_expander_{label}", distribution, args.expander_routes,
        )
        naive_expander_matrix = matrix_from_meta(naive_expander_root)
        naive_expander_wall = (
            analytical_wall_ms(naive_expander_matrix, GRAPH_PORT_GBPS)
            if args.analytical_only
            else astra(args, naive_expander_root, "expander", args.graph_network, "naive_expander")
        )
        results.append(row(
            exponent, seed, "expander_naive_routing", naive_expander_wall,
            naive_expander_matrix, switch_bytes,
        ))
    if args.designs == "expander_weighted":
        costs = (
            args.baseline_link_costs_file
            if args.baseline_link_costs_file is not None
            else train_uniform_weights(args, args.expander_routes, "baseline")
        )
        weighted_root = weighted_generator_command(
            args, f"weighted_expander_{label}", distribution, args.expander_routes, costs,
        )
        weighted_matrix = matrix_from_meta(weighted_root)
        weighted_wall = (
            analytical_wall_ms(weighted_matrix, GRAPH_PORT_GBPS)
            if args.analytical_only
            else astra(args, weighted_root, "expander", args.graph_network, "weighted_expander")
        )
        weighted = row(
            exponent, seed, "expander_weighted_tree_uniform_train",
            weighted_wall, weighted_matrix, switch_bytes,
        )
        weighted["link_costs_file"] = str(costs.resolve().relative_to(REPO))
        weighted["training_distribution"] = "uniform"
        weighted["routing_policy"] = args.weighted_staged_path_policy
        results.append(weighted)
    optimized_8 = None
    routes8 = None
    if args.designs in ("both", "direct", "weighted"):
        graph_directory = (
            args.reuse_optimized_graphs_from / "graphs"
            if args.reuse_optimized_graphs_from is not None
            else args.output_dir / "graphs"
        )
        graph_path = graph_directory / f"optimized8_{label}.json"
        if (args.reuse_optimized_graphs or args.reuse_optimized_graphs_from is not None) and graph_path.is_file():
            optimized_8 = graph_from_direct_routes(graph_path, args.nodes, 8)
            routes8 = graph_path
            print(f"[topology multi-start] reusing {graph_path}", flush=True)
        else:
            expander = graph_from_adjacency(args.expander_graph, args.nodes, 8)
            optimized_8, objective8 = optimize_topology_graph(
                args, traffic_tokens, runtime_distribution, seed + int(exponent * 1009), expander,
            )
            routes8 = graph_routes(optimized_8, graph_path, {
                "node_count": args.nodes, "degree": 8, "traffic_skew": exponent, "seed": seed,
                "optimization": (
                    "sampled BATON staged/coalesced routing refinement"
                    if args.topology_objective == "baton_sampled"
                    else "multi-start direct-pair seeding followed by exact generator regular_generalized routed-load refinement"
                ),
                "objective": {"peak_link_tokens": objective8[0], "wire_tokens": objective8[1], "squared_link_tokens": objective8[2]},
            })
    if args.designs in ("both", "direct"):
        assert routes8 is not None
        naive_root = generator_command(args, f"naive_graph8_{label}", distribution, routes8)
        naive_matrix = matrix_from_meta(naive_root)
        naive_wall = (
            analytical_wall_ms(naive_matrix, GRAPH_PORT_GBPS)
            if args.analytical_only
            else astra(args, naive_root, "expander", args.graph_network, "graph")
        )
        results.append(row(exponent, seed, "optimized_graph_8_naive", naive_wall, naive_matrix, switch_bytes))

    if args.designs == "weighted":
        assert routes8 is not None
        costs = train_uniform_weights(args, routes8, label)
        weighted_root = weighted_generator_command(args, f"weighted_graph8_{label}", distribution, routes8, costs)
        weighted_matrix = matrix_from_meta(weighted_root)
        weighted_wall = (
            analytical_wall_ms(weighted_matrix, GRAPH_PORT_GBPS)
            if args.analytical_only
            else astra(args, weighted_root, "expander", args.graph_network, "weighted_graph")
        )
        weighted = row(exponent, seed, "topology_optimized_weighted_routing", weighted_wall, weighted_matrix, switch_bytes)
        weighted["link_costs_file"] = str(costs.resolve().relative_to(REPO))
        weighted["training_distribution"] = "uniform"
        weighted["routing_policy"] = args.weighted_staged_path_policy
        results.append(weighted)

    if args.designs in ("both", "hybrid"):
        optimized_6 = mixnet_bottleneck_graph(traffic_tokens, 6, seed + int(exponent * 1009) + 503)
        graph_routes(optimized_6, args.output_dir / "graphs" / f"optimized6_{label}.json", {
            "node_count": args.nodes, "degree": 6, "traffic_skew": exponent, "seed": seed,
        "allocation": "descending directed-demand greedy selection, at most six graph ports per node",
        })
        graph_overlay = overlay_trace(args.output_dir / "overlays", f"topology_graph_{label}", traffic, lambda source, destination: optimized_6.has_edge(source, destination), force=args.force)
        switch_overlay = overlay_trace(args.output_dir / "overlays", f"topology_switch_{label}", traffic, lambda source, destination: not optimized_6.has_edge(source, destination), force=args.force)
        switch25 = args.output_dir / "configs" / f"switch_{args.nodes}n_25GBps.yml"
        if not switch25.is_file():
            switch25.parent.mkdir(parents=True, exist_ok=True)
            switch25.write_text(f"topology: [ Switch ]\nnpus_count: [ {args.nodes} ]\nbandwidth: [ 25.0 ]\nlatency: [ 500.0 ]\n", encoding="utf-8")
        graph_wall = astra(args, graph_overlay, "overlay", args.graph_network, "graph")
        fallback_wall = astra(args, switch_overlay, "overlay", switch25, "switch", switch=True)
        normalized = np.zeros((args.nodes, args.nodes), dtype=np.float64)
        for source in range(args.nodes):
            for destination in range(args.nodes):
                if source != destination:
                    normalized[source, destination] = traffic[source, destination] / (GRAPH_PORT_GBPS if optimized_6.has_edge(source, destination) else MIXNET_SWITCH_GBPS)
        hybrid = row(exponent, seed, "topology_optimized_6_plus_switch", max(graph_wall, fallback_wall), traffic, switch_bytes, {"graph": graph_wall, "switch": fallback_wall})
        hybrid["link_spread_max_over_avg"] = matrix_stats(normalized)["entry_maximum_divided_by_average"]
        hybrid["spread_units"] = "bytes_per_GBps (capacity-normalized)"
        results.append(hybrid)
    for result in results:
        result["skew_mode"] = args.skew_mode
        result["workload"] = (
            "recorded"
            if exponent == 0.0 and args.skew_mode in ("zipf_mandelbrot", "fast_bounded_zipf")
            else args.skew_mode
        )
        result["fast_zipf_s"] = "" if exponent == 0.0 or args.skew_mode != "fast_bounded_zipf" else exponent
        result["base_hidden_size"] = args.hidden_size
        result["effective_hidden_size"] = effective_hidden_size
        result["global_payload_scale"] = payload_scale
        result["zipf_alpha"] = exponent if args.skew_mode in ("zipf_mandelbrot", "correlated_zipf_mandelbrot") else ""
        result["zipf_q"] = args.zipf_offset if args.skew_mode in ("zipf_mandelbrot", "correlated_zipf_mandelbrot") else ""
        result["zipf_global_mixture"] = args.zipf_global_mixture if args.skew_mode == "correlated_zipf_mandelbrot" else ""
        result["zipf_head_plateau"] = args.zipf_head_plateau if args.skew_mode == "correlated_zipf_mandelbrot" else ""
        result["distribution_grouping"] = args.distribution_grouping
        result["engine"] = "analytical_bandwidth_only" if args.analytical_only else "astra_sim"
        result["phase"] = args.phase
        result["experts_compute"] = args.experts_compute if args.phase == "both" else "not_applicable"
        result["intermediate_size"] = args.intermediate_size if args.phase == "both" else ""
        result["weight_training_tokens_per_rank"] = args.weight_training_tokens_per_rank
        result["weight_training_monte_carlo_samples"] = args.weight_training_monte_carlo_samples
    return results


def write_matrix_only(args: argparse.Namespace, exponent: float, seed: int) -> None:
    """Write a reproducible endpoint matrix without generating a trace or ASTRA job."""
    distribution = make_skewed_distribution(
        args.distribution_file,
        args.output_dir / "distributions" / f"file_{suffix(exponent)}_{seed_label(seed)}.json",
        args.experts,
        exponent,
        nodes=args.nodes,
        seed=seed,
        mode=args.skew_mode,
        zipf_offset=args.zipf_offset,
        placement_seed=distribution_grouping_seed(args, seed),
        correlated_global_mixture=args.zipf_global_mixture,
        correlated_head_plateau=args.zipf_head_plateau,
        correlated_global_rank_seed=args.zipf_global_rank_seed,
        correlated_local_rank_seed=args.zipf_local_rank_seed,
    )
    traffic_tokens = sample_endpoint_traffic(
        load_file_distribution(distribution, args.experts), args.nodes, args.experts,
        args.top_k, args.tokens_per_rank, 1.0, seed, args.endpoint_placement_seed,
    )
    effective_hidden_size, payload_scale, target_token_copies = globally_normalized_hidden_size(
        args, traffic_tokens, seed,
    )
    traffic = traffic_tokens * effective_hidden_size * args.bytes_per_value
    write_json(
        args.output_dir / "traffic" / f"endpoint_matrix_{suffix(exponent)}_{seed_label(seed)}.json",
        {
            "nodes": args.nodes, "skew_exponent": exponent, "seed": seed,
            "endpoint_placement_seed": args.endpoint_placement_seed,
            "distribution_grouping": args.distribution_grouping,
            "base_hidden_size": args.hidden_size,
            "effective_hidden_size": effective_hidden_size,
            "global_payload_scale": payload_scale,
            "recorded_target_remote_token_copies": target_token_copies,
            "matrix_bytes": traffic.tolist(),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument("--nodes", type=int, choices=(16, 32), default=16)
    parser.add_argument("--distribution-file", type=Path)
    parser.add_argument("--expander-graph", type=Path)
    parser.add_argument("--docker-bin", type=Path, default=Path(shutil.which("docker") or "/opt/homebrew/bin/docker"))
    parser.add_argument("--astra-image", default="astra-sim:latest")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens-per-rank", type=int, default=5120)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--bytes-per-value", type=int, default=2)
    parser.add_argument("--packet-kib", type=int, default=1000)
    parser.add_argument("--phase", choices=("dispatch", "both"), default="dispatch",
                        help="dispatch only, or dispatch plus sized expert FFN compute and combine")
    parser.add_argument("--experts-compute", choices=("none", "sized"), default="sized",
                        help="phase=both compute model between dispatch and combine")
    parser.add_argument("--intermediate-size", type=int, default=2048,
                        help="expert FFN intermediate width used by sized compute")
    parser.add_argument("--seeds", type=parse_int_list, default=DEFAULT_SEEDS)
    parser.add_argument("--skew-exponents", type=parse_float_list, default=parse_float_list("1"))
    parser.add_argument("--skew-mode", choices=("link_bell", "zipf_mandelbrot", "correlated_zipf_mandelbrot", "fast_bounded_zipf"), default="link_bell",
                        help="legacy link bell, ranked Zipf--Mandelbrot, or FAST's independently sampled bounded-Zipf GPU-pair weights")
    parser.add_argument("--zipf-offset", type=float, default=1.0,
                        help="Zipf--Mandelbrot q offset; used with either Zipf--Mandelbrot mode")
    parser.add_argument("--zipf-global-mixture", type=float, default=0.85,
                        help="rho: fraction of correlated Zipf probability from the shared global expert ranking")
    parser.add_argument("--zipf-head-plateau", type=int, default=4,
                        help="h: give the hottest h experts equal Zipf rank weight")
    parser.add_argument("--zipf-global-rank-seed", type=lambda value: int(value, 0), default=0xC011AB1E)
    parser.add_argument("--zipf-local-rank-seed", type=lambda value: int(value, 0), default=0x0010CA1)
    parser.add_argument("--endpoint-placement-seed", type=lambda value: int(value, 0),
                        help="independent static expert-to-GPU placement seed; default reuses each evaluation seed")
    parser.add_argument(
        "--distribution-grouping", choices=("runtime", "evaluation"), default="runtime",
        help="group synthetic popularity with runtime placement or an evaluation-seed permutation",
    )
    parser.add_argument("--write-matrices-only", action="store_true",
                        help="write endpoint matrices only; do not generate traces or invoke ASTRA")
    parser.add_argument("--analytical-only", action="store_true",
                        help="generate exact routed-load matrices and report ideal bandwidth-only completion time without ASTRA")
    parser.add_argument("--cleanup-traces", action="store_true",
                        help="delete reproducible .et rank payloads after each successful ASTRA run")
    parser.add_argument("--optimizer-iterations", type=int, default=20_000)
    parser.add_argument("--topology-search-trials", type=int, default=6,
                        help="independent direct-pair seeds evaluated before exact routed-load selection")
    parser.add_argument("--topology-direct-seed-iterations", type=int, default=6_000)
    parser.add_argument("--topology-direct-seed-restarts", type=int, default=3)
    parser.add_argument("--topology-random-routed-restarts", type=int, default=0,
                        help="additional random regular starts refined by the exact naive-routing objective")
    parser.add_argument("--topology-objective", choices=("naive", "baton_sampled"), default="naive",
                        help="graph-search objective: exact naive routing or sampled BATON token routing")
    parser.add_argument("--topology-baton-sample-tokens", type=int, default=128,
                        help="tokens/GPU used by the BATON-aware graph-search surrogate")
    parser.add_argument("--topology-baton-refine-iterations", type=int, default=300,
                        help="degree-preserving edge swaps for the BATON-aware refinement")
    parser.add_argument("--topology-baton-random-restarts", type=int, default=3,
                        help="additional random regular graphs screened by the BATON-aware refinement")
    parser.add_argument("--reuse-optimized-graphs", action="store_true",
                        help="reuse existing degree-8 direct graphs in --output-dir/graphs")
    parser.add_argument("--reuse-optimized-graphs-from", type=Path,
                        help="reuse degree-8 direct graphs from another compatible experiment output")
    parser.add_argument("--designs", choices=("both", "direct", "hybrid", "weighted", "switch", "expander_naive", "expander_weighted"), default="both",
                        help="run direct, naive expander, standalone switch, 6+switch hybrid, or uniform-trained weighted routing")
    parser.add_argument("--weight-training-tokens-per-rank", type=int, default=1_000)
    parser.add_argument("--weight-training-seed", type=lambda value: int(value, 0), default=0x0BADF00D)
    parser.add_argument("--weight-training-monte-carlo-samples", type=int, default=1)
    parser.add_argument("--weight-training-iterations", type=int, default=3)
    parser.add_argument("--weight-training-maximum-refinements", type=int, default=1)
    parser.add_argument("--weight-training-learning-rate", type=float, default=0.05)
    parser.add_argument(
        "--baseline-link-costs-file", type=Path,
        help="validated pre-trained V5.5 table for the fixed expander; optimized graphs still train separately",
    )
    parser.add_argument(
        "--weighted-staged-path-policy",
        choices=(
            "source_local_weighted_edge_balance_lookahead",
            "source_local_weighted_edge_balance_direct_aware",
            "source_local_weighted_edge_balance_direct_first",
            "source_local_weighted_edge_balance_direct_first_fixed_background",
        ),
        default="source_local_weighted_edge_balance_lookahead",
        help="BATON runtime and uniform weight-training routing policy",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    profile = TOPOLOGY[args.nodes]
    args.distribution_file = args.distribution_file or profile["distribution"]
    args.expander_graph = args.expander_graph or profile["graph"]
    args.expander_routes = profile["routes"]
    args.experts = profile["experts"]
    args.system = REPO / f"oric/microbench/configs/system/1D_{args.nodes}npus.json"
    args.graph_network = REPO / f"oric/microbench/configs/network/1D_{args.nodes}npus_fc.yml"
    if args.skew_mode in ("zipf_mandelbrot", "correlated_zipf_mandelbrot") and any(exponent < 0.0 for exponent in args.skew_exponents):
        parser.error("Zipf--Mandelbrot alpha values must be non-negative")
    if args.skew_mode == "fast_bounded_zipf" and any(
        exponent != 0.0 and not 0.0 < exponent < 1.0 for exponent in args.skew_exponents
    ):
        parser.error("FAST bounded-Zipf s values must be zero (recorded anchor) or strictly between zero and one")
    if args.skew_mode == "link_bell" and any(exponent < 1.0 for exponent in args.skew_exponents):
        parser.error("link-bell skew exponents must be at least one")
    if args.zipf_offset < 0.0:
        parser.error("--zipf-offset must be non-negative")
    if not 0.0 <= args.zipf_global_mixture <= 1.0:
        parser.error("--zipf-global-mixture must be in [0, 1]")
    if not 1 <= args.zipf_head_plateau <= args.experts:
        parser.error("--zipf-head-plateau must be between one and the expert count")
    if args.weight_training_seed in args.seeds:
        parser.error("--weight-training-seed must differ from evaluation seeds")
    if args.weight_training_monte_carlo_samples < 1:
        parser.error("--weight-training-monte-carlo-samples must be at least one")
    if args.baseline_link_costs_file is not None and not args.baseline_link_costs_file.is_file():
        parser.error(f"--baseline-link-costs-file does not exist: {args.baseline_link_costs_file}")
    if args.phase == "both" and args.analytical_only:
        parser.error("--analytical-only models communication only and cannot be used with --phase both")
    if not args.docker_bin.is_file():
        parser.error(f"Docker client does not exist: {args.docker_bin}")
    try:
        args.output_dir.resolve().relative_to(REPO)
    except ValueError:
        parser.error("--output-dir must be inside the repository for Docker ASTRA runs")
    return args


def main() -> None:
    args = parse_args()
    if args.write_matrices_only:
        for exponent in args.skew_exponents:
            for seed in args.seeds:
                write_matrix_only(args, exponent, seed)
        return
    results_path = args.output_dir / "results.csv"
    rows_by_key: Dict[Tuple[float, int, str], Dict[str, Any]] = {}
    if results_path.is_file():
        for item in csv.DictReader(results_path.open(encoding="utf-8")):
            rows_by_key[(float(item["skew_exponent"]), int(item["seed"]), item["design"])] = item
    for exponent in args.skew_exponents:
        for seed in args.seeds:
            expected_designs = {
                "both": ("optimized_graph_8_naive", "topology_optimized_6_plus_switch"),
                "direct": ("optimized_graph_8_naive",),
                "hybrid": ("topology_optimized_6_plus_switch",),
                "weighted": ("topology_optimized_weighted_routing",),
                "switch": ("shared_switch",),
                "expander_naive": ("expander_naive_routing",),
                "expander_weighted": ("expander_weighted_tree_uniform_train",),
            }[args.designs]
            expected = {(exponent, seed, design) for design in expected_designs}
            if expected.issubset(rows_by_key) and not args.force:
                continue
            print(f"== file distribution skew exponent {exponent:g}, seed {seed:#x} ==", flush=True)
            for item in run_one(args, exponent, seed):
                rows_by_key[(exponent, seed, item["design"])] = item
            write_csv(
                results_path,
                [rows_by_key[key] for key in sorted(rows_by_key)],
            )
    rows = [rows_by_key[key] for key in sorted(rows_by_key)]
    write_json(args.output_dir / "summary.json", {"baseline_policy": "not-run; load canonical frontier separately", "designs_run": expected_designs, "rows": rows})
    print(results_path)


if __name__ == "__main__":
    main()
