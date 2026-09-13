#!/usr/bin/env python3
"""Run the TLOS2 DeepSeek full-MoE resilience microbenchmark.

The measured interval is one dispatch, sized expert FFN compute, and reverse
combine. Sixteen logical MoE ranks retain their physical placement whenever
possible; only failed compute ranks move to spares. After a fault, the
surviving optical ports are reconfigured into a degree-eight expander and any
remaining healthy non-compute nodes are forwarding-only.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
PREPARE = HERE / "prepare_topology.py"
GENERATOR = REPO / "oric/microbench/generalized_expander/gen_microbench_generalized.py"
TRAINER = REPO / "oric/microbench/generalized_expander/train_weighted_lookahead_costs.py"
ASTRA = REPO / "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
REMOTE_MEMORY = REPO / "examples/remote_memory/analytical/no_memory_expansion.json"
DISTRIBUTION = REPO / (
    "extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
)
ROUTES16 = REPO / (
    "oric/expander_switch_graph/"
    "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
    "routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
)
GRAPH16 = REPO / (
    "oric/expander_switch_graph/"
    "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
    "connected_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
)
GRAPH18 = HERE / "topology/connected_18n_8d_augmented_base.json"
ROUTES18 = HERE / "topology/routes_18n_8d_augmented_base_direct.json"
GRAPH17 = HERE / (
    "topology/reconfigured_17n/"
    "connected_17n_8d_diam2_circulant_1_2_3_4_"
    "swap1000000_seed20260621.json"
)
SYSTEM16 = REPO / "oric/microbench/configs/system/1D_16npus.json"
SYSTEM18 = HERE / "configs/system/1D_18npus.json"
NETWORK16 = HERE / "configs/network/1D_16npus_expander_100gbps.yml"
NETWORK18 = HERE / "configs/network/1D_18npus_expander_100gbps.yml"
WEIGHT16 = HERE / "weights/baton_16n_d8_active16_uniform_mc1_t1000.json"
FAULT_WEIGHT_DIR = HERE / "weights/fault_sanity"
FAULT_ROUTE_DIR = HERE / "topology/fault_routes"
RESULTS = HERE / "results.csv"
HEALTHY_RESULTS = HERE / "healthy_results.csv"
FAULT_SANITY_RESULTS = HERE / "fault_sanity_results.csv"
SUMMARY = HERE / "summary.csv"
TRACE_DIR = HERE / "traces"
LOG_DIR = HERE / "logs/augmented_base_v3"

SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
# Deterministic, bounded probes.  Both cases fail active nodes, so the first
# exercises one forwarding-only spare becoming a compute rank and the second
# exercises both spares becoming compute ranks.  They are not selected using
# the evaluation traffic and must not be described as worst-case faults.
FAULT_SANITY_CASES = ((0,), (0, 1))
ACTIVE_COUNT = 16
NUM_EXPERTS = 256
TOP_K = 8
TOKENS_PER_RANK = 5120
PACKET_KIB = 1000
TRAINING_SEED = 0x0BADF00D
TRAINING_TOKENS = 1000
TRAINING_SAMPLE_SEEDS = {
    16: (TRAINING_SEED,),
    18: (
        TRAINING_SEED, 2481511255, 2376110704, 4110870695,
        3496949757, 838001385, 1106857144, 2957249143,
        4075599915, 2681175687, 1421229310, 3384534210,
        2348349761, 2230303671, 3388511430, 1205103566,
    ),
}
TRAINING_ITERATIONS = {16: 3, 18: 12}
LEARNING_RATE = {16: 0.05, 18: 0.2}


def repo_path(path: Path) -> str:
    return str(path.resolve().relative_to(REPO))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command: list[str], *, log: Path | None = None) -> float:
    print("+ " + " ".join(command), flush=True)
    started = time.monotonic()
    if log is None:
        subprocess.run(command, cwd=REPO, check=True)
    else:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as handle:
            subprocess.run(
                command, cwd=REPO, check=True,
                stdout=handle, stderr=subprocess.STDOUT,
            )
    return time.monotonic() - started


def prepare(force: bool = False) -> None:
    command = [str(PYTHON), str(PREPARE)]
    if force:
        command.append("--force")
    run(command)


def validate_inputs() -> None:
    required = (
        PYTHON, PREPARE, GENERATOR, TRAINER, ASTRA, REMOTE_MEMORY,
        DISTRIBUTION, ROUTES16, GRAPH16, GRAPH17, GRAPH18, ROUTES18,
        SYSTEM16, SYSTEM18, NETWORK16, NETWORK18,
    )
    for path in required:
        if not path.exists():
            raise RuntimeError(f"missing required input: {path}")
    graph = json.loads(GRAPH18.read_text(encoding="utf-8"))
    if graph.get("node_count") != 18 or graph.get("degree") != 8:
        raise RuntimeError("the selected resilience graph is not 18-node degree-8")
    if len(graph.get("connected_graph_adjacency", [])) != 18:
        raise RuntimeError("the selected resilience graph has incomplete adjacency")
    if graph.get("format") != "tlos2_augmented_base_expander_v2":
        raise RuntimeError(
            "the selected resilience graph is not the augmented baseline expander"
        )
    adjacency = graph["connected_graph_adjacency"]
    if any(
        sum(neighbor < ACTIVE_COUNT for neighbor in adjacency[rank]) != 7
        for rank in range(ACTIVE_COUNT)
    ):
        raise RuntimeError("the selected resilience graph has imbalanced active degree")
    if any(
        sum(neighbor >= ACTIVE_COUNT for neighbor in adjacency[rank]) != 1
        for rank in range(ACTIVE_COUNT)
    ):
        raise RuntimeError("every active rank must have exactly one idle neighbour")
    graph17 = json.loads(GRAPH17.read_text(encoding="utf-8"))
    if (
        graph17.get("node_count") != 17
        or graph17.get("degree") != 8
        or graph17.get("diameter") != 2
        or any(len(neighbors) != 8 for neighbors in graph17.get("adjacency", []))
    ):
        raise RuntimeError("the post-one-fault graph is not 17-node degree-8 diameter-2")


def train_command(
    routes: Path,
    nodes: int,
    active: tuple[int, ...],
    output: Path,
    initial: Path | None = None,
) -> list[str]:
    policy = (
        "source_local_weighted_edge_balance_lookahead"
        if nodes == 16
        else "source_local_weighted_edge_balance_optional_forwarding"
    )
    command = [
        str(PYTHON), str(TRAINER),
        "--routes-file", str(routes),
        "--distribution", "uniform",
        "--output", str(output),
        "--ep-size", str(nodes),
        "--active-ranks", *[str(rank) for rank in active],
        "--num-experts", str(NUM_EXPERTS),
        "--tokens-per-rank", str(TRAINING_TOKENS),
        "--top-k", str(TOP_K),
        "--staged-path-policy", policy,
        "--seed", hex(TRAINING_SEED),
        "--monte-carlo-samples", str(len(TRAINING_SAMPLE_SEEDS[nodes])),
        "--iterations", str(TRAINING_ITERATIONS[nodes]),
        "--learning-rate", str(LEARNING_RATE[nodes]),
    ]
    if initial is not None:
        command.extend(("--initial-costs-file", str(initial)))
    return command


def validate_weight(
    path: Path, nodes: int, active: tuple[int, ...], routes: Path,
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = payload.get("configuration", {})
    expected = {
        "ep_size": nodes,
        "active_ranks": list(active),
        "active_rank_count": ACTIVE_COUNT,
        "num_experts": NUM_EXPERTS,
        "tokens_per_rank": TRAINING_TOKENS,
        "top_k": TOP_K,
        "staged_path_policy": (
            "source_local_weighted_edge_balance_lookahead"
            if nodes == 16
            else "source_local_weighted_edge_balance_optional_forwarding"
        ),
        "distribution": "uniform",
        "routes_file": repo_path(routes),
        "monte_carlo_samples": len(TRAINING_SAMPLE_SEEDS[nodes]),
        "monte_carlo_sample_seeds": list(TRAINING_SAMPLE_SEEDS[nodes]),
        "iterations": TRAINING_ITERATIONS[nodes],
        "learning_rate": LEARNING_RATE[nodes],
    }
    mismatches = {
        key: {"actual": config.get(key), "expected": value}
        for key, value in expected.items() if config.get(key) != value
    }
    expected_format = (
        "source_local_weighted_lookahead_link_costs_v1"
        if nodes == 16
        else "source_local_weighted_lookahead_link_costs_v2_fixed_background"
    )
    if payload.get("format") != expected_format:
        mismatches["format"] = payload.get("format")
    routes_payload = json.loads(routes.read_text(encoding="utf-8"))["routes"]
    expected_directed_edges = sum(len(destinations) for destinations in routes_payload.values())
    if len(payload.get("link_costs", {})) != expected_directed_edges:
        mismatches["directed_edge_count"] = len(payload.get("link_costs", {}))
    if mismatches:
        raise RuntimeError(f"invalid weight artifact {path}: {mismatches}")
    return payload


def train_one(
    routes: Path,
    nodes: int,
    active: tuple[int, ...],
    selected: Path,
    force: bool,
) -> None:
    if selected.is_file() and not force:
        validate_weight(selected, nodes, active, routes)
        print(f"reuse validated weights: {repo_path(selected)}", flush=True)
        return
    candidates = selected.parent / "candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    base = candidates / f"{selected.stem}_base.json"
    continuation = candidates / f"{selected.stem}_continue.json"
    run(train_command(routes, nodes, active, base))
    artifacts = [base]
    base_payload = validate_weight(base, nodes, active, routes)
    if base_payload.get("best_iteration") == TRAINING_ITERATIONS[nodes]:
        run(train_command(routes, nodes, active, continuation, base))
        validate_weight(continuation, nodes, active, routes)
        artifacts.append(continuation)
    winner = min(
        artifacts,
        key=lambda path: (
            validate_weight(path, nodes, active, routes)["best_metrics"]["maximum_edge_load"],
            validate_weight(path, nodes, active, routes)["best_metrics"][
                "maximum_over_average_edge_load"
            ],
        ),
    )
    selected.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(winner, selected)
    validate_weight(selected, nodes, active, routes)
    print(f"selected weights: {repo_path(selected)}", flush=True)


def train_weights(force: bool = False) -> None:
    train_one(ROUTES16, 16, tuple(range(ACTIVE_COUNT)), WEIGHT16, force)


def fault_route_path(failed: tuple[int, ...]) -> Path:
    return FAULT_ROUTE_DIR / f"routes_18n_{fault_key(failed)}.json"


def fault_weight_path(failed: tuple[int, ...]) -> Path:
    return FAULT_WEIGHT_DIR / (
        f"baton_18n_{fault_key(failed)}_active16_uniform_"
        f"mc{len(TRAINING_SAMPLE_SEEDS[18])}_t{TRAINING_TOKENS}.json"
    )


def prepare_fault_artifacts(
    failed: tuple[int, ...], force: bool,
) -> tuple[Path, Path, tuple[int, ...]]:
    """Build a surviving graph and a uniform-only BATON table for one fault."""
    routes = fault_route_path(failed)
    degraded_routes(failed, routes)
    active = active_ranks(18, failed)
    weights = fault_weight_path(failed)
    train_one(routes, 18, active, weights, force)
    return routes, weights, active


def fault_cases() -> Iterable[tuple[str, int, tuple[int, ...]]]:
    yield "16-node baseline", 16, ()
    yield "18-node healthy", 18, ()
    for failed in itertools.combinations(range(18), 1):
        yield "18-node one fault", 18, failed
    for failed in itertools.combinations(range(18), 2):
        yield "18-node two faults", 18, failed


def active_ranks(nodes: int, failed: tuple[int, ...]) -> tuple[int, ...]:
    """Map logical compute rank i to physical rank result[i].

    A fault must not renumber every later logical rank. Healthy compute ranks
    retain their original placement; only failed compute ranks are replaced,
    in logical-rank order, by healthy physical spares 16 and 17.
    """
    failed_set = set(failed)
    survivors = [rank for rank in range(nodes) if rank not in failed_set]
    if len(survivors) < ACTIVE_COUNT:
        raise ValueError("fault set leaves fewer than sixteen compute ranks")
    if nodes == ACTIVE_COUNT:
        if failed:
            raise ValueError("the 16-node baseline has no compute spare")
        return tuple(range(ACTIVE_COUNT))
    spares = [
        rank for rank in range(ACTIVE_COUNT, nodes) if rank not in failed_set
    ]
    mapping = list(range(ACTIVE_COUNT))
    for logical_rank in sorted(failed_set & set(range(ACTIVE_COUNT))):
        if not spares:
            raise ValueError("fault set leaves no spare for a failed compute rank")
        mapping[logical_rank] = spares.pop(0)
    if len(set(mapping)) != ACTIVE_COUNT or failed_set & set(mapping):
        raise RuntimeError("invalid logical-to-physical compute-rank mapping")
    return tuple(mapping)


def fault_key(failed: tuple[int, ...]) -> str:
    return "none" if not failed else "f" + "-".join(map(str, failed))


def degraded_routes(failed: tuple[int, ...], destination: Path) -> None:
    """Map a degree-eight post-fault expander onto surviving physical IDs."""
    if len(failed) == 1:
        canonical_path = GRAPH17
        canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
        adjacency = canonical["adjacency"]
    elif len(failed) == 2:
        canonical_path = GRAPH16
        canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
        adjacency = canonical["adjacency"]
    else:
        raise ValueError("post-fault reconfiguration requires one or two faults")
    failed_set = set(failed)
    survivors = [rank for rank in range(18) if rank not in failed_set]
    if len(adjacency) != len(survivors):
        raise RuntimeError("canonical fault topology has the wrong node count")
    physical = {rank: survivors[rank] for rank in range(len(survivors))}
    routes: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for source in range(18):
        routes[str(source)] = {}
    for canonical_source, neighbors in enumerate(adjacency):
        source = physical[canonical_source]
        for canonical_target in neighbors:
            target = physical[int(canonical_target)]
            routes[str(source)][str(target)] = [{
                "path": [source, target], "hops": 1, "weight": 1.0,
            }]
    if any(len(routes[str(rank)]) != 8 for rank in survivors):
        raise RuntimeError("post-fault reconfiguration did not preserve degree eight")
    payload = {
        "routes": routes,
        "metadata": {
            "node_count": 18,
            "healthy_node_count": 18 - len(failed),
            "degree": 8,
            "failed_ranks": list(failed),
            "base_graph_sha256": sha256(GRAPH18),
            "canonical_reconfigured_graph": repo_path(canonical_path),
            "canonical_reconfigured_graph_sha256": sha256(canonical_path),
            "canonical_to_physical": {
                str(rank): physical[rank] for rank in range(len(survivors))
            },
            "routing_strategy": "degree8_post_fault_reconfiguration",
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def trace_name(nodes: int, failed: tuple[int, ...], seed: int, tokens: int) -> str:
    return f"resilience_n{nodes}_{fault_key(failed)}_T{tokens}_seed{seed:08x}"


def log_path(nodes: int, failed: tuple[int, ...], seed: int, smoke: bool) -> Path:
    prefix = "smoke" if smoke else "full"
    return LOG_DIR / prefix / f"n{nodes}" / fault_key(failed) / f"seed{seed:08x}.log"


def parse_wall_time(path: Path, nodes: int) -> float | None:
    if not path.is_file():
        return None
    values = [
        int(value) for value in re.findall(
            r"Wall time: ([0-9]+)",
            path.read_text(encoding="utf-8", errors="replace"),
        )
    ]
    return max(values) / 1e6 if len(values) == nodes else None


def generate_and_simulate(
    scenario: str,
    nodes: int,
    failed: tuple[int, ...],
    seed: int,
    tokens: int,
    force: bool,
    smoke: bool,
) -> dict[str, Any]:
    active = active_ranks(nodes, failed)
    if nodes == 16:
        routes = ROUTES16
        weights = WEIGHT16
        logical_routes: Path | None = None
        staged_policy = "source_local_weighted_edge_balance_lookahead"
        expected_topology_sha = sha256(ROUTES16)
    elif failed:
        routes, weights, active = prepare_fault_artifacts(failed, force)
        logical_routes = None
        staged_policy = "source_local_weighted_edge_balance_optional_forwarding"
        expected_topology_sha = sha256(routes)
    else:
        routes = ROUTES18
        weights = WEIGHT16
        logical_routes = ROUTES16
        staged_policy = "source_local_weighted_edge_balance_lookahead"
        expected_topology_sha = sha256(GRAPH18)

    log = log_path(nodes, failed, seed, smoke)
    old_wall = None if force else parse_wall_time(log, nodes)
    sidecar = log.with_suffix(".json")
    # Retain the baseline logical-graph hash in every sidecar. For fault rows
    # it identifies the logical BATON design being reconfigured even though
    # routing decisions are recomputed on the surviving physical graph.
    expected_logical_routes_sha = sha256(ROUTES16)
    expected_generator_sha = sha256(GENERATOR)
    # The healthy 18-node case intentionally reuses the exact logical BATON
    # policy and uniform-only costs of the 16-node baseline. Only the removed
    # matching edges are physicalized through ranks 16/17.
    expected_weights_sha = sha256(weights)
    if old_wall is not None and sidecar.is_file():
        row = json.loads(sidecar.read_text(encoding="utf-8"))
        if (
            row.get("scenario") == scenario
            and row.get("trace_granularity") == "packet_dependency_aggregate"
            and int(row.get("tokens_per_active_rank", -1)) == tokens
            and row.get("topology_sha256") == expected_topology_sha
            and row.get("logical_routes_sha256") == expected_logical_routes_sha
            and row.get("weights_sha256") == expected_weights_sha
            and row.get("generator_sha256") == expected_generator_sha
            and (
                row.get("staged_path_policy") == staged_policy
                or (not failed and row.get("staged_path_policy") is None)
            )
            and int(row.get("dependency_packet_size_KiB", -1)) == PACKET_KIB
            and row.get("active_compute_ranks") == " ".join(map(str, active))
        ):
            print(
                f"reuse {scenario} {fault_key(failed)} seed={seed:08x}: "
                f"{old_wall:.6f} ms"
            )
            row.setdefault("maximum_directed_link_bytes", "")
            row.setdefault("mean_directed_link_bytes", "")
            row.setdefault("maximum_over_mean_link_load", "")
            row.setdefault("forwarding_only_incident_dispatch_bytes", "")
            row.setdefault("staged_path_policy", staged_policy)
            return row

    name = trace_name(nodes, failed, seed, tokens)
    work = TRACE_DIR / name
    command = [
        str(PYTHON), str(GENERATOR),
        "--out-dir", str(TRACE_DIR),
        "--emit-variants", "expander",
        "--name", name,
        "--ep-size", str(nodes),
        "--active-ranks", *[str(rank) for rank in active],
        "--num-experts", str(NUM_EXPERTS),
        "--top-k", str(TOP_K),
        "--tokens-per-rank", str(tokens),
        "--hidden-size", "7168",
        "--bytes-per-val", "2",
        "--token-distribution", "file",
        "--distribution-file", str(DISTRIBUTION),
        "--routes-file", str(routes),
        "--mid-policy", "round_robin",
        "--seed", hex(seed),
        "--phase", "both",
        "--experts-compute", "sized",
        "--intermediate-size", "2048",
        "--exp-dispatch-mode", "piggyback_generalized",
        "--staged-path-policy", staged_policy,
        "--max-hop-depth", "3",
        "--generalized-trace-granularity", "packet_dependency_aggregate",
        "--dependency-packet-size-kib", str(PACKET_KIB),
        "--exp-combine-mode", "pbfr",
        "--link-costs-file", str(weights),
    ]
    # Healthy rows retain compact metadata for byte-for-byte compatibility
    # with the already published controls. Fault probes retain the 18x18 byte
    # matrices so their directed-link load and spread can be inspected.
    if not failed:
        command.append("--compact-meta")
    if logical_routes:
        command.extend(("--logical-routes-file", str(logical_routes)))
    generation_log = log.with_suffix(".generate.log")
    generation_seconds = run(command, log=generation_log)
    meta_path = work / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("route_case_counts", {}).get("unresolved", 0):
        raise RuntimeError(f"unresolved routed destinations in {name}")
    if meta["active_ranks"] != list(active):
        raise RuntimeError(f"trace active-rank mapping mismatch in {name}")
    dispatch = meta["bytes"]["expander"]["dispatch"]
    edge_loads: list[int] = []
    forwarding_incident_bytes = 0
    if failed:
        matrix = dispatch.get("matrix")
        if matrix is None:
            raise RuntimeError(f"fault trace lacks byte matrix diagnostics: {name}")
        adjacency = json.loads(routes.read_text(encoding="utf-8"))["routes"]
        for source, destinations in adjacency.items():
            for destination in destinations:
                edge_loads.append(int(matrix[int(source)][int(destination)]))
        forwarding = set(range(nodes)) - set(active) - set(failed)
        forwarding_incident_bytes = sum(
            int(matrix[source][destination])
            for source in range(nodes)
            for destination in range(nodes)
            if source in forwarding or destination in forwarding
        )
    sim_command = [
        "docker", "run", "--rm",
        "--name", f"tlos2-res-{nodes}-{fault_key(failed)}-{seed:08x}",
        "--shm-size=4g",
        "-v", f"{REPO}:/workspace",
        "-w", "/workspace",
        "astra-sim:latest",
        "bash", "-c",
        " ".join([
            "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware",
            f"--workload-configuration={repo_path(work)}/expander/{name}",
            f"--system-configuration={repo_path(SYSTEM16 if nodes == 16 else SYSTEM18)}",
            f"--network-configuration={repo_path(NETWORK16 if nodes == 16 else NETWORK18)}",
            f"--remote-memory-configuration={repo_path(REMOTE_MEMORY)}",
            f"--comm-group-configuration={repo_path(work)}/expander/comm_groups.json",
            "--no-bw-recording=true",
            "--enable-reconfiguration=false",
            f"--ep-packet-size={PACKET_KIB}",
            "--suppress-schedule-log=true",
            "--suppress-reconfig-log=true",
            "--suppress-issue-queue-log=true",
            "--suppress-ep-network-log=true",
        ]),
    ]
    simulation_seconds = run(sim_command, log=log)
    wall = parse_wall_time(log, nodes)
    if wall is None:
        raise RuntimeError(f"simulation did not report exactly {nodes} wall times: {log}")
    row = {
        "scenario": scenario,
        "physical_nodes": nodes,
        "active_compute_ranks": " ".join(map(str, active)),
        "usable_network_nodes": nodes - len(failed),
        "forwarding_only_nodes": nodes - len(failed) - ACTIVE_COUNT,
        "failed_ranks": " ".join(map(str, failed)),
        "fault_count": len(failed),
        "seed": f"0x{seed:08x}",
        "wall_time_ms": f"{wall:.6f}",
        "bandwidth_GBps": 100,
        "bandwidth_Gbps": 800,
        "packet_size_KiB": PACKET_KIB,
        "tokens_per_active_rank": tokens,
        "num_experts": NUM_EXPERTS,
        "top_k": TOP_K,
        "phase": "dispatch+expert_compute+combine",
        "trace_granularity": "packet_dependency_aggregate",
        "dependency_packet_size_KiB": PACKET_KIB,
        "reconfiguration_delay_ns": 0,
        "dispatch_wire_bytes": dispatch["total"],
        "combine_wire_bytes": meta["bytes"]["expander"]["combine"]["total"],
        "maximum_directed_link_bytes": max(edge_loads) if edge_loads else "",
        "mean_directed_link_bytes": (
            f"{sum(edge_loads) / len(edge_loads):.6f}" if edge_loads else ""
        ),
        "maximum_over_mean_link_load": (
            f"{max(edge_loads) / (sum(edge_loads) / len(edge_loads)):.6f}"
            if edge_loads and sum(edge_loads) else ""
        ),
        "forwarding_only_incident_dispatch_bytes": forwarding_incident_bytes,
        "generation_seconds": f"{generation_seconds:.6f}",
        "simulation_seconds": f"{simulation_seconds:.6f}",
        "topology_sha256": expected_topology_sha,
        "logical_routes_sha256": expected_logical_routes_sha,
        "weights_sha256": expected_weights_sha,
        "generator_sha256": expected_generator_sha,
        "staged_path_policy": staged_policy,
        "trace_meta_sha256": sha256(meta_path),
        "log": repo_path(log),
    }
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    shutil.rmtree(work)
    print(f"{scenario} {fault_key(failed)} seed={seed:08x}: {wall:.6f} ms", flush=True)
    return row


def write_results(rows: list[dict[str, Any]]) -> None:
    rows.sort(key=lambda row: (
        int(row["physical_nodes"]), int(row["fault_count"]),
        str(row["failed_ranks"]), str(row["seed"]),
    ))
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with RESULTS.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_existing_results() -> list[dict[str, Any]]:
    if not RESULTS.is_file():
        return []
    with RESULTS.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_grid(
    force: bool,
    max_fault_cases: int | None = None,
    smoke: bool = False,
    start_fault_case: int = 0,
    write_authoritative_results: bool = True,
) -> None:
    cases = list(fault_cases())[start_fault_case:]
    if max_fault_cases is not None:
        cases = cases[:max_fault_cases]
    seeds = SEEDS[:1] if smoke else SEEDS
    tokens = 64 if smoke else TOKENS_PER_RANK
    rows = [] if smoke or not write_authoritative_results else read_existing_results()
    row_keys = {
        (row["scenario"], row["failed_ranks"], row["seed"]): index
        for index, row in enumerate(rows)
    }
    total = len(cases) * len(seeds)
    completed = 0
    for scenario, nodes, failed in cases:
        for seed in seeds:
            completed += 1
            print(f"[{completed}/{total}] {scenario} failed={failed} seed=0x{seed:08x}", flush=True)
            row = generate_and_simulate(
                scenario, nodes, failed, seed, tokens, force, smoke,
            )
            if not smoke and write_authoritative_results:
                key = (row["scenario"], row["failed_ranks"], row["seed"])
                if key in row_keys:
                    rows[row_keys[key]] = row
                else:
                    row_keys[key] = len(rows)
                    rows.append(row)
                write_results(rows)


def run_healthy_sanity(force: bool) -> None:
    """Run one full-size seed for each healthy topology without publishing it."""
    for scenario, nodes, failed in list(fault_cases())[:2]:
        row = generate_and_simulate(
            scenario, nodes, failed, SEEDS[0], TOKENS_PER_RANK, force, False,
        )
        print(
            f"sanity {scenario}: {row['wall_time_ms']} ms "
            f"({row['dispatch_wire_bytes']} dispatch bytes)"
        )


def run_fault_sanity(force: bool) -> None:
    """Run one full-size seed for two deterministic active-fault probes."""
    rows: list[dict[str, Any]] = []
    for scenario, nodes, failed in list(fault_cases())[:2]:
        rows.append(generate_and_simulate(
            scenario, nodes, failed, SEEDS[0], TOKENS_PER_RANK, force, False,
        ))
    for failed in FAULT_SANITY_CASES:
        rows.append(generate_and_simulate(
            f"18-node {len(failed)} fault sanity",
            18,
            failed,
            SEEDS[0],
            TOKENS_PER_RANK,
            force,
            False,
        ))
    columns = (
        "scenario", "physical_nodes", "active_compute_ranks",
        "forwarding_only_nodes", "failed_ranks", "fault_count", "seed",
        "wall_time_ms", "dispatch_wire_bytes", "maximum_directed_link_bytes",
        "mean_directed_link_bytes", "maximum_over_mean_link_load",
        "forwarding_only_incident_dispatch_bytes", "generation_seconds",
        "simulation_seconds", "log",
    )
    with FAULT_SANITY_RESULTS.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in columns} for row in rows)
    print(f"wrote {repo_path(FAULT_SANITY_RESULTS)}", flush=True)


def run_healthy(force: bool) -> None:
    """Recreate and publish the complete paired three-seed healthy result."""
    rows: list[dict[str, Any]] = []
    for scenario, nodes, failed in list(fault_cases())[:2]:
        for seed in SEEDS:
            rows.append(generate_and_simulate(
                scenario, nodes, failed, seed, TOKENS_PER_RANK, force, False,
            ))
    baseline = {
        row["seed"]: float(row["wall_time_ms"])
        for row in rows if row["scenario"] == "16-node baseline"
    }
    published: list[dict[str, Any]] = []
    for row in rows:
        comparison = ""
        slowdown = ""
        if row["scenario"] == "18-node healthy":
            base = baseline[row["seed"]]
            wall = float(row["wall_time_ms"])
            comparison = f"{wall - base:.6f}"
            slowdown = f"{(wall / base - 1.0) * 100:.6f}"
        published.append({
            "scenario": row["scenario"],
            "physical_nodes": row["physical_nodes"],
            "active_compute_gpus": ACTIVE_COUNT,
            "forwarding_only_gpus": row["forwarding_only_nodes"],
            "seed": row["seed"],
            "wall_time_ms": row["wall_time_ms"],
            "dispatch_wire_bytes": row["dispatch_wire_bytes"],
            "comparison_16_node_ms": comparison,
            "slowdown_percent": slowdown,
            "log": row["log"],
        })
    published.sort(key=lambda row: (
        int(row["physical_nodes"]), SEEDS.index(int(row["seed"], 16)),
    ))
    with HEALTHY_RESULTS.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(published[0]), lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(published)
    print(f"wrote {repo_path(HEALTHY_RESULTS)}", flush=True)


def summarize() -> None:
    rows = read_existing_results()
    expected = {
        ("16-node baseline", 0): 3,
        ("18-node healthy", 0): 3,
        ("18-node one fault", 1): 18 * 3,
        ("18-node two faults", 2): 153 * 3,
    }
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["scenario"], int(row["fault_count"]))
        grouped.setdefault(key, []).append(row)
    output: list[dict[str, Any]] = []
    import statistics
    for key, required in expected.items():
        group = grouped.get(key, [])
        values = [float(row["wall_time_ms"]) for row in group]
        worst = max(group, key=lambda row: float(row["wall_time_ms"])) if group else None
        output.append({
            "scenario": key[0],
            "fault_count": key[1],
            "sample_count": len(values),
            "expected_sample_count": required,
            "mean_wall_time_ms": f"{statistics.mean(values):.6f}" if values else "",
            "min_wall_time_ms": f"{min(values):.6f}" if values else "",
            "max_wall_time_ms": f"{max(values):.6f}" if values else "",
            "sample_stdev_ms": (
                f"{statistics.stdev(values):.6f}" if len(values) > 1 else ""
            ),
            "worst_failed_ranks": worst["failed_ranks"] if worst else "",
            "worst_seed": worst["seed"] if worst else "",
            "status": "complete" if len(values) == required else "partial",
        })
    with SUMMARY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
    for row in output:
        print(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=(
            "check", "prepare", "train", "smoke", "sanity", "fault-sanity",
            "healthy", "run", "summarize", "all",
        )
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--max-fault-cases", type=int,
        help="development/resume limiter",
    )
    parser.add_argument(
        "--approved-full-grid",
        action="store_true",
        help="explicit confirmation required before launching the exhaustive grid",
    )
    parser.add_argument("--start-fault-case", type=int, default=0)
    parser.add_argument(
        "--no-results",
        action="store_true",
        help="write per-run checkpoint sidecars only; for disjoint tail workers",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if (
        args.action in ("run", "all")
        and args.max_fault_cases is None
        and not args.approved_full_grid
    ):
        raise SystemExit(
            "refusing an unbounded resilience grid without --approved-full-grid; "
            "run a bounded healthy sanity case first"
        )
    if args.action in ("prepare", "all"):
        prepare(args.force)
    elif not GRAPH18.is_file():
        prepare(False)
    validate_inputs()
    if args.action == "check":
        return 0
    if args.action in ("train", "all"):
        train_weights(args.force)
    if args.action in ("train", "prepare"):
        return 0
    if args.action in (
        "smoke", "sanity", "fault-sanity", "healthy", "run", "all",
    ):
        if not WEIGHT16.is_file():
            train_weights(False)
        if args.action == "sanity":
            run_healthy_sanity(args.force)
        elif args.action == "fault-sanity":
            run_fault_sanity(args.force)
        elif args.action == "healthy":
            run_healthy(args.force)
        else:
            run_grid(
                args.force,
                max_fault_cases=(
                    args.max_fault_cases
                    if args.max_fault_cases is not None
                    else 4 if args.action == "smoke" else None
                ),
                smoke=args.action == "smoke",
                start_fault_case=args.start_fault_case,
                write_authoritative_results=not args.no_results,
            )
    if args.action in ("summarize", "all"):
        summarize()
    return 0


if __name__ == "__main__":
    if os.environ.get("TLOS2_RESILIENCE_PARALLEL_WORKER") == "1":
        raise SystemExit(main())
    lock_path = HERE / ".run.lock"
    with lock_path.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("another Experiment 3 runner is already active") from error
        raise SystemExit(main())
