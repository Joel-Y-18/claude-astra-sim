#!/usr/bin/env python3
"""Archived pre-selected-weight evaluation on degree-64 HGX supernodes.

Fast mode evaluates external byte tax and directed-link spread. ASTRA mode
generates exact full-forward traces (dispatch, pooled 8-GPU expert compute,
and reverse-tree combine) and records both simulated wall time and host process
runtime for every category. This driver predates the canonical V5.5 MC1 x
1,000 selected-weight workflow and must be updated before reuse.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


HERE = Path(__file__).resolve().parent
GENERALIZED = HERE.parent
REPO_ROOT = GENERALIZED.parents[2]
sys.path.insert(0, str(GENERALIZED))

from analyze_generalized_bw import matrix_stats  # noqa: E402
from gen_microbench_generalized import (  # noqa: E402
    bytes_matrix_dispatch_flat,
    bytes_matrix_dispatch_generalized_tree,
    compute_per_token_routing,
    load_adjacency,
    load_external_matrix,
)


GENERATOR = GENERALIZED / "gen_microbench_generalized.py"
GRAPH_DIR = GENERALIZED / "generated/hgx_degree64_optimized"
BASE_DISTRIBUTION = (
    REPO_ROOT
    / "extern/MLSynth/distribution_files/traffic_matrix_64experts_per_iteration.json"
)
PYTHON = REPO_ROOT / "extern/MLSynth/mlsynth_venv/bin/python"
REMOTE_MEMORY = Path("examples/remote_memory/analytical/no_memory_expansion.json")

CATEGORY_ORDER = (
    "switch",
    "expander_no_opt",
    "expander_bw_tax_only",
    "expander_tree_load_balancer",
)

CATEGORY_DESCRIPTION = {
    "switch": "flat shared-switch baseline",
    "expander_no_opt": "independent shortest paths without token-tree reuse",
    "expander_bw_tax_only": (
        "distance-reduction lookahead without physical-edge load counters"
    ),
    "expander_tree_load_balancer": (
        "distance-reduction lookahead with source-private physical-edge counters"
    ),
}


def parse_int(value: str) -> int:
    return int(value, 0)


def repo_path(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_store(path: Path, configuration: Dict[str, Any]) -> Dict[str, Any]:
    if not path.is_file():
        return {"configuration": configuration, "results": {}}
    store = json.loads(path.read_text(encoding="utf-8"))
    if store.get("configuration") != configuration:
        raise SystemExit(
            f"existing configuration differs in {path}; use another "
            "--output-dir or --force"
        )
    return store


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    materialized = list(rows)
    fields: List[str] = []
    for row in materialized:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(materialized)


def write_store(path: Path, store: Dict[str, Any]) -> None:
    write_json(path, store)
    rows = sorted(
        store["results"].values(),
        key=lambda row: (
            int(row["nodes"]),
            CATEGORY_ORDER.index(row["category"]),
        ),
    )
    write_csv(path.with_suffix(".csv"), rows)


def category_key(nodes: int, category: str) -> str:
    return f"nodes={nodes}:category={category}"


def graph_path(nodes: int, graph_seed: int) -> Path:
    return GRAPH_DIR / f"optimized_{nodes}n_64d_seed{graph_seed}.json"


def prepare_inputs(args: argparse.Namespace, nodes: int) -> Dict[str, Path]:
    topology = graph_path(nodes, args.graph_seed)
    payload = json.loads(topology.read_text(encoding="utf-8"))
    adjacency = payload["adjacency"]
    if len(adjacency) != nodes:
        raise ValueError(f"{topology} has {len(adjacency)} nodes, expected {nodes}")
    if any(len(neighbors) != 64 for neighbors in adjacency):
        raise ValueError(f"{topology} is not degree 64")

    generated = args.output_dir / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    routes = generated / f"routes_{nodes}n_seed{args.graph_seed}.json"
    if not routes.is_file():
        route_map = {
            str(source): {
                str(destination): [{
                    "path": [source, int(destination)],
                    "hops": 1,
                    "weight": 1.0,
                }]
                for destination in neighbors
            }
            for source, neighbors in enumerate(adjacency)
        }
        write_json(routes, {"routes": route_map})

    system = generated / f"system_{nodes}n_hgx8.json"
    write_json(system, {
        "scheduling-policy": "LIFO",
        "endpoint-delay": 10,
        "active-chunks-per-dimension": nodes,
        "preferred-dataset-splits": 4,
        "all-reduce-implementation": ["ring"],
        "all-gather-implementation": ["ring"],
        "reduce-scatter-implementation": ["ring"],
        "all-to-all-implementation": ["direct"],
        "collective-optimization": "localBWAware",
        # One endpoint pools eight GPUs: both roofline resources are 8x the
        # established single-GPU microbenchmark values.
        "local-mem-bw": 12800,
        "roofline-enabled": 1,
        "peak-perf": 6400,
    })

    switch_network = generated / f"network_{nodes}n_switch_800GBps.yml"
    switch_network.write_text(
        "topology: [ Switch ]\n"
        f"npus_count: [ {nodes} ]\n"
        "bandwidth: [ 800.0 ]\n"
        "latency: [ 500.0 ]\n",
        encoding="utf-8",
    )
    expander_network = generated / f"network_{nodes}n_degree64.yml"
    expander_network.write_text(
        "topology: [ FullyConnected ]\n"
        f"npus_count: [ {nodes} ]\n"
        "bandwidth: [ 12.5 ]\n"
        "latency: [ 500.0 ]\n",
        encoding="utf-8",
    )
    return {
        "topology": topology,
        "routes": routes,
        "system": system,
        "switch_network": switch_network,
        "expander_network": expander_network,
    }


def compute_routing(
    args: argparse.Namespace,
    nodes: int,
    adjacency: Dict[int, set[int]],
    external_matrix: np.ndarray,
    dispatch_mode: str,
    path_policy: str,
) -> Any:
    return compute_per_token_routing(
        ep_size=nodes,
        num_experts=nodes * args.gpus_per_node * args.experts_per_gpu,
        top_k=args.top_k,
        tokens_per_rank=args.tokens_per_node,
        bytes_per_token=args.hidden_size * args.bytes_per_val,
        adjacency=adjacency,
        distribution="file",
        external_matrix=external_matrix,
        dirichlet_alpha=1e6,
        mid_policy="round_robin",
        seed=args.traffic_seed,
        exp_dispatch_mode=dispatch_mode,
        staged_path_policy=path_policy,
        max_hops=3,
        extrapolate_external_experts=True,
    )


def fast_row(
    args: argparse.Namespace,
    nodes: int,
    category: str,
    matrix: np.ndarray,
    switch_total: float,
    elapsed: float,
    expert_apps: Dict[int, int],
) -> Dict[str, Any]:
    stats = matrix_stats(matrix)
    applications = list(expert_apps.values())
    return {
        "nodes": nodes,
        "gpus": nodes * args.gpus_per_node,
        "category": category,
        "description": CATEGORY_DESCRIPTION[category],
        "tokens_per_node": args.tokens_per_node,
        "tokens_per_gpu": args.tokens_per_node / args.gpus_per_node,
        "top_k": args.top_k,
        "num_experts": nodes * args.gpus_per_node * args.experts_per_gpu,
        "physical_bytes_per_direction_gb": stats["total_gb"],
        "bandwidth_tax_vs_switch": stats["total"] / switch_total,
        "maximum_directed_entry_mb": stats["maximum_entry_mb"],
        "maximum_over_average_directed_entry": stats[
            "entry_maximum_divided_by_average"
        ],
        "maximum_sender_total_mb": stats["maximum_source_total_mb"],
        "maximum_over_average_sender": stats[
            "source_total_maximum_divided_by_average"
        ],
        "expert_apps_mean_per_hgx": float(np.mean(applications)),
        "expert_apps_max_per_hgx": max(applications),
        "host_evaluation_seconds": elapsed,
        "graph_seed": args.graph_seed,
        "traffic_seed": hex(args.traffic_seed),
    }


def aggregate_no_opt_matrix(
    total_count: Dict[int, Dict[int, int]],
    adjacency: Dict[int, set[int]],
    nodes: int,
    bytes_per_token: int,
) -> np.ndarray:
    """Aggregate independent shortest-path RR without per-token graph search.

    The exact generator cycles through the sorted shortest paths for each
    (source, destination). Distributing the aggregate token count by quotient
    and remainder over that same ordered path set produces the identical
    physical-link byte matrix.
    """
    matrix = np.zeros((nodes, nodes), dtype=np.int64)
    for source, destination_counts in total_count.items():
        for destination, count in destination_counts.items():
            if not count or source == destination:
                continue
            if destination in adjacency[source]:
                matrix[source, destination] += count * bytes_per_token
                continue
            middle_nodes = sorted(adjacency[source] & adjacency[destination])
            if middle_nodes:
                quotient, remainder = divmod(count, len(middle_nodes))
                for index, middle in enumerate(middle_nodes):
                    routed = quotient + (1 if index < remainder else 0)
                    matrix[source, middle] += routed * bytes_per_token
                    matrix[middle, destination] += routed * bytes_per_token
                continue
            paths = sorted(
                (first, second)
                for first in adjacency[source]
                for second in (adjacency[first] & adjacency[destination])
            )
            if not paths:
                raise RuntimeError(
                    f"no path within three hops for {source}->{destination}"
                )
            quotient, remainder = divmod(count, len(paths))
            for index, (first, second) in enumerate(paths):
                routed = quotient + (1 if index < remainder else 0)
                matrix[source, first] += routed * bytes_per_token
                matrix[first, second] += routed * bytes_per_token
                matrix[second, destination] += routed * bytes_per_token
    return matrix


def run_fast(args: argparse.Namespace) -> None:
    configuration = base_configuration(args)
    result_path = args.output_dir / "fast_results.json"
    if args.force and result_path.exists():
        result_path.unlink()
    store = load_store(result_path, configuration)

    for nodes in args.nodes:
        inputs = prepare_inputs(args, nodes)
        adjacency = load_adjacency(str(inputs["routes"]), nodes)
        experts = nodes * args.gpus_per_node * args.experts_per_gpu
        external = load_external_matrix(
            str(args.distribution_file),
            experts,
            allow_expert_extrapolation=True,
        )
        if external is None:
            raise RuntimeError("file distribution extrapolation failed")

        print(f"[fast] nodes={nodes}: switch + expander_bw_tax_only", flush=True)
        started = time.monotonic()
        bw_only = compute_routing(
            args, nodes, adjacency, external,
            "piggyback_generalized", "lookahead_distance_reduction",
        )
        routing_elapsed = time.monotonic() - started
        switch_matrix = bytes_matrix_dispatch_flat(bw_only)
        switch_total = float(switch_matrix.sum())
        bw_matrix = bytes_matrix_dispatch_generalized_tree(bw_only)
        for category, matrix in (
            ("switch", switch_matrix),
            ("expander_bw_tax_only", bw_matrix),
        ):
            store["results"][category_key(nodes, category)] = fast_row(
                args, nodes, category, matrix, switch_total, routing_elapsed,
                bw_only.expert_apps_per_rank,
            )

        print(f"[fast] nodes={nodes}: expander_no_opt aggregate", flush=True)
        started = time.monotonic()
        no_opt_matrix = aggregate_no_opt_matrix(
            bw_only.total_count,
            adjacency,
            nodes,
            args.hidden_size * args.bytes_per_val,
        )
        no_opt_elapsed = time.monotonic() - started
        store["results"][category_key(nodes, "expander_no_opt")] = fast_row(
            args, nodes, "expander_no_opt", no_opt_matrix, switch_total,
            no_opt_elapsed, bw_only.expert_apps_per_rank,
        )
        del bw_only, switch_matrix, bw_matrix, no_opt_matrix
        gc.collect()
        write_store(result_path, store)

        for category, policy in ((
            "expander_tree_load_balancer",
            "source_local_edge_balance_lookahead",
        ),):
            print(f"[fast] nodes={nodes}: {category}", flush=True)
            started = time.monotonic()
            routing = compute_routing(
                args, nodes, adjacency, external,
                "piggyback_generalized", policy,
            )
            matrix = bytes_matrix_dispatch_generalized_tree(routing)
            elapsed = time.monotonic() - started
            store["results"][category_key(nodes, category)] = fast_row(
                args, nodes, category, matrix, switch_total, elapsed,
                routing.expert_apps_per_rank,
            )
            del routing, matrix
            gc.collect()
            write_store(result_path, store)
    print(result_path)
    print(result_path.with_suffix(".csv"))


def trace_name(args: argparse.Namespace, nodes: int, category: str) -> str:
    return (
        f"hgx_file_{nodes}n_T{args.tokens_per_node}_K{args.top_k}_"
        f"g{args.graph_seed}_s{args.traffic_seed:x}_{category}"
    )


def category_generator_settings(category: str) -> Tuple[str, str, str, str]:
    if category == "switch":
        return "switch", "regular_generalized", "regular", "interleaved_rr"
    if category == "expander_no_opt":
        return "expander", "regular_generalized", "regular", "interleaved_rr"
    if category == "expander_bw_tax_only":
        return (
            "expander", "piggyback_generalized", "pbfr",
            "lookahead_distance_reduction",
        )
    return (
        "expander", "piggyback_generalized", "pbfr",
        "source_local_edge_balance_lookahead",
    )


def generate_trace(
    args: argparse.Namespace,
    nodes: int,
    category: str,
    routes: Path,
) -> Tuple[Path, str, float]:
    name = trace_name(args, nodes, category)
    root = args.output_dir / "traces" / name
    variant, dispatch_mode, combine_mode, policy = category_generator_settings(category)
    command = [
        str(PYTHON), str(GENERATOR),
        "--out-dir", str(args.output_dir / "traces"),
        "--emit-variants", variant,
        "--compact-meta", "--name", name,
        "--ep-size", str(nodes),
        "--num-experts", str(nodes * args.gpus_per_node * args.experts_per_gpu),
        "--top-k", str(args.top_k),
        "--tokens-per-rank", str(args.tokens_per_node),
        "--token-coalescing-factor", "1",
        "--hidden-size", str(args.hidden_size),
        "--bytes-per-val", str(args.bytes_per_val),
        "--token-distribution", "file",
        "--distribution-file", str(args.distribution_file),
        "--extrapolate-file-distribution",
        "--routes-file", str(routes),
        "--phase", "both",
        "--experts-compute", "sized",
        "--intermediate-size", str(args.intermediate_size),
        "--exp-dispatch-mode", dispatch_mode,
        "--exp-combine-mode", combine_mode,
        "--staged-path-policy", policy,
        "--max-hop-depth", "3",
        "--mid-policy", "round_robin",
        "--seed", hex(args.traffic_seed),
    ]
    print("+ " + " ".join(command), flush=True)
    started = time.monotonic()
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    return root, variant, time.monotonic() - started


def parse_wall_ms(log: Path, nodes: int) -> float:
    values = [
        int(match.group(1))
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
        for match in [re.search(r"Wall time: ([0-9]+)", line)]
        if match
    ]
    if len(values) != nodes:
        raise RuntimeError(f"{log} contains {len(values)} wall times, expected {nodes}")
    return max(values) / 1e6


def simulate(
    args: argparse.Namespace,
    nodes: int,
    category: str,
    root: Path,
    variant: str,
    inputs: Dict[str, Path],
) -> Tuple[float, float, Path]:
    docker = os.environ.get("DOCKER_BIN") or shutil.which("docker")
    if not docker and Path("/opt/homebrew/bin/docker").is_file():
        docker = "/opt/homebrew/bin/docker"
    if not docker:
        raise RuntimeError("docker CLI not found")

    log = root / "log" / f"run_{variant}_800_GBps.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    network = (
        inputs["switch_network"] if category == "switch"
        else inputs["expander_network"]
    )
    packet_kib = (
        args.switch_packet_kib if category == "switch"
        else args.expander_packet_kib
    )
    extra = []
    if category == "switch":
        extra.extend(("--ep-main-topo-split=true", "--link-random-queue=true"))
    extra.extend((
        "--suppress-schedule-log=true",
        "--suppress-reconfig-log=true",
        "--suppress-issue-queue-log=true",
        "--suppress-ep-network-log=true",
    ))
    container = f"astra-hgx-file-{nodes}-{category.replace('_', '-')}"
    subprocess.run(
        [docker, "rm", "-f", container],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    command = [
        docker, "run", "--rm", "--name", container, "--shm-size=2g",
        "-v", f"{REPO_ROOT}:/workspace", "-w", "/workspace",
        "astra-sim:latest",
        "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware",
        f"--workload-configuration={repo_path(root)}/{variant}/{root.name}",
        f"--system-configuration={repo_path(inputs['system'])}",
        f"--network-configuration={repo_path(network)}",
        f"--remote-memory-configuration={REMOTE_MEMORY}",
        f"--comm-group-configuration={repo_path(root)}/{variant}/comm_groups.json",
        "--no-bw-recording=true", "--enable-reconfiguration=false",
        f"--ep-packet-size={packet_kib}", *extra,
    ]
    print(f"+ ASTRA nodes={nodes} category={category}", flush=True)
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.monotonic() - started
    if result.returncode:
        raise RuntimeError(f"ASTRA exited {result.returncode}; see {log}")
    wall = parse_wall_ms(log, nodes)
    print(
        f"[astra] nodes={nodes} category={category} "
        f"wall={wall:.6f}ms host_runtime={elapsed:.3f}s",
        flush=True,
    )
    return wall, elapsed, log


def run_astra(args: argparse.Namespace) -> None:
    configuration = base_configuration(args)
    result_path = args.output_dir / "astra_results.json"
    if args.force and result_path.exists():
        result_path.unlink()
    store = load_store(result_path, configuration)

    for nodes in args.nodes:
        inputs = prepare_inputs(args, nodes)
        switch_wall = None
        for category in CATEGORY_ORDER:
            key = category_key(nodes, category)
            if key in store["results"] and not args.force:
                print(f"[astra] reuse {key}", flush=True)
                if category == "switch":
                    switch_wall = float(store["results"][key]["wall_time_ms"])
                continue
            root, variant, generation_seconds = generate_trace(
                args, nodes, category, inputs["routes"]
            )
            wall, simulation_seconds, log = simulate(
                args, nodes, category, root, variant, inputs
            )
            if category == "switch":
                switch_wall = wall
            if switch_wall is None:
                raise RuntimeError("switch must run before expander categories")
            ratio = wall / switch_wall
            meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
            store["results"][key] = {
                "nodes": nodes,
                "gpus": nodes * args.gpus_per_node,
                "category": category,
                "description": CATEGORY_DESCRIPTION[category],
                "tokens_per_node": args.tokens_per_node,
                "tokens_per_gpu": args.tokens_per_node / args.gpus_per_node,
                "top_k": args.top_k,
                "num_experts": nodes * args.gpus_per_node * args.experts_per_gpu,
                "phase": "dispatch_compute_combine",
                "wall_time_ms": wall,
                "time_ratio_vs_switch": ratio,
                "slowdown_percent_vs_switch": 100.0 * (ratio - 1.0),
                "trace_generation_seconds": generation_seconds,
                "simulation_process_seconds": simulation_seconds,
                "packet_size_kib": (
                    args.switch_packet_kib if category == "switch"
                    else args.expander_packet_kib
                ),
                "graph_seed": args.graph_seed,
                "traffic_seed": hex(args.traffic_seed),
                "compute_peak_tflops_hgx": 6400,
                "compute_local_mem_gbps_hgx": 12800,
                "routing_samples_per_node": meta["routing_samples_per_rank"],
                "file_distribution_extrapolation": meta[
                    "file_distribution_extrapolation"
                ],
                "trace_root": repo_path(root),
                "log": repo_path(log),
            }
            write_store(result_path, store)
            if not args.keep_traces:
                shutil.rmtree(root / variant)
        print(
            f"[astra] completed nodes={nodes}; stop here before launching "
            "the next size",
            flush=True,
        )
    print(result_path)
    print(result_path.with_suffix(".csv"))


def base_configuration(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "experiment": "degree-64 HGX file-distribution evaluation",
        "gpus_per_node": args.gpus_per_node,
        "experts_per_gpu": args.experts_per_gpu,
        "tokens_per_node": args.tokens_per_node,
        "tokens_per_gpu": args.tokens_per_node / args.gpus_per_node,
        "top_k": args.top_k,
        "hidden_size": args.hidden_size,
        "bytes_per_val": args.bytes_per_val,
        "intermediate_size": args.intermediate_size,
        "graph_seed": args.graph_seed,
        "traffic_seed": args.traffic_seed,
        "distribution_file": repo_path(args.distribution_file),
        "distribution_mapping": (
            "source rank modulo 64; expert columns tiled then seed-permuted"
        ),
        "categories": list(CATEGORY_ORDER),
        "switch_bandwidth_gbps": 800.0,
        "expander_degree": 64,
        "expander_link_bandwidth_gbps": 12.5,
        "switch_packet_kib": args.switch_packet_kib,
        "expander_packet_kib": args.expander_packet_kib,
        "full_forward_compute": {
            "peak_tflops": 6400,
            "local_memory_gbps": 12800,
            "pooling": "8x single-GPU resources",
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fast", "astra"), required=True)
    parser.add_argument(
        "--nodes", type=int, nargs="+", default=[128, 256, 512, 1024],
        choices=(128, 256, 512, 1024),
    )
    parser.add_argument("--tokens-per-node", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--experts-per-gpu", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--bytes-per-val", type=int, default=2)
    parser.add_argument("--intermediate-size", type=int, default=2048)
    parser.add_argument("--graph-seed", type=int, default=64001)
    parser.add_argument("--traffic-seed", type=parse_int, default=0xDEADBEEF)
    parser.add_argument("--switch-packet-kib", type=int, default=14)
    parser.add_argument("--expander-packet-kib", type=int, default=10000)
    parser.add_argument("--distribution-file", type=Path, default=BASE_DISTRIBUTION)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument("--keep-traces", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.distribution_file = args.distribution_file.resolve()
    args.output_dir = args.output_dir.resolve()
    if not args.distribution_file.is_file():
        parser.error(f"missing distribution file: {args.distribution_file}")
    for nodes in args.nodes:
        path = graph_path(nodes, args.graph_seed)
        if not path.is_file():
            parser.error(f"missing optimized topology: {path}")
    if args.mode == "astra" and len(args.nodes) != 1:
        parser.error("ASTRA mode accepts exactly one node size per invocation")
    try:
        args.output_dir.relative_to(REPO_ROOT)
    except ValueError:
        if args.mode == "astra":
            parser.error("ASTRA output must be inside the Docker-mounted repository")
    return args


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "fast":
        run_fast(args)
    else:
        run_astra(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
