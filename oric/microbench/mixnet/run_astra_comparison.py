#!/usr/bin/env python3
"""ASTRA dispatch comparison for expander, switch, and two MixNet baselines.

Every row uses a file distribution.  ``s=1`` is the measured file and a
larger ``s`` writes a derived file whose rows are p**s / sum(p**s).  The four
requested designs are evaluated on every file:

* ``expander_weighted_tree``: canonical degree-8 expander with the generalized
  relay tree and trained static directed-link costs;
* ``switch``: flat 100 GB/s shared-switch baseline;
* ``optimized_graph_8_naive``: traffic-optimized degree-8 graph, independent
  shortest paths, and no online load balancer;
* ``mixnet_6_plus_switch``: traffic-optimized degree-6 graph; direct
  neighbours use its 12.5 GB/s graph links and all other pairs use a 25 GB/s
  switch port.

The MixNet fabric is an overlay of independent graph and switch resources.  It
therefore runs its graph-only and switch-only dispatch traces separately in
ASTRA and reports the maximum wall time.  For dispatch, where every send has
the same starter dependency, that maximum is the wall time of their parallel
composition.  This avoids pretending a homogeneous FC or switch YAML can
model two different link bandwidths.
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

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GENERALIZED = REPO / "oric/microbench/generalized_expander"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(GENERALIZED))

from run_mixnet_comparison import (  # noqa: E402
    DEFAULT_DISTRIBUTION,
    GRAPH_PORT_GBPS,
    MIXNET_SWITCH_GBPS,
    graph_from_adjacency,
    load_file_distribution,
    optimize_direct_graph,
    sample_endpoint_traffic,
    skew_row,
)
from analyze_generalized_bw import matrix_stats  # noqa: E402
from gen_microbench_generalized import (  # noqa: E402
    make_compute,
    make_recv,
    make_send,
    write_comm_groups,
    write_variant,
)


PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
GENERATOR = GENERALIZED / "gen_microbench_generalized.py"
TRAINER = GENERALIZED / "train_weighted_lookahead_costs.py"
REMOTE_MEMORY = REPO / "examples/remote_memory/analytical/no_memory_expansion.json"
TOPOLOGY = {
    16: {
        "graph": REPO / "oric/expander_switch_graph/expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/connected_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json",
        "routes": REPO / "oric/expander_switch_graph/expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json",
    },
    32: {
        "graph": REPO / "oric/expander_switch_graph/expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/connected_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json",
        "routes": REPO / "oric/expander_switch_graph/expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json",
    },
}


def parse_float_list(value: str) -> Tuple[float, ...]:
    result = tuple(float(item) for item in value.split(",") if item.strip())
    if not result or any(item < 1.0 for item in result):
        raise argparse.ArgumentTypeError("skew exponents must be comma-separated values >= 1")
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


def make_skewed_distribution(source: Path, output: Path, experts: int, exponent: float) -> Path:
    """Write a derived file distribution; s=1 retains the measured file."""
    if exponent == 1.0:
        return source
    raw = json.loads(source.read_text(encoding="utf-8"))
    normalized = load_file_distribution(source, experts)
    skewed = [skew_row(row, exponent).tolist() for row in normalized]
    raw["traffic_matrices"] = {"all_iterations": skewed}
    raw["skew_transform"] = {
        "formula": "p_i ** exponent / sum_j(p_j ** exponent)",
        "exponent": exponent,
        "source_file": str(source),
    }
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


def overlay_trace(
    root: Path,
    name: str,
    matrix: np.ndarray,
    predicate,
) -> Path:
    """Emit one flat dispatch trace containing only matrix entries selected by predicate."""
    output = root / name
    marker = output / "done.json"
    if marker.is_file():
        return output
    nodes = matrix.shape[0]

    def emit(rank: int):
        idgen = itertools.count()
        starter = make_compute(idgen, f"{name}_starter")
        emitted = [starter]
        for destination in range(nodes):
            size = int(matrix[rank, destination])
            if rank != destination and size and predicate(rank, destination):
                emitted.append(make_send(
                    idgen, rank, destination, size, f"{name}_send_{destination}",
                    parents=[starter], tag=rank,
                ))
        for source in range(nodes):
            size = int(matrix[source, rank])
            if source != rank and size and predicate(source, rank):
                emitted.append(make_recv(
                    idgen, source, rank, size, f"{name}_recv_{source}",
                    parents=[starter], tag=source,
                ))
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
        raise RuntimeError(
            f"ASTRA Docker runs can only use paths inside the repository; got {path}"
        ) from exc


def astra(
    args: argparse.Namespace,
    root: Path,
    variant: str,
    network: Path,
    label: str,
    switch: bool = False,
) -> float:
    log = root / "logs" / f"{label}.log"
    if log.is_file() and not args.force:
        try:
            return parse_wall_ms(log, args.nodes)
        except RuntimeError:
            # A host/orchestrator timeout can leave a partial log. Re-run it
            # rather than treating its mere presence as a completed cache.
            pass
    workload_root = root / variant
    command = [
        str(args.docker_bin), "run", "--rm", "--shm-size=2g",
        "-v", f"{REPO}:/workspace", "-w", "/workspace", args.astra_image,
        "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware",
        f"--workload-configuration={repo_relative(workload_root / root.name)}",
        f"--system-configuration={repo_relative(args.system)}",
        f"--network-configuration={repo_relative(network)}",
        f"--remote-memory-configuration={repo_relative(REMOTE_MEMORY)}",
        f"--comm-group-configuration={repo_relative(workload_root / 'comm_groups.json')}",
        "--no-bw-recording=true", "--enable-reconfiguration=false",
        f"--ep-packet-size={args.packet_kib}",
        "--suppress-schedule-log=true", "--suppress-reconfig-log=true",
        "--suppress-issue-queue-log=true", "--suppress-ep-network-log=true",
    ]
    if switch:
        command += ["--ep-main-topo-split=true", "--link-random-queue=true"]
    log.parent.mkdir(parents=True, exist_ok=True)
    print("+ " + " ".join(command), flush=True)
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(command, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT, check=True)
    return parse_wall_ms(log, args.nodes)


def generator_command(
    args: argparse.Namespace,
    name: str,
    distribution: Path,
    routes: Path,
    variant: str,
    dispatch_mode: str,
    policy: str,
    link_costs: Path | None = None,
) -> Path:
    root = args.output_dir / "traces" / name
    if (root / variant / f"{name}.0.et").is_file() and not args.force:
        return root
    command = [
        str(PYTHON), str(GENERATOR), "--out-dir", str(args.output_dir / "traces"),
        "--emit-variants", variant, "--name", name,
        "--phase", "dispatch", "--ep-size", str(args.nodes),
        "--num-experts", str(args.experts), "--top-k", str(args.top_k),
        "--tokens-per-rank", str(args.routing_samples),
        "--token-coalescing-factor", str(args.tokens_per_rank // args.routing_samples),
        "--hidden-size", str(args.hidden_size),
        "--bytes-per-val", str(args.bytes_per_value), "--token-distribution", "file",
        "--distribution-file", str(distribution), "--routes-file", str(routes),
        "--exp-dispatch-mode", dispatch_mode, "--exp-combine-mode", "regular",
        "--staged-path-policy", policy, "--max-hop-depth", "3", "--mid-policy", "round_robin",
        "--seed", hex(args.seed),
    ]
    if link_costs is not None:
        command += ["--link-costs-file", str(link_costs)]
    print("+ " + " ".join(command), flush=True)
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex_pycache"
    subprocess.run(command, cwd=REPO, env=env, check=True)
    return root


def train_costs(args: argparse.Namespace, distribution: Path, label: str) -> Path:
    output = args.output_dir / "weights" / f"weighted_tree_{label}.json"
    if output.is_file() and not args.force:
        return output
    initial = args.output_dir / "weights" / "initial_unit_link_costs.json"
    if not initial.is_file():
        graph = graph_from_adjacency(args.expander_graph, args.nodes, 8)
        write_json(initial, {
            "format": "source_local_weighted_lookahead_link_costs_v1",
            "link_costs": {
                f"{source}->{destination}": 1.0
                for source in graph.nodes() for destination in graph.neighbors(source)
            },
        })
    command = [
        str(PYTHON), str(TRAINER), "--routes-file", str(args.expander_routes),
        "--distribution", "file", "--distribution-file", str(distribution),
        "--output", str(output), "--ep-size", str(args.nodes),
        "--num-experts", str(args.experts), "--tokens-per-rank", str(args.routing_samples),
        "--top-k", str(args.top_k), "--seed", hex(args.seed),
        "--iterations", str(args.weight_iterations), "--monte-carlo-samples", str(args.weight_samples),
        "--initial-costs-file", str(initial),
    ]
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO, check=True)
    return output


def matrix_from_meta(root: Path, variant: str) -> np.ndarray:
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    return np.asarray(meta["bytes"][variant]["dispatch"]["matrix"], dtype=np.int64)


def row(
    exponent: float, name: str, wall_ms: float, matrix: np.ndarray, switch_bytes: float,
    component_walls: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    stats = matrix_stats(matrix)
    result = {
        "skew_exponent": exponent,
        "design": name,
        "wall_time_ms": wall_ms,
        "bw_tax_vs_switch": float(matrix.sum()) / switch_bytes,
        "link_spread_max_over_avg": stats["entry_maximum_divided_by_average"],
        "max_link_bytes": int(stats["maximum_entry_mb"] * 1e6),
        "total_wire_bytes": int(matrix.sum()),
    }
    if component_walls:
        result.update({f"{key}_wall_ms": value for key, value in component_walls.items()})
    return result


def run_one(args: argparse.Namespace, exponent: float) -> List[Dict[str, Any]]:
    label = suffix(exponent)
    distribution = make_skewed_distribution(
        args.distribution_file, args.output_dir / "distributions" / f"file_{label}.json",
        args.experts, exponent,
    )
    traffic_tokens = sample_endpoint_traffic(
        load_file_distribution(distribution, args.experts), args.nodes, args.experts, args.top_k,
        args.routing_samples, 1.0, args.seed,
    )
    traffic_tokens *= args.tokens_per_rank // args.routing_samples
    traffic = traffic_tokens * args.hidden_size * args.bytes_per_value
    write_json(
        args.output_dir / "traffic" / f"endpoint_matrix_{label}.json",
        {
            "nodes": args.nodes,
            "skew_exponent": exponent,
            "matrix_bytes": traffic.tolist(),
        },
    )
    expander = graph_from_adjacency(args.expander_graph, args.nodes, 8)
    optimized_8 = optimize_direct_graph(
        traffic_tokens, 8, args.seed + int(exponent * 1009), args.optimizer_iterations,
        args.optimizer_restarts, initial_graph=expander,
    )
    optimized_6 = optimize_direct_graph(
        traffic_tokens, 6, args.seed + int(exponent * 1009) + 503,
        args.optimizer_iterations, args.optimizer_restarts,
    )
    routes8 = graph_routes(optimized_8, args.output_dir / "graphs" / f"optimized8_{label}.json", {"node_count": args.nodes, "degree": 8})
    graph_routes(optimized_6, args.output_dir / "graphs" / f"optimized6_{label}.json", {"node_count": args.nodes, "degree": 6})

    costs = train_costs(args, distribution, label)
    weighted_root = generator_command(
        args, f"weighted_expander_{label}", distribution, args.expander_routes, "expander",
        "piggyback_generalized", "source_local_weighted_edge_balance_lookahead", costs,
    )
    switch_root = generator_command(
        args, f"switch_{label}", distribution, args.expander_routes, "switch",
        "regular_generalized", "interleaved_rr",
    )
    naive_root = generator_command(
        args, f"naive_graph8_{label}", distribution, routes8, "expander",
        "regular_generalized", "interleaved_rr",
    )
    weighted_matrix = matrix_from_meta(weighted_root, "expander")
    switch_matrix = matrix_from_meta(switch_root, "switch")
    naive_matrix = matrix_from_meta(naive_root, "expander")
    switch_bytes = float(switch_matrix.sum())
    weighted_wall = astra(args, weighted_root, "expander", args.graph_network, "graph")
    switch_wall = astra(args, switch_root, "switch", args.switch_network, "switch", switch=True)
    naive_wall = astra(args, naive_root, "expander", args.graph_network, "graph")

    graph_overlay = overlay_trace(
        args.output_dir / "overlays", f"mixnet_graph_{label}", traffic,
        lambda source, destination: optimized_6.has_edge(source, destination),
    )
    switch_overlay = overlay_trace(
        args.output_dir / "overlays", f"mixnet_switch_{label}", traffic,
        lambda source, destination: not optimized_6.has_edge(source, destination),
    )
    switch25 = args.output_dir / "configs" / f"switch_{args.nodes}n_25GBps.yml"
    if not switch25.is_file():
        switch25.parent.mkdir(parents=True, exist_ok=True)
        switch25.write_text(
            f"topology: [ Switch ]\nnpus_count: [ {args.nodes} ]\nbandwidth: [ 25.0 ]\nlatency: [ 500.0 ]\n"
        )
    graph_wall = astra(args, graph_overlay, "overlay", args.graph_network, "graph")
    fallback_wall = astra(args, switch_overlay, "overlay", switch25, "switch", switch=True)
    hybrid_matrix = traffic.copy()
    # Capacity-normalized spread: graph links are 12.5 GB/s and switch ports 25 GB/s.
    normalized = np.zeros((args.nodes, args.nodes), dtype=np.float64)
    for source in range(args.nodes):
        for destination in range(args.nodes):
            if source == destination:
                continue
            normalized[source, destination] = traffic[source, destination] / (
                GRAPH_PORT_GBPS if optimized_6.has_edge(source, destination) else MIXNET_SWITCH_GBPS
            )
    hybrid = row(exponent, "mixnet_6_plus_switch", max(graph_wall, fallback_wall), hybrid_matrix, switch_bytes,
                 {"graph": graph_wall, "switch": fallback_wall})
    hybrid["link_spread_max_over_avg"] = matrix_stats(normalized)["entry_maximum_divided_by_average"]
    hybrid["spread_units"] = "bytes_per_GBps (capacity-normalized)"
    return [
        row(exponent, "expander_weighted_tree", weighted_wall, weighted_matrix, switch_bytes),
        row(exponent, "switch", switch_wall, switch_matrix, switch_bytes),
        row(exponent, "optimized_graph_8_naive", naive_wall, naive_matrix, switch_bytes),
        hybrid,
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument("--distribution-file", type=Path, default=DEFAULT_DISTRIBUTION)
    parser.add_argument("--expander-graph", type=Path)
    parser.add_argument("--expander-routes", type=Path)
    parser.add_argument(
        "--docker-bin", type=Path,
        default=Path(shutil.which("docker") or "/opt/homebrew/bin/docker"),
    )
    parser.add_argument("--astra-image", default="astra-sim:latest")
    parser.add_argument("--nodes", type=int, choices=(16, 32), default=16)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens-per-rank", type=int, default=5120)
    parser.add_argument(
        "--routing-samples", type=int, default=512,
        help="Exact token samples per rank; each represents an equal number of logical tokens.",
    )
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--bytes-per-value", type=int, default=2)
    parser.add_argument("--packet-kib", type=int, default=1000)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0xDEADBEEF)
    parser.add_argument("--skew-exponents", type=parse_float_list, default=parse_float_list("1,10,20"))
    parser.add_argument("--optimizer-iterations", type=int, default=20_000)
    parser.add_argument("--optimizer-restarts", type=int, default=4)
    parser.add_argument("--weight-iterations", type=int, default=20)
    parser.add_argument("--weight-samples", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    profile = TOPOLOGY[args.nodes]
    args.expander_graph = args.expander_graph or profile["graph"]
    args.expander_routes = args.expander_routes or profile["routes"]
    args.system = REPO / f"oric/microbench/configs/system/1D_{args.nodes}npus.json"
    args.graph_network = REPO / f"oric/microbench/configs/network/1D_{args.nodes}npus_fc.yml"
    args.switch_network = REPO / f"oric/microbench/configs/network/1D_{args.nodes}npus_shared_switch.yml"
    if args.tokens_per_rank % args.routing_samples:
        parser.error("--tokens-per-rank must be divisible by --routing-samples")
    if not args.docker_bin.is_file():
        parser.error(f"Docker client does not exist: {args.docker_bin}")
    try:
        args.output_dir.resolve().relative_to(REPO)
    except ValueError:
        parser.error("--output-dir must be inside the repository for Docker ASTRA runs")
    return args


def main() -> None:
    args = parse_args()
    rows: List[Dict[str, Any]] = []
    for exponent in args.skew_exponents:
        print(f"== file distribution skew exponent {exponent:g} ==", flush=True)
        rows.extend(run_one(args, exponent))
        write_csv(args.output_dir / "results.csv", rows)
    comparisons = {}
    expander_rows = [item for item in rows if item["design"] == "expander_weighted_tree" and item["skew_exponent"] > 1]
    for design in ("optimized_graph_8_naive", "mixnet_6_plus_switch"):
        # The requested match asks how much additional skew the expander
        # needs to match each MixNet design on the *measured* file.
        candidates = [
            item for item in rows
            if item["design"] == design and item["skew_exponent"] == 1
        ]
        comparisons[design] = min(
            (
                (abs(float(expander["wall_time_ms"]) - float(candidate["wall_time_ms"])), expander, candidate)
                for expander in expander_rows for candidate in candidates
            ), default=None, key=lambda item: item[0],
        )
    summary = {"rows": rows, "closest_skewed_expander_wall_matches": {}}
    for design, match in comparisons.items():
        if match is not None:
            _difference, expander, candidate = match
            summary["closest_skewed_expander_wall_matches"][design] = {
                "expander_skew_exponent": expander["skew_exponent"],
                "expander_wall_time_ms": expander["wall_time_ms"],
                "mixnet_skew_exponent": candidate["skew_exponent"],
                "mixnet_wall_time_ms": candidate["wall_time_ms"],
            }
    write_json(args.output_dir / "summary.json", summary)
    print(args.output_dir / "results.csv")


if __name__ == "__main__":
    main()
