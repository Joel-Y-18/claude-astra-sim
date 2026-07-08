#!/usr/bin/env python3
"""Run one exact large-scale HGX inference point through ASTRA-Sim.

The driver is intentionally incremental: one node-count/token/top-k point per
invocation, with dispatch and full-forward phases selected explicitly.  It
uses the optimized degree-64 topology, aggressive newly-enabled-one-hop
look-ahead routing, and exact per-token dispatch/reverse-combine trees.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
GENERATOR = HERE.parent / "generalized_expander/gen_microbench_generalized.py"
PYTHON = REPO_ROOT / "extern/MLSynth/mlsynth_venv/bin/python"
GRAPH_DIR = HERE.parent / "generalized_expander/generated/hgx_degree64_optimized"
REMOTE_MEMORY = Path("examples/remote_memory/analytical/no_memory_expansion.json")
DOCKER = Path("/opt/homebrew/bin/docker")


def comma_strings(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def prepare_inputs(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    graph_path = GRAPH_DIR / (
        f"optimized_{args.nodes}n_64d_seed{args.graph_seed}.json"
    )
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    adjacency = graph["adjacency"]
    if len(adjacency) != args.nodes:
        raise ValueError(f"{graph_path} has {len(adjacency)} nodes")
    if any(len(neighbors) != 64 for neighbors in adjacency):
        raise ValueError(f"{graph_path} is not degree 64")

    generated = args.out_dir / "_generated"
    routes_path = generated / f"routes_{args.nodes}n_seed{args.graph_seed}.json"
    if not routes_path.is_file():
        routes = {
            str(src): {
                str(dst): [{"path": [src, int(dst)], "hops": 1, "weight": 1.0}]
                for dst in neighbors
            }
            for src, neighbors in enumerate(adjacency)
        }
        write_json(routes_path, {"routes": routes})

    system_path = generated / f"system_{args.nodes}n.json"
    write_json(system_path, {
        "scheduling-policy": "LIFO",
        "endpoint-delay": 10,
        "active-chunks-per-dimension": args.nodes,
        "preferred-dataset-splits": 4,
        "all-reduce-implementation": ["ring"],
        "all-gather-implementation": ["ring"],
        "reduce-scatter-implementation": ["ring"],
        "all-to-all-implementation": ["direct"],
        "collective-optimization": "localBWAware",
        # One ASTRA endpoint represents an eight-GPU HGX supernode. Pool the
        # per-GPU roofline consistently with the 8x network injection budget.
        "local-mem-bw": 12800,
        "roofline-enabled": 1,
        "peak-perf": 6400,
    })

    switch_path = generated / f"network_{args.nodes}n_switch.yml"
    switch_path.write_text(
        "topology: [ Switch ]\n"
        f"npus_count: [ {args.nodes} ]\n"
        "bandwidth: [ 800.0 ]\n"
        "latency: [ 500.0 ]\n",
        encoding="utf-8",
    )
    expander_path = generated / f"network_{args.nodes}n_expander.yml"
    expander_path.write_text(
        "topology: [ FullyConnected ]\n"
        f"npus_count: [ {args.nodes} ]\n"
        "bandwidth: [ 12.5 ]\n"
        "latency: [ 500.0 ]\n",
        encoding="utf-8",
    )
    return routes_path, system_path, switch_path, expander_path


def wall_ms(path: Path) -> float | None:
    if not path.is_file():
        return None
    values = [
        int(match.group(1))
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        for match in [re.search(r"Wall time: ([0-9]+)", line)]
        if match
    ]
    return max(values) / 1e6 if values else None


def generate(args: argparse.Namespace, routes: Path, phase: str) -> tuple[Path, float]:
    compute = "sized" if phase == "both" else "none"
    name = (
        f"hgx{args.nodes}_aggressive_{phase}_{compute}_T{args.tokens}_"
        f"K{args.top_k}_g{args.graph_seed}_s{args.traffic_seed:x}"
    )
    root = args.out_dir / name
    meta = root / "meta.json"
    if meta.is_file() and not args.force_generate:
        stored = json.loads(meta.read_text(encoding="utf-8"))
        if (
            stored.get("tokens_per_rank") == args.tokens
            and stored.get("routing_samples_per_rank") == args.tokens
            and stored.get("top_k") == args.top_k
            and stored.get("trace_dependency_model") == "exact_token_tree"
        ):
            print(f"[reuse trace] {root.relative_to(REPO_ROOT)}", flush=True)
            return root, 0.0

    command = [
        str(PYTHON), str(GENERATOR.relative_to(REPO_ROOT)),
        "--out-dir", str(args.out_dir.relative_to(REPO_ROOT)),
        "--name", name,
        "--emit-variants", "switch", "expander",
        "--compact-meta",
        "--ep-size", str(args.nodes),
        "--num-experts", str(args.nodes * 32),
        "--top-k", str(args.top_k),
        "--tokens-per-rank", str(args.tokens),
        "--token-coalescing-factor", "1",
        "--hidden-size", "7168", "--bytes-per-val", "2",
        "--token-distribution", "uniform",
        "--routes-file", str(routes.relative_to(REPO_ROOT)),
        "--phase", phase,
        "--experts-compute", compute,
        "--intermediate-size", "2048",
        "--exp-dispatch-mode", "piggyback_generalized",
        "--exp-combine-mode", "pbfr",
        "--staged-path-policy", "lookahead_new_onehop",
        "--max-hop-depth", "3", "--mid-policy", "round_robin",
        "--seed", hex(args.traffic_seed),
    ]
    print("+ " + " ".join(command), flush=True)
    started = time.monotonic()
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    return root, time.monotonic() - started


def simulate(
    args: argparse.Namespace,
    root: Path,
    variant: str,
    system: Path,
    switch_network: Path,
    expander_network: Path,
) -> tuple[float | None, float]:
    log_dir = root / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"run_{variant}_800_GBps.log"
    meta = root / "meta.json"
    if (
        wall_ms(log) is not None
        and log.stat().st_mtime_ns >= meta.stat().st_mtime_ns
        and not args.force_simulate
    ):
        print(f"[reuse result] {root.name}/{variant}", flush=True)
        return wall_ms(log), 0.0

    network = switch_network if variant == "switch" else expander_network
    packet_kib = "14" if variant == "switch" else "10000"
    extra = (
        ["--ep-main-topo-split=true", "--link-random-queue=true"]
        if variant == "switch" else []
    )
    container = (
        f"astra-hgx-{args.nodes}-{args.tokens}-k{args.top_k}-"
        f"{root.name.split('_')[2]}-{variant}"
    )
    subprocess.run(
        [str(DOCKER), "rm", "-f", container], cwd=REPO_ROOT,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    binary = "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
    inner = [
        binary,
        f"--workload-configuration={root.relative_to(REPO_ROOT)}/{variant}/{root.name}",
        f"--system-configuration={system.relative_to(REPO_ROOT)}",
        f"--network-configuration={network.relative_to(REPO_ROOT)}",
        f"--remote-memory-configuration={REMOTE_MEMORY}",
        f"--comm-group-configuration={root.relative_to(REPO_ROOT)}/{variant}/comm_groups.json",
        "--no-bw-recording=true", "--enable-reconfiguration=false",
        f"--ep-packet-size={packet_kib}", *extra,
    ]
    command = [
        str(DOCKER), "run", "--rm", "--name", container, "--shm-size=2g",
        "-v", f"{REPO_ROOT}:/workspace", "-w", "/workspace",
        "astra-sim:latest", *inner,
    ]
    print(f"+ ASTRA {root.name}/{variant}", flush=True)
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            command, cwd=REPO_ROOT, stdout=handle,
            stderr=subprocess.STDOUT, check=False,
        )
    elapsed = time.monotonic() - started
    if result.returncode:
        raise RuntimeError(
            f"ASTRA exited {result.returncode} for {root.name}/{variant}; see {log}"
        )
    parsed = wall_ms(log)
    if parsed is None:
        raise RuntimeError(f"no ASTRA wall time in {log}")
    print(f"  {variant}: wall={parsed:.6f} ms, runtime={elapsed:.1f}s", flush=True)
    return parsed, elapsed


def append_result(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if path.is_file():
        existing = list(csv.DictReader(path.open(encoding="utf-8")))
    key = (row["nodes"], row["tokens_per_node"], row["top_k"], row["phase"], row["variant"])
    existing = [
        old for old in existing
        if (old["nodes"], old["tokens_per_node"], old["top_k"], old["phase"], old["variant"])
        != tuple(str(item) for item in key)
    ]
    rows: list[dict[str, object]] = [*existing, row]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--top-k", type=int, required=True, choices=(8, 10, 12))
    parser.add_argument("--phases", type=comma_strings, default=["dispatch", "both"])
    parser.add_argument("--graph-seed", type=int, default=64001)
    parser.add_argument("--traffic-seed", type=lambda value: int(value, 0), default=0xDEADBEEF)
    parser.add_argument("--max-step-seconds", type=float, default=180.0)
    parser.add_argument("--out-dir", type=Path, default=HERE / "output_hgx_astra")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results_hgx_astra")
    parser.add_argument("--force-generate", action="store_true")
    parser.add_argument("--force-simulate", action="store_true")
    args = parser.parse_args()
    if set(args.phases) - {"dispatch", "both"}:
        parser.error("--phases supports dispatch,both")
    for name in ("out_dir", "results_dir"):
        path = getattr(args, name)
        if not path.is_absolute():
            setattr(args, name, (REPO_ROOT / path).resolve())
    return args


def main() -> int:
    args = parse_args()
    routes, system, switch_network, expander_network = prepare_inputs(args)
    result_path = args.results_dir / "raw_results.csv"
    for phase in args.phases:
        root, generation_seconds = generate(args, routes, phase)
        print(f"  generation runtime={generation_seconds:.1f}s", flush=True)
        if generation_seconds > args.max_step_seconds:
            print("STOP_THRESHOLD generation", flush=True)
            return 75
        for variant in ("switch", "expander"):
            value, runtime_seconds = simulate(
                args, root, variant, system, switch_network, expander_network
            )
            meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
            append_result(result_path, {
                "nodes": args.nodes,
                "gpus": args.nodes * 8,
                "tokens_per_node": args.tokens,
                "top_k": args.top_k,
                "phase": phase,
                "variant": variant,
                "wall_ms": f"{value:.9f}",
                "process_runtime_seconds": f"{runtime_seconds:.3f}",
                "graph_seed": args.graph_seed,
                "traffic_seed": hex(args.traffic_seed),
                "routing_samples_per_node": meta["routing_samples_per_rank"],
                "token_coalescing_factor": meta["token_coalescing_factor"],
                "trace_dependency_model": meta["trace_dependency_model"],
                "trace_root": str(root.relative_to(REPO_ROOT)),
            })
            if runtime_seconds > args.max_step_seconds:
                print(f"STOP_THRESHOLD {phase}/{variant}", flush=True)
                return 75
    print(result_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
