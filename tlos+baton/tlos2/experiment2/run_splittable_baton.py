#!/usr/bin/env python3
"""Run the TLOS2 32-GPU Splittable BATON microbenchmark.

The workflow deliberately lives outside the standalone BATON-paper artifact
tree. It reuses the BATON generator and weight optimizer, but writes every new
artifact under tlos+baton/tlos2/experiment2.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
GENERATOR = REPO / "oric/microbench/generalized_expander/gen_microbench_generalized.py"
WEIGHT_DRIVER = REPO / "oric/microbench/reproducibility2/weights/train.py"
ROUTES = REPO / (
    "oric/expander_switch_graph/expander_32n_8d_seed315/"
    "routes_32n_8d_min_hops_seed315.json"
)
GRAPH = REPO / (
    "oric/expander_switch_graph/expander_32n_8d_seed315/connected_32n_8d.json"
)
DISTRIBUTION = REPO / (
    "extern/MLSynth/distribution_files/"
    "traffic_matrix_32ranks_128experts_per_iteration.json"
)
SYSTEM = REPO / "oric/microbench/configs/system/1D_32npus.json"
REMOTE_MEMORY = REPO / "examples/remote_memory/analytical/no_memory_expansion.json"
ASTRA_BINARY = REPO / "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
OUTPUT = HERE / "output/splittable_baton"
WEIGHT_ROOT = HERE / "weights/v5_5_mc1_t1000"
WEIGHT_NAME = (
    "baton_v5_5_32splitd8_K8_uniform_mc1_T1000_seed0badf00d.json"
)
WEIGHT = WEIGHT_ROOT / "selected" / WEIGHT_NAME
SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
BANDWIDTHS = (100,)
EP_SIZE = 32
NUM_EXPERTS = 128
TOP_K = 8
TOKENS_PER_RANK = 5120
PACKET_KIB = 1000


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
                command,
                cwd=REPO,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )
    return time.monotonic() - started


def load_weight_module() -> Any:
    spec = importlib.util.spec_from_file_location("baton_weight_repro", WEIGHT_DRIVER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import weight driver: {WEIGHT_DRIVER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def split_case(module: Any) -> Any:
    return module.Case(
        "32splitd8",
        EP_SIZE,
        8,
        NUM_EXPERTS,
        repo_path(ROUTES),
    )


def validate_routes() -> dict[str, Any]:
    graph = json.loads(GRAPH.read_text(encoding="utf-8"))
    routes = json.loads(ROUTES.read_text(encoding="utf-8"))
    metadata = routes.get("metadata", {})
    expected = {"node_count": EP_SIZE, "degree": 8}
    for key, value in expected.items():
        if graph.get(key) != value or metadata.get(key) != value:
            raise RuntimeError(
                f"topology mismatch for {key}: graph={graph.get(key)}, "
                f"routes={metadata.get(key)}, expected={value}"
            )
    adjacency = graph.get("adjacency", [])
    if len(adjacency) != EP_SIZE or any(len(neighbors) != 8 for neighbors in adjacency):
        raise RuntimeError("splittable graph is not 32-node degree-8")
    if set(map(int, routes.get("routes", {}))) != set(range(EP_SIZE)):
        raise RuntimeError("route table does not contain exactly 32 source nodes")
    return {
        "graph": repo_path(GRAPH),
        "graph_sha256": sha256(GRAPH),
        "routes": repo_path(ROUTES),
        "routes_sha256": sha256(ROUTES),
        "route_metadata": metadata,
    }


def validate_inputs() -> None:
    for path in (
        PYTHON,
        GENERATOR,
        WEIGHT_DRIVER,
        ROUTES,
        GRAPH,
        DISTRIBUTION,
        SYSTEM,
        REMOTE_MEMORY,
        ASTRA_BINARY,
    ):
        if not path.exists():
            raise RuntimeError(f"missing required input: {path}")
    provenance = validate_routes()
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / "topology_provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("inputs and 32-node splittable topology validated", flush=True)


def train_weights(force: bool) -> None:
    module = load_weight_module()
    case = split_case(module)
    # The shared trainer's verifier resolves cases through its registry. Add
    # this TLOS2-only topology at runtime without changing the standalone
    # BATON-paper case matrix.
    module.CASES[case.name] = case
    if WEIGHT.exists() and not force:
        module.validate_artifact(WEIGHT, case, TOP_K)
        module.verify_manifest(WEIGHT_ROOT, [case.name], [TOP_K])
        print(f"reuse validated weights: {repo_path(WEIGHT)}", flush=True)
        return
    row = module.train_one(
        WEIGHT_ROOT,
        case,
        TOP_K,
        force,
        1,
    )
    module.write_manifest(WEIGHT_ROOT, [row])
    module.verify_manifest(WEIGHT_ROOT, [case.name], [TOP_K])


def trace_name(seed: int) -> str:
    return f"deepseek32_file_both_T5120_K8_seed{seed:08x}_splittable_baton"


def trace_root(seed: int) -> Path:
    return OUTPUT / "traces" / trace_name(seed)


def trace_is_complete(seed: int) -> bool:
    root = trace_root(seed)
    name = trace_name(seed)
    return (
        (root / "meta.json").is_file()
        and (root / "expander/comm_groups.json").is_file()
        and len(list((root / "expander").glob(f"{name}.*.et"))) == EP_SIZE
    )


def generate_trace(seed: int, force: bool) -> float | None:
    if trace_is_complete(seed) and not force:
        print(f"reuse complete trace for seed=0x{seed:08x}", flush=True)
        return None
    root = trace_root(seed)
    if root.exists():
        raise RuntimeError(
            f"incomplete trace exists at {root}; remove that exact directory or use --force"
        )
    command = [
        str(PYTHON),
        str(GENERATOR),
        "--out-dir", str(OUTPUT / "traces"),
        "--emit-variants", "expander",
        "--compact-meta",
        "--name", trace_name(seed),
        "--ep-size", str(EP_SIZE),
        "--num-experts", str(NUM_EXPERTS),
        "--top-k", str(TOP_K),
        "--tokens-per-rank", str(TOKENS_PER_RANK),
        "--hidden-size", "7168",
        "--bytes-per-val", "2",
        "--token-distribution", "file",
        "--distribution-file", str(DISTRIBUTION),
        "--routes-file", str(ROUTES),
        "--mid-policy", "round_robin",
        "--seed", hex(seed),
        "--phase", "both",
        "--experts-compute", "sized",
        "--intermediate-size", "2048",
        "--exp-dispatch-mode", "piggyback_generalized",
        "--staged-path-policy", "source_local_weighted_edge_balance_lookahead",
        "--max-hop-depth", "3",
        "--exp-combine-mode", "pbfr",
        "--link-costs-file", str(WEIGHT),
    ]
    return run(command)


def network_config(bandwidth: int) -> Path:
    return HERE / f"configs/network/1D_32npus_expander_{bandwidth}gbps.yml"


def simulation_log(seed: int, bandwidth: int) -> Path:
    return trace_root(seed) / "log" / f"run_splittable_baton_{bandwidth}_GBps.log"


def parse_wall_time(log: Path) -> float | None:
    if not log.is_file():
        return None
    values = [
        int(value)
        for value in re.findall(
            r"Wall time: ([0-9]+)", log.read_text(encoding="utf-8", errors="replace")
        )
    ]
    return max(values) / 1e6 if len(values) == EP_SIZE else None


def simulate(seed: int, bandwidth: int, force: bool) -> tuple[float, float | None]:
    log = simulation_log(seed, bandwidth)
    wall_ms = None if force else parse_wall_time(log)
    if wall_ms is not None:
        print(
            f"reuse seed=0x{seed:08x} bandwidth={bandwidth} GB/s: "
            f"{wall_ms:.6f} ms",
            flush=True,
        )
        return wall_ms, None
    root = trace_root(seed)
    name = trace_name(seed)
    if not trace_is_complete(seed):
        raise RuntimeError(f"trace is missing or incomplete: {root}")
    command = [
        "docker", "run", "--rm",
        "--name", f"tlos2-splitbaton32-{seed:08x}-{bandwidth}",
        "--shm-size=4g",
        "-v", f"{REPO}:/workspace",
        "-w", "/workspace",
        "astra-sim:latest",
        "bash", "-c",
        " ".join([
            "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware",
            f"--workload-configuration={repo_path(root)}/expander/{name}",
            f"--system-configuration={repo_path(SYSTEM)}",
            f"--network-configuration={repo_path(network_config(bandwidth))}",
            f"--remote-memory-configuration={repo_path(REMOTE_MEMORY)}",
            f"--comm-group-configuration={repo_path(root)}/expander/comm_groups.json",
            "--no-bw-recording=true",
            "--enable-reconfiguration=false",
            f"--ep-packet-size={PACKET_KIB}",
            "--suppress-schedule-log=true",
            "--suppress-reconfig-log=true",
            "--suppress-issue-queue-log=true",
            "--suppress-ep-network-log=true",
        ]),
    ]
    elapsed = run(command, log=log)
    wall_ms = parse_wall_time(log)
    if wall_ms is None:
        raise RuntimeError(f"simulation did not report exactly 32 wall times: {log}")
    print(
        f"seed=0x{seed:08x} bandwidth={bandwidth} GB/s: {wall_ms:.6f} ms",
        flush=True,
    )
    return wall_ms, elapsed


def metadata_row(seed: int) -> dict[str, Any]:
    meta = json.loads((trace_root(seed) / "meta.json").read_text(encoding="utf-8"))
    return {
        "seed": f"0x{seed:08x}",
        "meta_sha256": sha256(trace_root(seed) / "meta.json"),
        "meta": meta,
    }


def write_results(timings: dict[tuple[int, int], float | None]) -> None:
    rows: list[dict[str, Any]] = []
    for bandwidth in BANDWIDTHS:
        for seed in SEEDS:
            log = simulation_log(seed, bandwidth)
            wall_ms = parse_wall_time(log)
            if wall_ms is None:
                continue
            rows.append({
                "system": "Splittable BATON",
                "topology": "seed315 connected splittable 32n degree8",
                "bandwidth_GBps": bandwidth,
                "bandwidth_Gbps": bandwidth * 8,
                "seed": f"0x{seed:08x}",
                "wall_time_ms": f"{wall_ms:.6f}",
                "packet_size_KiB": PACKET_KIB,
                "phase": "both",
                "process_seconds": (
                    "" if timings.get((seed, bandwidth)) is None
                    else f"{timings[(seed, bandwidth)]:.6f}"
                ),
                "log": repo_path(log),
            })
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else [
        "system", "topology", "bandwidth_GBps", "bandwidth_Gbps", "seed",
        "wall_time_ms", "packet_size_KiB", "phase", "process_seconds", "log",
    ]
    with (OUTPUT / "raw_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        "configuration": {
            "system": "Splittable BATON",
            "ep_size": EP_SIZE,
            "num_experts": NUM_EXPERTS,
            "experts_per_gpu": NUM_EXPERTS // EP_SIZE,
            "tokens_per_rank": TOKENS_PER_RANK,
            "top_k": TOP_K,
            "hidden_size": 7168,
            "intermediate_size": 2048,
            "bytes_per_value": 2,
            "phase": "both",
            "experts_compute": "sized",
            "packet_size_KiB": PACKET_KIB,
            "seeds": [f"0x{seed:08x}" for seed in SEEDS],
            "bandwidths_GBps": list(BANDWIDTHS),
            "distribution": repo_path(DISTRIBUTION),
            "distribution_sha256": sha256(DISTRIBUTION),
            "weights": repo_path(WEIGHT),
            "weights_sha256": sha256(WEIGHT),
            "reconfiguration_delay_ns": 0,
        },
        "topology": validate_routes(),
        "traces": [metadata_row(seed) for seed in SEEDS if trace_is_complete(seed)],
    }
    (OUTPUT / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "run", "summarize", "all"))
    parser.add_argument(
        "--bandwidths", nargs="+", type=int, choices=BANDWIDTHS,
        default=list(BANDWIDTHS),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validate_inputs()
    if args.action == "check":
        return 0
    if args.action in ("train", "all"):
        train_weights(args.force)
    if args.action == "train":
        return 0
    if not WEIGHT.is_file():
        raise RuntimeError(f"missing topology-specific weights: {WEIGHT}")
    timings: dict[tuple[int, int], float | None] = {}
    if args.action in ("run", "all"):
        for seed in SEEDS:
            generate_trace(seed, args.force)
            for bandwidth in args.bandwidths:
                _, elapsed = simulate(seed, bandwidth, args.force)
                timings[(seed, bandwidth)] = elapsed
    write_results(timings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
