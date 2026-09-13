#!/usr/bin/env python3
"""Run the TLOS2 32-GPU physical-torus microbenchmark at 800 Gb/s."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
GENERATOR = REPO / "oric/microbench/generalized_expander/gen_microbench_generalized.py"
ROUTES = REPO / (
    "oric/expander_switch_graph/"
    "expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/"
    "routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json"
)
DISTRIBUTION = REPO / (
    "extern/MLSynth/distribution_files/"
    "traffic_matrix_32ranks_128experts_per_iteration.json"
)
SYSTEM = REPO / "examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_2_4_4.json"
NETWORK = HERE / "configs/network/3D_dims_2_4_4_torus_34gbps.yml"
REMOTE_MEMORY = REPO / "examples/remote_memory/analytical/no_memory_expansion.json"
ASTRA_BINARY = REPO / "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
OUTPUT = HERE / "output/torus"
SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
EP_SIZE = 32
NUM_EXPERTS = 128
TOP_K = 8
TOKENS_PER_RANK = 5120
PACKET_KIB = 1000
BANDWIDTH_GBPS = 800


def repo_path(path: Path) -> str:
    return str(path.resolve().relative_to(REPO))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace_name(seed: int) -> str:
    return f"deepseek32_file_both_T5120_K8_seed{seed:08x}_torus_direct"


def trace_root(seed: int) -> Path:
    return OUTPUT / "traces" / trace_name(seed)


def simulation_log(seed: int) -> Path:
    return OUTPUT / "logs" / f"run_torus_seed{seed:08x}_100_GBps.log"


def parse_wall_time(log: Path) -> float | None:
    if not log.is_file():
        return None
    walls = [
        int(value)
        for value in re.findall(
            r"Wall time: ([0-9]+)", log.read_text(encoding="utf-8", errors="replace")
        )
    ]
    return max(walls) / 1e6 if len(walls) == EP_SIZE else None


def trace_is_complete(seed: int) -> bool:
    root = trace_root(seed)
    name = trace_name(seed)
    return (
        (root / "meta.json").is_file()
        and (root / "switch/comm_groups.json").is_file()
        and len(list((root / "switch").glob(f"{name}.*.et"))) == EP_SIZE
    )


def validate_inputs() -> None:
    for path in (PYTHON, GENERATOR, ROUTES, DISTRIBUTION, SYSTEM, NETWORK, REMOTE_MEMORY, ASTRA_BINARY):
        if not path.exists():
            raise RuntimeError(f"missing required input: {path}")
    network = NETWORK.read_text(encoding="utf-8")
    if "npus_count: [ 2, 4, 4 ]" not in network or "bandwidth: [ 34.0, 34.0, 34.0 ]" not in network:
        raise RuntimeError("torus network is not the expected 2x4x4, 34-GB/s-per-dimension configuration")
    print("inputs and physical 2x4x4 torus configuration validated", flush=True)


def generate_trace(seed: int, force: bool) -> float | None:
    root = trace_root(seed)
    if trace_is_complete(seed) and not force:
        print(f"reuse complete direct trace for seed=0x{seed:08x}", flush=True)
        return None
    if root.exists():
        shutil.rmtree(root)
    command = [
        str(PYTHON), str(GENERATOR),
        "--out-dir", str(OUTPUT / "traces"),
        "--emit-variants", "switch",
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
        "--exp-dispatch-mode", "regular_generalized",
        "--staged-path-policy", "interleaved_rr",
        "--max-hop-depth", "3",
        "--exp-combine-mode", "regular",
    ]
    print("+ " + " ".join(command), flush=True)
    started = time.monotonic()
    subprocess.run(command, cwd=REPO, check=True)
    return time.monotonic() - started


def simulate(seed: int, force: bool) -> tuple[float, float | None]:
    log = simulation_log(seed)
    wall_ms = None if force else parse_wall_time(log)
    if wall_ms is not None:
        print(f"reuse seed=0x{seed:08x}: {wall_ms:.6f} ms", flush=True)
        return wall_ms, None
    if not trace_is_complete(seed):
        raise RuntimeError(f"direct trace is missing or incomplete: {trace_root(seed)}")
    root = trace_root(seed)
    name = trace_name(seed)
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "docker", "run", "--rm",
        "--name", f"tlos2-torus32-{seed:08x}",
        "--shm-size=4g",
        "-v", f"{REPO}:/workspace",
        "-w", "/workspace",
        "astra-sim:latest",
        "bash", "-c",
        " ".join([
            "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware",
            f"--workload-configuration={repo_path(root)}/switch/{name}",
            f"--system-configuration={repo_path(SYSTEM)}",
            f"--network-configuration={repo_path(NETWORK)}",
            f"--remote-memory-configuration={repo_path(REMOTE_MEMORY)}",
            f"--comm-group-configuration={repo_path(root)}/switch/comm_groups.json",
            "--no-bw-recording=true",
            "--enable-reconfiguration=false",
            f"--ep-packet-size={PACKET_KIB}",
            "--num-queues-per-dim=2",
            "--suppress-schedule-log=true",
            "--suppress-reconfig-log=true",
            "--suppress-issue-queue-log=true",
            "--suppress-ep-network-log=true",
        ]),
    ]
    print("+ " + " ".join(command), flush=True)
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(command, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT, check=True)
    elapsed = time.monotonic() - started
    wall_ms = parse_wall_time(log)
    if wall_ms is None:
        raise RuntimeError(f"simulation did not report exactly 32 wall times: {log}")
    print(f"seed=0x{seed:08x}: {wall_ms:.6f} ms", flush=True)
    return wall_ms, elapsed


def write_results(timings: dict[int, tuple[float | None, float | None]]) -> None:
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        wall_ms = parse_wall_time(simulation_log(seed))
        if wall_ms is None:
            continue
        generation, simulation = timings.get(seed, (None, None))
        rows.append({
            "system": "3D Torus",
            "topology": "physical 2x4x4 torus",
            "bandwidth_GBps": 100,
            "bandwidth_Gbps": BANDWIDTH_GBPS,
            "per_dimension_GBps": 34,
            "seed": f"0x{seed:08x}",
            "wall_time_ms": f"{wall_ms:.6f}",
            "packet_size_KiB": PACKET_KIB,
            "phase": "both",
            "trace_generation_seconds": "" if generation is None else f"{generation:.6f}",
            "simulation_process_seconds": "" if simulation is None else f"{simulation:.6f}",
            "log": repo_path(simulation_log(seed)),
        })
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else [
        "system", "topology", "bandwidth_GBps", "bandwidth_Gbps",
        "per_dimension_GBps", "seed", "wall_time_ms", "packet_size_KiB",
        "phase", "trace_generation_seconds", "simulation_process_seconds", "log",
    ]
    with (OUTPUT / "raw_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        "configuration": {
            "system": "3D Torus",
            "topology": "physical 2x4x4 torus",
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
            "aggregate_bandwidth_GBps": 100,
            "per_dimension_bandwidth_GBps": 34,
            "network": repo_path(NETWORK),
            "network_sha256": sha256(NETWORK),
            "distribution": repo_path(DISTRIBUTION),
            "distribution_sha256": sha256(DISTRIBUTION),
            "reconfiguration_delay_ns": 0,
        },
        "traces": [
            {
                "seed": f"0x{seed:08x}",
                "meta_sha256": sha256(trace_root(seed) / "meta.json"),
                "meta": json.loads((trace_root(seed) / "meta.json").read_text(encoding="utf-8")),
            }
            for seed in SEEDS
            if (trace_root(seed) / "meta.json").is_file()
        ],
    }
    (OUTPUT / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "summarize", "all"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-traces", action="store_true")
    args = parser.parse_args()
    validate_inputs()
    if args.action == "check":
        return 0
    timings: dict[int, tuple[float | None, float | None]] = {}
    if args.action in ("run", "all"):
        for seed in SEEDS:
            if parse_wall_time(simulation_log(seed)) is not None and not args.force:
                wall_ms, simulation = simulate(seed, args.force)
                timings[seed] = (None, simulation)
                continue
            generation = generate_trace(seed, args.force)
            wall_ms, simulation = simulate(seed, args.force)
            timings[seed] = (generation, simulation)
            if not args.keep_traces:
                payload = trace_root(seed) / "switch"
                if payload.exists():
                    shutil.rmtree(payload)
    write_results(timings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
