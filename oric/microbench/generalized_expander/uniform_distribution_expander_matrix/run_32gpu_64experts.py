#!/usr/bin/env python3
"""Run the 32-GPU, 64-expert uniform-distribution routing matrix."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
GENERALIZED = HERE.parent
REPO = HERE.parents[3]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
GENERATOR = REPO / "oric/microbench/gen_microbench.py"
TRAINER = (
    GENERALIZED
    / "file_distribution_expander_matrix/train_file_staged_weights.py"
)
ROUTES_BY_GPU_COUNT = {
    16: REPO / "oric/expander_switch_graph/expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json",
    32: REPO / "oric/expander_switch_graph/expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json",
}
SYSTEM_BY_GPU_COUNT = {
    16: "oric/microbench/configs/system/1D_16npus.json",
    32: "oric/microbench/configs/system/1D_32npus.json",
}
SWITCH_NETWORK_BY_GPU_COUNT = {
    16: "oric/microbench/configs/network/1D_16npus_shared_switch.yml",
    32: "oric/microbench/configs/network/1D_32npus_shared_switch.yml",
}
EXPANDER_NETWORK_BY_GPU_COUNT = {
    16: "oric/microbench/configs/network/1D_16npus_fc.yml",
    32: "oric/microbench/configs/network/1D_32npus_fc.yml",
}

GPUS = 32
ROUTES = ROUTES_BY_GPU_COUNT[GPUS]
SYSTEM = SYSTEM_BY_GPU_COUNT[GPUS]
SWITCH_NETWORK = SWITCH_NETWORK_BY_GPU_COUNT[GPUS]
EXPANDER_NETWORK = EXPANDER_NETWORK_BY_GPU_COUNT[GPUS]
NUM_EXPERTS = 64
TOKENS_PER_RANK = 5120
DIRICHLET_ALPHA = 1e6
PACKET_SIZE_KIB = 1000
TOP_K_VALUES = (8, 10, 12)
TRAFFIC_DISTRIBUTION = "uniform"
RUN_LABEL = "uniform64"
DISTRIBUTION: Path | None = None
ROOT = HERE / "uniform64_32gpu"
WEIGHTS = ROOT / "weights"
PROFILES = {
    "independent_two_hop": ("regular", "round_robin"),
    "staged_relay_round_robin": ("piggyback_staged_mid", "round_robin"),
    "staged_relay_trained_weights": ("piggyback_staged_mid", "subset_lp_rr"),
}


def run(command, *, env=None):
    print("+ " + " ".join(str(item) for item in command), flush=True)
    subprocess.run(command, cwd=REPO, env=env, check=True)


def train_weights(top_k: int) -> Path:
    output = WEIGHTS / f"{RUN_LABEL}_{GPUS}gpus_topk{top_k}_staged_weights.json"
    if output.is_file():
        return output
    command = [
            PYTHON,
            TRAINER,
            "--routes-file", ROUTES,
            "--ep-size", str(GPUS),
            "--num-experts", str(NUM_EXPERTS),
            "--top-k", str(top_k),
            "--tokens-per-rank", str(TOKENS_PER_RANK),
            "--token-distribution", TRAFFIC_DISTRIBUTION,
            "--seed", "0xdeadbeef",
            "--output", output,
    ]
    if DISTRIBUTION is not None:
        command.extend(["--distribution-file", DISTRIBUTION])
    run(command)
    return output


def generate(top_k: int, profile: str, phase: str, weights: Path) -> Path:
    phase_name = "dispatch" if phase == "dispatch" else "full_forward"
    traces = ROOT / f"{phase_name}_traces"
    name = f"{RUN_LABEL}_{GPUS}gpus_topk{top_k}_{profile}_{phase_name}"
    root = traces / name
    if (root / "meta.json").is_file():
        return root

    dispatch_mode, mid_policy = PROFILES[profile]
    command = [
        PYTHON,
        GENERATOR,
        "--out-dir", traces,
        "--name", name,
        "--phase", phase,
        "--experts-compute", "sized" if phase == "both" else "none",
        "--intermediate-size", "2048",
        "--ep-size", str(GPUS),
        "--num-experts", str(NUM_EXPERTS),
        "--top-k", str(top_k),
        "--tokens-per-rank", str(TOKENS_PER_RANK),
        "--hidden-size", "7168",
        "--token-distribution", TRAFFIC_DISTRIBUTION,
        "--dirichlet-alpha", str(DIRICHLET_ALPHA),
        "--routes-file", ROUTES,
        "--exp-dispatch-mode", dispatch_mode,
        "--exp-combine-mode", "regular" if dispatch_mode == "regular" else "pbfr",
        "--mid-policy", mid_policy,
        "--seed", "0xdeadbeef",
    ]
    if DISTRIBUTION is not None:
        command.extend(["--distribution-file", DISTRIBUTION])
    if profile == "staged_relay_trained_weights":
        command.extend(["--lp-weights-file", weights])
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex_pycache"
    run(command, env=env)
    return root


def parse_complete_log(log: Path) -> float | None:
    if not log.is_file():
        return None
    walls = [
        int(value)
        for value in re.findall(
            r"Wall time: ([0-9]+)", log.read_text(encoding="utf-8", errors="replace")
        )
    ]
    return max(walls) / 1e6 if len(walls) == GPUS else None


def run_astra(command, log: Path) -> None:
    """Retain result and error lines without storing multi-gigabyte debug logs."""
    print("+ " + " ".join(str(item) for item in command), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    pattern = r"Wall time:|error|Error|ERROR|fatal|terminate|what\(\)"
    with log.open("w", encoding="utf-8") as handle:
        simulator = subprocess.Popen(
            command,
            cwd=REPO,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert simulator.stdout is not None
        filter_process = subprocess.Popen(
            ["awk", f"/{pattern}/"],
            stdin=simulator.stdout,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        simulator.stdout.close()
        simulator_status = simulator.wait()
        filter_status = filter_process.wait()
    if simulator_status != 0 or filter_status != 0:
        raise RuntimeError(
            f"ASTRA-sim failed ({simulator_status=}, {filter_status=}): {log}"
        )


def simulate(top_k: int, profile: str, phase: str, root: Path, variant: str) -> float:
    phase_name = "dispatch" if phase == "dispatch" else "full_forward"
    logs = ROOT / f"{phase_name}_logs"
    log = logs / f"{RUN_LABEL}_{GPUS}gpus_topk{top_k}_{profile}_{variant}.log"
    existing = parse_complete_log(log)
    if existing is not None:
        print(f"[reuse completed result] {log.name}", flush=True)
        return existing

    name = root.name
    network = SWITCH_NETWORK if variant == "switch" else EXPANDER_NETWORK
    flags = []
    if variant == "switch":
        flags = ["--ep-main-topo-split=true", "--link-random-queue=true"]
    command = [
        "docker", "run", "--rm", "--shm-size=2g",
        "-v", f"{REPO}:/workspace", "-w", "/workspace", "astra-sim:latest",
        "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware",
        f"--workload-configuration={root.relative_to(REPO)}/{variant}/{name}",
        f"--system-configuration={SYSTEM}",
        f"--network-configuration={network}",
        "--remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json",
        f"--comm-group-configuration={root.relative_to(REPO)}/{variant}/comm_groups.json",
        "--no-bw-recording=true", "--enable-reconfiguration=false",
        f"--ep-packet-size={PACKET_SIZE_KIB}",
        *flags,
    ]
    run_astra(command, log)
    result = parse_complete_log(log)
    if result is None:
        raise RuntimeError(f"Incomplete ASTRA-sim log: {log}")
    return result


def main() -> None:
    global DISTRIBUTION, EXPANDER_NETWORK, GPUS, NUM_EXPERTS, ROOT, ROUTES
    global RUN_LABEL, SWITCH_NETWORK, SYSTEM, TRAFFIC_DISTRIBUTION, WEIGHTS

    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("dispatch", "both"), required=True)
    parser.add_argument("--gpus", type=int, choices=(16, 32), default=32)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument(
        "--traffic-distribution", choices=("file", "uniform"), default="uniform"
    )
    parser.add_argument("--distribution-file")
    args = parser.parse_args()

    GPUS = args.gpus
    NUM_EXPERTS = args.num_experts
    ROUTES = ROUTES_BY_GPU_COUNT[GPUS]
    SYSTEM = SYSTEM_BY_GPU_COUNT[GPUS]
    SWITCH_NETWORK = SWITCH_NETWORK_BY_GPU_COUNT[GPUS]
    EXPANDER_NETWORK = EXPANDER_NETWORK_BY_GPU_COUNT[GPUS]
    TRAFFIC_DISTRIBUTION = args.traffic_distribution
    RUN_LABEL = f"{TRAFFIC_DISTRIBUTION}{NUM_EXPERTS}"
    ROOT = HERE / f"{RUN_LABEL}_{GPUS}gpu"
    WEIGHTS = ROOT / "weights"
    if TRAFFIC_DISTRIBUTION == "file":
        if not args.distribution_file:
            parser.error("--distribution-file is required for file traffic")
        DISTRIBUTION = Path(args.distribution_file).resolve()
    else:
        DISTRIBUTION = None

    rows = []
    for top_k in TOP_K_VALUES:
        weights = train_weights(top_k)
        roots = {
            profile: generate(top_k, profile, args.phase, weights)
            for profile in PROFILES
        }
        switch_ms = simulate(
            top_k,
            "independent_two_hop",
            args.phase,
            roots["independent_two_hop"],
            "switch",
        )
        for profile, root in roots.items():
            expander_ms = simulate(top_k, profile, args.phase, root, "expander")
            meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
            rows.append(
                {
                    "gpus": GPUS,
                    "num_experts": NUM_EXPERTS,
                    "top_k": top_k,
                    "phase": args.phase,
                    "traffic_distribution": TRAFFIC_DISTRIBUTION,
                    "routing_method": profile,
                    "switch_ms": f"{switch_ms:.6f}",
                    "expander_ms": f"{expander_ms:.6f}",
                    "slowdown_percent": f"{100.0 * (expander_ms / switch_ms - 1.0):.6f}",
                    "switch_bytes_per_direction_gb": f"{meta['bytes']['switch']['dispatch']['total'] / 1e9:.6f}",
                    "expander_bytes_per_direction_gb": f"{meta['bytes']['expander']['dispatch']['total'] / 1e9:.6f}",
                }
            )

    filename = "dispatch_results.csv" if args.phase == "dispatch" else "full_forward_results.csv"
    output = ROOT / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
