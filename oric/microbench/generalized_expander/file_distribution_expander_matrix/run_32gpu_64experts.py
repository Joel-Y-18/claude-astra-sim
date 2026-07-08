#!/usr/bin/env python3
"""Run the exact 32-GPU, 64-expert file-distribution matrix."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

from run_matrix import (
    EXPANDER_NETWORK,
    GENERATOR,
    HERE,
    PACKET_SIZE_KIB,
    PROFILES,
    PYTHON,
    REPO,
    ROUTES,
    SWITCH_NETWORK,
    SYSTEM,
    TOP_K_VALUES,
    TRAINER,
    run,
)

GPUS = 32
NUM_EXPERTS = 64
DISTRIBUTION = (
    REPO
    / "extern/MLSynth/distribution_files/traffic_matrix_32experts_per_iteration.json"
)
ROOT = HERE / "file64_32gpu"
WEIGHTS = ROOT / "weights"


def train_weights(top_k: int) -> Path:
    output = WEIGHTS / f"file64_32gpus_topk{top_k}_staged_weights.json"
    if output.is_file():
        return output
    run(
        [
            PYTHON,
            TRAINER,
            "--routes-file", ROUTES[GPUS],
            "--ep-size", str(GPUS),
            "--num-experts", str(NUM_EXPERTS),
            "--top-k", str(top_k),
            "--distribution-file", DISTRIBUTION,
            "--seed", "0xdeadbeef",
            "--output", output,
        ]
    )
    return output


def generate(top_k: int, profile: str, phase: str, weights: Path) -> Path:
    phase_name = "dispatch" if phase == "dispatch" else "full_forward"
    traces = ROOT / f"{phase_name}_traces"
    name = f"file64_32gpus_topk{top_k}_{profile}_{phase_name}"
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
        "--tokens-per-rank", "5120",
        "--hidden-size", "7168",
        "--token-distribution", "file",
        "--distribution-file", DISTRIBUTION,
        "--routes-file", ROUTES[GPUS],
        "--exp-dispatch-mode", dispatch_mode,
        "--exp-combine-mode", "regular" if dispatch_mode == "regular" else "pbfr",
        "--mid-policy", mid_policy,
        "--seed", "0xdeadbeef",
    ]
    if profile == "staged_relay_trained_weights":
        command.extend(["--lp-weights-file", weights])
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex_pycache"
    run(command, env=env)
    return root


def parse_complete_log(log: Path) -> float | None:
    if not log.is_file():
        return None
    walls = []
    with log.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = re.search(r"Wall time: ([0-9]+)", line)
            if match:
                walls.append(int(match.group(1)))
    return max(walls) / 1e6 if len(walls) == GPUS else None


def simulate(top_k: int, profile: str, phase: str, root: Path, variant: str) -> float:
    phase_name = "dispatch" if phase == "dispatch" else "full_forward"
    logs = ROOT / f"{phase_name}_logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"file64_32gpus_topk{top_k}_{profile}_{variant}.log"
    existing = parse_complete_log(log)
    if existing is not None:
        print(f"[reuse completed result] {log.name}", flush=True)
        return existing

    name = root.name
    network = SWITCH_NETWORK[GPUS] if variant == "switch" else EXPANDER_NETWORK[GPUS]
    flags = []
    if variant == "switch":
        flags = ["--ep-main-topo-split=true", "--link-random-queue=true"]
    command = [
        "docker", "run", "--rm", "--shm-size=2g",
        "-v", f"{REPO}:/workspace", "-w", "/workspace", "astra-sim:latest",
        "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware",
        f"--workload-configuration={root.relative_to(REPO)}/{variant}/{name}",
        f"--system-configuration={SYSTEM[GPUS]}",
        f"--network-configuration={network}",
        "--remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json",
        f"--comm-group-configuration={root.relative_to(REPO)}/{variant}/comm_groups.json",
        "--no-bw-recording=true", "--enable-reconfiguration=false",
        f"--ep-packet-size={PACKET_SIZE_KIB}",
        *flags,
    ]
    with log.open("w", encoding="utf-8") as handle:
        run(command, stdout=handle)
    result = parse_complete_log(log)
    if result is None:
        raise RuntimeError(f"Incomplete ASTRA log: {log}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("dispatch", "both"), required=True)
    args = parser.parse_args()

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
