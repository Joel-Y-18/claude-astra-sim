#!/usr/bin/env python3
"""Run dispatch, sized expert compute, and combine for the file matrix."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

from run_matrix import (
    DISTRIBUTION,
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
    WEIGHTS,
    run,
)

TRACES = HERE / "full_forward_traces"
LOGS = HERE / "full_forward_logs"


def generate(gpus: int, top_k: int, profile: str) -> Path:
    name = f"file_{gpus}gpus_topk{top_k}_{profile}_full_forward"
    root = TRACES / name
    if (root / "meta.json").is_file():
        return root
    dispatch_mode, mid_policy = PROFILES[profile]
    command = [
        PYTHON,
        GENERATOR,
        "--out-dir", TRACES,
        "--name", name,
        "--phase", "both",
        "--experts-compute", "sized",
        "--intermediate-size", "2048",
        "--ep-size", str(gpus),
        "--num-experts", "256",
        "--top-k", str(top_k),
        "--tokens-per-rank", "5120",
        "--hidden-size", "7168",
        "--token-distribution", "file",
        "--distribution-file", DISTRIBUTION,
        "--routes-file", ROUTES[gpus],
        "--exp-dispatch-mode", dispatch_mode,
        "--exp-combine-mode", "regular" if dispatch_mode == "regular" else "pbfr",
        "--mid-policy", mid_policy,
        "--seed", "0xdeadbeef",
    ]
    if profile == "staged_relay_trained_weights":
        command.extend(
            [
                "--lp-weights-file",
                WEIGHTS / f"file_{gpus}gpus_topk{top_k}_staged_weights.json",
            ]
        )
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex_pycache"
    run(command, env=env)
    return root


def simulate(gpus: int, top_k: int, profile: str, root: Path, variant: str) -> float:
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"file_{gpus}gpus_topk{top_k}_{profile}_{variant}.log"
    if log.is_file():
        existing_walls = []
        with log.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = re.search(r"Wall time: ([0-9]+)", line)
                if match:
                    existing_walls.append(int(match.group(1)))
        if len(existing_walls) == gpus:
            print(f"[reuse completed result] {log.name}", flush=True)
            return max(existing_walls) / 1e6
    name = root.name
    network = SWITCH_NETWORK[gpus] if variant == "switch" else EXPANDER_NETWORK[gpus]
    flags = []
    if variant == "switch":
        flags = ["--ep-main-topo-split=true", "--link-random-queue=true"]
    command = [
        "docker", "run", "--rm", "--shm-size=2g",
        "-v", f"{REPO}:/workspace", "-w", "/workspace", "astra-sim:latest",
        "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware",
        f"--workload-configuration={root.relative_to(REPO)}/{variant}/{name}",
        f"--system-configuration={SYSTEM[gpus]}",
        f"--network-configuration={network}",
        "--remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json",
        f"--comm-group-configuration={root.relative_to(REPO)}/{variant}/comm_groups.json",
        "--no-bw-recording=true", "--enable-reconfiguration=false",
        f"--ep-packet-size={PACKET_SIZE_KIB}",
        *flags,
    ]
    with log.open("w", encoding="utf-8") as handle:
        run(command, stdout=handle)
    walls = []
    with log.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = re.search(r"Wall time: ([0-9]+)", line)
            if match:
                walls.append(int(match.group(1)))
    if len(walls) != gpus:
        raise RuntimeError(f"Expected {gpus} wall times in {log}, found {len(walls)}")
    return max(walls) / 1e6


def main() -> None:
    rows = []
    for gpus in (16, 32):
        for top_k in TOP_K_VALUES:
            roots = {profile: generate(gpus, top_k, profile) for profile in PROFILES}
            switch_ms = simulate(
                gpus,
                top_k,
                "independent_two_hop",
                roots["independent_two_hop"],
                "switch",
            )
            for profile, root in roots.items():
                expander_ms = simulate(gpus, top_k, profile, root, "expander")
                meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
                rows.append(
                    {
                        "gpus": gpus,
                        "top_k": top_k,
                        "routing_method": profile,
                        "switch_ms": f"{switch_ms:.6f}",
                        "expander_ms": f"{expander_ms:.6f}",
                        "slowdown_percent": f"{100.0 * (expander_ms / switch_ms - 1.0):.6f}",
                        "switch_bytes_per_direction_gb": f"{meta['bytes']['switch']['dispatch']['total'] / 1e9:.6f}",
                        "expander_bytes_per_direction_gb": f"{meta['bytes']['expander']['dispatch']['total'] / 1e9:.6f}",
                    }
                )

    output = HERE / "full_forward_results.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
