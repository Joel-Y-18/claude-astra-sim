#!/usr/bin/env python3
"""Generate and run the 16/32-GPU file-distribution routing matrix."""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
GENERATOR = REPO / "oric/microbench/gen_microbench.py"
TRAINER = HERE / "train_file_staged_weights.py"
TRACES = HERE / "traces"
WEIGHTS = HERE / "weights"
LOGS = HERE / "logs"
DISTRIBUTION = (
    REPO
    / "extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
)
PACKET_SIZE_KIB = 1000
TOP_K_VALUES = (8, 10, 12)

ROUTES = {
    16: REPO / "oric/expander_switch_graph/expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json",
    32: REPO / "oric/expander_switch_graph/expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json",
}
SYSTEM = {
    16: "oric/microbench/configs/system/1D_16npus.json",
    32: "oric/microbench/configs/system/1D_32npus.json",
}
SWITCH_NETWORK = {
    16: "oric/microbench/configs/network/1D_16npus_shared_switch.yml",
    32: "oric/microbench/configs/network/1D_32npus_shared_switch.yml",
}
EXPANDER_NETWORK = {
    16: "oric/microbench/configs/network/1D_16npus_fc.yml",
    32: "oric/microbench/configs/network/1D_32npus_fc.yml",
}
PROFILES = {
    "independent_two_hop": ("regular", "round_robin"),
    "staged_relay_round_robin": ("piggyback_staged_mid", "round_robin"),
    "staged_relay_trained_weights": ("piggyback_staged_mid", "subset_lp_rr"),
}


def run(command, *, env=None, stdout=None):
    print("+ " + " ".join(str(item) for item in command), flush=True)
    subprocess.run(command, cwd=REPO, env=env, stdout=stdout, stderr=subprocess.STDOUT, check=True)


def train_weights(gpus, top_k):
    output = WEIGHTS / f"file_{gpus}gpus_topk{top_k}_staged_weights.json"
    if output.is_file():
        return output
    run(
        [
            PYTHON,
            TRAINER,
            "--routes-file", ROUTES[gpus],
            "--ep-size", str(gpus),
            "--top-k", str(top_k),
            "--distribution-file", DISTRIBUTION,
            "--seed", "0xdeadbeef",
            "--output", output,
        ]
    )
    return output


def generate(gpus, top_k, profile, weights):
    name = f"file_{gpus}gpus_topk{top_k}_{profile}"
    root = TRACES / name
    if (root / "meta.json").is_file():
        return root
    dispatch_mode, mid_policy = PROFILES[profile]
    command = [
        PYTHON,
        GENERATOR,
        "--out-dir", TRACES,
        "--name", name,
        "--phase", "dispatch",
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
    if weights is not None:
        command.extend(["--lp-weights-file", weights])
    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex_pycache"
    run(command, env=env)
    return root


def astra(gpus, top_k, profile, root, variant):
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"file_{gpus}gpus_topk{top_k}_{profile}_{variant}.log"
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
    walls = [int(value) for value in re.findall(r"Wall time: ([0-9]+)", log.read_text(errors="replace"))]
    if len(walls) != gpus:
        raise RuntimeError(f"Expected {gpus} wall times in {log}, found {len(walls)}")
    return max(walls) / 1e6


def main():
    rows = []
    for gpus in (16, 32):
        for top_k in TOP_K_VALUES:
            weights = train_weights(gpus, top_k)
            roots = {
                profile: generate(
                    gpus,
                    top_k,
                    profile,
                    weights if profile == "staged_relay_trained_weights" else None,
                )
                for profile in PROFILES
            }
            switch_ms = astra(
                gpus, top_k, "independent_two_hop", roots["independent_two_hop"], "switch"
            )
            for profile, root in roots.items():
                expander_ms = astra(gpus, top_k, profile, root, "expander")
                meta = json.loads((root / "meta.json").read_text())
                rows.append(
                    {
                        "gpus": gpus,
                        "top_k": top_k,
                        "routing_method": profile,
                        "switch_ms": f"{switch_ms:.6f}",
                        "expander_ms": f"{expander_ms:.6f}",
                        "slowdown_percent": f"{100.0 * (expander_ms / switch_ms - 1.0):.6f}",
                        "switch_bytes_gb": f"{meta['bytes']['switch']['dispatch']['total'] / 1e9:.6f}",
                        "expander_bytes_gb": f"{meta['bytes']['expander']['dispatch']['total'] / 1e9:.6f}",
                    }
                )

    output = HERE / "results.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
