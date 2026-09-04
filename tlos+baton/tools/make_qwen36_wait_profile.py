#!/usr/bin/env python3
"""Build a Qwen3.6 empirical BATON-wait profile from paired microbenchmarks."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def wall_ns(path: Path) -> int:
    values = [int(value) for value in re.findall(r"Wall time: (\d+)", path.read_text(errors="replace"))]
    if not values:
        raise ValueError(f"no ASTRA wall time in {path}")
    return max(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bandwidth", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", required=True)
    parser.add_argument("--variant", choices=("baton", "switch"), default="baton")
    args = parser.parse_args()

    collectives: dict[str, dict[str, object]] = {}
    for phase in ("dispatch", "combine"):
        logs = [args.traces / f"qwen36_b1024_s4096_seed{seed}_{phase}" / "log" /
                f"run_{args.variant}_{args.bandwidth}gbps_pkt1000kib.log" for seed in args.seeds]
        samples = [wall_ns(path) for path in logs]
        collectives[phase] = {
            "samples_ns": samples,
            "min_ns": min(samples),
            "median_ns": sorted(samples)[len(samples) // 2],
            "max_ns": max(samples),
            "logs": [str(path) for path in logs],
        }

    profile = {
        "format": "tlos_baton_wait_profile_v1",
        "wait_source": args.variant,
        "model": "Qwen3.6-35B-A3B (EP + linear-attention proxy)",
        "assumptions": {
            "routing": "shared 256-expert file distribution (DeepSeek-V3 traffic proxy); no Qwen3.6 router trace is available",
            "capacity_factor": 1.0,
            "linear_attention": "projection-only GatedDeltaNet proxy on 30 of 40 layers",
        },
        "global_batch": 1024,
        "sequence_len": 4096,
        "parallelism": {"dp": 16, "pp": 4, "tp": 1, "ep": 16},
        "moe": {"num_experts": 256, "top_k": 8, "hidden_size": 2048,
                "capacity_factor": 1.0, "intermediate_size": 512},
        "microbenchmark_token_coalescing_factor": 8,
        "microbenchmark_packet_size_kib": 1000,
        "nominal_nic_bandwidth_gbps": args.bandwidth,
        "routing": {"policy": "source_local_weighted_edge_balance_lookahead",
                    "weight_training": "uniform MC1 x 1000, seed 0x0badf00d, iterations 0--3"},
        "seeds": args.seeds,
        "collectives": collectives,
        "backward_mapping": {"grad_combine": "dispatch", "grad_dispatch": "combine"},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
