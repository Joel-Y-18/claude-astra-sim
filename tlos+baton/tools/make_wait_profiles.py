#!/usr/bin/env python3
"""Build deterministic MLSynth wait profiles from BATON microbenchmark logs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def parse_wall_ns(path: Path) -> int:
    walls = [int(value) for value in re.findall(r"Wall time: (\d+)", path.read_text(errors="replace"))]
    if not walls:
        raise ValueError(f"no ASTRA wall time in {path}")
    return max(walls)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", type=int, required=True)
    parser.add_argument("--bandwidth", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", required=True)
    args = parser.parse_args()

    collectives: dict[str, dict[str, object]] = {}
    for phase in ("dispatch", "combine"):
        samples: list[int] = []
        logs: list[str] = []
        for seed in args.seeds:
            name = f"qwen_baton_s{args.sequence}_seed{seed}_{phase}"
            log = args.traces / name / "log" / f"run_expander_{args.bandwidth}gbps.log"
            samples.append(parse_wall_ns(log))
            logs.append(str(log))
        collectives[phase] = {
            "samples_ns": samples,
            "min_ns": min(samples),
            "median_ns": sorted(samples)[len(samples) // 2],
            "max_ns": max(samples),
            "logs": logs,
        }

    profile = {
        "format": "tlos_baton_wait_profile_v1",
        "model": "Qwen2-57B-A14B",
        "global_batch": 1024,
        "sequence_len": args.sequence,
        "parallelism": {"dp": 16, "pp": 4, "tp": 1, "ep": 16},
        "moe": {"num_experts": 64, "top_k": 8, "hidden_size": 3584,
                "capacity_factor": 1.25, "intermediate_size": 2560},
        "microbenchmark_token_coalescing_factor": 8,
        "nominal_nic_bandwidth_gbps": args.bandwidth,
        "routing": {
            "policy": "source_local_weighted_edge_balance_lookahead",
            "weight_training": "uniform MC1 x 1000, seed 0x0badf00d, iterations 0--3",
        },
        "seeds": args.seeds,
        "collectives": collectives,
        "backward_mapping": {
            "grad_combine": "dispatch",
            "grad_dispatch": "combine",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
