#!/usr/bin/env python3
"""Render Qwen3.6-35B-A3B E2E proxy configurations for the three EP modes."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml


MLSYNTH = Path(__file__).resolve().parents[1] / "mlsynth"


def mlsynth_path(path: Path) -> str:
    return os.path.relpath(path.resolve(), MLSYNTH)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("switch", "legacy", "baton_wait", "switch_wait", "legacy_minhop_wait"), required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-stat", choices=("sample", "median", "mean", "max"), default="sample")
    parser.add_argument("--wait-seed", type=lambda value: int(value, 0), default=0xBA70)
    args = parser.parse_args()
    if args.mode in ("baton_wait", "switch_wait", "legacy_minhop_wait") and args.profile is None:
        parser.error("--profile is required for a wait mode")

    moe = {
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_shared_experts": 1,
        "moe_intermediate_size": 512,
        "capacity_factor": 1.0,
        "token_distribution": "file",
        "token_distribution_file": "distribution_files/traffic_matrix_256experts_per_iteration.json",
    }
    if args.mode in ("baton_wait", "switch_wait", "legacy_minhop_wait"):
        moe.update({"ep_comm_type": "baton_wait", "baton_wait_profile": mlsynth_path(args.profile),
                    "baton_wait_stat": args.wait_stat, "baton_wait_seed": args.wait_seed,
                    "baton_wait_peak_tflops": 800.0})
    else:
        moe.update({"ep_comm_type": "p2p", "ep_routing": "direct"})
        if args.mode == "legacy":
            moe.update({"ep_routing": "direct_piggyback", "ep_routes_file": mlsynth_path(args.routes),
                        "ep_fwd_combine_reduce": True})

    config = {
        "model": {
            "name": f"qwen36-{args.mode}-b1024-s4k",
            "num_layers": 40, "sequence_len": 4096, "vocab_size": 248320,
            "hidden_size": 2048, "batch_size": 1024, "num_microbatches": 16,
            "bytes_per_val": 2, "scale": 1, "moe": moe,
            "attention": {"num_attention_heads": 16, "num_kv_heads": 2,
                          "layer_types": ["linear", "linear", "linear", "full"] * 10},
        },
        "parallelism": {"dp_size": 16, "pp_size": 4, "tp_size": 1, "ep": 16},
        "workload": {"trace_type": "moe"},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(config, sort_keys=False))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
