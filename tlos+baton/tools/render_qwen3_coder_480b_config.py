#!/usr/bin/env python3
"""Render the Qwen3-Coder-480B-A35B E2E sensitivity configuration."""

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
    parser.add_argument("--mode", choices=("direct", "switch_wait", "baton_wait"), required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-seed", type=lambda value: int(value, 0), default=0xBA70)
    parser.add_argument("--name-suffix", default="")
    parser.add_argument("--routing-seed", type=lambda value: int(value, 0), default=0)
    args = parser.parse_args()

    if args.mode != "direct" and args.profile is None:
        parser.error("--profile is required for wait-profile modes")

    moe = {
        "num_experts": 160,
        "num_experts_per_tok": 8,
        "num_shared_experts": 0,
        "moe_intermediate_size": 2560,
        "capacity_factor": 1.0,
        "token_distribution": "file",
        "token_distribution_file": "distribution_files/traffic_matrix_64experts_per_iteration.json",
        "token_distribution_alpha": 100.0,
        "ep_comm_type": "p2p" if args.mode == "direct" else "baton_wait",
        "routing_seed": args.routing_seed,
    }
    if args.mode != "direct":
        moe.update({
            "baton_wait_profile": mlsynth_path(args.profile),
            "baton_wait_stat": "sample",
            "baton_wait_seed": args.wait_seed,
            "baton_wait_peak_tflops": 800.0,
        })

    config = {
        "model": {
            "name": f"qwen3-coder-480b-filex160-{args.mode}-b1024-s8k{args.name_suffix}",
            "num_layers": 62,
            "sequence_len": 8192,
            "vocab_size": 151936,
            "hidden_size": 6144,
            "batch_size": 1024,
            "num_microbatches": 16,
            "bytes_per_val": 2,
            "scale": 1,
            "moe": moe,
            "attention": {"num_attention_heads": 96, "num_kv_heads": 8},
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
