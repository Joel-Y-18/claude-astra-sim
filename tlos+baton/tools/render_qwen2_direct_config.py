#!/usr/bin/env python3
"""Render a Qwen2-57B-A14B direct-EP configuration at sequence length 8192."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name-suffix", default="")
    parser.add_argument("--routing-seed", type=lambda value: int(value, 0), default=0)
    args = parser.parse_args()

    config = {
        "model": {
            "name": f"qwen2-moe-direct-b1024-s8k{args.name_suffix}",
            "num_layers": 28,
            "sequence_len": 8192,
            "vocab_size": 151936,
            "hidden_size": 3584,
            "batch_size": 1024,
            "num_microbatches": 16,
            "bytes_per_val": 2,
            "scale": 1,
            "moe": {
                "num_experts": 64,
                "num_experts_per_tok": 8,
                "num_shared_experts": 8,
                "moe_intermediate_size": 2560,
                "capacity_factor": 1.25,
                "ep_comm_type": "p2p",
                "token_distribution": "file",
                "token_distribution_file": "distribution_files/traffic_matrix_64experts_per_iteration.json",
                "routing_seed": args.routing_seed,
            },
            "attention": {"num_attention_heads": 28, "num_kv_heads": 4},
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
