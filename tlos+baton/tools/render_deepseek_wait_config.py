#!/usr/bin/env python3
"""Render the DeepSeek-V3 all-MoE E2E config using an empirical BATON wait."""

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
    parser.add_argument("--batch", type=int, choices=(256, 512, 1024), required=True)
    parser.add_argument("--sequence", type=int, choices=(4096,), required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-stat", choices=("sample", "median", "mean", "max"), default="sample")
    parser.add_argument("--wait-seed", type=lambda x: int(x, 0), default=0xBA70)
    parser.add_argument("--label", choices=("baton_wait", "switch_wait", "legacy_minhop_wait"), default="baton_wait")
    args = parser.parse_args()

    config = {
        "model": {
            "name": f"deepseek-v3-{args.label.replace('_', '-')}-b{args.batch}-s4k",
            "num_layers": 58,
            "sequence_len": args.sequence,
            "vocab_size": 129280,
            "hidden_size": 7168,
            "batch_size": args.batch,
            "num_microbatches": 16,
            "bytes_per_val": 2,
            "scale": 1,
            "moe": {
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "num_shared_experts": 1,
                "moe_intermediate_size": 2048,
                "capacity_factor": 1.25,
                "ep_comm_type": "baton_wait",
                "token_distribution": "file",
                "token_distribution_file": "distribution_files/traffic_matrix_256experts_per_iteration.json",
                "baton_wait_profile": mlsynth_path(args.profile),
                "baton_wait_stat": args.wait_stat,
                "baton_wait_seed": args.wait_seed,
                "baton_wait_peak_tflops": 800.0,
            },
            "attention": {"num_attention_heads": 128, "num_kv_heads": 128},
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
