#!/usr/bin/env python3
"""Render an isolated Qwen b=1024 MLSynth configuration using BATON waits."""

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
    parser.add_argument("--sequence", type=int, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--label", choices=("switch_wait", "baton_wait", "legacy_minhop_wait"), default="baton_wait")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-stat", choices=("sample", "median", "mean", "max"), default="sample")
    parser.add_argument("--wait-seed", type=lambda value: int(value, 0), default=0xBA70)
    parser.add_argument("--name-suffix", default="")
    args = parser.parse_args()

    seq_tag = {4096: "s4k", 8192: "s8k", 16384: "s16k"}.get(args.sequence, f"s{args.sequence}")
    cfg = {
        "model": {
            "name": f"qwen2-moe-{args.label.replace('_', '-')}-b1024-{seq_tag}{args.name_suffix}",
            "num_layers": 28,
            "sequence_len": args.sequence,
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
                "ep_comm_type": "baton_wait",
                "token_distribution": "file",
                "token_distribution_file": "distribution_files/traffic_matrix_64experts_per_iteration.json",
                "baton_wait_profile": mlsynth_path(args.profile),
                "baton_wait_stat": args.wait_stat,
                "baton_wait_seed": args.wait_seed,
                "baton_wait_peak_tflops": 800.0,
            },
            "attention": {"num_attention_heads": 28, "num_kv_heads": 4},
        },
        "parallelism": {"dp_size": 16, "pp_size": 4, "tp_size": 1, "ep": 16},
        "workload": {"trace_type": "moe"},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
