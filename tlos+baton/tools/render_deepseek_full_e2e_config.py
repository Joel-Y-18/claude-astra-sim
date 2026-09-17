#!/usr/bin/env python3
"""Render full packet-level DeepSeek-V3 E2E configurations at S=4k."""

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
    parser.add_argument("--batch", type=int, choices=(256, 512, 1024), default=1024)
    parser.add_argument("--sequence", type=int, choices=(4080, 4096), default=4096)
    parser.add_argument("--baton-exact-token-coalescing", type=int, default=8)
    parser.add_argument("--variant", choices=("switch", "legacy-minhop", "baton", "baton-exact"), required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name-suffix", default="")
    parser.add_argument("--routing-seed", type=lambda value: int(value, 0), default=0)
    args = parser.parse_args()

    moe = {
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_shared_experts": 1,
        "moe_intermediate_size": 2048,
        "capacity_factor": 1.25,
        "ep_comm_type": "p2p",
        "token_distribution": "file",
        "token_distribution_file": "distribution_files/traffic_matrix_256experts_per_iteration.json",
        "routing_seed": args.routing_seed,
    }
    if args.variant == "legacy-minhop":
        # Independent per-destination shortest paths: no relay reuse, no
        # bandwidth-tax or load-spread optimisation.
        moe.update({"ep_routing": "multi_hop", "ep_routes_file": mlsynth_path(args.routes)})
    elif args.variant == "baton":
        # Full Chakra graph for BATON's piggyback dispatch plus in-network
        # forward combine reduction.
        moe.update({"ep_routing": "direct_piggyback", "ep_fwd_combine_reduce": True,
                    "ep_routes_file": mlsynth_path(args.routes)})
    elif args.variant == "baton-exact":
        if args.weights is None:
            raise SystemExit("--weights is required for baton-exact")
        if args.baton_exact_token_coalescing <= 0:
            raise SystemExit("--baton-exact-token-coalescing must be positive")
        sequences_per_gpu_per_microbatch = args.batch // (16 * 16)
        capacity_tokens = args.sequence * sequences_per_gpu_per_microbatch * 5 // 4
        if capacity_tokens % args.baton_exact_token_coalescing:
            raise SystemExit(
                f"exact BATON token count {capacity_tokens} is not divisible by "
                f"coalescing {args.baton_exact_token_coalescing}"
            )
        # Full token-level Chakra graph using the microbenchmark's exact
        # generalized router, its coalescing factor, and trained link costs.
        moe.update({"ep_routing": "exact_baton",
                    "ep_routes_file": mlsynth_path(args.routes),
                    "baton_exact_token_coalescing": args.baton_exact_token_coalescing,
                    "baton_exact_link_costs_file": mlsynth_path(args.weights),
                    "baton_exact_seed": 0xDEADBEEF})
    else:
        moe.update({"ep_routing": "direct"})

    if args.variant == "baton-exact":
        model_name = (
            f"deepseek-v3-full-{args.variant}-b{args.batch}-s{args.sequence}"
            f"-c{args.baton_exact_token_coalescing}"
        )
    else:
        model_name = f"deepseek-v3-full-{args.variant}-b{args.batch}-s4k{args.name_suffix}"

    config = {
        "model": {
            "name": model_name,
            "num_layers": 58,
            "sequence_len": args.sequence,
            "vocab_size": 129280,
            "hidden_size": 7168,
            "batch_size": args.batch,
            "num_microbatches": 16,
            "bytes_per_val": 2,
            "scale": 1,
            "moe": moe,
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
