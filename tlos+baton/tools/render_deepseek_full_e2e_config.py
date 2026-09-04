#!/usr/bin/env python3
"""Render full packet-level DeepSeek-V3 E2E configurations at b=256/S=4k."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("switch", "legacy-minhop", "baton", "baton-exact"), required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, required=True)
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
    }
    if args.variant == "legacy-minhop":
        # Independent per-destination shortest paths: no relay reuse, no
        # bandwidth-tax or load-spread optimisation.
        moe.update({"ep_routing": "multi_hop", "ep_routes_file": str(args.routes.resolve())})
    elif args.variant == "baton":
        # Full Chakra graph for BATON's piggyback dispatch plus in-network
        # forward combine reduction.
        moe.update({"ep_routing": "direct_piggyback", "ep_fwd_combine_reduce": True,
                    "ep_routes_file": str(args.routes.resolve())})
    elif args.variant == "baton-exact":
        if args.weights is None:
            raise SystemExit("--weights is required for baton-exact")
        # Full token-level Chakra graph using the microbenchmark's exact
        # generalized router, its coalescing factor, and trained link costs.
        moe.update({"ep_routing": "exact_baton",
                    "ep_routes_file": str(args.routes.resolve()),
                    "baton_exact_token_coalescing": 8,
                    "baton_exact_link_costs_file": str(args.weights.resolve()),
                    "baton_exact_seed": 0xDEADBEEF})
    else:
        moe.update({"ep_routing": "direct"})

    config = {
        "model": {
            "name": f"deepseek-v3-full-{args.variant}-b256-s4k",
            "num_layers": 58,
            "sequence_len": 4096,
            "vocab_size": 129280,
            "hidden_size": 7168,
            "batch_size": 256,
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
