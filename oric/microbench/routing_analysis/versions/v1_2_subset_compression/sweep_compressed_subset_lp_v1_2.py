#!/usr/bin/env python3
"""Sweep compressed subset-LP budgets and evaluate routing spread."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from gen_microbench import (  # noqa: E402
    compute_per_token_routing,
    load_adjacency,
    load_external_matrix,
    load_lp_weights,
)
from solve_compressed_subset_lp_v1_2 import build_artifact  # noqa: E402
from verify_subset_aware_lp_v1_2 import simulate  # noqa: E402


def full_edge_metrics(weights_path: Path, seed: int) -> dict[str, float | str]:
    ep_size = 16
    hidden_size = 7168
    bytes_per_token = hidden_size * 2
    num_experts = 256
    tokens_per_rank = 5120
    routes_file = (
        REPO_ROOT
        / "oric/expander_switch_graph/expander_32n_8d_seed315/"
        "routes_16n_8d_min_hops_seed315_b.json"
    )
    dist_file = (
        REPO_ROOT
        / "extern/MLSynth/distribution_files/"
        "traffic_matrix_256experts_per_iteration.json"
    )
    adjacency = load_adjacency(str(routes_file), ep_size)
    external_matrix = load_external_matrix(str(dist_file), num_experts)
    lp_weights = load_lp_weights(str(weights_path))
    routing = compute_per_token_routing(
        ep_size=ep_size,
        num_experts=num_experts,
        top_k=8,
        tokens_per_rank=tokens_per_rank,
        bytes_per_token=bytes_per_token,
        adjacency=adjacency,
        distribution="file",
        external_matrix=external_matrix,
        dirichlet_alpha=1.0,
        mid_policy="subset_lp",
        seed=seed,
        exp_dispatch_mode="piggyback",
        lp_weights=lp_weights,
    )

    direct = np.zeros((ep_size, ep_size), dtype=np.int64)
    residual = np.zeros((ep_size, ep_size), dtype=np.int64)
    forward = np.zeros((ep_size, ep_size), dtype=np.int64)
    for src in range(ep_size):
        for dst, count in routing.direct_count[src].items():
            direct[src, dst] = count * bytes_per_token
        for dst, count in routing.residual_count[src].items():
            residual[src, dst] = count * bytes_per_token
    for _origin, per_mid in routing.forward_count.items():
        for mid, per_dest in per_mid.items():
            for dest, count in per_dest.items():
                forward[mid, dest] += count * bytes_per_token

    edge = direct + residual + forward
    nonzero_edge = edge[edge > 0]
    nonzero_forward = forward[forward > 0]
    nonzero_residual = residual[residual > 0]
    max_index = np.unravel_index(edge.argmax(), edge.shape)
    return {
        "edge_max_avg": float(edge.max()) / float(nonzero_edge.mean()),
        "forward_max_avg": float(forward.max()) / float(nonzero_forward.mean()),
        "residual_max_avg": float(residual.max()) / float(nonzero_residual.mean()),
        "max_edge": f"{int(max_index[0])}->{int(max_index[1])}",
        "max_edge_mb": float(edge.max()) / 1e6,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--budgets",
        nargs="+",
        type=int,
        default=[0, 128, 256, 512, 1000, 2000, 3000, 5000, 6952],
    )
    parser.add_argument("--tokens-per-source", type=int, default=5120)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0xDEADBEEF)
    parser.add_argument(
        "--selection",
        choices=("top_probability", "random"),
        default="top_probability",
    )
    parser.add_argument("--selection-seed", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=Path("/private/tmp/astra_compress_sweep"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for budget in args.budgets:
        artifact = build_artifact(
            num_nodes=16,
            topk=8,
            tokens_per_source=args.tokens_per_source,
            sampling_mode="expert_deduplicated",
            experts_per_gpu=4,
            budget=budget,
            selection=args.selection,
            selection_seed=args.selection_seed,
        )
        actual_budget = artifact["lp"]["trainable_weights"]
        weights_path = args.out_dir / f"compressed_budget{actual_budget}.json"
        weights_path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")

        verifier = simulate(weights_path, args.tokens_per_source, 9000, 19000)
        edge = full_edge_metrics(weights_path, args.seed)
        target = verifier["target_tokens_per_link"]
        rows.append(
            {
                "budget_requested": budget,
                "trainable_weights": actual_budget,
                "lp_expected_max": artifact["lp"]["expected_load_max"],
                "verifier_max_avg": verifier["max"] / target,
                "verifier_max": verifier["max"],
                "verifier_min": verifier["min"],
                **edge,
            }
        )

    print(
        "budget trainable lp_exp verifier edge_bytes forward residual max_edge maxMB"
    )
    for row in rows:
        print(
            f"{row['budget_requested']:>6} "
            f"{row['trainable_weights']:>9} "
            f"{row['lp_expected_max']:.4f} "
            f"{row['verifier_max_avg']:.4f} "
            f"{row['edge_max_avg']:.4f} "
            f"{row['forward_max_avg']:.4f} "
            f"{row['residual_max_avg']:.4f} "
            f"{row['max_edge']:>5} "
            f"{row['max_edge_mb']:.1f}"
        )


if __name__ == "__main__":
    main()
