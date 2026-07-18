#!/usr/bin/env python3
"""Evaluate Boardfly dispatch, BF16 expert compute, and reverse-tree combine."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
GENERALIZED = HERE.parent / "generalized_expander"
sys.path.insert(0, str(GENERALIZED))

from gen_microbench_generalized import load_external_matrix  # noqa: E402


CATEGORIES = (
    "no_optimization",
    "piggyback_only",
    "piggyback_weighted_tree",
)


def parse_int(value: str) -> int:
    return int(value, 0)


def sample_expert_applications(
    external: np.ndarray,
    *,
    nodes: int,
    num_experts: int,
    tokens_per_node: int,
    top_k: int,
    seed: int,
) -> np.ndarray:
    """Reproduce the router's exact tiled-file expert sampling."""
    if num_experts % external.shape[1]:
        raise ValueError("expert count must be a multiple of the file expert count")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(num_experts)
    counts = np.zeros(num_experts, dtype=np.int64)
    for source in range(nodes):
        original = external[source % external.shape[0]].astype(np.float64)
        if original.size != num_experts:
            original = np.tile(original, num_experts // original.size)
        probabilities = original[permutation]
        probabilities /= probabilities.sum()

        # This is the extrapolated-file branch used by
        # compute_per_token_routing: O(T*K) draws followed by duplicate
        # rejection within each token.
        picks = rng.choice(
            num_experts,
            size=(tokens_per_node, top_k),
            replace=True,
            p=probabilities,
        )
        duplicate_rows = np.flatnonzero(
            np.array([len(set(map(int, row))) != top_k for row in picks])
        )
        for token in duplicate_rows:
            seen: set[int] = set()
            for position in range(top_k):
                expert = int(picks[token, position])
                while expert in seen:
                    expert = int(rng.choice(num_experts, p=probabilities))
                picks[token, position] = expert
                seen.add(expert)
        counts += np.bincount(picks.ravel(), minlength=num_experts)
    return counts


def load_dispatch_rows(results_dir: Path, top_k: int) -> list[dict[str, str]]:
    path = results_dir / f"k{top_k}" / "results.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by_category = {row["category"]: row for row in rows}
    if set(by_category) != set(CATEGORIES):
        raise RuntimeError(f"unexpected categories in {path}: {sorted(by_category)}")
    return [by_category[category] for category in CATEGORIES]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dispatch-results", type=Path,
        default=HERE / "results/dispatch_5k",
    )
    parser.add_argument(
        "--distribution-file", type=Path,
        default=(
            REPO_ROOT
            / "extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "results/full_forward_5k")
    parser.add_argument("--nodes", type=int, default=256)
    parser.add_argument("--num-experts", type=int, default=1024)
    parser.add_argument("--tokens-per-node", type=int, default=5120)
    parser.add_argument("--top-k", type=int, nargs="+", default=[8, 10, 12])
    parser.add_argument("--seed", type=parse_int, default=0xDEADBEEF)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--intermediate-size", type=int, default=2048)
    parser.add_argument("--bytes-per-value", type=int, default=2)
    parser.add_argument("--link-bandwidth-tbps", type=float, default=3.2)
    parser.add_argument("--fp4-pflops-per-tpu", type=float, default=10.1)
    parser.add_argument("--fp4-to-bf16-throughput-ratio", type=float, default=4.0)
    args = parser.parse_args()

    external = load_external_matrix(
        str(args.distribution_file.resolve()),
        args.num_experts,
        allow_expert_extrapolation=True,
    )
    if external is None:
        raise RuntimeError("failed to load expert distribution")

    bytes_per_token = args.hidden_size * args.bytes_per_value
    bytes_per_second_per_link = args.link_bandwidth_tbps * 1e12 / 8.0
    flops_per_application = 6 * args.hidden_size * args.intermediate_size
    bf16_flops_per_second_per_tpu = (
        args.fp4_pflops_per_tpu * 1e15 / args.fp4_to_bf16_throughput_ratio
    )

    output_rows: list[dict[str, object]] = []
    compute_rows: list[dict[str, object]] = []
    for top_k in args.top_k:
        expert_counts = sample_expert_applications(
            external,
            nodes=args.nodes,
            num_experts=args.num_experts,
            tokens_per_node=args.tokens_per_node,
            top_k=top_k,
            seed=args.seed,
        )
        max_expert = int(expert_counts.argmax())
        max_applications = int(expert_counts[max_expert])
        compute_seconds = (
            max_applications * flops_per_application
            / bf16_flops_per_second_per_tpu
        )
        compute_rows.append({
            "top_k": top_k,
            "total_expert_applications": int(expert_counts.sum()),
            "average_applications_per_tpu": float(expert_counts.mean()),
            "maximum_applications_per_tpu": max_applications,
            "maximum_over_average_tpu_compute_load": (
                max_applications / float(expert_counts.mean())
            ),
            "bottleneck_expert": max_expert,
            "bottleneck_board": max_expert // (args.num_experts // args.nodes),
            "bottleneck_local_tpu": max_expert % (args.num_experts // args.nodes),
            "compute_time_ms": compute_seconds * 1e3,
        })

        dispatch_rows = load_dispatch_rows(args.dispatch_results.resolve(), top_k)
        baseline_total_seconds = None
        pending: list[dict[str, object]] = []
        for dispatch in dispatch_rows:
            dispatch_max_tokens = float(dispatch["maximum_per_cable_load"])
            dispatch_seconds = (
                dispatch_max_tokens * bytes_per_token / bytes_per_second_per_link
            )
            # Combine reverses every selected dispatch edge. The topology and
            # cable multiplicities are symmetric, so its maximum cable load
            # and phase time equal dispatch exactly.
            combine_seconds = dispatch_seconds
            total_seconds = dispatch_seconds + compute_seconds + combine_seconds
            row: dict[str, object] = {
                "seed": args.seed,
                "seed_hex": f"0x{args.seed:08x}",
                "top_k": top_k,
                "category": dispatch["category"],
                "dispatch_maximum_per_cable_tokens": dispatch_max_tokens,
                "dispatch_time_ms": dispatch_seconds * 1e3,
                "compute_maximum_applications_per_tpu": max_applications,
                "compute_time_ms": compute_seconds * 1e3,
                "combine_maximum_per_cable_tokens": dispatch_max_tokens,
                "combine_time_ms": combine_seconds * 1e3,
                "full_forward_time_ms": total_seconds * 1e3,
                "communication_time_ms": (dispatch_seconds + combine_seconds) * 1e3,
                "compute_fraction_of_full_forward": compute_seconds / total_seconds,
                "dispatch_bandwidth_tax": float(dispatch["bandwidth_tax"]),
                "dispatch_physical_hop_token_units": int(
                    dispatch["physical_hop_bytes_in_token_units"]
                ),
                "dispatch_plus_combine_physical_hop_token_units": (
                    2 * int(dispatch["physical_hop_bytes_in_token_units"])
                ),
            }
            if dispatch["category"] == "no_optimization":
                baseline_total_seconds = total_seconds
            pending.append(row)
        if baseline_total_seconds is None:
            raise RuntimeError(f"missing no-optimization baseline for top-k {top_k}")
        for row in pending:
            total_seconds = float(row["full_forward_time_ms"]) / 1e3
            row["normalized_full_forward_time"] = total_seconds / baseline_total_seconds
            row["full_forward_improvement_vs_no_optimization"] = (
                1.0 - total_seconds / baseline_total_seconds
            )
            output_rows.append(row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "model": "barriered analytical dispatch + compute + combine",
        "dispatch_results": str(args.dispatch_results.resolve().relative_to(REPO_ROOT)),
        "distribution_file": str(args.distribution_file.resolve().relative_to(REPO_ROOT)),
        "nodes_are_four_tpu_boards": True,
        "nodes": args.nodes,
        "tpus_per_board": 4,
        "num_experts": args.num_experts,
        "experts_per_tpu": 1,
        "tokens_per_node": args.tokens_per_node,
        "top_k": args.top_k,
        "seed": args.seed,
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "bytes_per_value": args.bytes_per_value,
        "bytes_per_token": bytes_per_token,
        "flops_per_expert_application": flops_per_application,
        "link_bandwidth_tbps": args.link_bandwidth_tbps,
        "external_links_per_board": 16,
        "aggregate_external_bandwidth_per_board_tbps": 16 * args.link_bandwidth_tbps,
        "fp4_peak_pflops_per_tpu": args.fp4_pflops_per_tpu,
        "assumed_fp4_to_bf16_throughput_ratio": args.fp4_to_bf16_throughput_ratio,
        "assumed_bf16_peak_pflops_per_tpu": (
            args.fp4_pflops_per_tpu / args.fp4_to_bf16_throughput_ratio
        ),
        "aggregate_bf16_peak_pflops_per_board": (
            4 * args.fp4_pflops_per_tpu / args.fp4_to_bf16_throughput_ratio
        ),
        "compute_tail_model": "maximum single-TPU expert workload",
        "combine_model": "exact reverse of dispatch tree/path with reduction",
    }
    payload = {
        "configuration": configuration,
        "compute_load": compute_rows,
        "results": output_rows,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)
    with (args.output_dir / "compute_load.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(compute_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(compute_rows)
    print(args.output_dir / "results.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
