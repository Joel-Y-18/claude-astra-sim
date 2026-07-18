#!/usr/bin/env python3
"""Reproduce the paper's 32- or 64-GPU EP dispatch evaluation.

The harness supports a fast analytical backend and exact ASTRA-sim traces for
the same sampled tokens. Results are checkpointed after every (seed, top-k,
category), so a long ASTRA sweep can be resumed safely.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
GENERALIZED = REPO_ROOT / "oric/microbench/generalized_expander"
sys.path.insert(0, str(GENERALIZED))

from analyze_generalized_bw import matrix_stats  # noqa: E402
from gen_microbench_generalized import (  # noqa: E402
    bytes_matrix_dispatch_flat,
    bytes_matrix_dispatch_generalized_noopt,
    bytes_matrix_dispatch_generalized_tree,
    compute_per_token_routing,
    load_adjacency,
    load_external_matrix,
    load_link_costs,
)


DEFAULT_TOP_K = (8, 10, 12, 16, 20)
DEFAULT_SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
DEFAULT_TRAINING_SEEDS = (0x0BADF00D, 0x31415926, 0xA5A5A5A5)
GENERATOR = GENERALIZED / "gen_microbench_generalized.py"
TRAINER = GENERALIZED / "train_weighted_lookahead_costs.py"
ASTRA_RUNNER = HERE / "run_astra_sim_case.sh"
TRACKED_ARTIFACTS = HERE / "artifacts"

CASE_DEFAULTS = {
    16: {
        "top_k": (8, 10, 12),
        "num_experts": 64,
        "routes": REPO_ROOT / (
            "oric/expander_switch_graph/"
            "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
            "routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
        ),
        "distribution": REPO_ROOT / (
            "extern/MLSynth/distribution_files/"
            "traffic_matrix_16ranks_64experts_per_iteration.json"
        ),
    },
    32: {
        "top_k": (8, 10, 12),
        "num_experts": 128,
        "routes": REPO_ROOT / (
            "oric/expander_switch_graph/"
            "expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/"
            "routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json"
        ),
        "distribution": REPO_ROOT / (
            "extern/MLSynth/distribution_files/"
            "traffic_matrix_32ranks_128experts_per_iteration.json"
        ),
    },
    64: {
        "top_k": DEFAULT_TOP_K,
        "num_experts": 256,
        "routes": GENERALIZED
        / "generated/optimized_64n_8d_swaps50000_seed20260626"
        / "optimized_64n_8d_swaps50000_seed20260626_routes.json",
        "distribution": REPO_ROOT / (
            "extern/MLSynth/distribution_files/"
            "traffic_matrix_256experts_per_iteration.json"
        ),
    },
}


DEFAULT_CATEGORIES = (
    "switch",
    "expander_no_opt",
    "expander_bw_tax_only",
    "expander_weighted_tree_load_balancer",
)
CATEGORY_ORDER = (
    *DEFAULT_CATEGORIES,
    "expander_weighted_tree_stateless_sampling",
)

CATEGORY_DESCRIPTION = {
    "switch": "flat shared-switch baseline",
    "expander_no_opt": "independent shortest paths; no token-tree reuse",
    "expander_bw_tax_only": (
        "token-local distance-reduction lookahead; no physical-edge load counters"
    ),
    "expander_weighted_tree_load_balancer": (
        "distance-reduction lookahead plus source-private counters and "
        "offline-trained directed-edge congestion costs"
    ),
    "expander_weighted_tree_stateless_sampling": (
        "distance-reduction lookahead plus counter-free inverse-cost "
        "statistical sampling using the same offline-trained link costs"
    ),
}


def parse_int(value: str) -> int:
    return int(value, 0)


def result_key(engine: str, seed: int, top_k: int, category: str) -> str:
    return f"{engine}:seed={seed:08x}:k={top_k}:category={category}"


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def maximum_tree_depth(root: int, edges: Iterable[Tuple[int, int]]) -> int:
    depth = {root: 0}
    pending = list(edges)
    while pending:
        progressed = False
        deferred = []
        for parent, child in pending:
            if parent not in depth:
                deferred.append((parent, child))
                continue
            depth[child] = max(depth.get(child, 0), depth[parent] + 1)
            progressed = True
        if not progressed:
            break
        pending = deferred
    return max(depth.values(), default=0)


def tree_stats(result: Any) -> Dict[str, Optional[float]]:
    edge_counts: List[int] = []
    depths: List[int] = []
    for root, per_token in result.token_tree_edges.items():
        for edges in per_token.values():
            edge_counts.append(len(edges))
            depths.append(maximum_tree_depth(root, edges))
    return {
        "mean_tree_edges": float(np.mean(edge_counts)) if edge_counts else None,
        "mean_tree_depth": float(np.mean(depths)) if depths else None,
        "maximum_tree_depth": max(depths) if depths else None,
    }


def expert_compute_stats(result: Any, args: argparse.Namespace) -> Dict[str, float]:
    """Return the analytical critical-rank FFN time used by full-MoE plots."""
    maximum_apps = max(result.expert_apps_per_rank.values(), default=0)
    flops_per_app = 6 * args.hidden_size * args.intermediate_size
    maximum_flops = maximum_apps * flops_per_app
    return {
        "maximum_expert_apps": int(maximum_apps),
        "maximum_expert_flops": int(maximum_flops),
        "analytical_compute_ms_at_800_tflops": maximum_flops / 800e12 * 1e3,
    }


def matrix_row(
    *,
    seed: int,
    top_k: int,
    category: str,
    matrix: np.ndarray,
    switch_total: float,
    elapsed_s: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    stats = matrix_stats(matrix)
    row: Dict[str, Any] = {
        "key": result_key("fast", seed, top_k, category),
        "engine": "fast",
        "seed": seed,
        "seed_hex": f"0x{seed:08x}",
        "top_k": top_k,
        "category": category,
        "description": CATEGORY_DESCRIPTION[category],
        "total_physical_bytes_gb": stats["total_gb"],
        "bandwidth_tax_vs_switch": stats["total"] / switch_total,
        "maximum_entry_mb": stats["maximum_entry_mb"],
        "maximum_over_average_entry": stats["entry_maximum_divided_by_average"],
        "maximum_sender_total_mb": stats["maximum_source_total_mb"],
        "maximum_over_average_sender": stats[
            "source_total_maximum_divided_by_average"
        ],
        "maximum_receiver_total_mb": stats["maximum_destination_total_mb"],
        "maximum_over_average_receiver": stats[
            "destination_total_maximum_divided_by_average"
        ],
        "nonzero_entries": stats["nonzero_entries"],
        "host_seconds": elapsed_s,
    }
    row.update(extra or {})
    return row


def load_or_initialize_store(path: Path, configuration: Dict[str, Any]) -> Dict[str, Any]:
    if not path.exists():
        return {"configuration": configuration, "results": {}}
    store = json.loads(path.read_text(encoding="utf-8"))
    if store.get("configuration") != configuration:
        raise SystemExit(
            f"Existing result configuration differs: {path}. "
            "Use a different --output-dir or pass --force to replace it."
        )
    return store


def write_store(output_dir: Path, store: Dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results.json"
    json_path.write_text(json.dumps(store, indent=2, sort_keys=True) + "\n")

    rows = sorted(
        store["results"].values(),
        key=lambda row: (
            row["engine"],
            int(row["top_k"]),
            int(row["seed"]),
            CATEGORY_ORDER.index(row["category"]),
        ),
    )
    fieldnames: List[str] = []
    for row in rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        if fieldnames:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    grouped: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["engine"], int(row["top_k"]), row["category"])].append(row)
    summary_rows: List[Dict[str, Any]] = []
    metric_by_engine = {
        "fast": (
            "total_physical_bytes_gb",
            "bandwidth_tax_vs_switch",
            "maximum_entry_mb",
            "maximum_over_average_entry",
        ),
        "astra": (
            "wall_time_ms",
            "time_ratio_vs_switch",
            "slowdown_vs_switch",
            "slowdown_percent_vs_switch",
        ),
    }
    for (engine, top_k, category), group in sorted(
        grouped.items(), key=lambda item: (
            item[0][0], item[0][1], CATEGORY_ORDER.index(item[0][2])
        )
    ):
        summary: Dict[str, Any] = {
            "engine": engine,
            "top_k": top_k,
            "category": category,
            "samples": len(group),
        }
        for metric in metric_by_engine[engine]:
            values = [float(row[metric]) for row in group if row.get(metric) is not None]
            if not values:
                continue
            summary[f"{metric}_mean"] = statistics.fmean(values)
            summary[f"{metric}_population_stdev"] = statistics.pstdev(values)
        summary_rows.append(summary)
    summary_fields: List[str] = []
    for row in summary_rows:
        for field in row:
            if field not in summary_fields:
                summary_fields.append(field)
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        if summary_fields:
            writer = csv.DictWriter(handle, fieldnames=summary_fields)
            writer.writeheader()
            writer.writerows(summary_rows)


def compute_routing(
    *,
    args: argparse.Namespace,
    adjacency: Dict[int, set[int]],
    external_matrix: Optional[np.ndarray],
    seed: int,
    top_k: int,
    exp_dispatch_mode: str,
    staged_path_policy: str,
    link_costs: Optional[Dict[Tuple[int, int], float]] = None,
) -> Any:
    return compute_per_token_routing(
        ep_size=args.ep_size,
        num_experts=args.num_experts,
        top_k=top_k,
        tokens_per_rank=args.tokens_per_rank,
        bytes_per_token=args.hidden_size * args.bytes_per_val,
        adjacency=adjacency,
        distribution=args.traffic,
        external_matrix=external_matrix,
        dirichlet_alpha=1e6,
        mid_policy="round_robin",
        seed=seed,
        exp_dispatch_mode=exp_dispatch_mode,
        staged_path_policy=staged_path_policy,
        max_hops=3,
        extrapolate_external_experts=True,
        link_costs=link_costs,
    )


def weight_path(args: argparse.Namespace, top_k: int) -> Path:
    if args.weights_dir is not None:
        candidates = []
        for candidate in sorted(args.weights_dir.glob("*.json")):
            try:
                config = json.loads(candidate.read_text(encoding="utf-8")).get(
                    "configuration", {}
                )
            except (OSError, json.JSONDecodeError):
                continue
            if (
                config.get("ep_size") == args.ep_size
                and config.get("top_k") == top_k
                and config.get("routes_file") == display_path(args.routes_file)
            ):
                candidates.append(candidate)
        if len(candidates) != 1:
            raise RuntimeError(
                f"expected exactly one ep_size={args.ep_size}, K={top_k}, "
                f"routes={display_path(args.routes_file)} table "
                f"in {args.weights_dir}, "
                f"found {len(candidates)}: {candidates}"
            )
        return candidates[0]
    seed_tag = "-".join(f"{seed:08x}" for seed in args.training_seeds)
    filename = (
        f"weighted_lookahead_{args.ep_size}n_T{args.tokens_per_rank}_K{top_k}_"
        f"train-{seed_tag}.json"
    )
    tracked = TRACKED_ARTIFACTS / f"{args.ep_size}gpu_file_training/weights" / filename
    if tracked.exists():
        return tracked
    return args.output_dir / "weights" / filename


def weight_training_command(
    args: argparse.Namespace, top_k: int, output: Path
) -> List[str]:
    return [
        sys.executable,
        str(TRAINER),
        "--routes-file", str(args.routes_file),
        "--distribution", "file",
        "--distribution-file", str(args.distribution_file),
        "--output", str(output),
        "--ep-size", str(args.ep_size),
        "--num-experts", str(args.num_experts),
        "--tokens-per-rank", str(args.tokens_per_rank),
        "--top-k", str(top_k),
        "--training-seeds", *(hex(seed) for seed in args.training_seeds),
        "--iterations", str(args.weight_training_iterations),
        "--learning-rate", str(args.weight_learning_rate),
    ]


def ensure_weight_costs(
    args: argparse.Namespace, top_k: int, *, dry_run: bool = False
) -> Tuple[Path, Optional[Dict[Tuple[int, int], float]]]:
    output = weight_path(args, top_k)
    if not output.exists():
        command = weight_training_command(args, top_k, output)
        if dry_run:
            print("+ " + " ".join(command))
            return output, None
        output.parent.mkdir(parents=True, exist_ok=True)
        run_command(command)
    payload = json.loads(output.read_text(encoding="utf-8"))
    config = payload.get("configuration", {})
    if args.weights_dir is not None:
        expected = {
            "ep_size": args.ep_size,
            "num_experts": args.num_experts,
            "top_k": top_k,
            "routes_file": display_path(args.routes_file),
        }
        mismatches = {
            key: (config.get(key), value)
            for key, value in expected.items()
            if config.get(key) != value
        }
        if mismatches:
            raise RuntimeError(
                f"pretrained weight artifact does not match this case: "
                f"{output}: {mismatches}"
            )
        return output, load_link_costs(str(output))
    expected = {
        "ep_size": args.ep_size,
        "num_experts": args.num_experts,
        "tokens_per_rank": args.tokens_per_rank,
        "top_k": top_k,
        "training_seeds": list(args.training_seeds),
        "distribution": "file",
        "routes_file": display_path(args.routes_file),
        "distribution_file": display_path(args.distribution_file),
        "iterations": args.weight_training_iterations,
        "learning_rate": args.weight_learning_rate,
    }
    mismatches = {
        key: (config.get(key), value)
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        raise RuntimeError(
            f"weight artifact does not match this paper case: {output}: {mismatches}"
        )
    return output, load_link_costs(str(output))


def run_fast(
    args: argparse.Namespace,
    store: Dict[str, Any],
    output_dir: Path,
) -> None:
    adjacency = load_adjacency(str(args.routes_file), args.ep_size)
    external_matrix = (
        load_external_matrix(str(args.distribution_file), args.num_experts)
        if args.traffic == "file"
        else None
    )
    if args.traffic == "file" and external_matrix is None:
        raise SystemExit("File distribution failed to load; refusing uniform fallback")

    for seed in args.seeds:
        for top_k in args.top_k:
            wanted = {
                category: result_key("fast", seed, top_k, category)
                for category in args.categories
            }
            if not args.force and all(key in store["results"] for key in wanted.values()):
                print(f"[fast] skip complete seed=0x{seed:x} k={top_k}", flush=True)
                continue

            print(f"[fast] seed=0x{seed:x} k={top_k}: no-opt + switch", flush=True)
            started = time.perf_counter()
            no_opt = compute_routing(
                args=args,
                adjacency=adjacency,
                external_matrix=external_matrix,
                seed=seed,
                top_k=top_k,
                exp_dispatch_mode="regular_generalized",
                staged_path_policy="interleaved_rr",
            )
            switch_matrix = bytes_matrix_dispatch_flat(no_opt)
            switch_total = float(switch_matrix.sum())
            compute_stats = expert_compute_stats(no_opt, args)
            elapsed = time.perf_counter() - started
            if "switch" in args.categories:
                store["results"][wanted["switch"]] = matrix_row(
                    seed=seed,
                    top_k=top_k,
                    category="switch",
                    matrix=switch_matrix,
                    switch_total=switch_total,
                    elapsed_s=elapsed,
                    extra=compute_stats,
                )
            if "expander_no_opt" in args.categories:
                no_opt_matrix = bytes_matrix_dispatch_generalized_noopt(no_opt)
                store["results"][wanted["expander_no_opt"]] = matrix_row(
                    seed=seed,
                    top_k=top_k,
                    category="expander_no_opt",
                    matrix=no_opt_matrix,
                    switch_total=switch_total,
                    elapsed_s=elapsed,
                    extra=compute_stats,
                )
            del no_opt
            gc.collect()

            policy_specs = (
                ("expander_bw_tax_only", "lookahead_distance_reduction", None),
                (
                    "expander_weighted_tree_load_balancer",
                    "source_local_weighted_edge_balance_lookahead",
                    "trained",
                ),
                (
                    "expander_weighted_tree_stateless_sampling",
                    "stateless_weighted_sampling_lookahead",
                    "trained",
                ),
            )
            for category, policy, weight_mode in policy_specs:
                if category not in args.categories:
                    continue
                key = wanted[category]
                if not args.force and key in store["results"]:
                    continue
                print(f"[fast] seed=0x{seed:x} k={top_k}: {category}", flush=True)
                link_costs = None
                if weight_mode == "trained":
                    costs_file, link_costs = ensure_weight_costs(args, top_k)
                started = time.perf_counter()
                result = compute_routing(
                    args=args,
                    adjacency=adjacency,
                    external_matrix=external_matrix,
                    seed=seed,
                    top_k=top_k,
                    exp_dispatch_mode="piggyback_generalized",
                    staged_path_policy=policy,
                    link_costs=link_costs,
                )
                matrix = bytes_matrix_dispatch_generalized_tree(result)
                elapsed = time.perf_counter() - started
                store["results"][key] = matrix_row(
                    seed=seed,
                    top_k=top_k,
                    category=category,
                    matrix=matrix,
                    switch_total=switch_total,
                    elapsed_s=elapsed,
                    extra={
                        **expert_compute_stats(result, args),
                        **tree_stats(result),
                        **(
                            {"link_costs_file": display_path(costs_file)}
                            if weight_mode == "trained" else {}
                        ),
                    },
                )
                del result
                gc.collect()
                write_store(output_dir, store)
            write_store(output_dir, store)


def trace_name(
    tokens_per_rank: int,
    seed: int,
    top_k: int,
    category: str,
    phase: str = "dispatch",
) -> str:
    return (
        f"paper_file_{phase}_T{tokens_per_rank}_K{top_k}_"
        f"seed{seed:08x}_{category}"
    )


def generator_command(
    args: argparse.Namespace,
    *,
    seed: int,
    top_k: int,
    category: str,
    trace_parent: Path,
) -> Tuple[List[str], str]:
    name = trace_name(args.tokens_per_rank, seed, top_k, category, args.phase)
    variant = "switch" if category == "switch" else "expander"
    if category in ("switch", "expander_no_opt"):
        dispatch_mode = "regular_generalized"
        combine_mode = "regular"
        path_policy = "interleaved_rr"
    elif category == "expander_bw_tax_only":
        dispatch_mode = "piggyback_generalized"
        combine_mode = "pbfr"
        path_policy = "lookahead_distance_reduction"
    elif category == "expander_weighted_tree_load_balancer":
        dispatch_mode = "piggyback_generalized"
        combine_mode = "pbfr"
        path_policy = "source_local_weighted_edge_balance_lookahead"
    else:
        dispatch_mode = "piggyback_generalized"
        combine_mode = "pbfr"
        path_policy = "stateless_weighted_sampling_lookahead"
    command = [
        sys.executable,
        str(GENERATOR),
        "--out-dir",
        str(trace_parent),
        "--emit-variants",
        variant,
        "--compact-meta",
        "--name",
        name,
        "--ep-size",
        str(args.ep_size),
        "--num-experts",
        str(args.num_experts),
        "--top-k",
        str(top_k),
        "--tokens-per-rank",
        str(args.tokens_per_rank),
        "--hidden-size",
        str(args.hidden_size),
        "--bytes-per-val",
        str(args.bytes_per_val),
        "--token-distribution",
        args.traffic,
        "--routes-file",
        str(args.routes_file),
        "--mid-policy",
        "round_robin",
        "--seed",
        hex(seed),
        "--phase",
        args.phase,
        "--experts-compute",
        args.experts_compute,
        "--intermediate-size",
        str(args.intermediate_size),
        "--exp-dispatch-mode",
        dispatch_mode,
        "--staged-path-policy",
        path_policy,
        "--max-hop-depth",
        "3",
        "--exp-combine-mode",
        combine_mode,
    ]
    if args.traffic == "file":
        command.extend(["--distribution-file", str(args.distribution_file)])
    if category in (
        "expander_weighted_tree_load_balancer",
        "expander_weighted_tree_stateless_sampling",
    ):
        costs_file, _ = ensure_weight_costs(args, top_k, dry_run=args.dry_run)
        command.extend(["--link-costs-file", str(costs_file)])
    return command, variant


def parse_astra_log(
    trace_root: Path, variant: str, expected_ranks: int
) -> Optional[float]:
    log = trace_root / "log" / f"run_{variant}_100_GBps.log"
    if not log.exists():
        return None
    walls = [
        int(value)
        for value in re.findall(r"Wall time: ([0-9]+)", log.read_text(errors="replace"))
    ]
    return max(walls) / 1e6 if len(walls) == expected_ranks else None


def run_command(command: Sequence[str], *, env: Optional[Dict[str, str]] = None) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


def remove_trace_payload(trace_root: Path, variant: str) -> None:
    payload = trace_root / variant
    if payload.exists():
        shutil.rmtree(payload)


def run_astra(
    args: argparse.Namespace,
    store: Dict[str, Any],
    output_dir: Path,
) -> None:
    trace_parent = output_dir / "traces"
    if not args.dry_run:
        trace_parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for top_k in args.top_k:
            switch_key = result_key("astra", seed, top_k, "switch")
            for category in args.categories:
                if (top_k, category) in args.skip_astra_cases:
                    print(
                        f"[astra] intentionally skip k={top_k} category={category}",
                        flush=True,
                    )
                    continue
                key = result_key("astra", seed, top_k, category)
                if not args.force and key in store["results"]:
                    print(f"[astra] skip {key}", flush=True)
                    continue
                command, variant = generator_command(
                    args,
                    seed=seed,
                    top_k=top_k,
                    category=category,
                    trace_parent=trace_parent,
                )
                trace_root = trace_parent / trace_name(
                    args.tokens_per_rank, seed, top_k, category, args.phase
                )
                runner_trace_root = display_path(trace_root)
                wall_ms = (
                    None if args.force
                    else parse_astra_log(trace_root, variant, args.ep_size)
                )
                generation_seconds = None
                simulation_seconds = None
                if wall_ms is None:
                    if args.dry_run:
                        print("+ " + " ".join(command))
                        print(
                            f"+ EP_PACKET_SIZE_KIB={args.packet_size_kib} "
                            f"{ASTRA_RUNNER} {args.ep_size} "
                            f"{runner_trace_root} {variant}"
                        )
                        continue
                    if trace_root.exists():
                        shutil.rmtree(trace_root)
                    started = time.monotonic()
                    run_command(command)
                    generation_seconds = time.monotonic() - started
                    env = os.environ.copy()
                    env["EP_PACKET_SIZE_KIB"] = str(args.packet_size_kib)
                    if args.expander_network_config is not None:
                        env["EXPANDER_NETWORK_CONFIG"] = display_path(
                            args.expander_network_config
                        )
                    started = time.monotonic()
                    run_command(
                        [
                            str(ASTRA_RUNNER),
                            str(args.ep_size),
                            runner_trace_root,
                            variant,
                        ],
                        env=env,
                    )
                    simulation_seconds = time.monotonic() - started
                    wall_ms = parse_astra_log(
                        trace_root, variant, args.ep_size
                    )
                if wall_ms is None:
                    raise RuntimeError(
                        f"ASTRA run has no complete {args.ep_size}-rank wall set: "
                        f"{trace_root}"
                    )
                if category == "switch":
                    time_ratio = 1.0
                else:
                    switch_row = store["results"].get(switch_key)
                    time_ratio = (
                        wall_ms / float(switch_row["wall_time_ms"])
                        if switch_row is not None
                        else None
                    )
                slowdown = time_ratio - 1.0 if time_ratio is not None else None
                astra_row = {
                    "key": key,
                    "engine": "astra",
                    "seed": seed,
                    "seed_hex": f"0x{seed:08x}",
                    "top_k": top_k,
                    "phase": args.phase,
                    "experts_compute": args.experts_compute,
                    "category": category,
                    "description": CATEGORY_DESCRIPTION[category],
                    "wall_time_ms": wall_ms,
                    "time_ratio_vs_switch": time_ratio,
                    "slowdown_vs_switch": slowdown,
                    "slowdown_percent_vs_switch": (
                        slowdown * 100.0 if slowdown is not None else None
                    ),
                    "packet_size_kib": args.packet_size_kib,
                    "trace_generation_seconds": generation_seconds,
                    "simulation_process_seconds": simulation_seconds,
                    "trace_root": display_path(trace_root),
                }
                if category == "expander_weighted_tree_load_balancer":
                    astra_row["link_costs_file"] = display_path(
                        weight_path(args, top_k)
                    )
                store["results"][key] = astra_row
                write_store(output_dir, store)
                if not args.keep_traces:
                    remove_trace_payload(trace_root, variant)


def build_configuration(args: argparse.Namespace) -> Dict[str, Any]:
    config = {
        "case": f"{args.ep_size}-GPU paper evaluation",
        "policy_version": "V5.5 weighted source-local balanced lookahead",
        "ep_size": args.ep_size,
        "num_experts": args.num_experts,
        "tokens_per_rank": args.tokens_per_rank,
        "hidden_size": args.hidden_size,
        "bytes_per_val": args.bytes_per_val,
        "top_k": list(args.top_k),
        "seeds": list(args.seeds),
        "traffic": args.traffic,
        "distribution_file": (
            display_path(args.distribution_file) if args.traffic == "file" else None
        ),
        "routes_file": display_path(args.routes_file),
        "phase": args.phase,
        "experts_compute": args.experts_compute,
        "intermediate_size": args.intermediate_size,
        "packet_size_kib": args.packet_size_kib,
        "expander_network_config": (
            display_path(args.expander_network_config)
            if args.expander_network_config is not None
            else None
        ),
        "categories": list(args.categories),
        "category_description": CATEGORY_DESCRIPTION,
    }
    if args.weights_dir is not None:
        config["pretrained_weights_dir"] = display_path(args.weights_dir)
        config["weight_training"] = (
            "reused pretrained tables; see each table's embedded configuration"
        )
    else:
        config["weight_training_seeds"] = list(args.training_seeds)
        config["weight_training_iterations"] = args.weight_training_iterations
        config["weight_learning_rate"] = args.weight_learning_rate
    if args.skip_astra_cases:
        config["intentionally_skipped_astra_cases"] = [
            f"{top_k}:{category}"
            for top_k, category in sorted(args.skip_astra_cases)
        ]
    return config


def backfill_result_provenance(
    args: argparse.Namespace, store: Dict[str, Any]
) -> None:
    """Add deterministic artifact references to older resumable rows."""
    for row in store["results"].values():
        if row.get("category") == "expander_weighted_tree_load_balancer":
            row["link_costs_file"] = display_path(
                weight_path(args, int(row["top_k"]))
            )


def parse_args(default_ep_size: int = 64) -> argparse.Namespace:
    defaults = CASE_DEFAULTS[default_ep_size]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fast", "astra", "all"), default="fast")
    parser.add_argument("--top-k", nargs="+", type=int, default=list(defaults["top_k"]))
    parser.add_argument("--seeds", nargs="+", type=parse_int, default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--training-seeds",
        nargs="+",
        type=parse_int,
        default=list(DEFAULT_TRAINING_SEEDS),
        help="Held-out seeds used only to train the static link-cost table.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=CATEGORY_ORDER,
        default=list(DEFAULT_CATEGORIES),
    )
    parser.add_argument(
        "--ep-size", type=int, default=default_ep_size, choices=tuple(CASE_DEFAULTS)
    )
    parser.add_argument("--num-experts", type=int, default=defaults["num_experts"])
    parser.add_argument("--tokens-per-rank", type=int, default=5120)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--bytes-per-val", type=int, default=2)
    parser.add_argument("--phase", choices=("dispatch", "both"), default="dispatch")
    parser.add_argument(
        "--experts-compute", choices=("none", "sized"), default="sized"
    )
    parser.add_argument("--intermediate-size", type=int, default=2048)
    parser.add_argument("--packet-size-kib", type=int, default=1000)
    parser.add_argument("--routes-file", type=Path, default=defaults["routes"])
    parser.add_argument("--distribution-file", type=Path, default=defaults["distribution"])
    parser.add_argument("--traffic", choices=("file", "uniform"), default="file")
    parser.add_argument(
        "--weights-dir",
        type=Path,
        help="Reuse one validated pretrained JSON table per requested top-k.",
    )
    parser.add_argument(
        "--expander-network-config",
        type=Path,
        help=(
            "Override the ASTRA expander network configuration. This is needed "
            "when evaluating a non-default degree at the same endpoint count."
        ),
    )
    parser.add_argument("--weight-training-iterations", type=int, default=9)
    parser.add_argument("--weight-learning-rate", type=float, default=1.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / f"output/{default_ep_size}gpu_file_training",
    )
    parser.add_argument("--keep-traces", action="store_true")
    parser.add_argument(
        "--skip-astra-case",
        action="append",
        default=[],
        metavar="K:CATEGORY",
        help="Intentionally omit a known-unrunnable ASTRA case; repeatable.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.routes_file = args.routes_file.resolve()
    args.distribution_file = args.distribution_file.resolve()
    if args.weights_dir is not None:
        args.weights_dir = args.weights_dir.resolve()
    if args.expander_network_config is not None:
        args.expander_network_config = args.expander_network_config.resolve()
    args.output_dir = args.output_dir.resolve()
    args.top_k = tuple(args.top_k)
    args.seeds = tuple(args.seeds)
    args.training_seeds = tuple(args.training_seeds)
    parsed_skips = set()
    for value in args.skip_astra_case:
        try:
            top_k_text, category = value.split(":", 1)
            top_k = int(top_k_text)
        except ValueError:
            parser.error(f"invalid --skip-astra-case {value!r}; expected K:CATEGORY")
        if top_k not in args.top_k or category not in CATEGORY_ORDER:
            parser.error(f"invalid --skip-astra-case {value!r} for this sweep")
        parsed_skips.add((top_k, category))
    args.skip_astra_cases = frozenset(parsed_skips)
    if set(args.seeds) & set(args.training_seeds):
        parser.error("evaluation --seeds and --training-seeds must be disjoint")
    requested_categories = set(args.categories)
    args.categories = tuple(
        category for category in CATEGORY_ORDER if category in requested_categories
    )
    if args.dry_run and args.mode != "astra":
        parser.error("--dry-run is supported with --mode astra")
    if args.mode in ("astra", "all") and not args.dry_run:
        try:
            args.output_dir.relative_to(REPO_ROOT)
        except ValueError:
            parser.error(
                "ASTRA output must be inside the repository because Docker mounts "
                f"only {REPO_ROOT}; got {args.output_dir}"
            )
    required_paths = [args.routes_file, GENERATOR, TRAINER, ASTRA_RUNNER]
    if args.traffic == "file":
        required_paths.append(args.distribution_file)
    if args.weights_dir is not None:
        required_paths.append(args.weights_dir)
    for required in required_paths:
        if not required.exists():
            parser.error(f"required path does not exist: {required}")
    if (
        args.expander_network_config is not None
        and not args.expander_network_config.exists()
    ):
        parser.error(
            "required path does not exist: "
            f"{args.expander_network_config}"
        )
    return args


def main(default_ep_size: int = 64) -> int:
    args = parse_args(default_ep_size)
    configuration = build_configuration(args)
    if args.dry_run:
        run_astra(args, {"configuration": configuration, "results": {}}, args.output_dir)
        print("dry-run complete")
        return 0
    result_path = args.output_dir / "results.json"
    if args.force and result_path.exists():
        result_path.unlink()
    store = load_or_initialize_store(result_path, configuration)
    backfill_result_provenance(args, store)
    write_store(args.output_dir, store)
    if args.mode in ("fast", "all"):
        run_fast(args, store, args.output_dir)
    if args.mode in ("astra", "all"):
        run_astra(args, store, args.output_dir)
    write_store(args.output_dir, store)
    print(args.output_dir / "results.json")
    print(args.output_dir / "results.csv")
    print(args.output_dir / "summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
