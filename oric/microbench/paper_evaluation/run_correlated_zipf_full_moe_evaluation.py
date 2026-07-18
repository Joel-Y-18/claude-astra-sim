#!/usr/bin/env python3
"""Run the eight-workload correlated-Zipf figure matrix as full MoE in ASTRA.

This is intentionally ASTRA-only.  It reuses the dispatch study's realized
workload inputs, traffic-optimized graphs, and uniformly trained BATON weights,
then emits new ``phase=both`` traces containing dispatch, sized expert FFN
compute, and combine.  Every BATON table follows the V5.5 uniform-training
policy (one Monte Carlo workload of 1,000 tokens/GPU). Results live in a
separate ``full_moe_mc1_t1000`` tree so older checkpoints remain unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
RUNNER = REPO / "oric/microbench/mixnet/run_astra_comparison.py"
QWEN_RUNNER = HERE / "run_qwen3_reduced_ep16_topology_evaluation.py"

DEFAULT_STUDY = HERE / "artifacts/correlated_zipf_topology/16n"
STUDY = DEFAULT_STUDY
SAVED = STUDY / "full_moe_mc1_t1000"
OUTPUT = SAVED
SYNTHETIC_GRAPHS = STUDY / "evaluation/analytical"
QWEN_INPUT = Path("/Users/oric/Downloads/traffic_matrix_ep128_8k_layer00.txt")
BASELINE_MC1_WEIGHT = REPO / (
    "oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected/"
    "baton_v5_5_16d8_K8_uniform_mc1_T1000_seed0badf00d.json"
)
FULL_MOE_REFERENCE = REPO / (
    "oric/microbench/generalized_expander/paper/figures/requested_16_32_64/"
    "acm_baton_comparisons/full_moe_baton_normalized_breakdown.csv"
)

SEED = 0xDEADBEEF
DESIGNS = ("switch", "expander_weighted", "expander_naive", "direct", "weighted")


def invoke(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    environment = os.environ.copy()
    environment["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex_pycache"
    subprocess.run(command, cwd=REPO, env=environment, check=True)


def copy_tree(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(source)
    if source.resolve() == destination.resolve():
        return
    shutil.copytree(source, destination, dirs_exist_ok=True)


def copy_file(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copy2(source, destination)


def seed_unaffected_rows(source: Path, destination: Path) -> None:
    """Copy only weight-independent rows into a fresh result store."""
    if destination.is_file():
        return
    excluded = {
        "expander_weighted_tree_uniform_train",
        "topology_optimized_weighted_routing",
    }
    rows = [
        row for row in csv.DictReader(source.open(encoding="utf-8"))
        if row["design"] not in excluded
    ]
    for row in rows:
        for field in (
            "weight_training_tokens_per_rank",
            "weight_training_monte_carlo_samples",
            "training_tokens_per_rank",
            "training_monte_carlo_samples",
            "link_costs_file",
            "training_distribution",
            "routing_policy",
        ):
            row[field] = ""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def common(output: Path) -> list[str]:
    return [
        str(PYTHON), str(RUNNER),
        "--output-dir", str(output),
        "--nodes", "16",
        "--phase", "both",
        "--experts-compute", "sized",
        "--intermediate-size", "2048",
        "--tokens-per-rank", "5120",
        "--top-k", "8",
        "--seeds", hex(SEED),
        "--cleanup-traces",
    ]


def run_designs(
    base: list[str], graph_source: Path, force: bool,
    designs: Iterable[str] = DESIGNS,
) -> None:
    for design in designs:
        command = [*base, "--designs", design]
        if design in ("direct", "weighted"):
            command.extend(("--reuse-optimized-graphs-from", str(graph_source)))
        if force:
            command.append("--force")
        invoke(command)


def run_synthetic(force: bool) -> None:
    output = OUTPUT / "synthetic"
    seed_unaffected_rows(SAVED / "synthetic/results.csv", output / "results.csv")
    points = json.loads((STUDY / "summary.json").read_text(encoding="utf-8"))["points"]
    alphas = ",".join(f"{float(point['alpha']):.12g}" for point in points)
    base = [
        *common(output),
        "--skew-mode", "correlated_zipf_mandelbrot",
        "--skew-exponents", alphas,
        "--zipf-offset", "16",
        "--zipf-global-mixture", "0.85",
        "--zipf-head-plateau", "4",
        "--zipf-global-rank-seed", "0xC011AB1E",
        "--zipf-local-rank-seed", "0x0010CA1",
        "--endpoint-placement-seed", "0xC0FFEE",
        "--distribution-grouping", "runtime",
        "--weight-training-tokens-per-rank", "1000",
        "--weight-training-monte-carlo-samples", "1",
        "--weight-training-seed", "0x0BADF00D",
        "--weight-training-iterations", "3",
        "--weight-training-maximum-refinements", "1",
        "--weighted-staged-path-policy", "source_local_weighted_edge_balance_lookahead",
        "--baseline-link-costs-file", str(BASELINE_MC1_WEIGHT),
    ]
    run_designs(base, SYNTHETIC_GRAPHS, force, designs=("expander_weighted", "weighted"))


def prepare_dsv3(output: Path) -> None:
    frozen = SAVED / "dsv3"
    copy_file(
        frozen / "graphs/optimized8_s0_seeddeadbeef.json",
        output / "graphs/optimized8_s0_seeddeadbeef.json",
    )


def seed_dsv3_reference_rows(output: Path) -> None:
    """Preserve the exact three-seed means used by the existing paper figure."""
    reference = {
        row["system"]: row
        for row in csv.DictReader(FULL_MOE_REFERENCE.open(encoding="utf-8"))
        if int(row["size"]) == 16 and int(row["top_k"]) == 8
    }
    mapping = {
        "switch": "shared_switch",
        "baton": "expander_weighted_tree_uniform_train",
        "direct": "expander_naive_routing",
    }
    results_path = output / "results.csv"
    rows: dict[tuple[float, int, str], dict[str, str]] = {}
    if results_path.is_file():
        for row in csv.DictReader(results_path.open(encoding="utf-8")):
            rows[(float(row["skew_exponent"]), int(row["seed"]), row["design"])] = row
    for system, design in mapping.items():
        source = reference[system]
        row = {
            "nodes": "16",
            "skew_exponent": "0",
            "seed": str(SEED),
            "seed_hex": f"0x{SEED:08x}",
            "design": design,
            "wall_time_ms": source["full_wall_time_ms"],
            "phase": "both",
            "experts_compute": "sized",
            "intermediate_size": "2048",
            "engine": "astra_sim",
            "aggregation": "three_seed_mean",
            "source": str(FULL_MOE_REFERENCE.relative_to(REPO)),
        }
        if design == "expander_weighted_tree_uniform_train":
            row.update({
                "weight_training_tokens_per_rank": "1000",
                "weight_training_monte_carlo_samples": "1",
                "link_costs_file": str(BASELINE_MC1_WEIGHT.relative_to(REPO)),
                "training_distribution": "uniform",
                "routing_policy": "source_local_weighted_edge_balance_lookahead",
            })
        rows[(0.0, SEED, design)] = row
    materialized = [rows[key] for key in sorted(rows)]
    fields: list[str] = []
    for row in materialized:
        fields.extend(field for field in row if field not in fields)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)


def run_dsv3(force: bool) -> None:
    output = OUTPUT / "dsv3"
    prepare_dsv3(output)
    seed_unaffected_rows(SAVED / "dsv3/results.csv", output / "results.csv")
    # These are the exact full-MoE values already used in the paper. The BATON
    # row was produced with the canonical V5.5 MC1 x T1000 table, so it must not
    # be replaced by a new single-seed run.
    seed_dsv3_reference_rows(output)
    base = [
        *common(output),
        "--skew-mode", "zipf_mandelbrot",
        "--skew-exponents", "0",
        "--zipf-offset", "16",
        "--endpoint-placement-seed", "0xC0FFEE",
        "--distribution-grouping", "evaluation",
        "--weight-training-tokens-per-rank", "1000",
        "--weight-training-monte-carlo-samples", "1",
        "--weight-training-seed", "0x0BADF00D",
        "--weight-training-iterations", "3",
        "--weight-training-maximum-refinements", "1",
        "--weighted-staged-path-policy", "source_local_weighted_edge_balance_lookahead",
        "--baseline-link-costs-file", str(BASELINE_MC1_WEIGHT),
    ]
    run_designs(base, output, force, designs=("weighted",))


def run_qwen3(force: bool) -> None:
    output = OUTPUT / "qwen3"
    frozen = SAVED / "qwen3"
    seed_unaffected_rows(frozen / "results.csv", output / "results.csv")
    copy_file(frozen / "inputs/reduction.json", output / "inputs/reduction.json")
    seed_name = f"seed{SEED:08x}"
    copy_tree(frozen / "inputs" / seed_name, output / "inputs" / seed_name)
    copy_tree(frozen / seed_name / "topologies", output / seed_name / "topologies")
    command = [
        str(PYTHON), str(QWEN_RUNNER),
        "--input", str(QWEN_INPUT),
        "--output-dir", str(output),
        "--seeds", hex(SEED),
        "--phase", "both",
        "--experts-compute", "sized",
        "--intermediate-size", "2048",
        "--baseline-link-costs-file", str(BASELINE_MC1_WEIGHT),
    ]
    if force:
        command.append("--force")
    invoke(command)


def write_combined_results() -> Path:
    rows: list[dict[str, str]] = []
    sources: Iterable[tuple[str, Path]] = (
        ("synthetic", OUTPUT / "synthetic/results.csv"),
        ("DSv3", OUTPUT / "dsv3/results.csv"),
        ("Qwen3", OUTPUT / "qwen3/results.csv"),
    )
    for workload, path in sources:
        for row in csv.DictReader(path.open(encoding="utf-8")):
            if row["design"] not in {
                "expander_weighted_tree_uniform_train",
                "topology_optimized_weighted_routing",
            }:
                for field in (
                    "weight_training_tokens_per_rank",
                    "weight_training_monte_carlo_samples",
                    "training_tokens_per_rank",
                    "training_monte_carlo_samples",
                    "link_costs_file",
                    "training_distribution",
                    "routing_policy",
                ):
                    row[field] = ""
            rows.append({"workload_group": workload, **row})
    fields: list[str] = []
    for row in rows:
        fields.extend(field for field in row if field not in fields)
    destination = OUTPUT / "results.csv"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("all", "synthetic", "dsv3", "qwen3", "collect"),
        default="all",
    )
    parser.add_argument(
        "--study-root", type=Path, default=DEFAULT_STUDY,
        help="frozen calibration, dispatch weights, and optimized-graph store",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        help="separate checkpoint directory; defaults to STUDY/full_moe_mc1_t1000",
    )
    parser.add_argument(
        "--qwen-input", type=Path, default=QWEN_INPUT,
        help="original Qwen3 128x128 matrix (required only for the qwen3 stage)",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    global STUDY, SAVED, OUTPUT, SYNTHETIC_GRAPHS, QWEN_INPUT
    args = parse_args()
    STUDY = args.study_root.resolve()
    SAVED = STUDY / "full_moe_mc1_t1000"
    OUTPUT = (args.output_dir or (STUDY / "full_moe_mc1_t1000")).resolve()
    SYNTHETIC_GRAPHS = STUDY / "evaluation/analytical"
    QWEN_INPUT = args.qwen_input.resolve()
    try:
        OUTPUT.relative_to(REPO)
    except ValueError as error:
        raise SystemExit("--output-dir must be inside the repository") from error
    if args.stage in ("all", "qwen3") and not QWEN_INPUT.is_file():
        raise SystemExit(f"Qwen3 input matrix does not exist: {QWEN_INPUT}")
    if not BASELINE_MC1_WEIGHT.is_file():
        raise SystemExit(f"canonical MC1 x 1,000 weight is missing: {BASELINE_MC1_WEIGHT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "synthetic"):
        run_synthetic(args.force)
    if args.stage in ("all", "dsv3"):
        run_dsv3(args.force)
    if args.stage in ("all", "qwen3"):
        run_qwen3(args.force)
    if args.stage in ("all", "collect"):
        print(write_combined_results())


if __name__ == "__main__":
    main()
