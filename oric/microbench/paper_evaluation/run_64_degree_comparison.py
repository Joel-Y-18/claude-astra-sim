#!/usr/bin/env python3
"""Run the 64-node degree-8/degree-16 supplied-weight comparison.

This driver never trains weights. It evaluates the canonical V5.5 uniform
MC1 x 1,000 tables on held-out file traffic. The shared Switch is run once;
each requested expander degree is then evaluated with its matching topology,
bandwidth, and metadata-matched table. The finalized figure gate is
``reproducibility2/degree_comparison/reproduce.sh``.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
CASE_RUNNER = HERE / "run_moe_ep_routing_policy_evaluation.py"
GENERALIZED = REPO / "oric/microbench/generalized_expander"
ROUTES = {
    8: GENERALIZED
    / "generated/optimized_64n_8d_swaps50000_seed20260626"
    / "optimized_64n_8d_swaps50000_seed20260626_routes.json",
    16: GENERALIZED
    / "generated/optimized_64n_16d_swaps50000_seed20260626"
    / "optimized_64n_16d_swaps50000_seed20260626_routes.json",
}
NETWORK_16 = GENERALIZED / "configs/network/1D_64npus_expander_edges_6_25_GBps.yml"
DEFAULT_WEIGHTS = GENERALIZED / "weights/v5_5_mc1_t1000/selected"
DEFAULT_OUTPUT = HERE / "output/64_degree_comparison_mc1_t1000"
TOP_K = (8, 10, 12)
WEIGHTED = "expander_weighted_tree_load_balancer"
BASELINES = ("expander_no_opt", "expander_bw_tax_only")


def run(command: list[str], *, dry_run: bool = False) -> None:
    print("+ " + " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=REPO, check=True)


def common(args: argparse.Namespace) -> list[str]:
    return [
        str(PYTHON), str(CASE_RUNNER),
        "--mode", args.mode,
        "--tokens-per-rank", "5120",
        "--top-k", *(str(value) for value in args.top_k),
        "--phase", "dispatch",
        "--packet-size-kib", "1000",
        "--traffic", "file",
    ]


def run_switch(args: argparse.Namespace) -> None:
    run([
        *common(args),
        "--seeds", *(hex(seed) for seed in args.switch_seeds),
        "--categories", "switch",
        "--routes-file", str(ROUTES[8]),
        "--output-dir", str(args.output_dir / "switch"),
    ], dry_run=args.dry_run)


def run_degree(args: argparse.Namespace, degree: int) -> None:
    categories = [WEIGHTED]
    if args.include_baselines:
        categories = [*BASELINES, *categories]
    command = [
        *common(args),
        "--seeds", hex(args.expander_seed),
        "--categories", *categories,
        "--routes-file", str(ROUTES[degree]),
        "--weights-dir", str(args.weights_dir),
        "--output-dir", str(args.output_dir / f"degree{degree}"),
    ]
    if degree == 16:
        command.extend(("--expander-network-config", str(NETWORK_16)))
    run(command, dry_run=args.dry_run)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fast", "astra", "all"), default="all")
    parser.add_argument("--degrees", nargs="+", type=int, choices=(8, 16), default=(8, 16))
    parser.add_argument("--top-k", nargs="+", type=int, choices=TOP_K, default=TOP_K)
    parser.add_argument("--expander-seed", type=lambda value: int(value, 0), default=0xDEADBEEF)
    parser.add_argument(
        "--switch-seeds", nargs="+", type=lambda value: int(value, 0),
        default=(0xDEADBEEF, 0xCAFEBABE, 0x12345678),
    )
    parser.add_argument(
        "--weights-dir", type=Path, default=DEFAULT_WEIGHTS,
        help="supplied V5.5 metadata-matched tables; no training fallback",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--include-baselines", action="store_true",
        help="also run weight-independent Min-Hop and Bandwidth-Tax policies",
    )
    args = parser.parse_args()
    args.degrees = tuple(args.degrees)
    args.top_k = tuple(args.top_k)
    args.switch_seeds = tuple(args.switch_seeds)
    args.weights_dir = args.weights_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    for path in (PYTHON, CASE_RUNNER, args.weights_dir, *(ROUTES[d] for d in args.degrees)):
        if not path.exists():
            parser.error(f"missing required path: {path}")
    if 16 in args.degrees and not NETWORK_16.exists():
        parser.error(f"missing required path: {NETWORK_16}")
    return args


def main() -> None:
    args = parse_args()
    run_switch(args)
    for degree in args.degrees:
        run_degree(args, degree)


if __name__ == "__main__":
    main()
