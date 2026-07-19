#!/usr/bin/env python3
"""Run current full-forward training cases without touching dispatch results.

The driver evaluates switch, no optimization, relaying-only, and the fully
optimized weighted tree for 16/32/64-GPU degree-8 expanders. It reuses the
canonical uniform-trained weights and writes to a dedicated output tree.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
RUNNERS = {
    16: HERE / "run_16_case.py",
    32: HERE / "run_32_case.py",
    64: HERE / "run_moe_ep_routing_policy_evaluation.py",
}
DEFAULT_WEIGHTS = (
    REPO / "oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected"
)
DEFAULT_OUTPUT = HERE / "output/training_full_forward_16_32_64_degree8"
DEFAULT_ARTIFACTS = HERE / "artifacts/training_full_forward_16_32_64_degree8"
SIZES = (16, 32, 64)
TOP_K = (8, 10, 12)
SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
TOKENS_PER_GPU = 5120
NO_OPT_EXTRAPOLATION_TOKENS = 2000
NO_OPT_EXTRAPOLATION_FACTOR = 2.5
CATEGORIES = (
    "switch",
    "expander_no_opt",
    "expander_bw_tax_only",
    "expander_weighted_tree_load_balancer",
)


def weights_dir(args: argparse.Namespace, size: int) -> Path:
    """Return the shared metadata-matched weight root."""
    return args.weights_dir


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip(), 0) for item in value.split(",") if item.strip())


def case_dir(root: Path, size: int) -> Path:
    return root / f"size{size}"


def command(args: argparse.Namespace, size: int) -> list[str]:
    return [
        str(PYTHON), str(RUNNERS[size]),
        "--mode", "astra",
        "--tokens-per-rank", str(TOKENS_PER_GPU),
        "--top-k", *(str(value) for value in args.top_k),
        "--seeds", *(hex(value) for value in args.seeds),
        "--categories", *CATEGORIES,
        "--phase", "both",
        "--experts-compute", "sized",
        "--intermediate-size", "2048",
        "--packet-size-kib", "1000",
        "--traffic", "file",
        "--weights-dir", str(weights_dir(args, size)),
        "--output-dir", str(case_dir(args.output_dir, size)),
    ]


def command_64_special(
    args: argparse.Namespace, *, variant_group: str
) -> list[str]:
    if variant_group == "switch":
        seeds = args.seeds
        categories = ("switch",)
        skips: tuple[str, ...] = ()
        output = args.output_dir / "size64_switch"
        tokens_per_rank = TOKENS_PER_GPU
        top_k = args.top_k
    elif variant_group == "expanders":
        seeds = (0xDEADBEEF,)
        categories = CATEGORIES[1:]
        skips = (
            "10:expander_no_opt",
            "12:expander_no_opt",
        )
        output = args.output_dir / "size64_expanders"
        tokens_per_rank = TOKENS_PER_GPU
        top_k = args.top_k
    elif variant_group in ("noopt_extrap_k10", "noopt_extrap_k12"):
        value = int(variant_group.rsplit("k", 1)[1])
        seeds = (0xDEADBEEF,)
        categories = ("expander_no_opt",)
        skips = ()
        output = args.output_dir / (
            "size64_noopt_2000" if value == 10 else "size64_noopt_2000_k12"
        )
        tokens_per_rank = NO_OPT_EXTRAPOLATION_TOKENS
        top_k = (value,)
    else:
        raise ValueError(f"unknown 64-GPU variant group: {variant_group}")
    result = [
        str(PYTHON), str(RUNNERS[64]),
        "--mode", "astra",
        "--tokens-per-rank", str(tokens_per_rank),
        "--top-k", *(str(value) for value in top_k),
        "--seeds", *(hex(value) for value in seeds),
        "--categories", *categories,
        "--phase", "both",
        "--experts-compute", "sized",
        "--intermediate-size", "2048",
        "--packet-size-kib", "1000",
        "--traffic", "file",
        "--output-dir", str(output),
    ]
    if variant_group in ("switch", "expanders"):
        result.extend(("--weights-dir", str(weights_dir(args, 64))))
    for skip in skips:
        result.extend(("--skip-astra-case", skip))
    return result


def run_one(args: argparse.Namespace, size: int) -> dict[str, Any]:
    output = case_dir(args.output_dir, size)
    output.mkdir(parents=True, exist_ok=True)
    log = output / "driver.log"
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            command(args, size), cwd=REPO, stdout=handle,
            stderr=subprocess.STDOUT, check=False,
        )
    elapsed = time.monotonic() - started
    if result.returncode:
        raise RuntimeError(f"size={size} failed; see {log}")
    return {
        "size": size,
        "process_seconds": elapsed,
        "log": str(log.relative_to(REPO)),
    }


def run_64_special(args: argparse.Namespace) -> dict[str, Any]:
    output = args.output_dir / "size64"
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    groups = ["switch", "expanders"]
    groups.extend(
        f"noopt_extrap_k{top_k}" for top_k in (10, 12) if top_k in args.top_k
    )
    for group in groups:
        log = output / f"driver_{group}.log"
        with log.open("w", encoding="utf-8") as handle:
            result = subprocess.run(
                command_64_special(args, variant_group=group),
                cwd=REPO,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            raise RuntimeError(f"64-GPU {group} failed; see {log}")
    return {
        "size": 64,
        "process_seconds": time.monotonic() - started,
        "log": str(output.relative_to(REPO)),
    }


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    materialized = list(rows)
    fields: list[str] = []
    for row in materialized:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(materialized)


def collect(args: argparse.Namespace, timings: list[dict[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    for size in args.sizes:
        paths = (
            (
                args.output_dir / "size64_switch/results.json",
                args.output_dir / "size64_expanders/results.json",
                args.output_dir / "size64_noopt_2000/results.json",
                args.output_dir / "size64_noopt_2000_k12/results.json",
            )
            if size == 64
            else (case_dir(args.output_dir, size) / "results.json",)
        )
        for path in paths:
            if not path.exists():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            for result in payload.get("results", {}).values():
                row = {"size": size, **result}
                if (
                    size == 64
                    and row["category"] == "expander_no_opt"
                    and int(row["top_k"]) in (10, 12)
                    and "T2000" in str(row.get("trace_root", ""))
                ):
                    row["source_wall_time_ms"] = row["wall_time_ms"]
                    row["source_tokens_per_gpu"] = NO_OPT_EXTRAPOLATION_TOKENS
                    row["extrapolation_factor"] = NO_OPT_EXTRAPOLATION_FACTOR
                    row["measurement_method"] = "ASTRA T2000 x2.5 extrapolation"
                    row["wall_time_ms"] = (
                        float(row["wall_time_ms"]) * NO_OPT_EXTRAPOLATION_FACTOR
                    )
                    # The source checkpoint has no same-run switch row.
                    row["time_ratio_vs_switch"] = None
                    row["slowdown_vs_switch"] = None
                    row["slowdown_percent_vs_switch"] = None
                rows.append(row)
    switch = {
        (int(row["size"]), int(row["seed"]), int(row["top_k"])):
        float(row["wall_time_ms"])
        for row in rows
        if row["category"] == "switch"
    }
    for row in rows:
        if row["category"] == "switch" or row.get("time_ratio_vs_switch") is not None:
            continue
        reference = switch.get((int(row["size"]), int(row["seed"]), int(row["top_k"])))
        if reference is not None:
            row["time_ratio_vs_switch"] = float(row["wall_time_ms"]) / reference
            row["slowdown_vs_switch"] = row["time_ratio_vs_switch"] - 1.0
            row["slowdown_percent_vs_switch"] = 100.0 * row["slowdown_vs_switch"]
    rows.sort(key=lambda row: (
        row["size"], row["top_k"], row["seed"],
        CATEGORIES.index(row["category"]),
    ))

    grouped: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(
            (int(row["size"]), int(row["top_k"]), row["category"]), []
        ).append(row)
    summary: list[dict[str, Any]] = []
    for (size, top_k, category), group in sorted(grouped.items()):
        item: dict[str, Any] = {
            "size": size,
            "tokens_per_gpu": TOKENS_PER_GPU,
            "top_k": top_k,
            "phase": "both",
            "category": category,
            "samples": len(group),
        }
        for metric in ("wall_time_ms", "time_ratio_vs_switch"):
            values = [float(row[metric]) for row in group if row.get(metric) is not None]
            if values:
                item[f"{metric}_mean"] = statistics.fmean(values)
                item[f"{metric}_population_stdev"] = statistics.pstdev(values)
        summary.append(item)

    config = {
        "sizes": list(args.sizes),
        "degree": 8,
        "tokens_per_gpu": TOKENS_PER_GPU,
        "top_k": list(args.top_k),
        "evaluation_seeds": list(args.seeds),
        "phase": "both",
        "experts_compute": "sized",
        "intermediate_size": 2048,
        "packet_size_kib": 1000,
        "traffic": "file",
        "categories": list(CATEGORIES),
        "size64_seed_policy": "three switch seeds; one expander seed",
        "size64_no_opt_extrapolation": {
            "top_k": [10, 12],
            "source_tokens_per_gpu": NO_OPT_EXTRAPOLATION_TOKENS,
            "factor": NO_OPT_EXTRAPOLATION_FACTOR,
            "reason": "Exact T5120 k=10 exceeded the 31.3 GiB Docker limit; k=12 has a larger event graph",
        },
        "weight_training": "reused; no training performed",
        "weights": {
            str(size): str(weights_dir(args, size).relative_to(REPO))
            for size in args.sizes
        },
    }
    for destination in (args.output_dir, args.artifact_dir):
        destination.mkdir(parents=True, exist_ok=True)
        write_csv(destination / "raw_results.csv", rows)
        write_csv(destination / "summary.csv", summary)
        timing_path = destination / "driver_timings.csv"
        existing: list[dict[str, Any]] = []
        if timing_path.exists():
            existing = list(csv.DictReader(timing_path.open(encoding="utf-8")))
        timing_by_size: dict[int, dict[str, Any]] = {}
        for timing in [*existing, *timings]:
            size = int(timing["size"])
            previous = timing_by_size.get(size)
            if previous is None or float(timing["process_seconds"]) > float(
                previous["process_seconds"]
            ):
                timing_by_size[size] = timing
        write_csv(timing_path, timing_by_size.values())
        (destination / "configuration.json").write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=parse_ints, default=SIZES)
    parser.add_argument("--top-k", type=parse_ints, default=TOP_K)
    parser.add_argument("--seeds", type=parse_ints, default=SEEDS)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=(
            "shared pretrained weight root containing one metadata-matched "
            "table per (topology, top-k); defaults to canonical V5.5 MC1 x T1000"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.artifact_dir = args.artifact_dir.resolve()
    args.weights_dir = args.weights_dir.resolve()
    if set(args.sizes) - set(SIZES):
        parser.error("supported sizes are 16, 32, and 64")
    if set(args.top_k) - set(TOP_K):
        parser.error("supported top-k values are 8, 10, and 12")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    for size in args.sizes:
        for path in (RUNNERS[size], weights_dir(args, size)):
            if not path.exists():
                parser.error(f"required artifact missing: {path}")
    return args


def main() -> int:
    args = parse_args()
    if args.dry_run:
        for size in args.sizes:
            if size == 64:
                groups = ["switch", "expanders"]
                groups.extend(
                    f"noopt_extrap_k{top_k}"
                    for top_k in (10, 12)
                    if top_k in args.top_k
                )
                for group in groups:
                    print("+ " + " ".join(command_64_special(args, variant_group=group)))
            else:
                print("+ " + " ".join(command(args, size)))
        return 0
    timings: list[dict[str, Any]] = []
    smaller = tuple(size for size in args.sizes if size != 64)
    if smaller:
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(smaller))) as pool:
            futures = {pool.submit(run_one, args, size): size for size in smaller}
            for future in as_completed(futures):
                row = future.result()
                timings.append(row)
                print(
                    f"size={row['size']} completed in {row['process_seconds']:.1f}s",
                    flush=True,
                )
    # A 64-GPU exact independent-path trace can consume ~27 GiB in ASTRA.
    # Keep it isolated from the smaller cases regardless of --jobs.
    if 64 in args.sizes:
        row = run_64_special(args)
        timings.append(row)
        print(
            f"size={row['size']} completed in {row['process_seconds']:.1f}s",
            flush=True,
        )
    collect(args, timings)
    print(args.artifact_dir / "summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
