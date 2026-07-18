#!/usr/bin/env python3
"""Rerun the 16/32-GPU inference matrix with canonical V5.5 weights.

This driver never trains weights. It reuses the canonical uniform-trained
MC1 x 1,000 tables and evaluates held-out file-traffic batches at k=8/10/12.
Independent cases run concurrently while each case remains resumable.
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
REPO = HERE.parents[3]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
PAPER_EVAL = HERE.parent
RUNNERS = {
    16: PAPER_EVAL / "run_16_case.py",
    32: PAPER_EVAL / "run_32_case.py",
}
DEFAULT_WEIGHTS = (
    REPO / "oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected"
)
DEFAULT_OUTPUT = HERE / "output/inference_weighted_tree_16_32"
SIZES = (16, 32)
TOKENS = (64, 128, 256)
TOP_K = (8, 10, 12)
SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
DEFAULT_PHASES = ("dispatch", "both")
DEFAULT_CATEGORIES = (
    "switch",
    "expander_no_opt",
    "expander_bw_tax_only",
    "expander_weighted_tree_load_balancer",
)


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip(), 0) for item in value.split(",") if item.strip())


def case_dir(output: Path, size: int, tokens: int, phase: str) -> Path:
    return output / f"size{size}" / f"T{tokens}" / phase


def command_for(
    args: argparse.Namespace,
    *,
    size: int,
    tokens: int,
    phase: str,
    mode: str,
) -> list[str]:
    return [
        str(PYTHON),
        str(RUNNERS[size]),
        "--mode", mode,
        "--tokens-per-rank", str(tokens),
        "--top-k", *(str(value) for value in args.top_k),
        "--seeds", *(hex(value) for value in args.seeds),
        "--categories", *args.categories,
        "--phase", phase,
        "--experts-compute", "sized",
        "--intermediate-size", "2048",
        "--packet-size-kib", "14",
        "--traffic", "file",
        "--weights-dir", str(args.weights_dir),
        "--output-dir", str(case_dir(args.output_dir, size, tokens, phase)),
    ]


def run_one(task: tuple[str, int, int, str, list[str], Path]) -> dict[str, Any]:
    stage, size, tokens, phase, command, output = task
    output.mkdir(parents=True, exist_ok=True)
    log = output / f"driver_{stage}.log"
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            command,
            cwd=REPO,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.monotonic() - started
    if result.returncode:
        raise RuntimeError(
            f"{stage} failed for size={size}, T={tokens}, phase={phase}; see {log}"
        )
    return {
        "stage": stage,
        "size": size,
        "tokens_per_gpu": tokens,
        "phase": phase,
        "process_seconds": elapsed,
        "log": str(log.relative_to(REPO)),
    }


def run_parallel(
    args: argparse.Namespace,
    tasks: list[tuple[str, int, int, str, list[str], Path]],
) -> list[dict[str, Any]]:
    if args.dry_run:
        for task in tasks:
            print("+ " + " ".join(task[4]))
        return []
    completed: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_one, task): task for task in tasks}
        for future in as_completed(futures):
            row = future.result()
            completed.append(row)
            print(
                f"[{row['stage']}] size={row['size']} T={row['tokens_per_gpu']} "
                f"phase={row['phase']} completed in {row['process_seconds']:.1f}s",
                flush=True,
            )
    return completed


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    materialized = list(rows)
    fields: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(materialized)


def collect(args: argparse.Namespace, timings: list[dict[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    for size in args.sizes:
        for tokens in args.tokens:
            for phase in args.phases:
                path = case_dir(args.output_dir, size, tokens, phase) / "results.json"
                if not path.exists():
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
                for result in payload.get("results", {}).values():
                    rows.append({
                        "size": size,
                        "tokens_per_gpu": tokens,
                        "phase": phase,
                        **result,
                    })
    rows.sort(key=lambda row: (
        row["engine"], row["size"], row["tokens_per_gpu"], row["phase"],
        row["top_k"], row["seed"], row["category"],
    ))
    write_csv(args.output_dir / "raw_results.csv", rows)

    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["engine"], row["size"], row["tokens_per_gpu"], row["phase"],
            row["top_k"], row["category"],
        )
        groups.setdefault(key, []).append(row)
    summary: list[dict[str, Any]] = []
    metric_names = {
        "fast": ("bandwidth_tax_vs_switch", "maximum_over_average_entry"),
        "astra": ("wall_time_ms", "time_ratio_vs_switch"),
    }
    for key, group in sorted(groups.items()):
        engine, size, tokens, phase, top_k, category = key
        item: dict[str, Any] = {
            "engine": engine,
            "size": size,
            "tokens_per_gpu": tokens,
            "phase": phase,
            "top_k": top_k,
            "category": category,
            "samples": len(group),
        }
        for metric in metric_names[engine]:
            values = [float(row[metric]) for row in group if row.get(metric) is not None]
            if values:
                item[f"{metric}_mean"] = statistics.fmean(values)
                item[f"{metric}_population_stdev"] = statistics.pstdev(values)
        summary.append(item)
    write_csv(args.output_dir / "summary.csv", summary)
    if timings:
        previous: list[dict[str, Any]] = []
        timing_path = args.output_dir / "driver_timings.csv"
        if timing_path.exists():
            previous = list(csv.DictReader(timing_path.open(encoding="utf-8")))
        keyed = {
            (row["stage"], str(row["size"]), str(row["tokens_per_gpu"]), row["phase"]): row
            for row in [*previous, *timings]
        }
        write_csv(timing_path, keyed.values())

    config = {
        "sizes": list(args.sizes),
        "tokens_per_gpu": list(args.tokens),
        "top_k": list(args.top_k),
        "evaluation_seeds": list(args.seeds),
        "phases": list(args.phases),
        "traffic": "file",
        "packet_size_kib": 14,
        "weights_dir": str(args.weights_dir.relative_to(REPO)),
        "weight_training": "reused; no training performed",
        "experts_per_gpu": 4,
        "categories": list(args.categories),
    }
    (args.output_dir / "configuration.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fast", "astra", "all"), default="all")
    parser.add_argument("--sizes", type=parse_ints, default=SIZES)
    parser.add_argument("--tokens", type=parse_ints, default=TOKENS)
    parser.add_argument("--top-k", type=parse_ints, default=TOP_K)
    parser.add_argument("--seeds", type=parse_ints, default=SEEDS)
    parser.add_argument(
        "--phases", nargs="+", choices=DEFAULT_PHASES,
        default=list(DEFAULT_PHASES),
    )
    parser.add_argument(
        "--categories", nargs="+", choices=DEFAULT_CATEGORIES,
        default=list(DEFAULT_CATEGORIES),
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.weights_dir = args.weights_dir.resolve()
    args.phases = tuple(args.phases)
    args.categories = tuple(args.categories)
    if set(args.sizes) - set(SIZES):
        parser.error("this inference rerun supports only sizes 16 and 32")
    if set(args.top_k) - set(TOP_K):
        parser.error("this inference rerun supports only top-k 8, 10, and 12")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    for path in (*RUNNERS.values(), args.weights_dir, PYTHON):
        if not path.exists():
            parser.error(f"required artifact missing: {path}")
    return args


def main() -> int:
    args = parse_args()
    timings: list[dict[str, Any]] = []
    if args.stage in ("fast", "all"):
        tasks = []
        for size in args.sizes:
            for tokens in args.tokens:
                output = case_dir(args.output_dir, size, tokens, "dispatch")
                tasks.append((
                    "fast", size, tokens, "dispatch",
                    command_for(
                        args, size=size, tokens=tokens, phase="dispatch", mode="fast"
                    ),
                    output,
                ))
        fast_timings = run_parallel(args, tasks)
        timings.extend(fast_timings)
        collect(args, fast_timings)
    if args.stage in ("astra", "all"):
        tasks = []
        for size in args.sizes:
            for tokens in args.tokens:
                for phase in args.phases:
                    output = case_dir(args.output_dir, size, tokens, phase)
                    tasks.append((
                        "astra", size, tokens, phase,
                        command_for(
                            args, size=size, tokens=tokens, phase=phase, mode="astra"
                        ),
                        output,
                    ))
        astra_timings = run_parallel(args, tasks)
        timings.extend(astra_timings)
        collect(args, astra_timings)
    if not args.dry_run:
        print(args.output_dir / "summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
