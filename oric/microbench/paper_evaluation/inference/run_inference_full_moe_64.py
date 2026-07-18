#!/usr/bin/env python3
"""Run the 64-GPU degree-8 full-MoE inference matrix.

The experiment reuses the canonical V5.5 MC1 x 1,000 uniform-trained degree-8
link-cost tables. It never trains or modifies weights. Token-count cases run
in parallel; the shared runner remains resumable at every seed/top-k/policy row.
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
from typing import Any


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
RUNNER = HERE.parent / "run_moe_ep_routing_policy_evaluation.py"
DEFAULT_WEIGHTS = (
    REPO / "oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected"
)
DEFAULT_OUTPUT = HERE / "output/inference_full_moe_64_degree8"
TOKENS = (64, 128, 256)
TOP_K = (8, 10, 12)
SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
DEFAULT_CATEGORIES = (
    "switch",
    "expander_no_opt",
    "expander_weighted_tree_load_balancer",
)


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip(), 0) for item in value.split(",") if item.strip())


def command(args: argparse.Namespace, tokens: int) -> list[str]:
    result = [
        str(PYTHON), str(RUNNER),
        "--mode", "astra",
        "--tokens-per-rank", str(tokens),
        "--top-k", *(str(value) for value in args.top_k),
        "--seeds", *(hex(value) for value in args.seeds),
        "--categories", *args.categories,
        "--phase", "both",
        "--experts-compute", "sized",
        "--intermediate-size", "2048",
        "--packet-size-kib", "14",
        "--traffic", "file",
        "--weights-dir", str(args.weights_dir),
        "--output-dir", str(args.output_dir / f"T{tokens}"),
    ]
    if args.dry_run:
        result.append("--dry-run")
    return result


def run_one(args: argparse.Namespace, tokens: int) -> dict[str, Any]:
    output = args.output_dir / f"T{tokens}"
    output.mkdir(parents=True, exist_ok=True)
    log = output / ("driver_dry_run.log" if args.dry_run else "driver.log")
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            command(args, tokens),
            cwd=REPO,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        raise RuntimeError(f"T={tokens} failed; see {log}")
    return {
        "tokens_per_gpu": tokens,
        "process_seconds": time.monotonic() - started,
        "log": str(log.relative_to(REPO)),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        if fields:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def collect(args: argparse.Namespace, timings: list[dict[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    for tokens in args.tokens:
        path = args.output_dir / f"T{tokens}" / "results.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        for result in payload["results"].values():
            if result["engine"] == "astra":
                rows.append({"size": 64, "tokens_per_gpu": tokens, **result})
    rows.sort(key=lambda row: (row["top_k"], row["seed"], row["category"]))
    write_csv(args.output_dir / "raw_results.csv", rows)

    groups: dict[tuple[int, int, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (int(row["tokens_per_gpu"]), int(row["top_k"]), row["category"])
        groups.setdefault(key, []).append(row)
    summary: list[dict[str, Any]] = []
    for (tokens, top_k, category), group in sorted(groups.items()):
        wall = [float(row["wall_time_ms"]) for row in group]
        ratio = [
            float(row["time_ratio_vs_switch"])
            for row in group
            if row.get("time_ratio_vs_switch") is not None
        ]
        summary.append({
            "engine": "astra",
            "size": 64,
            "tokens_per_gpu": tokens,
            "phase": "both",
            "top_k": top_k,
            "category": category,
            "samples": len(group),
            "wall_time_ms_mean": statistics.fmean(wall),
            "wall_time_ms_population_stdev": statistics.pstdev(wall),
            "time_ratio_vs_switch_mean": (
                statistics.fmean(ratio) if ratio else None
            ),
            "time_ratio_vs_switch_population_stdev": (
                statistics.pstdev(ratio) if ratio else None
            ),
        })
    write_csv(args.output_dir / "summary.csv", summary)
    write_csv(args.output_dir / "driver_timings.csv", timings)
    config = {
        "size": 64,
        "degree": 8,
        "tokens_per_gpu": list(args.tokens),
        "top_k": list(args.top_k),
        "evaluation_seeds": list(args.seeds),
        "phase": "both",
        "experts_per_gpu": 4,
        "traffic": "file",
        "packet_size_kib": 14,
        "categories": list(args.categories),
        "weights_dir": str(args.weights_dir.relative_to(REPO)),
        "weight_training": "reused; no training performed",
    }
    (args.output_dir / "configuration.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=parse_ints, default=TOKENS)
    parser.add_argument("--top-k", type=parse_ints, default=TOP_K)
    parser.add_argument("--seeds", type=parse_ints, default=SEEDS)
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=DEFAULT_CATEGORIES,
        default=list(DEFAULT_CATEGORIES),
    )
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.weights_dir = args.weights_dir.resolve()
    if set(args.tokens) - set(TOKENS):
        parser.error("supported token counts are 64, 128, and 256")
    if set(args.top_k) - set(TOP_K):
        parser.error("supported top-k values are 8, 10, and 12")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    for path in (PYTHON, RUNNER, args.weights_dir):
        if not path.exists():
            parser.error(f"required artifact missing: {path}")
    return args


def main() -> int:
    args = parse_args()
    timings: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_one, args, tokens): tokens for tokens in args.tokens}
        for future in as_completed(futures):
            row = future.result()
            timings.append(row)
            print(
                f"T={row['tokens_per_gpu']} completed in "
                f"{row['process_seconds']:.1f}s",
                flush=True,
            )
    if not args.dry_run:
        collect(args, timings)
        print(args.output_dir / "summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
