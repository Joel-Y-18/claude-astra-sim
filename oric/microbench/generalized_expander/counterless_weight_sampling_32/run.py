#!/usr/bin/env python3
"""Run the 32-GPU counter-free weighted-sampling experiment."""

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
RUNNER = REPO / "oric/microbench/paper_evaluation/run_32_case.py"
WEIGHTS = (
    REPO
    / "oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected"
)
WEIGHT_FILE = (
    WEIGHTS
    / "baton_v5_5_32d8_K8_uniform_mc1_T1000_seed0badf00d.json"
)
DEFAULT_OUTPUT = HERE / "output"
DEFAULT_RESULTS = HERE / "results"

TRAFFIC = ("file", "uniform")
SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
CATEGORIES = (
    "switch",
    "expander_weighted_tree_load_balancer",
    "expander_weighted_tree_stateless_sampling",
)
CATEGORY_LABEL = {
    "switch": "Switch",
    "expander_weighted_tree_load_balancer": "BATON With Counters",
    "expander_weighted_tree_stateless_sampling": (
        "BATON Weights, Statistical Sampling Without Counters"
    ),
}


def display(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def command(args: argparse.Namespace, traffic: str) -> list[str]:
    result = [
        str(PYTHON),
        str(RUNNER),
        "--mode", "all",
        "--top-k", "8",
        "--seeds", *(hex(seed) for seed in SEEDS),
        "--tokens-per-rank", "5120",
        "--traffic", traffic,
        "--categories", *CATEGORIES,
        "--weights-dir", str(WEIGHTS),
        "--phase", "both",
        "--experts-compute", "sized",
        "--intermediate-size", "2048",
        "--packet-size-kib", "1000",
        "--output-dir", str(args.output_dir / traffic),
    ]
    if args.force:
        result.append("--force")
    return result


def run_traffic(args: argparse.Namespace, traffic: str) -> dict[str, Any]:
    destination = args.output_dir / traffic
    destination.mkdir(parents=True, exist_ok=True)
    log = destination / "driver.log"
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command(args, traffic),
            cwd=REPO,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.monotonic() - started
    if completed.returncode:
        raise RuntimeError(f"{traffic} failed; see {display(log)}")
    return {
        "traffic": traffic,
        "process_seconds": elapsed,
        "log": display(log),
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
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(materialized)


def collect(args: argparse.Namespace, timings: list[dict[str, Any]]) -> None:
    rows: list[dict[str, Any]] = []
    for traffic in TRAFFIC:
        path = args.output_dir / traffic / "results.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload.get("results", {}).values():
            if row["category"] not in CATEGORIES:
                continue
            rows.append(
                {
                    "traffic": traffic,
                    "category_label": CATEGORY_LABEL[row["category"]],
                    **row,
                }
            )
    rows.sort(
        key=lambda row: (
            TRAFFIC.index(row["traffic"]),
            row["engine"],
            CATEGORIES.index(row["category"]),
            int(row["seed"]),
        )
    )

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["traffic"], row["category"]), []).append(row)
    summary: list[dict[str, Any]] = []
    for traffic in TRAFFIC:
        for category in CATEGORIES:
            group = grouped[(traffic, category)]
            astra = [row for row in group if row["engine"] == "astra"]
            fast = [row for row in group if row["engine"] == "fast"]
            item: dict[str, Any] = {
                "traffic": traffic,
                "category": category,
                "category_label": CATEGORY_LABEL[category],
                "astra_samples": len(astra),
                "fast_samples": len(fast),
            }
            for name, source_rows, field in (
                ("wall_time_ms", astra, "wall_time_ms"),
                ("time_ratio_vs_switch", astra, "time_ratio_vs_switch"),
                ("bandwidth_tax_vs_switch", fast, "bandwidth_tax_vs_switch"),
                ("maximum_over_average_link", fast, "maximum_over_average_entry"),
            ):
                values = [
                    float(row[field])
                    for row in source_rows
                    if row.get(field) is not None
                ]
                if values:
                    item[f"{name}_mean"] = statistics.fmean(values)
                    item[f"{name}_population_stdev"] = statistics.pstdev(values)
            summary.append(item)

    configuration = {
        "ep_size": 32,
        "degree": 8,
        "num_experts": 128,
        "experts_per_gpu": 4,
        "tokens_per_gpu": 5120,
        "top_k": 8,
        "traffic": list(TRAFFIC),
        "seeds": list(SEEDS),
        "phase": "both",
        "experts_compute": "sized",
        "hidden_size": 7168,
        "intermediate_size": 2048,
        "packet_size_kib": 1000,
        "categories": list(CATEGORIES),
        "weights": display(WEIGHT_FILE),
        "weight_training": "reused without retraining; uniform MC1 T1000",
        "counter_policy_score": "(source_local_edge_counter + 1) * link_cost",
        "stateless_policy": (
            "preserve distance-reduction lookahead; sample tied actions with "
            "probability proportional to inverse saved directed-link/path cost"
        ),
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.results_dir / "raw_results.csv", rows)
    write_csv(args.results_dir / "summary.csv", summary)
    if timings:
        write_csv(args.results_dir / "driver_timings.csv", timings)
    (args.results_dir / "configuration.json").write_text(
        json.dumps(configuration, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.results_dir = args.results_dir.resolve()
    if not RUNNER.exists() or not WEIGHT_FILE.exists():
        parser.error("runner or canonical MC1 x 1000 weight is missing")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    return args


def main() -> int:
    args = parse_args()
    if args.dry_run:
        for traffic in TRAFFIC:
            print("+ " + " ".join(command(args, traffic)))
        return 0
    timings: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(args.jobs, len(TRAFFIC))) as pool:
        futures = {
            pool.submit(run_traffic, args, traffic): traffic for traffic in TRAFFIC
        }
        for future in as_completed(futures):
            row = future.result()
            timings.append(row)
            print(
                f"{row['traffic']} completed in {row['process_seconds']:.1f}s",
                flush=True,
            )
    collect(args, timings)
    print(args.results_dir / "summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
