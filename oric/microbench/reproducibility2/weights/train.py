#!/usr/bin/env python3
"""Reproduce and validate canonical V5.5 BATON link-cost tables."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
TRAINER = REPO / "oric/microbench/generalized_expander/train_weighted_lookahead_costs.py"
POLICY = "source_local_weighted_edge_balance_lookahead"
TRAINING_TOKENS = 1_000
MONTE_CARLO_SAMPLES = 1
TRAINING_SEED = 0x0BADF00D
ITERATIONS = 3
LEARNING_RATE = 0.05
DEFAULT_OUTPUT = (
    REPO / "oric/microbench/generalized_expander/weights/v5_5_mc1_t1000"
)


@dataclass(frozen=True)
class Case:
    name: str
    nodes: int
    degree: int
    experts: int
    routes: str


CASES = {
    case.name: case
    for case in (
        Case(
            "16d8", 16, 8, 64,
            "oric/expander_switch_graph/"
            "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
            "routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json",
        ),
        Case(
            "32d8", 32, 8, 128,
            "oric/expander_switch_graph/"
            "expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/"
            "routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json",
        ),
        Case(
            "64d8", 64, 8, 256,
            "oric/microbench/generalized_expander/generated/"
            "optimized_64n_8d_swaps50000_seed20260626/"
            "optimized_64n_8d_swaps50000_seed20260626_routes.json",
        ),
        Case(
            "64d16", 64, 16, 256,
            "oric/microbench/generalized_expander/generated/"
            "optimized_64n_16d_swaps50000_seed20260626/"
            "optimized_64n_16d_swaps50000_seed20260626_routes.json",
        ),
    )
}
DEFAULT_CASES = ("16d8", "32d8", "64d8")


def artifact_key(payload: dict[str, Any]) -> tuple[float, float]:
    metrics = payload["best_metrics"]
    return (
        float(metrics["maximum_edge_load"]),
        float(metrics["maximum_over_average_edge_load"]),
    )


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO))
    except ValueError:
        return str(resolved)


def load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot load {path}: {error}") from error


def validate_artifact(path: Path, case: Case, top_k: int) -> dict[str, Any]:
    payload = load_json(path)
    config = payload.get("configuration", {})
    expected = {
        "ep_size": case.nodes,
        "num_experts": case.experts,
        "tokens_per_rank": TRAINING_TOKENS,
        "top_k": top_k,
        "staged_path_policy": POLICY,
        "seed": TRAINING_SEED,
        "sampling_mode": "seeded_monte_carlo_substreams",
        "monte_carlo_seed": TRAINING_SEED,
        "monte_carlo_samples": MONTE_CARLO_SAMPLES,
        "monte_carlo_sample_seeds": [TRAINING_SEED],
        "distribution": "uniform",
        "distribution_file": None,
        "routes_file": case.routes,
        "iterations": ITERATIONS,
        "learning_rate": LEARNING_RATE,
    }
    mismatches = {
        key: {"actual": config.get(key), "expected": value}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if payload.get("format") != "source_local_weighted_lookahead_link_costs_v1":
        mismatches["format"] = {
            "actual": payload.get("format"),
            "expected": "source_local_weighted_lookahead_link_costs_v1",
        }
    if payload.get("policy") != POLICY:
        mismatches["policy"] = {"actual": payload.get("policy"), "expected": POLICY}
    expected_edges = case.nodes * case.degree
    actual_edges = len(payload.get("link_costs", {}))
    if actual_edges != expected_edges:
        mismatches["directed_edge_count"] = {
            "actual": actual_edges,
            "expected": expected_edges,
        }
    if mismatches:
        raise RuntimeError(f"metadata mismatch in {path}: {mismatches}")
    if payload.get("best_iteration") not in range(ITERATIONS + 1):
        raise RuntimeError(f"invalid best_iteration in {path}")
    return payload


def stem(case: Case, top_k: int) -> str:
    return (
        f"baton_v5_5_{case.name}_K{top_k}_uniform_"
        f"mc{MONTE_CARLO_SAMPLES}_T{TRAINING_TOKENS}_seed{TRAINING_SEED:08x}"
    )


def selected_path(output_dir: Path, case: Case, top_k: int) -> Path:
    return output_dir / "selected" / f"{stem(case, top_k)}.json"


def trainer_command(case: Case, top_k: int, output: Path, initial: Path | None) -> list[str]:
    command = [
        sys.executable,
        str(TRAINER),
        "--routes-file", str(REPO / case.routes),
        "--distribution", "uniform",
        "--output", str(output),
        "--ep-size", str(case.nodes),
        "--num-experts", str(case.experts),
        "--tokens-per-rank", str(TRAINING_TOKENS),
        "--top-k", str(top_k),
        "--staged-path-policy", POLICY,
        "--seed", hex(TRAINING_SEED),
        "--monte-carlo-samples", str(MONTE_CARLO_SAMPLES),
        "--iterations", str(ITERATIONS),
        "--learning-rate", str(LEARNING_RATE),
    ]
    if initial is not None:
        command.extend(("--initial-costs-file", str(initial)))
    return command


def run_stage(
    case: Case,
    top_k: int,
    output: Path,
    initial: Path | None,
    force: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    timing_path = output.with_suffix(".timing.json")
    log_path = output.with_suffix(".log")
    reused = output.is_file() and not force
    if not reused:
        output.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.run(
                trainer_command(case, top_k, output, initial),
                cwd=REPO,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        timing = {
            "process_wall_seconds": time.perf_counter() - started,
        }
        timing_path.write_text(json.dumps(timing, indent=2, sort_keys=True) + "\n")
    payload = validate_artifact(output, case, top_k)
    timing = load_json(timing_path) if timing_path.is_file() else {
        "process_wall_seconds": None,
    }
    timing["optimizer_seconds"] = sum(
        float(point["seconds"]) for point in payload["history"]
    )
    timing["reused"] = reused
    return payload, timing


def train_one(
    output_dir: Path,
    case: Case,
    top_k: int,
    force: bool,
    maximum_continuations: int,
) -> dict[str, Any]:
    stable = selected_path(output_dir, case, top_k)
    if stable.is_file() and not force:
        selected = validate_artifact(stable, case, top_k)
        selection = selected.get("selection_provenance")
        if not isinstance(selection, dict) or not selection.get("stages"):
            raise RuntimeError(
                f"selected table lacks selection provenance: {stable}; "
                "rerun with --force"
            )
        if selection.get("maximum_continuations") != maximum_continuations:
            raise RuntimeError(
                f"selected table used maximum_continuations="
                f"{selection.get('maximum_continuations')}, requested "
                f"{maximum_continuations}; rerun with --force"
            )
        return result_row(case, top_k, stable, selected, selection["stages"])

    base = output_dir / "candidates" / f"{stem(case, top_k)}.json"
    payload, timing = run_stage(case, top_k, base, None, force)
    candidates = [(base, payload, timing)]
    previous = base
    current = payload
    for index in range(1, maximum_continuations + 1):
        if current["best_iteration"] != ITERATIONS:
            break
        continuation = base.with_name(f"{base.stem}_continue{index}x{ITERATIONS}.json")
        current, continuation_timing = run_stage(
            case, top_k, continuation, previous, force
        )
        candidates.append((continuation, current, continuation_timing))
        previous = continuation

    winning_path, selected, _ = min(candidates, key=lambda item: artifact_key(item[1]))
    stages = [
        {
            "stage": index,
            "kind": "base" if index == 0 else "continuation",
            "selected": path == winning_path,
            "best_iteration": artifact["best_iteration"],
            "maximum_edge_load": artifact["best_metrics"]["maximum_edge_load"],
            "maximum_over_average_edge_load": artifact["best_metrics"][
                "maximum_over_average_edge_load"
            ],
            "optimizer_seconds": stage_timing["optimizer_seconds"],
            "process_wall_seconds": stage_timing["process_wall_seconds"],
        }
        for index, (path, artifact, stage_timing) in enumerate(candidates)
    ]
    selected = dict(selected)
    selected["selection_provenance"] = {
        "rule": "minimum maximum edge load, then minimum maximum/average load",
        "maximum_continuations": maximum_continuations,
        "stages": stages,
    }
    stable.parent.mkdir(parents=True, exist_ok=True)
    stable.write_text(json.dumps(selected, indent=2, sort_keys=True) + "\n")
    selected = validate_artifact(stable, case, top_k)

    # Candidate tables are temporary. Once the selected table contains the
    # complete comparison provenance and validates, remove every candidate
    # weight, timing sidecar, and log.
    for path, _, _ in candidates:
        for temporary in (path, path.with_suffix(".timing.json"), path.with_suffix(".log")):
            temporary.unlink(missing_ok=True)
    try:
        base.parent.rmdir()
    except OSError:
        # Parallel tasks may still have candidates in the shared directory.
        pass

    return result_row(case, top_k, stable, selected, stages)


def result_row(
    case: Case,
    top_k: int,
    stable: Path,
    selected: dict[str, Any],
    stages: list[dict[str, Any]],
) -> dict[str, Any]:
    selected_stages = [stage for stage in stages if stage.get("selected")]
    if len(selected_stages) != 1:
        raise RuntimeError(f"selected table must identify exactly one winning stage: {stable}")

    return {
        "case": case.name,
        "nodes": case.nodes,
        "degree": case.degree,
        "experts": case.experts,
        "top_k": top_k,
        "routes_file": case.routes,
        "selected": display_path(stable),
        "selected_stage": selected_stages[0]["stage"],
        "selected_best_iteration": selected["best_iteration"],
        "selected_maximum_edge_load": selected["best_metrics"]["maximum_edge_load"],
        "selected_maximum_over_average_edge_load": selected["best_metrics"][
            "maximum_over_average_edge_load"
        ],
        "stages": stages,
    }


def discover_selected(output_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for case in CASES.values():
        for top_k in (8, 10, 12, 16, 20):
            stable = selected_path(output_dir, case, top_k)
            if not stable.is_file():
                continue
            selected = validate_artifact(stable, case, top_k)
            selection = selected.get("selection_provenance", {})
            stages = selection.get("stages", [])
            rows.append(result_row(case, top_k, stable, selected, stages))
    rows.sort(key=lambda row: (row["nodes"], row["degree"], row["top_k"]))
    return rows


def write_manifest(output_dir: Path, rows: list[dict[str, Any]]) -> Path:
    manifest = {
        "policy": POLICY,
        "training": {
            "distribution": "uniform",
            "tokens_per_rank": TRAINING_TOKENS,
            "monte_carlo_samples": MONTE_CARLO_SAMPLES,
            "seed": TRAINING_SEED,
            "iterations": ITERATIONS,
            "learning_rate": LEARNING_RATE,
            "selection": "minimum maximum edge load, then minimum maximum/average load",
        },
        "tables": rows,
    }
    path = output_dir / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    csv_rows = []
    for row in rows:
        csv_rows.append({
            "case": row["case"],
            "nodes": row["nodes"],
            "degree": row["degree"],
            "top_k": row["top_k"],
            "selected": row["selected"],
            "selected_stage": row["selected_stage"],
            "selected_maximum_edge_load": row["selected_maximum_edge_load"],
            "selected_maximum_over_average_edge_load": row[
                "selected_maximum_over_average_edge_load"
            ],
            "stage_count": len(row["stages"]),
            "optimizer_seconds": sum(stage["optimizer_seconds"] for stage in row["stages"]),
            "process_wall_seconds": (
                sum(stage["process_wall_seconds"] for stage in row["stages"])
                if all(stage["process_wall_seconds"] is not None for stage in row["stages"])
                else ""
            ),
        })
    with (output_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(csv_rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(csv_rows)
    return path


def expected_tasks(case_names: list[str], top_ks: list[int]) -> set[tuple[str, int]]:
    return {(name, top_k) for name in case_names for top_k in top_ks}


def verify_manifest(output_dir: Path, case_names: list[str], top_ks: list[int]) -> None:
    path = output_dir / "manifest.json"
    manifest = load_json(path)
    training = manifest.get("training", {})
    expected_training = {
        "distribution": "uniform",
        "tokens_per_rank": TRAINING_TOKENS,
        "monte_carlo_samples": MONTE_CARLO_SAMPLES,
        "seed": TRAINING_SEED,
        "iterations": ITERATIONS,
        "learning_rate": LEARNING_RATE,
    }
    if manifest.get("policy") != POLICY:
        raise RuntimeError(f"wrong policy in {path}")
    for key, value in expected_training.items():
        if training.get(key) != value:
            raise RuntimeError(f"wrong {key} in {path}: {training.get(key)} != {value}")
    rows = {
        (row["case"], int(row["top_k"])): row
        for row in manifest.get("tables", [])
    }
    expected = expected_tasks(case_names, top_ks)
    missing = expected - set(rows)
    if missing:
        raise RuntimeError(f"manifest is missing tables: {sorted(missing)}")
    for name, top_k in sorted(expected):
        selected = REPO / rows[(name, top_k)]["selected"]
        payload = validate_artifact(selected, CASES[name], top_k)
        selection = payload.get("selection_provenance", {})
        stages = selection.get("stages", [])
        if len([stage for stage in stages if stage.get("selected")]) != 1:
            raise RuntimeError(f"invalid selection provenance in {selected}")
    candidates = output_dir / "candidates"
    if candidates.exists() and any(candidates.iterdir()):
        raise RuntimeError(f"temporary candidate files remain in {candidates}")
    if candidates.exists():
        candidates.rmdir()
    print(f"verified {len(expected)} canonical V5.5 weight tables in {output_dir}")


def check_inputs(case_names: list[str]) -> None:
    if not TRAINER.is_file():
        raise RuntimeError(f"missing trainer: {TRAINER}")
    for name in case_names:
        routes = REPO / CASES[name].routes
        if not routes.is_file():
            raise RuntimeError(f"missing routes file: {routes}")
    subprocess.run(
        [sys.executable, str(TRAINER), "--help"],
        cwd=REPO,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    print(f"weight-training environment is ready: {sys.executable}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "verify"))
    parser.add_argument(
        "--cases", nargs="+", choices=tuple(CASES), default=list(DEFAULT_CASES),
        help="Topology cases; defaults to the tracked degree-8 training matrix.",
    )
    parser.add_argument(
        "--top-k", nargs="+", type=int, choices=(8, 10, 12, 16, 20),
        default=[8, 10, 12],
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--maximum-continuations", type=int, choices=(0, 1), default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    return args


def main() -> int:
    args = parse_args()
    case_names = list(dict.fromkeys(args.cases))
    top_ks = list(dict.fromkeys(args.top_k))
    check_inputs(case_names)
    if args.action == "check":
        return 0
    if args.action == "verify":
        verify_manifest(args.output_dir, case_names, top_ks)
        return 0

    tasks = [(CASES[name], top_k) for name in case_names for top_k in top_ks]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {
            executor.submit(
                train_one,
                args.output_dir,
                case,
                top_k,
                args.force,
                args.maximum_continuations,
            ): (case.name, top_k)
            for case, top_k in tasks
        }
        for future in concurrent.futures.as_completed(futures):
            name, top_k = futures[future]
            row = future.result()
            print(f"completed {name} k={top_k}: {row['selected']}", flush=True)
    rows = discover_selected(args.output_dir)
    manifest = write_manifest(args.output_dir, rows)
    verify_manifest(args.output_dir, case_names, top_ks)
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
