#!/usr/bin/env python3
"""Verify sampling-vs-counters sources, frozen reference, and figure."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


TRAFFIC = ("file", "uniform")
CATEGORIES = (
    "switch",
    "expander_weighted_tree_load_balancer",
    "expander_weighted_tree_stateless_sampling",
)
ENGINES = ("fast", "astra")
SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
FIGURE_BASENAME = "counter_ablation_full_moe_mean"
COUNTER = "expander_weighted_tree_load_balancer"
SAMPLING = "expander_weighted_tree_stateless_sampling"
EXPECTED_WEIGHT = (
    "oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected/"
    "baton_v5_5_32d8_K8_uniform_mc1_T1000_seed0badf00d.json"
)
EXPECTED_ROUTES = (
    "oric/expander_switch_graph/"
    "expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/"
    "routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json"
)
MC_SUBSTREAMS = (0x0BADF00D,)


def fail(message: str) -> None:
    raise SystemExit(f"verification failed: {message}")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"missing {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(actual: float, expected: float, context: str) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
        fail(f"{context}: {actual} != {expected}")


def raw_key(row: dict[str, str]) -> tuple[str, str, str, int]:
    return row["traffic"], row["category"], row["engine"], int(row["seed"])


def reference_key(row: dict[str, str]) -> tuple[str, str, int]:
    return row["traffic"], row["category"], int(row["seed_hex"], 0)


def validate_configuration(path: Path) -> None:
    if not path.is_file():
        fail(f"missing {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    expected = {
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
        "weights": EXPECTED_WEIGHT,
        "weight_training": "reused without retraining; uniform MC1 T1000",
        "counter_policy_score": "(source_local_edge_counter + 1) * link_cost",
    }
    mismatches = {
        key: (config.get(key), value)
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        fail(f"configuration mismatch: {mismatches}")
    stateless = config.get("stateless_policy", "")
    for phrase in (
        "distance-reduction lookahead",
        "inverse saved directed-link/path cost",
    ):
        if phrase not in stateless:
            fail(f"configuration stateless policy is missing {phrase!r}")


def validate_weights(path: Path) -> None:
    if not path.is_file():
        fail(f"missing {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "source_local_weighted_lookahead_link_costs_v1":
        fail("unexpected weight artifact format")
    config = payload.get("configuration", {})
    expected = {
        "distribution": "uniform",
        "distribution_file": None,
        "ep_size": 32,
        "num_experts": 128,
        "tokens_per_rank": 1000,
        "top_k": 8,
        "routes_file": EXPECTED_ROUTES,
        "monte_carlo_seed": 0x0BADF00D,
        "monte_carlo_samples": 1,
        "monte_carlo_sample_seeds": list(MC_SUBSTREAMS),
        "iterations": 3,
        "learning_rate": 0.05,
    }
    mismatches = {
        key: (config.get(key), value)
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        fail(f"weight provenance mismatch: {mismatches}")
    if payload.get("best_iteration") != 3:
        fail("weight artifact did not select refinement iteration 3")


def validate_raw_and_reference(
    raw_path: Path,
    reference_path: Path,
) -> dict[tuple[str, str, str, int], dict[str, str]]:
    rows = read_csv(raw_path)
    keyed = {raw_key(row): row for row in rows}
    expected_keys = {
        (traffic, category, engine, seed)
        for traffic in TRAFFIC
        for category in CATEGORIES
        for engine in ENGINES
        for seed in SEEDS
    }
    if len(rows) != 36 or set(keyed) != expected_keys:
        fail(
            f"raw rows differ: count={len(rows)}, "
            f"missing={expected_keys - set(keyed)}, extra={set(keyed) - expected_keys}"
        )
    for key, row in keyed.items():
        _traffic, _category, engine, seed = key
        if row["seed_hex"] != f"0x{seed:08x}" or int(row["top_k"]) != 8:
            fail(f"seed/top-k mismatch for {key}")
        if engine == "astra":
            if (
                row["phase"] != "both"
                or row["experts_compute"] != "sized"
                or int(row["packet_size_kib"]) != 1000
            ):
                fail(f"full-MoE ASTRA configuration mismatch for {key}")
            if not row["wall_time_ms"]:
                fail(f"missing ASTRA wall time for {key}")
        else:
            for field in (
                "bandwidth_tax_vs_switch",
                "maximum_over_average_entry",
                "total_physical_bytes_gb",
            ):
                if not row[field]:
                    fail(f"missing fast field {field} for {key}")

    reference_rows = read_csv(reference_path)
    reference = {reference_key(row): row for row in reference_rows}
    expected_reference = {
        (traffic, category, seed)
        for traffic in TRAFFIC
        for category in CATEGORIES
        for seed in SEEDS
    }
    if len(reference_rows) != 18 or set(reference) != expected_reference:
        fail("frozen reference does not contain the expected 18 tuples")
    for key, frozen in reference.items():
        traffic, category, seed = key
        astra = keyed[(traffic, category, "astra", seed)]
        fast = keyed[(traffic, category, "fast", seed)]
        for field, source in (
            ("wall_time_ms", astra),
            ("time_ratio_vs_switch", astra),
            ("bandwidth_tax_vs_switch", fast),
        ):
            close(float(source[field]), float(frozen[field]), f"{key} {field}")
        close(
            float(fast["maximum_over_average_entry"]),
            float(frozen["maximum_over_average_link"]),
            f"{key} maximum_over_average_link",
        )
    return keyed


def validate_summary(
    path: Path,
    raw: dict[tuple[str, str, str, int], dict[str, str]],
) -> None:
    rows = read_csv(path)
    keyed = {(row["traffic"], row["category"]): row for row in rows}
    expected = {
        (traffic, category)
        for traffic in TRAFFIC
        for category in CATEGORIES
    }
    if len(rows) != 6 or set(keyed) != expected:
        fail("summary does not contain the expected six traffic/category rows")
    for traffic, category in expected:
        row = keyed[(traffic, category)]
        if int(row["astra_samples"]) != 3 or int(row["fast_samples"]) != 3:
            fail(f"summary sample count mismatch for {(traffic, category)}")
        metric_sources = (
            ("wall_time_ms", "astra", "wall_time_ms"),
            ("time_ratio_vs_switch", "astra", "time_ratio_vs_switch"),
            ("bandwidth_tax_vs_switch", "fast", "bandwidth_tax_vs_switch"),
            ("maximum_over_average_link", "fast", "maximum_over_average_entry"),
        )
        for summary_name, engine, raw_name in metric_sources:
            values = [
                float(raw[(traffic, category, engine, seed)][raw_name])
                for seed in SEEDS
            ]
            close(
                float(row[f"{summary_name}_mean"]),
                statistics.fmean(values),
                f"{(traffic, category)} {summary_name}_mean",
            )
            close(
                float(row[f"{summary_name}_population_stdev"]),
                statistics.pstdev(values),
                f"{(traffic, category)} {summary_name}_population_stdev",
            )


def validate_figure(
    figure_dir: Path,
    raw: dict[tuple[str, str, str, int], dict[str, str]],
) -> None:
    svg = figure_dir / f"{FIGURE_BASENAME}.svg"
    pdf = figure_dir / f"{FIGURE_BASENAME}.pdf"
    if not svg.is_file() or svg.stat().st_size == 0:
        fail(f"missing or empty {svg}")
    if not pdf.is_file() or pdf.stat().st_size == 0:
        fail(f"missing or empty {pdf}")
    if pdf.read_bytes()[:4] != b"%PDF":
        fail(f"{pdf} is not a PDF")

    svg_text = svg.read_text(encoding="utf-8")
    for label in (
        "BATON With Counters",
        "Statistical Sampling",
        "Recorded File",
        "Uniform",
        "Traffic Distribution",
        "Collective Wall Time [ms]",
    ):
        if label not in svg_text:
            fail(f"SVG is missing {label!r}")
    for obsolete in ("Switch", "Collective Wall Time [%]", "100.00%"):
        if obsolete in svg_text:
            fail(f"SVG unexpectedly contains {obsolete!r}")

    for traffic, traffic_label in (("file", "Recorded File"), ("uniform", "Uniform")):
        counter_values = [
            float(raw[(traffic, COUNTER, "astra", seed)]["wall_time_ms"])
            for seed in SEEDS
        ]
        sampling_values = [
            float(raw[(traffic, SAMPLING, "astra", seed)]["wall_time_ms"])
            for seed in SEEDS
        ]
        counter_mean = statistics.fmean(counter_values)
        sampling_mean = statistics.fmean(sampling_values)
        penalty = 100.0 * (
            statistics.fmean(
                sampling / counter
                for sampling, counter in zip(sampling_values, counter_values)
            )
            - 1.0
        )
        for label in (
            f"{counter_mean:.2f} ms",
            f"{sampling_mean:.2f} ms",
            f"+{penalty:.2f}%",
        ):
            if label not in svg_text:
                fail(f"SVG is missing {traffic_label} value {label!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-results", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()

    validate_configuration(args.configuration)
    validate_weights(args.weights)
    raw = validate_raw_and_reference(args.raw_results, args.reference)
    validate_summary(args.summary, raw)
    validate_figure(args.figure_dir, raw)
    print(
        "verified sampling-vs-counters: 18 frozen seed tuples, six summaries, "
        "absolute mean line graph, and paired percentage labels"
    )


if __name__ == "__main__":
    main()
