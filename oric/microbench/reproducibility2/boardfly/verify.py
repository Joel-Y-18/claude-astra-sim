#!/usr/bin/env python3
"""Verify the Boardfly dispatch inputs and the plotted comparison."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


TOP_K = (8, 10, 12)
CATEGORIES = (
    "no_optimization",
    "piggyback_only",
    "piggyback_weighted_tree",
)
LABELS = {
    "no_optimization": "Min-Hop Routing",
    "piggyback_only": "BW-Tax",
    "piggyback_weighted_tree": "BATON",
}
WORKLOADS = {
    "training": 5120,
    "inference": 256,
}
FIGURE_BASENAME = "training_inference_dispatch_side_by_side"
TOPOLOGY_NAME = "boardfly_256b_32g_seedb04df17.json"
TRAFFIC_NAME = "traffic_matrix_256experts_per_iteration.json"
TRAINING_SEED = 0x0BADF00D
EVALUATION_SEED = 0xDEADBEEF
COLORS = {8: "#0173B2", 10: "#DE8F05", 12: "#029E73"}


def fail(message: str) -> None:
    raise SystemExit(f"verification failed: {message}")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"missing {path}")
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> object:
    if not path.is_file():
        fail(f"missing {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def verify_frozen_inputs(
    topology_path: Path,
    traffic_path: Path,
    weights_root: Path,
) -> None:
    topology = read_json(topology_path)
    if not isinstance(topology, dict):
        fail("topology is not a JSON object")
    metadata = topology.get("metadata", {})
    expected_metadata = {
        "board_count": 256,
        "groups": 32,
        "boards_per_group": 8,
        "internal_links_per_board": 11,
        "external_links_per_board": 5,
        "total_links_per_board": 16,
        "link_bandwidth_tbps": 3.2,
    }
    for field, expected in expected_metadata.items():
        if metadata.get(field) != expected:
            fail(f"topology {field} is {metadata.get(field)!r}, expected {expected!r}")
    edges = topology.get("edges")
    if not isinstance(edges, list) or len(edges) != 1536:
        fail("topology must contain 1,536 aggregated board-pair edges")
    physical_cables = sum(int(edge["multiplicity"]) for edge in edges)
    if physical_cables != 2048:
        fail(f"topology has {physical_cables} physical cables instead of 2,048")

    traffic = read_json(traffic_path)
    if not isinstance(traffic, dict):
        fail("traffic distribution is not a JSON object")
    expected_traffic = {
        "num_experts": 256,
        "num_ranks": 256,
        "num_experts_per_rank": 1,
        "num_iterations": 3,
    }
    for field, expected in expected_traffic.items():
        if int(traffic.get(field, -1)) != expected:
            fail(f"traffic {field} is {traffic.get(field)!r}, expected {expected}")
    if not isinstance(traffic.get("traffic_matrices"), dict):
        fail("traffic distribution has no traffic_matrices object")

    for top_k in TOP_K:
        weight_path = (
            weights_root / f"k{top_k}" / "weights" / f"weighted_tree_k{top_k}.json"
        )
        weight = read_json(weight_path)
        if not isinstance(weight, dict):
            fail(f"k={top_k} weight artifact is not a JSON object")
        if weight.get("format") != "boardfly_capacity_weighted_lookahead_costs_v1":
            fail(f"k={top_k} has the wrong weight format")
        configuration = weight.get("configuration", {})
        expected_configuration = {
            "nodes": 256,
            "num_experts": 1024,
            "top_k": top_k,
            "training_tokens_per_node": 512,
            "training_seeds": [TRAINING_SEED],
            "iterations": 5,
            "learning_rate": 0.2,
        }
        for field, expected in expected_configuration.items():
            if configuration.get(field) != expected:
                fail(
                    f"k={top_k} weight {field} is {configuration.get(field)!r}, "
                    f"expected {expected!r}"
                )
        if Path(str(configuration.get("topology", ""))).name != TOPOLOGY_NAME:
            fail(f"k={top_k} weight points to the wrong topology")
        if Path(str(configuration.get("distribution_file", ""))).name != TRAFFIC_NAME:
            fail(f"k={top_k} weight points to the wrong traffic distribution")
        if not weight.get("link_costs"):
            fail(f"k={top_k} weight artifact has no link costs")
    if TRAINING_SEED == EVALUATION_SEED:
        fail("training and evaluation seeds are not disjoint")


def load_results(
    training_dir: Path,
    inference_dir: Path,
) -> dict[tuple[str, int, str], dict[str, str]]:
    output: dict[tuple[str, int, str], dict[str, str]] = {}
    for workload, tokens in WORKLOADS.items():
        root = training_dir if workload == "training" else inference_dir
        for top_k in TOP_K:
            result_json = read_json(root / f"k{top_k}" / "results.json")
            if not isinstance(result_json, dict):
                fail(f"{workload} k={top_k} result JSON is not an object")
            configuration = result_json.get("configuration", {})
            expected_configuration = {
                "nodes": 256,
                "num_experts": 1024,
                "tokens_per_node": tokens,
                "top_k": [top_k],
                "evaluation_seeds": [EVALUATION_SEED],
                "link_model": "perfect striping over parallel physical cables",
            }
            for field, expected in expected_configuration.items():
                if configuration.get(field) != expected:
                    fail(
                        f"{workload} k={top_k} {field} is "
                        f"{configuration.get(field)!r}, expected {expected!r}"
                    )
            if Path(str(configuration.get("topology", ""))).name != TOPOLOGY_NAME:
                fail(f"{workload} k={top_k} points to the wrong topology")
            if Path(str(configuration.get("distribution_file", ""))).name != TRAFFIC_NAME:
                fail(f"{workload} k={top_k} points to the wrong traffic distribution")
            rows = read_csv(root / f"k{top_k}" / "results.csv")
            if len(rows) != len(CATEGORIES):
                fail(f"{workload} k={top_k} has {len(rows)} result rows")
            categories = {row.get("category") for row in rows}
            if categories != set(CATEGORIES):
                fail(f"{workload} k={top_k} categories are {sorted(categories)}")
            for row in rows:
                if int(row["top_k"]) != top_k:
                    fail(f"wrong top-k in {workload} k={top_k}")
                if int(row["tokens_per_node"]) != tokens:
                    fail(f"wrong token count in {workload} k={top_k}")
                if int(row["num_experts"]) != 1024:
                    fail(f"wrong expert count in {workload} k={top_k}")
                if int(row["seed"]) != EVALUATION_SEED:
                    fail(f"wrong evaluation seed in {workload} k={top_k}")
                if int(row["physical_directed_cables"]) != 4096:
                    fail(f"wrong physical-cable count in {workload} k={top_k}")
                output[(workload, top_k, row["category"])] = row
    return output


def figure_key(row: dict[str, str]) -> tuple[str, int, str]:
    return row["workload"], int(row["top_k"]), row["category"]


def verify_figure(
    figure_dir: Path,
    results: dict[tuple[str, int, str], dict[str, str]],
    reference_csv: Path | None,
) -> None:
    csv_path = figure_dir / f"{FIGURE_BASENAME}.csv"
    rows = read_csv(csv_path)
    if len(rows) != len(WORKLOADS) * len(TOP_K) * len(CATEGORIES):
        fail(f"figure table has {len(rows)} rows")
    plotted = {figure_key(row): row for row in rows}
    if len(plotted) != len(rows):
        fail("figure table contains duplicate rows")

    for key, source in results.items():
        if key not in plotted:
            fail(f"figure table is missing {key}")
        workload, top_k, category = key
        row = plotted[key]
        baseline = float(results[(workload, top_k, "no_optimization")]["maximum_per_cable_load"])
        maximum = float(source["maximum_per_cable_load"])
        expected = maximum / baseline
        actual = float(row["normalized_maximum_load"])
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
            fail(f"wrong normalized value for {key}: {actual} != {expected}")
        if row["category_label"] != LABELS[category]:
            fail(f"wrong label for {key}: {row['category_label']}")
        if int(row["tokens_per_board"]) != WORKLOADS[workload]:
            fail(f"wrong plotted token count for {key}")

    if reference_csv is not None:
        reference = {figure_key(row): row for row in read_csv(reference_csv)}
        if set(reference) != set(plotted):
            fail("plotted row keys differ from the frozen reference")
        for key, row in plotted.items():
            for field in (
                "maximum_per_cable_load",
                "no_optimization_maximum",
                "normalized_maximum_load",
            ):
                actual = float(row[field])
                expected = float(reference[key][field])
                if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
                    fail(f"{key} {field} differs from frozen reference")

    svg = figure_dir / f"{FIGURE_BASENAME}.svg"
    pdf = figure_dir / f"{FIGURE_BASENAME}.pdf"
    if not svg.is_file() or svg.stat().st_size == 0:
        fail(f"missing or empty {svg}")
    if not pdf.is_file() or pdf.stat().st_size == 0:
        fail(f"missing or empty {pdf}")
    svg_text = svg.read_text(encoding="utf-8")
    for text in ("Training", "Inference", "Min-Hop Routing", "BW-Tax", "BATON"):
        if text not in svg_text:
            fail(f"SVG is missing label {text!r}")
    if "Relaying" in svg_text or "No Optimization" in svg_text or "Naive Routing" in svg_text:
        fail("SVG contains an obsolete category label")
    if "Boardfly Dispatch: Training vs. Inference" not in svg_text:
        fail("SVG is missing its title")
    if "Normalized Maximum Physical-Link Load" not in svg_text:
        fail("SVG is missing the final y-axis label")
    for top_k, color in COLORS.items():
        if color not in svg_text:
            fail(f"SVG is missing the top-k {top_k} color {color}")
    if pdf.read_bytes()[:4] != b"%PDF":
        fail(f"{pdf} is not a PDF")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--inference-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path)
    parser.add_argument("--topology", type=Path, required=True)
    parser.add_argument("--traffic", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, required=True)
    args = parser.parse_args()
    verify_frozen_inputs(args.topology, args.traffic, args.weights_root)
    results = load_results(args.training_dir, args.inference_dir)
    verify_figure(args.figure_dir, results, args.reference_csv)
    print(
        "verified Boardfly dispatch figure: "
        f"{len(results)} source rows, 18 plotted rows, SVG and PDF"
    )


if __name__ == "__main__":
    main()
