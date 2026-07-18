#!/usr/bin/env python3
"""Verify frozen inputs, raw ASTRA rows, summaries, and inference figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def fail(message: str) -> None:
    raise SystemExit(f"verification failed: {message}")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"missing {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail(f"missing {path}")
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        fail(f"{path} does not contain a JSON object")
    return value


def require_equal(actual: Any, expected: Any, description: str) -> None:
    if actual != expected:
        fail(f"{description}: {actual!r} != {expected!r}")


def require_close(actual: float, expected: float, description: str) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
        fail(f"{description}: {actual} != {expected}")


def manifest_categories(manifest: dict[str, Any]) -> dict[str, str]:
    categories = manifest.get("categories")
    if not isinstance(categories, dict) or not categories:
        fail("manifest categories are missing")
    return {str(key): str(value) for key, value in categories.items()}


def verify_manifest(manifest: dict[str, Any], repo_root: Path) -> None:
    require_equal(manifest.get("schema_version"), 1, "manifest schema")
    require_equal(manifest.get("sizes"), [16, 32, 64], "manifest sizes")
    require_equal(manifest.get("degree"), 8, "manifest degree")
    require_equal(manifest.get("experts_per_gpu"), 4, "experts/GPU")
    require_equal(manifest.get("tokens_per_gpu"), [64, 128, 256], "token counts")
    require_equal(manifest.get("top_k"), [8, 10, 12], "top-k values")
    require_equal(manifest.get("phase"), "both", "phase")
    require_equal(manifest.get("experts_compute"), "sized", "compute mode")
    require_equal(manifest.get("hidden_size"), 7168, "hidden size")
    require_equal(manifest.get("intermediate_size"), 2048, "intermediate size")
    require_equal(manifest.get("bytes_per_value"), 2, "bytes/value")
    require_equal(manifest.get("packet_size_kib"), 14, "packet size")
    require_equal(manifest.get("traffic"), "file", "traffic mode")
    require_equal(
        manifest.get("evaluation_seeds"),
        [0xDEADBEEF, 0xCAFEBABE, 0x12345678],
        "evaluation seeds",
    )
    require_equal(
        manifest_categories(manifest),
        {
            "switch": "Switch",
            "expander_weighted_tree_load_balancer": "BATON",
            "expander_no_opt": "Min-Hop",
        },
        "plotted categories",
    )
    for section in ("canonical_sources", "traffic_files", "routes_files", "weights_dirs"):
        values = manifest.get(section)
        if not isinstance(values, dict) or not values:
            fail(f"manifest section {section!r} is missing")
        for value in values.values():
            path = repo_root / str(value)
            if not path.exists():
                fail(f"manifest dependency does not exist: {path}")
    reference = repo_root / str(manifest.get("reference_csv", ""))
    if not reference.is_file():
        fail(f"manifest reference CSV does not exist: {reference}")


def verify_source_configuration(
    summary_path: Path,
    *,
    sizes: list[int],
    manifest: dict[str, Any],
) -> None:
    config = read_json(summary_path.parent / "configuration.json")
    tokens = manifest["tokens_per_gpu"]
    top_k = manifest["top_k"]
    seeds = manifest["evaluation_seeds"]
    required_categories = set(manifest_categories(manifest))

    if sizes == [16, 32]:
        require_equal(config.get("sizes"), sizes, "16/32 configuration sizes")
        phases = config.get("phases")
        if not isinstance(phases, list) or "both" not in phases:
            fail("16/32 configuration does not contain phase=both")
        expected_weights = manifest["weights_dirs"]["16"]
    else:
        require_equal(config.get("size"), 64, "64 configuration size")
        require_equal(config.get("degree"), 8, "64 configuration degree")
        require_equal(config.get("phase"), "both", "64 configuration phase")
        expected_weights = manifest["weights_dirs"]["64"]

    require_equal(config.get("tokens_per_gpu"), tokens, "configuration token counts")
    require_equal(config.get("top_k"), top_k, "configuration top-k")
    require_equal(config.get("evaluation_seeds"), seeds, "configuration seeds")
    require_equal(config.get("experts_per_gpu"), 4, "configuration experts/GPU")
    require_equal(config.get("traffic"), "file", "configuration traffic")
    require_equal(config.get("packet_size_kib"), 14, "configuration packet size")
    require_equal(config.get("weights_dir"), expected_weights, "configuration weights")
    require_equal(
        config.get("weight_training"),
        "reused; no training performed",
        "configuration weight-training mode",
    )
    categories = config.get("categories")
    if not isinstance(categories, list) or not required_categories.issubset(categories):
        fail(f"configuration categories omit plotted policies: {categories!r}")


def verify_traffic_and_routes(manifest: dict[str, Any], repo_root: Path) -> None:
    for size in manifest["sizes"]:
        key = str(size)
        traffic = read_json(repo_root / manifest["traffic_files"][key])
        expected_shape = manifest["traffic_shapes"][key]
        require_equal(traffic.get("num_ranks"), expected_shape["num_ranks"], f"{size} traffic ranks")
        require_equal(
            traffic.get("num_experts"), expected_shape["num_experts"], f"{size} traffic experts"
        )
        if not traffic.get("description"):
            fail(f"{size} traffic file lacks derivation description")

        routes = read_json(repo_root / manifest["routes_files"][key])
        metadata = routes.get("metadata")
        if not isinstance(metadata, dict):
            fail(f"{size} route table lacks metadata")
        node_count = metadata.get("node_count", metadata.get("nodes"))
        require_equal(node_count, size, f"{size} route-table node count")
        require_equal(metadata.get("degree"), 8, f"{size} route-table degree")
        route_rows = routes.get("routes")
        if not isinstance(route_rows, dict) or len(route_rows) != size:
            fail(f"{size} route table does not contain {size} sources")


def verify_weights(manifest: dict[str, Any], repo_root: Path) -> None:
    training = manifest["weight_training"]
    evaluation_seeds = set(manifest["evaluation_seeds"])
    for size in manifest["sizes"]:
        directory = repo_root / manifest["weights_dirs"][str(size)]
        for top_k in manifest["top_k"]:
            candidates = sorted(directory.glob(f"baton_v5_5_{size}d8_K{top_k}_*.json"))
            if len(candidates) != 1:
                fail(
                    f"expected exactly one {size}-GPU k={top_k} weight table in "
                    f"{directory}, found {len(candidates)}"
                )
            payload = read_json(candidates[0])
            require_equal(
                payload.get("format"),
                "source_local_weighted_lookahead_link_costs_v1",
                f"weight format for {size}/k={top_k}",
            )
            require_equal(
                payload.get("policy"),
                "source_local_weighted_edge_balance_lookahead",
                f"weight policy for {size}/k={top_k}",
            )
            config = payload.get("configuration")
            if not isinstance(config, dict):
                fail(f"weight table lacks configuration: {candidates[0]}")
            require_equal(config.get("distribution"), "uniform", "weight distribution")
            require_equal(config.get("distribution_file"), None, "weight distribution file")
            require_equal(config.get("ep_size"), size, "weight EP size")
            require_equal(config.get("num_experts"), size * 4, "weight expert count")
            require_equal(config.get("top_k"), top_k, "weight top-k")
            require_equal(
                config.get("tokens_per_rank"), training["tokens_per_gpu"], "weight tokens/GPU"
            )
            require_equal(config.get("monte_carlo_seed"), training["base_seed"], "MC base seed")
            require_equal(
                config.get("monte_carlo_samples"),
                training["monte_carlo_samples"],
                "MC sample count",
            )
            sample_seeds = config.get("monte_carlo_sample_seeds")
            if not isinstance(sample_seeds, list) or len(sample_seeds) != training["monte_carlo_samples"]:
                fail(f"wrong MC substream list in {candidates[0]}")
            if len(set(sample_seeds)) != len(sample_seeds):
                fail(f"duplicate MC substream seed in {candidates[0]}")
            if evaluation_seeds.intersection(sample_seeds):
                fail(f"evaluation seed leaked into weight training: {candidates[0]}")
            require_equal(
                config.get("iterations"),
                training["optimizer_iterations_per_stage"],
                "optimizer iterations per stage",
            )
            selection = payload.get("selection_provenance")
            if not isinstance(selection, dict):
                fail(f"weight table lacks selection provenance: {candidates[0]}")
            require_equal(
                selection.get("maximum_continuations"),
                training["maximum_continuations"],
                f"maximum continuations for {size}/k={top_k}",
            )
            stages = selection.get("stages")
            if not isinstance(stages, list) or sum(bool(stage.get("selected")) for stage in stages) != 1:
                fail(f"weight table must identify one selected stage: {candidates[0]}")
            require_close(
                float(config.get("learning_rate")),
                float(training["learning_rate"]),
                "weight learning rate",
            )
            require_equal(
                config.get("routes_file"),
                manifest["routes_files"][str(size)],
                f"weight topology for {size}/k={top_k}",
            )
            link_costs = payload.get("link_costs")
            if not isinstance(link_costs, dict) or not link_costs:
                fail(f"weight table has no link costs: {candidates[0]}")


def summary_key(row: dict[str, str], labels: dict[str, str]) -> tuple[int, int, int, str]:
    return (
        int(row["size"]),
        int(row["tokens_per_gpu"]),
        int(row["top_k"]),
        labels[row["category"]],
    )


def load_summaries(
    small_summary: Path,
    large_summary: Path,
    manifest: dict[str, Any],
) -> dict[tuple[int, int, int, str], dict[str, str]]:
    labels = manifest_categories(manifest)
    result: dict[tuple[int, int, int, str], dict[str, str]] = {}
    for path in (small_summary, large_summary):
        for row in read_csv(path):
            if row["engine"] != "astra" or row["phase"] != "both":
                continue
            if row["category"] not in labels:
                continue
            key = summary_key(row, labels)
            if key in result:
                fail(f"duplicate summary row {key}")
            if int(row["samples"]) != len(manifest["evaluation_seeds"]):
                fail(f"{key} has {row['samples']} samples")
            result[key] = row
    expected = {
        (size, tokens, top_k, label)
        for size in manifest["sizes"]
        for tokens in manifest["tokens_per_gpu"]
        for top_k in manifest["top_k"]
        for label in labels.values()
    }
    if set(result) != expected:
        fail(f"summary rows differ: missing={expected - set(result)}, extra={set(result) - expected}")
    return result


def verify_raw_rows(
    summary_path: Path,
    *,
    sizes: list[int],
    summaries: dict[tuple[int, int, int, str], dict[str, str]],
    manifest: dict[str, Any],
) -> None:
    categories = manifest_categories(manifest)
    rows = [
        row
        for row in read_csv(summary_path.parent / "raw_results.csv")
        if row["engine"] == "astra"
        and row["phase"] == "both"
        and row["category"] in categories
        and int(row["size"]) in sizes
    ]
    expected_keys = {
        (size, tokens, top_k, category, seed)
        for size in sizes
        for tokens in manifest["tokens_per_gpu"]
        for top_k in manifest["top_k"]
        for category in categories
        for seed in manifest["evaluation_seeds"]
    }
    keyed: dict[tuple[int, int, int, str, int], dict[str, str]] = {}
    for row in rows:
        key = (
            int(row["size"]),
            int(row["tokens_per_gpu"]),
            int(row["top_k"]),
            row["category"],
            int(row["seed"]),
        )
        if key in keyed:
            fail(f"duplicate raw row {key}")
        keyed[key] = row
        require_equal(row.get("experts_compute"), "sized", f"raw compute mode for {key}")
        require_equal(int(row["packet_size_kib"]), 14, f"raw packet size for {key}")
    if set(keyed) != expected_keys:
        fail(f"raw rows differ: missing={expected_keys - set(keyed)}, extra={set(keyed) - expected_keys}")

    groups: dict[tuple[int, int, int, str], list[dict[str, str]]] = {}
    for key, row in keyed.items():
        groups.setdefault(key[:4], []).append(row)
        switch = keyed[(key[0], key[1], key[2], "switch", key[4])]
        expected_ratio = float(row["wall_time_ms"]) / float(switch["wall_time_ms"])
        require_close(float(row["time_ratio_vs_switch"]), expected_ratio, f"paired ratio for {key}")

    for (size, tokens, top_k, category), group in groups.items():
        label = categories[category]
        summary = summaries[(size, tokens, top_k, label)]
        walls = [float(row["wall_time_ms"]) for row in group]
        ratios = [float(row["time_ratio_vs_switch"]) for row in group]
        require_close(
            float(summary["wall_time_ms_mean"]),
            statistics.fmean(walls),
            f"summary wall mean for {size}/{tokens}/k={top_k}/{category}",
        )
        require_close(
            float(summary["wall_time_ms_population_stdev"]),
            statistics.pstdev(walls),
            f"summary wall stdev for {size}/{tokens}/k={top_k}/{category}",
        )
        require_close(
            float(summary["time_ratio_vs_switch_mean"]),
            statistics.fmean(ratios),
            f"summary ratio mean for {size}/{tokens}/k={top_k}/{category}",
        )
        require_close(
            float(summary["time_ratio_vs_switch_population_stdev"]),
            statistics.pstdev(ratios),
            f"summary ratio stdev for {size}/{tokens}/k={top_k}/{category}",
        )


def figure_key(row: dict[str, str]) -> tuple[int, int, int, str]:
    return (
        int(row["size"]),
        int(row["tokens_per_gpu"]),
        int(row["top_k"]),
        row["system"],
    )


def baton_result_label(total_ratio: float) -> str:
    inverse_ratio = 1.0 / total_ratio
    if inverse_ratio <= 1.0:
        performance_fraction = 1.0 / inverse_ratio - 1.0
    else:
        performance_fraction = -(inverse_ratio - 1.0)
    if abs(performance_fraction) < 0.005:
        return "0.00"
    return f"{performance_fraction:+.2f}"


def require_figure_pair(figure_dir: Path, basename: str) -> tuple[str, Path]:
    svg = figure_dir / f"{basename}.svg"
    pdf = figure_dir / f"{basename}.pdf"
    if not svg.is_file() or svg.stat().st_size == 0:
        fail(f"missing or empty {svg}")
    if not pdf.is_file() or pdf.stat().st_size == 0:
        fail(f"missing or empty {pdf}")
    if pdf.read_bytes()[:4] != b"%PDF":
        fail(f"{pdf} is not a PDF")
    return svg.read_text(encoding="utf-8"), pdf


def verify_figures(
    figure_dir: Path,
    summaries: dict[tuple[int, int, int, str], dict[str, str]],
    reference_csv: Path,
    manifest: dict[str, Any],
) -> None:
    basenames = manifest["figure_basenames"]
    horizontal = basenames["horizontal"]
    csv_path = figure_dir / f"{horizontal}.csv"
    plotted_rows = read_csv(csv_path)
    if len(plotted_rows) != 81:
        fail(f"figure table has {len(plotted_rows)} rows instead of 81")
    plotted = {figure_key(row): row for row in plotted_rows}
    if len(plotted) != len(plotted_rows) or set(plotted) != set(summaries):
        fail("figure table keys differ from source summaries")
    for key, source in summaries.items():
        row = plotted[key]
        require_close(float(row["wall_time_ms"]), float(source["wall_time_ms_mean"]), f"figure wall {key}")
        require_close(
            float(row["ratio_to_switch"]),
            float(source["time_ratio_vs_switch_mean"]),
            f"figure ratio {key}",
        )

    reference = {figure_key(row): row for row in read_csv(reference_csv)}
    if set(reference) != set(plotted):
        fail("plotted row keys differ from frozen reference")
    for key, row in plotted.items():
        for field in ("wall_time_ms", "ratio_to_switch"):
            require_close(float(row[field]), float(reference[key][field]), f"frozen {field} for {key}")

    required_text = (
        "64 Tokens/GPU", "128 Tokens/GPU", "256 Tokens/GPU",
        "16 GPUs", "32 GPUs", "64 GPUs", "Switch", "BATON", "Min-Hop",
        "Normalized MoE Block", "Wall Time",
    )
    horizontal_text, _ = require_figure_pair(figure_dir, horizontal)
    vertical_text, _ = require_figure_pair(figure_dir, basenames["vertical"])
    values_text, _ = require_figure_pair(figure_dir, basenames["canonical"])
    for name, svg_text in (
        ("horizontal", horizontal_text),
        ("vertical", vertical_text),
        ("BATON-value vertical", values_text),
    ):
        for label in required_text:
            if label not in svg_text:
                fail(f"{name} SVG is missing label {label!r}")
        for obsolete in ("Dispatch", "Compute", "Combine", "Naive Routing", "Naïve Routing"):
            if obsolete in svg_text:
                fail(f"{name} SVG unexpectedly contains {obsolete!r}")

    signed_pattern = re.compile(r">([+-]\d+\.\d{2}|0\.00)</text>")
    clean_labels = Counter(signed_pattern.findall(vertical_text))
    if clean_labels != Counter({"0.00": 1}):
        fail(f"clean vertical figure unexpectedly contains result labels: {clean_labels}")
    expected_labels = Counter({"0.00": 1})
    for key, source in summaries.items():
        if key[3] == "BATON":
            expected_labels[baton_result_label(float(source["time_ratio_vs_switch_mean"]))] += 1
    actual_labels = Counter(signed_pattern.findall(values_text))
    if actual_labels != expected_labels:
        fail(f"BATON result labels differ: {actual_labels} != {expected_labels}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--small-summary", type=Path, required=True)
    parser.add_argument("--large-summary", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path)
    parser.add_argument("--reference-csv", type=Path)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    if not args.inputs_only and (args.figure_dir is None or args.reference_csv is None):
        parser.error("figure-dir and reference-csv are required unless --inputs-only is used")
    return args


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    manifest = read_json(args.manifest)
    verify_manifest(manifest, repo_root)
    verify_source_configuration(args.small_summary, sizes=[16, 32], manifest=manifest)
    verify_source_configuration(args.large_summary, sizes=[64], manifest=manifest)
    verify_traffic_and_routes(manifest, repo_root)
    verify_weights(manifest, repo_root)
    summaries = load_summaries(args.small_summary, args.large_summary, manifest)
    verify_raw_rows(
        args.small_summary,
        sizes=[16, 32],
        summaries=summaries,
        manifest=manifest,
    )
    verify_raw_rows(
        args.large_summary,
        sizes=[64],
        summaries=summaries,
        manifest=manifest,
    )
    if args.inputs_only:
        print("verified frozen inference configurations, traffic, routes, weights, raw rows, and summaries")
        return
    require_equal(
        args.reference_csv.resolve(),
        (repo_root / manifest["reference_csv"]).resolve(),
        "reference CSV path",
    )
    verify_figures(args.figure_dir, summaries, args.reference_csv, manifest)
    print(
        "verified frozen inference inputs, 243 plotted ASTRA rows, "
        "81 summary bars, and all SVG/PDF variants"
    )


if __name__ == "__main__":
    main()
