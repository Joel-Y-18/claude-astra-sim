#!/usr/bin/env python3
"""Create the requested 16/32/64 top-k comparison SVG/PDF suite."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-expander")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
GENERALIZED = HERE.parents[1]
MATRIX_ROOT = GENERALIZED / "uniform_distribution_expander_matrix"
RESULT_ROOT = GENERALIZED / "results"
TRACE_ROOT = GENERALIZED / "astra_sim_traces"
OUT = HERE / "requested_16_32_64"
PAPER_EVAL = GENERALIZED.parent / "paper_evaluation"
FRONTIER = PAPER_EVAL / "artifacts/16_32_frontier/frontier.csv"
DEGREE_COMPARISON = PAPER_EVAL / "artifacts/64_degree_comparison/comparison.csv"
DEGREE_RAW = PAPER_EVAL / "artifacts/64_degree_comparison/raw"
FULL_FORWARD = (
    PAPER_EVAL
    / "artifacts/training_full_forward_16_32_64_degree8/summary.csv"
)
TOP_K = (8, 10, 12)
DEGREE_TOP_K = (8, 10, 12, 16)
SIZES = (16, 32, 64)
MODES = ("switch", "best", "bw_only", "no_opt")

MODE_LABEL = {
    "switch": "Switch",
    "best": "Best load-balanced policy",
    "bw_only": "Bandwidth-tax only",
    "no_opt": "No optimization",
}
MODE_COLOR = {
    "switch": "#4E79A7",
    "best": "#59A14F",
    "bw_only": "#F28E2B",
    "no_opt": "#E15759",
}
MODE_MARKER = {"switch": "o", "best": "D", "bw_only": "s", "no_opt": "^"}
K_COLOR = {8: "#4E79A7", 10: "#F28E2B", 12: "#59A14F"}
DEGREE_SWITCH_COLOR = "#666666"
# Seaborn's colorblind categorical palette: blue and orange remain distinct
# in common color-vision deficiencies and in grayscale marker shapes.
DEGREE_COLOR = {8: "#0173B2", 16: "#DE8F05"}
METRICS = {
    "wall_pct": ("ASTRA dispatch wall time (% of switch)", 100.0),
    "spread": ("Maximum / average directed load", None),
    "bw_tax": ("Physical bytes / switch bytes", 1.0),
}
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def matrix_stats(path: Path, variant: str) -> tuple[float, float]:
    meta = load_json(path)
    matrix = meta["bytes"][variant]["dispatch"]["matrix"]
    values = np.asarray(matrix, dtype=np.float64)
    nonzero = values[values > 0]
    return float(values.sum()), float(nonzero.max() / nonzero.mean())


def maximum_wall(path: Path) -> float:
    values = [
        int(value)
        for value in re.findall(
            r"Wall time: ([0-9]+)", path.read_text(encoding="utf-8", errors="replace")
        )
    ]
    if not values:
        raise RuntimeError(f"no ASTRA wall times in {path}")
    return max(values) / 1e6


def small_rows(size: int) -> list[dict]:
    source = list(csv.DictReader(FRONTIER.open(encoding="utf-8")))
    mode = {
        "switch": "switch",
        "no_opt": "no_opt",
        "relay_only": "bw_only",
        "fully_optimized": "best",
    }
    rows = []
    for item in source:
        if int(item["size"]) != size:
            continue
        category = item["category"]
        rows.append(
            dict(
                size=size,
                degree=8,
                top_k=int(item["top_k"]),
                mode=mode[category],
                wall_ms=float(item["astra_wall_time_ms_mean"]),
                wall_pct=100.0 + float(item["slowdown_percent_vs_switch_mean_ratio"]),
                spread=float(item["maximum_over_average_link_mean"]),
                bw_tax=float(item["bandwidth_tax_vs_switch_mean"]),
                traffic="file" if size == 16 else "extrapolated file",
                policy=category,
                spread_domain=(
                    "logical source/destination pairs" if category == "switch"
                    else "physical directed links"
                ),
            )
        )
    return rows


def result_rows(path: Path) -> list[dict]:
    results = load_json(path)["results"]
    return list(results.values()) if isinstance(results, dict) else list(results)


def result_row(
    rows: list[dict], engine: str, top_k: int, category: str, seed: int | None = None
) -> dict:
    selected = [
        row
        for row in rows
        if row["engine"] == engine
        and int(row["top_k"]) == top_k
        and row["category"] == category
        and (seed is None or int(row["seed"]) == seed)
    ]
    if len(selected) != 1:
        raise RuntimeError(
            f"expected one {engine}/{category}/k={top_k}/seed={seed}, "
            f"found {len(selected)}"
        )
    return selected[0]


def comparison_rows() -> list[dict[str, str]]:
    with DEGREE_COMPARISON.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def large_rows() -> list[dict]:
    comparison = {
        (int(row["degree"]), int(row["top_k"])): row
        for row in comparison_rows()
    }
    switch_fast = result_rows(DEGREE_RAW / "switch/results.json")
    baseline_fast = result_rows(DEGREE_RAW / "degree8_baselines/results.json")
    weighted_fast = result_rows(DEGREE_RAW / "degree8_weighted_k8_12/results.json")
    rows: list[dict] = []
    for top_k in TOP_K:
        wall = comparison[(8, top_k)]
        switch_ms = float(wall["switch_wall_time_ms_mean"])
        switch_points = [
            row
            for row in switch_fast
            if row["engine"] == "fast"
            and int(row["top_k"]) == top_k
            and row["category"] == "switch"
        ]
        if len(switch_points) != 3:
            raise RuntimeError(f"expected three switch fast rows for k={top_k}")
        switch_spread = float(np.mean([
            float(row["maximum_over_average_entry"]) for row in switch_points
        ]))
        rows.append(
            dict(
                size=64,
                degree=8,
                top_k=top_k,
                mode="switch",
                wall_ms=switch_ms,
                wall_pct=100.0,
                spread=switch_spread,
                bw_tax=1.0,
                traffic="file",
                policy="shared switch",
                spread_domain="logical source/destination pairs",
            )
        )
        rows.append(
            dict(
                size=64,
                degree=8,
                top_k=top_k,
                mode="best",
                wall_ms=float(wall["weighted_tree_wall_time_ms"]),
                wall_pct=100.0 * float(wall["weighted_tree_over_switch_mean"]),
                spread=float(result_row(
                    weighted_fast, "fast", top_k, "weighted_tree", 0xDEADBEEF
                )["maximum_over_average_entry"]),
                bw_tax=float(result_row(
                    weighted_fast, "fast", top_k, "weighted_tree", 0xDEADBEEF
                )["bandwidth_tax_vs_switch"]),
                traffic="file",
                policy="weighted_source_local_balanced_lookahead",
                spread_domain="physical directed links",
            )
        )
        bw_point = result_row(
            baseline_fast, "fast", top_k, "expander_bw_tax_only", 0xDEADBEEF
        )
        rows.append(
            dict(
                size=64,
                degree=8,
                top_k=top_k,
                mode="bw_only",
                wall_ms=float(wall["piggyback_wall_time_ms"]),
                wall_pct=100.0 * float(wall["piggyback_over_switch_mean"]),
                spread=float(bw_point["maximum_over_average_entry"]),
                bw_tax=float(bw_point["bandwidth_tax_vs_switch"]),
                traffic="file",
                policy="distance_reduction_piggyback",
                spread_domain="physical directed links",
            )
        )
        no_opt_point = result_row(
            baseline_fast, "fast", top_k, "expander_no_opt", 0xDEADBEEF
        )
        rows.append(
            dict(
                size=64,
                degree=8,
                top_k=top_k,
                mode="no_opt",
                wall_ms=float(wall["no_opt_wall_time_ms"]),
                wall_pct=100.0 * float(wall["no_opt_over_switch_mean"]),
                spread=float(no_opt_point["maximum_over_average_entry"]),
                bw_tax=float(no_opt_point["bandwidth_tax_vs_switch"]),
                traffic="file",
                policy="independent_shortest_paths",
                spread_domain="physical directed links",
            )
        )
    return rows


def build_data() -> list[dict]:
    rows = small_rows(16) + small_rows(32) + large_rows()
    keys = {(row["size"], row["top_k"], row["mode"]) for row in rows}
    expected = {(size, top_k, mode) for size in SIZES for top_k in TOP_K for mode in MODES}
    if keys != expected:
        raise RuntimeError(f"incomplete plot data: missing={expected - keys}, extra={keys - expected}")
    fields = list(rows[0])
    with (OUT / "plot_data.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["size"], row["top_k"], MODES.index(row["mode"]))))
    return rows


def configure() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "svg.fonttype": "none",
        }
    )


def finish(fig: plt.Figure, relative: str) -> None:
    path = OUT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    # Paper PDFs are embedded under a document-level caption, so omit the
    # redundant chart title while retaining it in the standalone SVG.
    if fig._suptitle is not None:
        fig._suptitle.set_text("")
    for axis in fig.axes:
        axis.set_title("")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def add_reference(ax: plt.Axes, metric: str) -> None:
    reference = METRICS[metric][1]
    if reference is not None:
        ax.axhline(reference, color="#666666", linewidth=1, linestyle="--", label="Switch baseline")


def overview(rows: list[dict]) -> None:
    best = [row for row in rows if row["mode"] == "best"]
    for metric, (ylabel, _) in METRICS.items():
        fig, ax = plt.subplots(figsize=(7.1, 4.5))
        for top_k in TOP_K:
            points = sorted((row for row in best if row["top_k"] == top_k), key=lambda row: row["size"])
            ax.plot(
                [row["size"] for row in points],
                [row[metric] for row in points],
                marker="o",
                linewidth=2.2,
                markersize=6,
                color=K_COLOR[top_k],
                label=f"top-k {top_k}",
            )
        add_reference(ax, metric)
        ax.set_xticks(SIZES)
        ax.set_xlabel("Expander size (GPUs)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Best policy: {ylabel} vs. expander size")
        ax.legend(frameon=False)
        finish(fig, f"overview/best_{metric}_vs_size.svg")


def category_plot(points: list[dict], metric: str, xlabel: str, title: str, x_values: list[int], path: str) -> None:
    fig, ax = plt.subplots(figsize=(7.1, 4.5))
    for mode in MODES:
        selected = [row for row in points if row["mode"] == mode]
        by_x = {int(row["top_k"] if xlabel == "Top-k experts" else row["size"]): row for row in selected}
        ax.plot(
            x_values,
            [by_x[x][metric] for x in x_values],
            marker=MODE_MARKER[mode],
            linewidth=2.0,
            markersize=5.5,
            color=MODE_COLOR[mode],
            label=MODE_LABEL[mode] + (" (logical pairs)" if metric == "spread" and mode == "switch" else ""),
        )
    ax.set_xticks(x_values)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(METRICS[metric][0])
    ax.set_title(title)
    ax.legend(frameon=False)
    finish(fig, path)


def per_size(rows: list[dict]) -> None:
    for size in SIZES:
        points = [row for row in rows if row["size"] == size]
        for metric in METRICS:
            category_plot(
                points,
                metric,
                "Top-k experts",
                (
                    f"{size}-GPU degree-{points[0]['degree']} expander: "
                    f"{METRICS[metric][0]}"
                ),
                list(TOP_K),
                f"by_size/size_{size}_{metric}_vs_topk.svg",
            )


def per_k(rows: list[dict]) -> None:
    for top_k in TOP_K:
        points = [row for row in rows if row["top_k"] == top_k]
        for metric in METRICS:
            category_plot(
                points,
                metric,
                "Expander size (GPUs)",
                f"Top-k {top_k}: {METRICS[metric][0]}",
                list(SIZES),
                f"by_topk/topk_{top_k}_{metric}_vs_size.svg",
            )


def combined_topk8_spread_bw_tax(rows: list[dict]) -> None:
    points = [row for row in rows if row["top_k"] == 8]
    fig, spread_ax = plt.subplots(figsize=(7.6, 4.7))
    tax_ax = spread_ax.twinx()

    for mode in MODES:
        selected = sorted(
            (row for row in points if row["mode"] == mode),
            key=lambda row: row["size"],
        )
        sizes = [row["size"] for row in selected]
        spread_ax.plot(
            sizes,
            [row["spread"] for row in selected],
            color=MODE_COLOR[mode],
            marker=MODE_MARKER[mode],
            linewidth=2.0,
            markersize=5.5,
        )
        tax_ax.plot(
            sizes,
            [row["bw_tax"] for row in selected],
            color=MODE_COLOR[mode],
            marker=MODE_MARKER[mode],
            markerfacecolor="white",
            linestyle="--",
            linewidth=1.8,
            markersize=5.5,
        )

    spread_ax.set_xticks(SIZES)
    spread_ax.set_xlabel("Expander Size (GPUs)")
    spread_ax.set_ylabel("Maximum / Average\nLink Load")
    tax_ax.set_ylabel("Bandwidth Tax Traffic\nvs Switch")
    spread_ax.set_title("Top-k 8: Load Spread And Bandwidth Tax")
    spread_ax.tick_params(axis="both", labelsize=18)
    tax_ax.tick_params(axis="y", labelsize=18)
    spread_ax.xaxis.label.set_size(20)
    spread_ax.yaxis.label.set_size(20)
    tax_ax.yaxis.label.set_size(20)
    spread_ax.title.set_size(20)

    policy_handles = [
        Line2D(
            [0],
            [0],
            color=MODE_COLOR[mode],
            marker=MODE_MARKER[mode],
            linewidth=3.0,
            label=(
                "Switch"
                if mode == "switch"
                else {
                    "best": "BATON",
                    "bw_only": "Bandwidth Tax",
                    "no_opt": "No Optimization",
                }[mode]
            ),
        )
        # Matplotlib fills columns first. This ordering produces the visual
        # rows: Switch/BATON, then Bandwidth Tax/No Optimization.
        for mode in ("switch", "bw_only", "best", "no_opt")
    ]
    metric_handles = [
        Line2D(
            [0],
            [0],
            color="#333333",
            linestyle=linestyle,
            linewidth=2.5,
            label=label,
        )
        for linestyle, label in (
            ("-", "Load Spread"),
            ("--", "Bandwidth Tax"),
        )
    ]

    spread_low, spread_high = spread_ax.get_ylim()
    tax_low, tax_high = tax_ax.get_ylim()
    spread_ax.set_ylim(spread_low, spread_high + 0.62 * (spread_high - spread_low))
    tax_ax.set_ylim(tax_low, tax_high + 0.62 * (tax_high - tax_low))

    load_spread_legend = spread_ax.legend(
        handles=[metric_handles[0]],
        loc="upper left",
        frameon=False,
        fontsize=16,
        handletextpad=0.6,
    )
    tax_ax.legend(
        handles=[metric_handles[1]],
        loc="upper right",
        frameon=False,
        fontsize=16,
        ncol=1,
        handletextpad=0.6,
    )
    spread_ax.add_artist(load_spread_legend)
    spread_ax.legend(
        handles=policy_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.88),
        frameon=False,
        fontsize=16,
        ncol=2,
        columnspacing=1.4,
        handletextpad=0.5,
    )
    finish(fig, "by_topk/topk_8_spread_bw_tax_vs_size.svg")


def layered_columns(
    rows: list[dict],
    output: str = "columns/layered_wall_time_percent.svg",
) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.3))
    x = []
    labels = []
    gap = 0.9
    width = 0.72
    position = 0.0
    for size in SIZES:
        for top_k in TOP_K:
            x.append(position)
            labels.append(f"k={top_k}")
            point = {row["mode"]: row["wall_pct"] for row in rows if row["size"] == size and row["top_k"] == top_k}
            switch = point["switch"]
            best = point["best"]
            bw_only = point["bw_only"]
            no_opt = point["no_opt"]
            boundaries = (switch, best, bw_only, no_opt)
            bottoms = (0.0, switch, max(switch, best), max(switch, best, bw_only))
            heights = (
                switch,
                max(0.0, best - switch),
                max(0.0, bw_only - max(switch, best)),
                max(0.0, no_opt - max(switch, best, bw_only)),
            )
            for mode, bottom, height in zip(MODES, bottoms, heights):
                if height > 0:
                    ax.bar(position, height, width, bottom=bottom, color=MODE_COLOR[mode], edgecolor="white", linewidth=0.5)
            # Exact category boundaries make sub-100 wins and any ordering anomaly visible.
            for mode, value in zip(MODES, boundaries):
                ax.plot([position - width / 2, position + width / 2], [value, value], color=MODE_COLOR[mode], linewidth=1.5)
            for mode, value in (
                ("best", best),
                ("bw_only", bw_only),
                ("no_opt", no_opt),
            ):
                ax.annotate(
                    f"{value:.1f}%",
                    xy=(position, value),
                    xytext=(0, 1 if size == 16 and mode == "best" else 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    fontweight="bold",
                    color=MODE_COLOR[mode],
                )
            position += 1.0
        position += gap
    ax.set_xticks(x, labels)
    centers = [1.0, 4.0 + gap, 7.0 + 2 * gap]
    for center, size in zip(centers, SIZES):
        ax.text(center, -0.12, f"{size} GPUs", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10, fontweight="bold")
    ax.axhline(100, color="#333333", linewidth=1, linestyle="--")
    ax.set_ylabel("Collective Wall Time Overhead (Normalized vs Switch)")
    ax.set_title("Collective Wall Time Overhead By Expander Size And Top-k")
    handles = [plt.Rectangle((0, 0), 1, 1, color=MODE_COLOR[mode]) for mode in MODES]
    ax.legend(
        handles,
        [
            "Switch",
            "Best Load-Balanced Policy",
            "Bandwidth-Tax Only",
            "No Optimization",
        ],
        frameon=False,
        ncol=2,
    )
    finish(fig, output)


def full_forward_layered_rows() -> list[dict]:
    category_to_mode = {
        "switch": "switch",
        "expander_no_opt": "no_opt",
        "expander_bw_tax_only": "bw_only",
        "expander_weighted_tree_load_balancer": "best",
    }
    with FULL_FORWARD.open(newline="", encoding="utf-8") as handle:
        source = list(csv.DictReader(handle))
    rows = []
    for item in source:
        size = int(item["size"])
        top_k = int(item["top_k"])
        if size not in SIZES or top_k not in TOP_K:
            continue
        rows.append(
            {
                "size": size,
                "top_k": top_k,
                "mode": category_to_mode[item["category"]],
                "wall_pct": 100.0 * float(item["time_ratio_vs_switch_mean"]),
            }
        )
    expected = len(SIZES) * len(TOP_K) * len(MODES)
    if len(rows) != expected:
        raise RuntimeError(
            f"expected {expected} full-forward layered rows, found {len(rows)}"
        )
    return rows


def degree_wall_time() -> None:
    source = comparison_rows()
    by_degree = {
        degree: {
            int(row["top_k"]): float(row["weighted_tree_wall_time_ms"])
            for row in source
            if int(row["degree"]) == degree
        }
        for degree in (8, 16)
    }
    switch = {
        int(row["top_k"]): float(row["switch_wall_time_ms_mean"])
        for row in source
        if int(row["degree"]) == 8
    }
    fig, ax = plt.subplots(figsize=(7.1, 4.5))
    ax.plot(
        DEGREE_TOP_K,
        [switch[top_k] for top_k in DEGREE_TOP_K],
        color=DEGREE_SWITCH_COLOR,
        marker=MODE_MARKER["switch"],
        linewidth=2.2,
        markersize=6,
        label="Switch",
    )
    for degree in (8, 16):
        values = [by_degree[degree][top_k] for top_k in DEGREE_TOP_K]
        ax.plot(
            DEGREE_TOP_K,
            values,
            color=DEGREE_COLOR[degree],
            marker="D" if degree == 16 else "s",
            linewidth=2.2,
            markersize=6,
            label=f"Degree {degree} Expander",
        )
    ax.set_xticks(DEGREE_TOP_K)
    ax.set_xlabel("Top-k Experts")
    ax.set_ylabel("Collective Wall Time (ms)")
    ax.set_title("Expander 64: Wall Time Degree Impact")
    ax.legend(frameon=False)
    finish(fig, "degree_comparison/size_64_weighted_wall_time_by_degree.svg")

    fig, ax = plt.subplots(figsize=(7.1, 4.5))
    ax.plot(
        DEGREE_TOP_K,
        [0.0] * len(DEGREE_TOP_K),
        color=DEGREE_SWITCH_COLOR,
        marker=MODE_MARKER["switch"],
        linewidth=2.2,
        markersize=6,
        label="Switch",
    )
    for degree in (8, 16):
        values = [
            100.0 * (by_degree[degree][top_k] / switch[top_k] - 1.0)
            for top_k in DEGREE_TOP_K
        ]
        ax.plot(
            DEGREE_TOP_K,
            values,
            color=DEGREE_COLOR[degree],
            marker="D" if degree == 16 else "s",
            linewidth=2.2,
            markersize=6,
            label=f"Degree {degree} Expander",
        )
    ax.set_xticks(DEGREE_TOP_K)
    ax.set_xlabel("Top-k Experts")
    ax.set_ylabel("Collective Wall Time Overhead [%]")
    ax.set_title("Expander 64: Wall Time Degree Impact")
    ax.set_ylim(bottom=0.0)
    ax.legend(frameon=False)
    finish(
        fig,
        "degree_comparison/size_64_weighted_wall_time_by_degree_normalized.svg",
    )

    path = OUT / "degree_comparison/size_64_weighted_wall_time_by_degree.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "top_k",
                "switch_ms",
                "degree8_weighted_ms",
                "degree16_weighted_ms",
                "degree8_overhead_percent_vs_switch",
                "degree16_overhead_percent_vs_switch",
            ),
        )
        writer.writeheader()
        for top_k in DEGREE_TOP_K:
            writer.writerow(
                {
                    "top_k": top_k,
                    "switch_ms": switch[top_k],
                    "degree8_weighted_ms": by_degree[8][top_k],
                    "degree16_weighted_ms": by_degree[16][top_k],
                    "degree8_overhead_percent_vs_switch": (
                        100.0 * (by_degree[8][top_k] / switch[top_k] - 1.0)
                    ),
                    "degree16_overhead_percent_vs_switch": (
                        100.0 * (by_degree[16][top_k] / switch[top_k] - 1.0)
                    ),
                }
            )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    configure()
    rows = build_data()
    overview(rows)
    per_size(rows)
    per_k(rows)
    combined_topk8_spread_bw_tax(rows)
    layered_columns(rows)
    layered_columns(
        full_forward_layered_rows(),
        "columns/layered_wall_time_percent_full_forward.svg",
    )
    degree_wall_time()
    count = len(list(OUT.rglob("*.svg")))
    print(f"Wrote {count} SVGs and {count} PDFs to {OUT}")


if __name__ == "__main__":
    main()
