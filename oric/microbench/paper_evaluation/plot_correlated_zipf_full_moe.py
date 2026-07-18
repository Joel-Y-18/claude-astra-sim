#!/usr/bin/env python3
"""Plot the ASTRA full-MoE correlated-Zipf, DSv3, and Qwen3 results."""

from __future__ import annotations

import csv
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
STUDY = HERE / "artifacts/correlated_zipf_topology/16n"
RESULTS = STUDY / "full_moe_mc1_t1000/results.csv"
FIGURES = STUDY / "full_moe_mc1_t1000/figures"
SEED = 0xDEADBEEF

AXIS_LABEL_SIZE = 22
X_TICK_LABEL_SIZE = 18
Y_TICK_LABEL_SIZE = 20
LEGEND_SIZE = 17
WALL_TEXT_SCALE = 3.4 / 4.2

DESIGNS = (
    ("shared_switch", "Switch", "#79706E"),
    ("expander_weighted_tree_uniform_train", "BATON", "#4C78A8"),
    ("expander_naive_routing", "Min-Hop", "#E45756"),
    ("optimized_graph_8_naive", "Topology Optimized", "#F58518"),
    ("topology_optimized_weighted_routing", "Topology Optimized, BATON", "#54A24B"),
)


def recorded_points(full_moe_root: Path, rows: list[dict[str, str]]) -> list[dict[str, object]]:
    dsv3_payload = json.loads(
        (full_moe_root / "dsv3/traffic/endpoint_matrix_s0_seeddeadbeef.json").read_text(
            encoding="utf-8"
        )
    )
    dsv3_matrix = np.asarray(dsv3_payload["matrix_bytes"], dtype=np.float64)
    dsv3_values = dsv3_matrix[~np.eye(dsv3_matrix.shape[0], dtype=bool)]
    qwen_rows = [row for row in rows if row["workload_group"] == "Qwen3"]
    qwen_cvs = {float(row["endpoint_cv"]) for row in qwen_rows}
    if len(qwen_cvs) != 1:
        raise ValueError(f"expected one Qwen3 endpoint CV, found {sorted(qwen_cvs)}")
    return [
        {"label": "DSv3", "marker": "D", "cv": float(dsv3_values.std() / dsv3_values.mean())},
        {"label": "Qwen3", "marker": "s", "cv": qwen_cvs.pop()},
    ]


def load_rows(results: Path) -> list[dict[str, str]]:
    rows = list(csv.DictReader(results.open(encoding="utf-8")))
    if len(rows) != 40:
        raise ValueError(f"expected 40 full-MoE rows, found {len(rows)}")
    if {row["phase"] for row in rows} != {"both"}:
        raise ValueError("full-MoE plot received a non-both phase")
    if {row["engine"] for row in rows} != {"astra_sim"}:
        raise ValueError("full-MoE plot received a non-ASTRA result")
    return rows


def save(figure: plt.Figure, figures: Path, stem: str) -> tuple[Path, Path]:
    figures.mkdir(parents=True, exist_ok=True)
    svg = figures / f"{stem}.svg"
    pdf = figures / f"{stem}.pdf"
    figure.savefig(svg, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    figure.savefig(pdf, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    return svg, pdf


def plot(
    study: Path, results: Path, figures: Path, *, normalized: bool,
) -> tuple[Path, Path]:
    rows = load_rows(results)
    summary = json.loads((study / "summary.json").read_text(encoding="utf-8"))
    points = summary["points"]
    alphas = [float(point["alpha"]) for point in points]
    x_values = [float(point["mean_pair_cv_across_seeds"]) for point in points]

    synthetic = [row for row in rows if row["workload_group"] == "synthetic"]
    by_case = {}
    for row in synthetic:
        realized = float(row["skew_exponent"])
        calibrated = min(alphas, key=lambda alpha: abs(alpha - realized))
        if abs(calibrated - realized) > 1e-8:
            raise ValueError(f"result alpha {realized} does not match the calibration")
        by_case[(calibrated, row["design"])] = float(row["wall_time_ms"])
    switch_by_alpha = {alpha: by_case[(alpha, "shared_switch")] for alpha in alphas}
    plotted_designs = [item for item in DESIGNS if not (normalized and item[0] == "shared_switch")]

    figure, axis = plt.subplots(figsize=(7.7, 3.4))
    for design, label, color in plotted_designs:
        values = [by_case[(alpha, design)] for alpha in alphas]
        if normalized:
            values = [value / switch_by_alpha[alpha] - 1.0 for alpha, value in zip(alphas, values)]
        axis.plot(
            x_values, values, marker="o", markersize=5.5, linewidth=2.0,
            label=label, color=color,
        )

    recorded = recorded_points(results.parent, rows)
    full_by_workload: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        if row["workload_group"] in ("DSv3", "Qwen3"):
            full_by_workload[row["workload_group"]][row["design"]] = float(row["wall_time_ms"])
    color_by_design = {design: color for design, _label, color in DESIGNS}
    for point in recorded:
        label = str(point["label"])
        x = float(point["cv"])
        axis.axvline(x, color="#79706E", linewidth=1.2, linestyle=":", alpha=0.65, zorder=0)
        switch = full_by_workload[label]["shared_switch"]
        for design, _design_label, _color in plotted_designs:
            value = full_by_workload[label][design]
            if normalized:
                value = value / switch - 1.0
            axis.scatter(
                [x], [value], marker=str(point["marker"]), s=62,
                color=color_by_design[design], edgecolor="#252525",
                linewidth=0.8, zorder=6,
            )

    axis.set_xlabel(
        r"Endpoint Traffic Coefficient of Variation ($\sigma/\mu$)",
        fontsize=AXIS_LABEL_SIZE * WALL_TEXT_SCALE,
    )
    axis.set_ylabel(
        "MoE Block Wall Time\nOverhead" if normalized else "MoE Block Wall Time\n(ms)",
        fontsize=AXIS_LABEL_SIZE * WALL_TEXT_SCALE,
    )
    if normalized:
        axis.set_ylim(bottom=0.0)
    else:
        axis.set_ylim(bottom=14.9, top=axis.get_ylim()[1] * 1.06)
    ticks = np.asarray([
        x_values[0], x_values[2], x_values[3], x_values[4], x_values[-1],
        *(float(point["cv"]) for point in recorded),
    ])
    ticks = np.unique(np.round(ticks, 2))
    axis.set_xticks(ticks, [f"{value:.2f}" for value in ticks])
    axis.tick_params(axis="x", labelsize=X_TICK_LABEL_SIZE * WALL_TEXT_SCALE)
    axis.tick_params(axis="y", labelsize=Y_TICK_LABEL_SIZE * WALL_TEXT_SCALE)
    axis.grid(alpha=0.25)

    policy_handles, policy_labels = axis.get_legend_handles_labels()
    workload_handles = [
        Line2D(
            [], [], linestyle="none", marker=str(point["marker"]), markersize=7,
            markerfacecolor="#B9B4B2", markeredgecolor="#252525",
            markeredgewidth=0.8, label=str(point["label"]),
        )
        for point in recorded
    ]
    axis.legend(
        handles=[*policy_handles, *workload_handles],
        labels=[*policy_labels, *(str(point["label"]) for point in recorded)],
        frameon=False, ncol=3, columnspacing=0.8,
        fontsize=LEGEND_SIZE * WALL_TEXT_SCALE,
        loc="lower left", bbox_to_anchor=(-0.08, 1.02),
        borderaxespad=0.0, borderpad=0.1,
    )
    figure.subplots_adjust(left=0.105, right=0.985, bottom=0.15, top=0.79)
    stem = (
        "correlated_zipf_astra_full_moe_relative_to_switch_vs_cv"
        if normalized else "correlated_zipf_astra_full_moe_wall_time_vs_cv"
    )
    outputs = save(figure, figures, stem)
    plt.close(figure)
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-root", type=Path, default=STUDY)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for output in (
        *plot(args.study_root, args.results, args.output_dir, normalized=False),
        *plot(args.study_root, args.results, args.output_dir, normalized=True),
    ):
        print(output)


if __name__ == "__main__":
    main()
