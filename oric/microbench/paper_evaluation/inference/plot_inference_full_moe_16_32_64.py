#!/usr/bin/env python3
"""Plot the switch-normalized 16/32/64-GPU full-MoE inference matrix."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-inference-full-moe")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter


HERE = Path(__file__).resolve().parent
MICROBENCH = HERE.parents[1]
RESULTS = MICROBENCH / "reproducibility2/inference/results/mc1_t1000"
SMALL = RESULTS / "16_32/summary.csv"
LARGE = RESULTS / "64/summary.csv"
OUT = HERE / "figures/inference_full_moe_16_32_64"

SIZES = (16, 32, 64)
TOKENS = (64, 128, 256)
TOP_K = (8, 10, 12)
SYSTEMS = ("switch", "baton", "naive")
CATEGORY_TO_SYSTEM = {
    "switch": "switch",
    "expander_weighted_tree_load_balancer": "baton",
    "expander_no_opt": "naive",
}
LABEL = {
    "switch": "Switch",
    "baton": "BATON",
    "naive": "Min-Hop",
}
COLOR = {
    "switch": "#FFFFFF",
    "baton": "#0173B2",
    "naive": "#DE8F05",
}
GROUP_BACKGROUND = {
    16: "#EAF2F8",
    32: "#FBF3E4",
    64: "#EAF6F0",
}


def configure() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 26,
        "axes.titlesize": 32,
        "axes.labelsize": 32,
        "xtick.labelsize": 27,
        "ytick.labelsize": 28,
        "legend.fontsize": 30,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def load_rows(
    small: Path, large: Path,
) -> dict[tuple[int, int, int, str], dict[str, float]]:
    rows: dict[tuple[int, int, int, str], dict[str, float]] = {}
    for path in (small, large):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["engine"] != "astra" or row["phase"] != "both":
                    continue
                category = row["category"]
                if category not in CATEGORY_TO_SYSTEM:
                    continue
                key = (
                    int(row["size"]),
                    int(row["tokens_per_gpu"]),
                    int(row["top_k"]),
                    CATEGORY_TO_SYSTEM[category],
                )
                rows[key] = {
                    "wall_time_ms": float(row["wall_time_ms_mean"]),
                    "ratio_to_switch": float(row["time_ratio_vs_switch_mean"]),
                }
    expected = {
        (size, tokens, top_k, system)
        for size in SIZES
        for tokens in TOKENS
        for top_k in TOP_K
        for system in SYSTEMS
    }
    if set(rows) != expected:
        raise RuntimeError(
            f"incomplete inference data: missing={expected - set(rows)}, "
            f"extra={set(rows) - expected}"
        )
    return rows


def group_positions() -> tuple[list[float], list[str]]:
    positions: list[float] = []
    labels: list[str] = []
    position = 0.0
    for size in SIZES:
        for index, top_k in enumerate(TOP_K):
            positions.append(position)
            label = str(top_k)
            if index == 1:
                label += f"\n\n{size} GPUs"
            labels.append(label)
            position += 1.0
        position += 0.75
    return positions, labels


def baton_result_label(total_ratio: float) -> str:
    """Match the BATON-only fractional labels used by the training figure."""
    inverse_ratio = 1.0 / total_ratio
    if inverse_ratio <= 1.0:
        performance_fraction = 1.0 / inverse_ratio - 1.0
    else:
        performance_fraction = -(inverse_ratio - 1.0)
    if abs(performance_fraction) < 0.005:
        return "0.00"
    return f"{performance_fraction:+.2f}"


def save_snapshot(
    rows: dict[tuple[int, int, int, str], dict[str, float]],
    output: Path,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "inference_full_moe_normalized_to_switch_by_tokens.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "tokens_per_gpu", "size", "top_k", "system",
            "wall_time_ms", "ratio_to_switch",
        ))
        writer.writeheader()
        for tokens in TOKENS:
            for size in SIZES:
                for top_k in TOP_K:
                    for system in SYSTEMS:
                        point = rows[(size, tokens, top_k, system)]
                        writer.writerow({
                            "tokens_per_gpu": tokens,
                            "size": size,
                            "top_k": top_k,
                            "system": LABEL[system],
                            **point,
                        })


def plot(
    rows: dict[tuple[int, int, int, str], dict[str, float]], output: Path,
) -> None:
    positions, labels = group_positions()
    figure, axes = plt.subplots(
        1, 3, figsize=(21.0, 7.0), sharey=True,
        gridspec_kw={"wspace": 0.0},
    )
    width = 0.27
    maximum = max(point["ratio_to_switch"] for point in rows.values())
    for index, (axis, tokens) in enumerate(zip(axes, TOKENS)):
        for group, (size, top_k) in enumerate(
            (size, top_k) for size in SIZES for top_k in TOP_K
        ):
            for offset, system in zip((-width, 0.0, width), SYSTEMS):
                point = rows[(size, tokens, top_k, system)]
                axis.bar(
                    positions[group] + offset,
                    point["ratio_to_switch"],
                    width=width,
                    color=COLOR[system],
                    edgecolor="#222222",
                    linewidth=0.7,
                    zorder=3,
                )
        for boundary in (
            (positions[2] + positions[3]) / 2,
            (positions[5] + positions[6]) / 2,
        ):
            axis.axvline(boundary, color="#777777", linewidth=0.6, alpha=0.45)
        axis.axhline(1.0, color="#444444", linestyle="--", linewidth=0.9)
        axis.set_xticks(positions, labels)
        axis.set_title(f"{tokens} Tokens/GPU", pad=12)
        axis.set_ylim(0.0, maximum + 0.10)
        axis.grid(axis="x", visible=False)
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axes[0].set_ylabel("Normalized MoE Block\nWall Time")
    handles = [
        Patch(
            facecolor=COLOR[system],
            edgecolor="#222222",
            linewidth=0.8,
            label=LABEL[system],
        )
        for system in SYSTEMS
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        columnspacing=1.6,
        handlelength=1.7,
    )
    figure.supxlabel("Top-k", fontsize=30, y=0.015)
    figure.subplots_adjust(left=0.074, right=0.995, bottom=0.28, top=0.78)
    stem = output / "inference_full_moe_normalized_to_switch_by_tokens"
    figure.savefig(
        stem.with_suffix(".svg"), format="svg", bbox_inches="tight", facecolor="white"
    )
    figure.savefig(
        stem.with_suffix(".pdf"), format="pdf", bbox_inches="tight", facecolor="white"
    )
    plt.close(figure)


def plot_vertical(
    rows: dict[tuple[int, int, int, str], dict[str, float]], output: Path,
    *,
    annotate_baton_only: bool = False,
) -> None:
    """Stack token counts and show shared size/top-k notation only once."""
    positions, labels = group_positions()
    figure, axes = plt.subplots(
        3, 1, figsize=(10.164, 6.48), sharex=True, sharey=False,
        gridspec_kw={"hspace": 0.0},
    )
    width = 0.27
    maximum = max(point["ratio_to_switch"] for point in rows.values())
    boundaries = (
        (positions[2] + positions[3]) / 2,
        (positions[5] + positions[6]) / 2,
    )
    left, right = -0.62, positions[-1] + 0.62
    for index, (axis, tokens) in enumerate(zip(axes, TOKENS)):
        for group, (size, top_k) in enumerate(
            (size, top_k) for size in SIZES for top_k in TOP_K
        ):
            for offset, system in zip((-width, 0.0, width), SYSTEMS):
                point = rows[(size, tokens, top_k, system)]
                axis.bar(
                    positions[group] + offset,
                    point["ratio_to_switch"],
                    width=width,
                    color=COLOR[system],
                    edgecolor="#222222",
                    linewidth=0.65,
                    zorder=3,
                )
                if annotate_baton_only and system == "baton":
                    axis.text(
                        positions[group] + offset,
                        point["ratio_to_switch"] + 0.02,
                        baton_result_label(point["ratio_to_switch"]),
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=14,
                        fontweight="normal",
                        color="#222222",
                        clip_on=False,
                        zorder=5,
                    )
        for boundary in boundaries:
            axis.axvline(boundary, color="#777777", linewidth=0.55, alpha=0.45)
        axis.axhline(1.0, color="#444444", linestyle="--", linewidth=0.8)
        axis.text(
            0.015, 0.94, f"{tokens} Tokens/GPU",
            transform=axis.transAxes,
            ha="left", va="top",
            fontsize=20,
            zorder=6,
        )
        axis.set_xlim(left, right)
        axis.set_ylim(0.0, maximum + (0.55 if annotate_baton_only else 0.10))
        axis.grid(axis="x", visible=False)
        axis.set_yticks((0.0, 1.0, 2.0))
        axis.set_yticklabels(
            ("0.00", "1.00", "2.00") if index == len(TOKENS) - 1
            else ("", "1.00", "2.00")
        )
        axis.label_outer()
    vertical_labels = []
    for group_index, label in enumerate(labels):
        top_k, *size_label = label.split("\n\n", 1)
        # Write each size group as "k=8, 10, 12" while keeping every value
        # centered beneath its corresponding group of policy bars.
        top_k_label = f"k={top_k}" if group_index % len(TOP_K) == 0 else top_k
        vertical_labels.append(
            top_k_label + (f"\n{size_label[0]}" if size_label else "")
        )
    axes[-1].set_xticks(positions, vertical_labels)
    for axis in axes:
        axis.tick_params(axis="y", labelsize=20)
    # The inference figure is wider than the reference figure. Scale these
    # labels by the output-width ratio so they match at equal paper width.
    axes[-1].tick_params(axis="x", labelsize=22.4)
    figure.supylabel(
        "Normalized MoE Block\nWall Time", fontsize=27.3, x=0.015,
        linespacing=0.8, multialignment="center",
    )
    handles = [
        Patch(
            facecolor=COLOR[system],
            edgecolor="#222222",
            linewidth=0.8,
            label=LABEL[system],
        )
        for system in SYSTEMS
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.6,
        fontsize=17,
    )
    figure.subplots_adjust(left=0.18, right=0.995, bottom=0.22, top=0.92)
    stem_name = "inference_full_moe_normalized_to_switch_by_tokens_vertical"
    if annotate_baton_only:
        stem_name += "_with_baton_values"
    stem = output / stem_name
    figure.savefig(
        stem.with_suffix(".svg"), format="svg", bbox_inches="tight", facecolor="white"
    )
    figure.savefig(
        stem.with_suffix(".pdf"), format="pdf", bbox_inches="tight", facecolor="white"
    )
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small-summary", type=Path, default=SMALL)
    parser.add_argument("--large-summary", type=Path, default=LARGE)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure()
    rows = load_rows(args.small_summary, args.large_summary)
    save_snapshot(rows, args.output_dir)
    plot(rows, args.output_dir)
    plot_vertical(rows, args.output_dir)
    plot_vertical(rows, args.output_dir, annotate_baton_only=True)
    print(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
