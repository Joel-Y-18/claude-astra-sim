#!/usr/bin/env python3
"""Plot normalized full-forward inference wall time for 16/32 GPUs."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-inference-paper-eval")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
MICROBENCH = HERE.parents[1]
DEFAULT_RESULTS = (
    MICROBENCH / "reproducibility2/inference/results/mc1_t1000/16_32/summary.csv"
)
DEFAULT_OUTPUT = HERE / "figures/inference_weighted_tree_16_32"
SIZES = (16, 32)
TOKENS = (64, 128, 256)
TOP_K = (8, 10, 12)
K_MARKER = {8: "o", 10: "s", 12: "^"}
K_COLOR = {8: "#0173B2", 10: "#DE8F05", 12: "#029E73"}
POLICIES = (
    "expander_weighted_tree_load_balancer",
    "expander_no_opt",
)
POLICY_LABEL = {
    "expander_weighted_tree_load_balancer": "BATON",
    "expander_no_opt": "Naïve Routing",
}
POLICY_STYLE = {
    "expander_weighted_tree_load_balancer": "-",
    "expander_no_opt": "--",
}


def load_points(path: Path) -> dict[tuple[str, int, int, int], float]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = [
        row
        for row in rows
        if row["engine"] == "astra"
        and row["phase"] == "both"
        and row["category"] in POLICIES
    ]
    points = {
        (
            row["category"],
            int(row["size"]),
            int(row["tokens_per_gpu"]),
            int(row["top_k"]),
        ):
        100.0 * (float(row["time_ratio_vs_switch_mean"]) - 1.0)
        for row in selected
    }
    expected = {
        (policy, size, tokens, top_k)
        for policy in POLICIES
        for size in SIZES
        for tokens in TOKENS
        for top_k in TOP_K
    }
    if set(points) != expected:
        raise RuntimeError(
            f"incomplete inference summary: missing={expected - set(points)}, "
            f"extra={set(points) - expected}"
        )
    return points


def write_snapshot(
    path: Path,
    points: dict[tuple[str, int, int, int], float],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "policy",
                "gpus",
                "tokens_per_gpu",
                "top_k",
                "overhead_percent_vs_switch",
            ),
        )
        writer.writeheader()
        for policy in POLICIES:
            for size in SIZES:
                for top_k in TOP_K:
                    for tokens in TOKENS:
                        writer.writerow({
                            "policy": POLICY_LABEL[policy],
                            "gpus": size,
                            "tokens_per_gpu": tokens,
                            "top_k": top_k,
                            "overhead_percent_vs_switch": points[
                                (policy, size, tokens, top_k)
                            ],
                        })


def plot(points: dict[tuple[str, int, int, int], float], output: Path) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.5), sharey=True)
    for ax, size in zip(axes, SIZES):
        for policy in POLICIES:
            for top_k in TOP_K:
                ax.plot(
                    TOKENS,
                    [
                        points[(policy, size, tokens, top_k)]
                        for tokens in TOKENS
                    ],
                    color=K_COLOR[top_k],
                    linestyle=POLICY_STYLE[policy],
                    marker=K_MARKER[top_k],
                    markerfacecolor=K_COLOR[top_k],
                    markeredgecolor=K_COLOR[top_k],
                    markeredgewidth=1.4,
                    linewidth=2.1,
                    markersize=6.5,
                )
        ax.axhline(0.0, color="#555555", linestyle=":", linewidth=1.5)
        ax.set_xticks(TOKENS)
        ax.set_xlabel("Tokens Per GPU")
        ax.set_title(f"{size}-GPU Expander")
        ax.set_ylim(0.0, max(points.values()) + 10.0)
    axes[0].set_ylabel("Collective Wall Time Overhead [%]")
    legend_handles = [
        Line2D(
            [0], [0],
            color=K_COLOR[top_k],
            marker=K_MARKER[top_k],
            linewidth=2.1,
            markersize=6.5,
            label=f"k={top_k}",
        )
        for top_k in TOP_K
    ] + [
        Line2D(
            [0], [0],
            color="#444444",
            linestyle=POLICY_STYLE[policy],
            linewidth=2.1,
            label=POLICY_LABEL[policy],
        )
        for policy in POLICIES
    ]
    fig.legend(
        handles=legend_handles,
        frameon=False,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    output.mkdir(parents=True, exist_ok=True)
    stem = output / "inference_full_path_normalized_16_32"
    fig.savefig(stem.with_suffix(".svg"), format="svg", bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)
    write_snapshot(stem.with_suffix(".csv"), points)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    plot(load_points(args.results.resolve()), args.output_dir.resolve())
    print(args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
