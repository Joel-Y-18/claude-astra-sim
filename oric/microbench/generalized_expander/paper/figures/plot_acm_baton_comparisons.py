#!/usr/bin/env python3
"""Create ACM-ready BATON-normalized routing and full-MoE comparisons."""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-acm-baton")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import plot_requested_16_32_64 as source


HERE = Path(__file__).resolve().parent
GENERALIZED = HERE.parents[1]
PAPER_EVAL = GENERALIZED.parent / "paper_evaluation"
FULL_FORWARD = (
    PAPER_EVAL
    / "artifacts/training_full_forward_16_32_64_degree8/summary.csv"
)
OUT = HERE / "requested_16_32_64/acm_baton_comparisons"
DEGREE_OUT = HERE / "requested_16_32_64/degree_comparison"

SIZES = (16, 32, 64)
TOP_K = (8, 10, 12)
BAR_SYSTEMS = ("switch", "baton", "direct")
PHASES = ("dispatch", "compute", "combine")

LABEL = {
    "switch": "Switch",
    "baton": "BATON",
    "direct": "Direct Routing (No Opt.)",
    "bw_only": "Bandwidth-Tax Only",
}
COLOR = {
    "switch": "#FFFFFF",
    # Seaborn colorblind palette, with Switch kept white for the bar figures.
    "baton": "#0173B2",
    "direct": "#DE8F05",
    "bw_only": "#029E73",
}
MARKER = {"baton": "D", "direct": "s", "bw_only": "o"}
HATCH = {"dispatch": "////", "compute": "....", "combine": "xxxx"}


def configure() -> None:
    """Use compact, embedded, publication-readable ACM figure typography."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.8,
            "hatch.linewidth": 0.65,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_pair(fig: plt.Figure, stem: str, output_dir: Path = OUT) -> None:
    """Keep standalone SVG titles and omit redundant global titles in PDFs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / stem
    fig.tight_layout(pad=0.45)
    fig.savefig(path.with_suffix(".svg"), format="svg", bbox_inches="tight")
    if fig._suptitle is not None:
        fig._suptitle.set_text("")
    for axis in fig.axes:
        axis.set_title("")
    fig.tight_layout(pad=0.45)
    fig.savefig(path.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def dispatch_rows() -> dict[tuple[int, int, str], dict[str, float]]:
    mode_to_system = {
        "switch": "switch",
        "best": "baton",
        "no_opt": "direct",
        "bw_only": "bw_only",
    }
    raw = source.small_rows(16) + source.small_rows(32) + source.large_rows()
    rows = {
        (int(row["size"]), int(row["top_k"]), mode_to_system[row["mode"]]): {
            "wall_ms": float(row["wall_ms"]),
            "ratio_to_switch": float(row["wall_pct"]) / 100.0,
        }
        for row in raw
    }
    expected = {
        (size, top_k, system)
        for size in SIZES
        for top_k in TOP_K
        for system in (*BAR_SYSTEMS, "bw_only")
    }
    if set(rows) != expected:
        raise RuntimeError(
            f"incomplete dispatch data: missing={expected - set(rows)}, "
            f"extra={set(rows) - expected}"
        )
    return rows


def full_rows() -> dict[tuple[int, int, str], dict[str, float]]:
    category_to_system = {
        "switch": "switch",
        "expander_weighted_tree_load_balancer": "baton",
        "expander_no_opt": "direct",
        "expander_bw_tax_only": "bw_only",
    }
    with FULL_FORWARD.open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    rows = {
        (
            int(row["size"]),
            int(row["top_k"]),
            category_to_system[row["category"]],
        ): {
            "wall_ms": float(row["wall_time_ms_mean"]),
            # Recomputed below from the matching Switch wall time. The source
            # summary's stored ratio can retain a stale baseline after wall
            # times are replaced or re-aggregated.
            "ratio_to_switch": 0.0,
        }
        for row in source_rows
    }
    expected = {
        (size, top_k, system)
        for size in SIZES
        for top_k in TOP_K
        for system in (*BAR_SYSTEMS, "bw_only")
    }
    if set(rows) != expected:
        raise RuntimeError(
            f"incomplete full-MoE data: missing={expected - set(rows)}, "
            f"extra={set(rows) - expected}"
        )
    for size in SIZES:
        for top_k in TOP_K:
            switch_wall_ms = rows[(size, top_k, "switch")]["wall_ms"]
            if switch_wall_ms <= 0.0:
                raise RuntimeError(
                    f"non-positive full-MoE Switch wall time for {size=}, {top_k=}"
                )
            for system in (*BAR_SYSTEMS, "bw_only"):
                rows[(size, top_k, system)]["ratio_to_switch"] = (
                    rows[(size, top_k, system)]["wall_ms"] / switch_wall_ms
                )
    return rows


def group_positions() -> tuple[list[float], list[str]]:
    positions: list[float] = []
    labels: list[str] = []
    position = 0.0
    for size in SIZES:
        for index, top_k in enumerate(TOP_K):
            positions.append(position)
            label = f"k={top_k}"
            if index == 1:
                label += f"\n\n{size} GPUs"
            labels.append(label)
            position += 1.0
        position += 0.75
    return positions, labels


def system_legend() -> list[Patch]:
    return [
        Patch(
            facecolor=COLOR[system],
            edgecolor="#222222",
            linewidth=0.8,
            label=LABEL[system],
        )
        for system in BAR_SYSTEMS
    ]


def format_grouped_axis(
    ax: plt.Axes,
    positions: list[float],
    labels: list[str],
    *,
    reference: float = 100.0,
    ylabel: str = "Collective Wall Time (BATON = 100%)",
) -> None:
    ax.set_xticks(positions, labels)
    for boundary in ((positions[2] + positions[3]) / 2, (positions[5] + positions[6]) / 2):
        ax.axvline(boundary, color="#777777", linewidth=0.55, alpha=0.45)
    ax.axhline(reference, color="#444444", linestyle="--", linewidth=0.8)
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0.0)
    ax.grid(axis="x", visible=False)


def signed_label(value: float) -> str:
    if abs(value) < 0.05:
        return "0%"
    return f"{value:+.1f}%"


def signed_performance(time_ratio_to_reference: float) -> float:
    """Positive speedup or negative slowdown relative to a reference."""
    if time_ratio_to_reference <= 0.0:
        raise ValueError("time ratio must be positive")
    if time_ratio_to_reference <= 1.0:
        return 100.0 * (1.0 / time_ratio_to_reference - 1.0)
    return -100.0 * (time_ratio_to_reference - 1.0)


def add_bar_result(
    ax: plt.Axes,
    x: float,
    total: float,
    *,
    fontsize: float = 7,
    fontweight: str = "bold",
) -> None:
    # total is alternative/BATON. Report BATON's performance relative to the
    # alternative, using the conventional denominator for speedup/slowdown.
    baton_over_alternative = 100.0 / total
    ax.text(
        x,
        total + 2.0,
        signed_label(signed_performance(baton_over_alternative)),
        ha="center",
        va="bottom",
        rotation=90,
        fontsize=fontsize,
        fontweight=fontweight,
        color="#222222",
        clip_on=False,
    )


def add_fractional_bar_result(
    ax: plt.Axes,
    x: float,
    total_ratio: float,
    *,
    align_to_reference: bool = False,
    fontsize: float = 14,
) -> None:
    """Annotate signed BATON performance as a fraction with two decimals."""
    performance_fraction = signed_performance(1.0 / total_ratio) / 100.0
    label = "0.00" if abs(performance_fraction) < 0.005 else f"{performance_fraction:+.2f}"
    anchor = 1.0 if align_to_reference else total_ratio
    ax.text(
        x,
        anchor + 0.02,
        label,
        ha="center",
        va="bottom",
        rotation=90,
        fontsize=fontsize,
        fontweight="normal",
        color="#222222",
        clip_on=False,
    )


def plot_dispatch(
    rows: dict[tuple[int, int, str], dict[str, float]],
    *,
    annotate: bool = False,
) -> list[dict]:
    fig, ax = plt.subplots(figsize=(7.05, 3.05))
    positions, labels = group_positions()
    width = 0.235
    records: list[dict] = []
    maximum = 0.0
    for group, (size, top_k) in enumerate(
        (size, top_k) for size in SIZES for top_k in TOP_K
    ):
        baton_ratio = rows[(size, top_k, "baton")]["ratio_to_switch"]
        for offset, system in zip((-width, 0.0, width), BAR_SYSTEMS):
            point = rows[(size, top_k, system)]
            normalized = 100.0 * point["ratio_to_switch"] / baton_ratio
            ax.bar(
                positions[group] + offset,
                normalized,
                width=width,
                color=COLOR[system],
                edgecolor="#222222",
                linewidth=0.65,
                zorder=3,
            )
            maximum = max(maximum, normalized)
            if annotate:
                add_bar_result(ax, positions[group] + offset, normalized)
            records.append(
                {
                    "size": size,
                    "top_k": top_k,
                    "system": system,
                    "wall_time_ms": point["wall_ms"],
                    "ratio_to_switch": point["ratio_to_switch"],
                    "percent_of_baton": normalized,
                    "baton_signed_performance_percent_vs_system": (
                        signed_performance(100.0 / normalized)
                    ),
                }
            )
    format_grouped_axis(ax, positions, labels)
    ax.set_title("Dispatch Wall Time Normalized to BATON")
    ax.legend(handles=system_legend(), loc="upper left", ncol=3, frameon=False)
    if annotate:
        ax.set_ylim(0.0, maximum + 30.0)
    save_pair(
        fig,
        "dispatch_baton_normalized_grouped_with_percent_results"
        if annotate
        else "dispatch_baton_normalized_grouped",
    )
    return records


def plot_full_moe_totals(
    full: dict[tuple[int, int, str], dict[str, float]],
    *,
    annotate: bool = False,
) -> list[dict]:
    """Plot full-MoE totals without the phase-breakdown hatching."""
    fig, ax = plt.subplots(figsize=(7.05, 3.05))
    positions, labels = group_positions()
    width = 0.235
    records: list[dict] = []
    maximum = 0.0
    for group, (size, top_k) in enumerate(
        (size, top_k) for size in SIZES for top_k in TOP_K
    ):
        baton_ratio = full[(size, top_k, "baton")]["ratio_to_switch"]
        for offset, system in zip((-width, 0.0, width), BAR_SYSTEMS):
            point = full[(size, top_k, system)]
            normalized = 100.0 * point["ratio_to_switch"] / baton_ratio
            ax.bar(
                positions[group] + offset,
                normalized,
                width=width,
                color=COLOR[system],
                edgecolor="#222222",
                linewidth=0.65,
                zorder=3,
            )
            maximum = max(maximum, normalized)
            if annotate:
                add_bar_result(ax, positions[group] + offset, normalized)
            records.append(
                {
                    "size": size,
                    "top_k": top_k,
                    "system": system,
                    "full_wall_time_ms": point["wall_ms"],
                    "ratio_to_switch": point["ratio_to_switch"],
                    "percent_of_baton": normalized,
                    "baton_signed_performance_percent_vs_system": (
                        signed_performance(100.0 / normalized)
                    ),
                    "extrapolated": (
                        system == "direct" and size == 64 and top_k in (10, 12)
                    ),
                }
            )
    format_grouped_axis(ax, positions, labels)
    ax.set_title("Full MoE Wall Time Normalized to BATON")
    ax.legend(handles=system_legend(), loc="upper left", ncol=3, frameon=False)
    if annotate:
        ax.set_ylim(0.0, maximum + 30.0)
    save_pair(
        fig,
        "full_moe_baton_normalized_grouped_with_percent_results"
        if annotate
        else "full_moe_baton_normalized_grouped",
    )
    return records


def phase_components(
    dispatch: dict[tuple[int, int, str], dict[str, float]],
    full: dict[tuple[int, int, str], dict[str, float]],
    size: int,
    top_k: int,
    system: str,
) -> dict[str, float]:
    dispatch_ms = dispatch[(size, top_k, system)]["wall_ms"]
    combine_ms = dispatch_ms
    full_ms = full[(size, top_k, system)]["wall_ms"]
    compute_ms = full_ms - dispatch_ms - combine_ms
    if compute_ms < -1e-9:
        raise RuntimeError(
            f"negative compute remainder for {size=}, {top_k=}, {system=}: "
            f"full={full_ms}, dispatch={dispatch_ms}, combine={combine_ms}"
        )
    return {
        "dispatch": dispatch_ms,
        "compute": max(0.0, compute_ms),
        "combine": combine_ms,
    }


def plot_full_moe(
    dispatch: dict[tuple[int, int, str], dict[str, float]],
    full: dict[tuple[int, int, str], dict[str, float]],
    *,
    annotate: bool = False,
    large_text: bool = False,
    switch_reference: bool = False,
    annotate_baton_only: bool = False,
    output_stem: str = "",
) -> list[dict]:
    fig, ax = plt.subplots(figsize=(7.05, 4.2 if large_text else 3.35))
    positions, labels = group_positions()
    ratio_display = switch_reference
    if ratio_display:
        labels = [
            label
            for size in SIZES
            for label in ("k= 8", f"10\n\n{size} GPUs", "12")
        ]
    if ratio_display:
        fig.set_size_inches(8.1, 4.2)
    width = 0.235 * (1.2 if ratio_display else 1.0)
    records: list[dict] = []
    maximum = 0.0
    for group, (size, top_k) in enumerate(
        (size, top_k) for size in SIZES for top_k in TOP_K
    ):
        baton_ratio = full[(size, top_k, "baton")]["ratio_to_switch"]
        switch_ratio = full[(size, top_k, "switch")]["ratio_to_switch"]
        for offset, system in zip((-width, 0.0, width), BAR_SYSTEMS):
            point = full[(size, top_k, system)]
            total_percent = 100.0 * point["ratio_to_switch"] / baton_ratio
            total_display = (
                point["ratio_to_switch"] / switch_ratio
                if ratio_display
                else total_percent
            )
            components = phase_components(dispatch, full, size, top_k, system)
            bottom = 0.0
            component_normalized: dict[str, float] = {}
            for phase in PHASES:
                height_percent = total_percent * components[phase] / point["wall_ms"]
                height = (
                    total_display * components[phase] / point["wall_ms"]
                    if ratio_display
                    else height_percent
                )
                component_normalized[phase] = height_percent
                ax.bar(
                    positions[group] + offset,
                    height,
                    width=width,
                    bottom=bottom,
                    color=COLOR[system],
                    edgecolor="#222222",
                    linewidth=0.65,
                    hatch=HATCH[phase],
                    zorder=3,
                )
                bottom += height
            maximum = max(maximum, total_display)
            if annotate:
                if ratio_display and system != "switch":
                    add_fractional_bar_result(
                        ax,
                        positions[group] + offset,
                        total_display,
                        fontsize=18,
                    )
                elif not ratio_display:
                    add_bar_result(
                        ax,
                        positions[group] + offset,
                        total_display,
                        fontsize=7,
                        fontweight="bold",
                    )
            elif annotate_baton_only and ratio_display and system == "baton":
                add_fractional_bar_result(
                    ax,
                    positions[group] + offset,
                    total_display,
                    fontsize=12,
                )
            records.append(
                {
                    "size": size,
                    "top_k": top_k,
                    "system": system,
                    "full_wall_time_ms": point["wall_ms"],
                    "ratio_to_switch": point["ratio_to_switch"],
                    "percent_of_baton": total_percent,
                    "baton_signed_performance_percent_vs_system": (
                        signed_performance(100.0 / total_percent)
                    ),
                    "dispatch_ms": components["dispatch"],
                    "compute_ms": components["compute"],
                    "combine_ms": components["combine"],
                    "dispatch_percent_of_baton": component_normalized["dispatch"],
                    "compute_percent_of_baton": component_normalized["compute"],
                    "combine_percent_of_baton": component_normalized["combine"],
                    "extrapolated": (
                        system == "direct" and size == 64 and top_k in (10, 12)
                    ),
                }
            )
    format_grouped_axis(
        ax,
        positions,
        labels,
        reference=1.0 if ratio_display else 100.0,
        ylabel=(
            ("MoE Block Wall Time" if annotate else "Normalized MoE Block\nWall Time")
            if ratio_display
            else "Collective Wall Time (BATON = 100%)"
        ),
    )
    ax.set_title(
        "Full MoE Wall Time" if ratio_display else "Full MoE Wall Time Normalized to BATON",
        fontsize=24 if large_text else None,
    )
    if large_text:
        ax.tick_params(axis="y", labelsize=20)
        ax.tick_params(axis="x", labelsize=18)
        ax.xaxis.label.set_size(22)
        ax.yaxis.label.set_size(22)
        if ratio_display:
            ax.yaxis.set_major_formatter("{x:.2f}")
    phase_legend = [
        Patch(
            facecolor="#FFFFFF",
            edgecolor="#222222",
            linewidth=0.8,
            hatch=HATCH[phase],
            label=phase.capitalize(),
        )
        for phase in PHASES
    ]
    systems = system_legend()
    if ratio_display:
        systems[2].set_label("Naive Routing" if annotate else "Min-Hop")
    # Matplotlib fills multi-column legends column-first. Interleave the
    # handles so the visible first row is systems and the second is phases.
    legend_handles = [
        systems[0], phase_legend[0],
        systems[1], phase_legend[1],
        systems[2], phase_legend[2],
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        ncol=3,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.6,
        fontsize=17 if large_text else None,
    )
    if annotate or ratio_display:
        headroom = (
            (1.15 if annotate else 0.55)
            if ratio_display
            else (95.0 if large_text else 30.0)
        )
        ax.set_ylim(
            0.0,
            maximum + headroom,
        )
    save_pair(
        fig,
        output_stem
        or (
            "full_moe_baton_normalized_breakdown_with_percent_results"
            if annotate
            else "full_moe_baton_normalized_breakdown"
        ),
    )
    return records


def plot_k8_policy(
    full: dict[tuple[int, int, str], dict[str, float]],
    *,
    paper_aspect: bool = False,
    large_text: bool = False,
) -> list[dict]:
    if large_text:
        figure_size = (7.6, 4.7)
    else:
        figure_size = (5.4, 5.4 * 4.7 / 7.6) if paper_aspect else (5.4, 2.15)
    fig, ax = plt.subplots(figsize=figure_size)
    records: list[dict] = []
    maximum = 0.0
    policy_label = {
        "baton": "BATON",
        "direct": "Min-Hop",
        "bw_only": "Bandwidth Tax",
    }
    for system in ("baton", "direct", "bw_only"):
        overhead = [
            100.0 * (full[(size, 8, system)]["ratio_to_switch"] - 1.0)
            for size in SIZES
        ]
        maximum = max(maximum, *overhead)
        ax.plot(
            SIZES,
            overhead,
            color=COLOR[system],
            marker=MARKER[system],
            markersize=5,
            label=policy_label[system],
        )
        for size, value in zip(SIZES, overhead):
            records.append(
                {
                    "size": size,
                    "top_k": 8,
                    "system": system,
                    "full_wall_time_ms": full[(size, 8, system)]["wall_ms"],
                    "ratio_to_switch": full[(size, 8, system)]["ratio_to_switch"],
                    "overhead_percent_vs_switch": value,
                }
            )
    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=0.8)
    ax.set_xticks(SIZES)
    ax.set_xlabel("Expander Size (GPUs)")
    ax.set_ylabel("MoE Block Wall Time Overhead [%]")
    ax.set_ylim(0.0, maximum + (45.0 if large_text else 20.0))
    ax.set_title(
        "Full MoE Policy Overhead at Top-k 8",
        fontsize=23 if large_text else None,
    )
    if large_text:
        ax.tick_params(axis="both", labelsize=25)
        ax.xaxis.label.set_size(26)
        ax.yaxis.label.set_size(22)
        ax.yaxis.label.set_y(0.42)
    ax.legend(
        frameon=False,
        loc="upper left",
        ncol=1 if large_text else 3,
        fontsize=25 if large_text else None,
        columnspacing=1.0 if large_text else 2.0,
        handlelength=1.6 if large_text else 2.0,
        handletextpad=0.5 if large_text else 0.8,
    )
    save_pair(
        fig,
        "full_moe_k8_policy_overhead_vs_switch"
        if paper_aspect
        else "full_moe_k8_policy_overhead_vs_switch_compact",
    )
    return records


def plot_k8_policy_signed_results(
    full: dict[tuple[int, int, str], dict[str, float]],
) -> list[dict]:
    """Plot signed performance: positive is speedup, negative is slowdown."""
    fig, ax = plt.subplots(figsize=(5.4, 2.25))
    minimum = 0.0
    records: list[dict] = []
    for system in ("baton", "direct", "bw_only"):
        signed = [
            signed_performance(full[(size, 8, system)]["ratio_to_switch"])
            for size in SIZES
        ]
        minimum = min(minimum, *signed)
        ax.plot(
            SIZES,
            signed,
            color=COLOR[system],
            marker=MARKER[system],
            markersize=5,
            label=LABEL[system],
        )
        for size, value in zip(SIZES, signed):
            records.append(
                {
                    "size": size,
                    "top_k": 8,
                    "system": system,
                    "signed_performance_percent_vs_switch": value,
                }
            )
            ax.annotate(
                signed_label(value),
                (size, value),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                fontweight="bold",
                color=COLOR[system],
            )
    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=0.8)
    ax.set_xticks(SIZES)
    ax.set_xlabel("Expander Size (GPUs)")
    ax.set_ylabel("Performance vs Switch (%)\n(+ Speedup, − Slowdown)")
    ax.set_ylim(minimum - 25.0, 10.0)
    ax.set_title("Full MoE Policy Performance at Top-k 8")
    ax.legend(frameon=False, loc="lower left", ncol=3)
    save_pair(fig, "full_moe_k8_policy_signed_with_percent_results")
    return records


def full_moe_degree_rows(
    full: dict[tuple[int, int, str], dict[str, float]],
) -> list[dict]:
    comparison = {
        (int(row["degree"]), int(row["top_k"])): row
        for row in source.comparison_rows()
    }
    rows: list[dict] = []
    for top_k in TOP_K:
        degree8 = comparison[(8, top_k)]
        degree16 = comparison[(16, top_k)]
        switch_ms = full[(64, top_k, "switch")]["wall_ms"]
        degree8_full_ms = full[(64, top_k, "baton")]["wall_ms"]
        degree8_dispatch_ms = float(degree8["weighted_tree_wall_time_ms"])
        compute_ms = degree8_full_ms - 2.0 * degree8_dispatch_ms
        if compute_ms < 0.0:
            raise RuntimeError(f"negative full-MoE compute component at k={top_k}")
        degree16_dispatch_ms = float(degree16["weighted_tree_wall_time_ms"])
        degree16_full_ms = 2.0 * degree16_dispatch_ms + compute_ms
        for system, wall_ms, provenance in (
            ("switch", switch_ms, "measured full-MoE ASTRA"),
            ("degree8", degree8_full_ms, "measured full-MoE ASTRA"),
            (
                "degree16",
                degree16_full_ms,
                "degree16 dispatch + exact reverse combine + measured compute",
            ),
        ):
            rows.append(
                {
                    "top_k": top_k,
                    "system": system,
                    "full_wall_time_ms": wall_ms,
                    "switch_full_wall_time_ms": switch_ms,
                    "overhead_percent_vs_switch": 100.0 * (wall_ms / switch_ms - 1.0),
                    "compute_component_ms": compute_ms,
                    "provenance": provenance,
                }
            )
    return rows


def plot_full_moe_degree(
    full: dict[tuple[int, int, str], dict[str, float]],
    *,
    annotate: bool = False,
    combined_aspect: bool = False,
    large_text: bool = False,
) -> list[dict]:
    rows = full_moe_degree_rows(full)
    by_system = {
        system: [row for row in rows if row["system"] == system]
        for system in ("switch", "degree8", "degree16")
    }
    style = {
        "switch": {
            "label": "Switch",
            "color": "#666666",
            "marker": "o",
            "linestyle": "--",
        },
        "degree8": {
            "label": "BATON, Degree 8",
            "color": "#0173B2",
            "marker": "s",
            "linestyle": "-",
        },
        "degree16": {
            "label": "BATON, Degree 16",
            "color": "#DE8F05",
            "marker": "D",
            "linestyle": "-",
        },
    }
    # Match the 7.6:4.7 ratio used by the combined bandwidth-tax/load-spread
    # graph while keeping the ACM figure's current 5.4-inch width.
    if large_text:
        figure_size = (7.6, 4.7)
    else:
        figure_size = (5.4, 5.4 * 4.7 / 7.6) if combined_aspect else (5.4, 2.25)
    fig, ax = plt.subplots(figsize=figure_size)
    maximum = 0.0
    line_handles: dict[str, plt.Line2D] = {}
    for system in ("switch", "degree8", "degree16"):
        points = sorted(by_system[system], key=lambda row: row["top_k"])
        values = [float(row["overhead_percent_vs_switch"]) for row in points]
        maximum = max(maximum, *values)
        spec = style[system]
        line, = ax.plot(
            TOP_K,
            values,
            color=spec["color"],
            marker=spec["marker"],
            linestyle=spec["linestyle"],
            markersize=5,
            label=spec["label"],
        )
        line_handles[system] = line
        if annotate:
            for top_k, value in zip(TOP_K, values):
                label_offset = 2 if system == "switch" else (10 if system == "degree16" else 5)
                ax.annotate(
                    f"{value:.1f}%" if system != "switch" else "0%",
                    (top_k, value),
                    xytext=(0, label_offset),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    fontweight="bold",
                    color=spec["color"],
                )
    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=0.8)
    ax.set_xticks(TOP_K)
    ax.set_xlabel("Top-k Experts")
    ax.set_ylabel("MoE Block Wall Time Overhead [%]")
    extra_headroom = 10.0 if large_text else (6.0 if annotate else 3.0)
    ax.set_ylim(0.0, maximum + extra_headroom)
    ax.set_title(
        "Expander 64: Full MoE Wall Time Degree Impact",
        fontsize=22 if large_text else None,
    )
    if large_text:
        ax.tick_params(axis="both", labelsize=24)
        ax.xaxis.label.set_size(26)
        ax.yaxis.label.set_size(21)
        ax.yaxis.label.set_y(0.42)
    if large_text:
        switch_legend = ax.legend(
            handles=[line_handles["switch"]],
            loc="upper left",
            frameon=False,
            fontsize=25,
        )
        ax.add_artist(switch_legend)
        ax.legend(
            handles=[line_handles["degree8"], line_handles["degree16"]],
            loc="upper right",
            frameon=False,
            ncol=1,
            fontsize=25,
        )
    else:
        ax.legend(
            frameon=False,
            loc="upper right",
            ncol=3,
        )
    stem = "full_moe_size_64_degree_impact"
    if combined_aspect:
        stem += "_combined_spread_bw_aspect"
    if annotate:
        stem += "_with_percent_results"
    save_pair(fig, stem, DEGREE_OUT)
    return rows


def write_csv(name: str, rows: list[dict], output_dir: Path = OUT) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    configure()
    dispatch = dispatch_rows()
    full = full_rows()
    write_csv("dispatch_baton_normalized_grouped.csv", plot_dispatch(dispatch))
    plot_dispatch(dispatch, annotate=True)
    write_csv(
        "full_moe_baton_normalized_grouped.csv",
        plot_full_moe_totals(full),
    )
    plot_full_moe_totals(full, annotate=True)
    write_csv(
        "full_moe_baton_normalized_breakdown.csv",
        plot_full_moe(dispatch, full),
    )
    plot_full_moe(
        dispatch,
        full,
        annotate=True,
        large_text=True,
        switch_reference=True,
    )
    plot_full_moe(
        dispatch,
        full,
        large_text=True,
        switch_reference=True,
        annotate_baton_only=True,
        output_stem="full_moe_switch_normalized_breakdown_without_bar_values",
    )
    write_csv("full_moe_k8_policy_overhead_vs_switch.csv", plot_k8_policy(full))
    plot_k8_policy(full, paper_aspect=True, large_text=True)
    write_csv(
        "full_moe_k8_policy_signed_with_percent_results.csv",
        plot_k8_policy_signed_results(full),
    )
    write_csv(
        "full_moe_size_64_degree_impact.csv",
        plot_full_moe_degree(full),
        DEGREE_OUT,
    )
    plot_full_moe_degree(full, annotate=True)
    plot_full_moe_degree(full, combined_aspect=True, large_text=True)
    plot_full_moe_degree(full, annotate=True, combined_aspect=True)
    print(OUT)


if __name__ == "__main__":
    main()
