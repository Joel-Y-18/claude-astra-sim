#!/usr/bin/env python3
"""Plot analytical dispatch overhead against saved ASTRA results for 16/32/64 GPUs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-dispatch-validation")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
PAPER_EVAL = REPO / "oric/microbench/paper_evaluation"
FRONTIER = PAPER_EVAL / "artifacts/16_32_frontier/frontier.csv"
DEGREE_COMPARISON = (
    PAPER_EVAL / "artifacts/64_degree_comparison/comparison.csv"
)
FULL_FORWARD = (
    PAPER_EVAL
    / "artifacts/training_full_forward_16_32_64_degree8/summary.csv"
)
FULL_FORWARD_OUTPUT = (
    PAPER_EVAL / "output/training_full_forward_16_32_64_degree8"
)
ANALYTICAL = {
    16: PAPER_EVAL
    / "output/analytical_dispatch_correlation_16_allk_5seeds/results.csv",
    32: PAPER_EVAL
    / "output/analytical_dispatch_correlation_32_allk_5seeds/results.csv",
    64: PAPER_EVAL
    / "output/analytical_dispatch_correlation_64_allk_3seeds/results.csv",
}
LEGACY_ANALYTICAL_64 = (
    PAPER_EVAL
    / "output/analytical_dispatch_correlation_64_allk_5seeds/results.csv"
)
OUT = HERE / "requested_16_32_64/analytical_validation"

SIZES = (16, 32, 64)
TOP_KS = (8, 10, 12)
SYSTEMS = ("Min-Hop Routing", "BATON")
EVALUATION_SEEDS = (
    "0xdeadbeef",
    "0xcafebabe",
    "0x12345678",
    "0xa5a5a5a5",
    "0xfeedface",
)
FRONTIER_CATEGORY = {
    "Switch": "switch",
    "Min-Hop Routing": "no_opt",
    "BATON": "fully_optimized",
}
ANALYTICAL_CATEGORY = {
    "Switch": "switch",
    "Min-Hop Routing": "expander_no_opt",
    "BATON": "expander_weighted_tree_load_balancer",
}
FULL_FORWARD_CATEGORY = {
    "Switch": "switch",
    "Min-Hop Routing": "expander_no_opt",
    "BATON": "expander_weighted_tree_load_balancer",
}
COLOR = {"ASTRA-Sim": "#0173B2", "Analytical": "#DE8F05"}
MARKER = {"ASTRA-Sim": "o", "Analytical": "s"}
SYSTEM_COLOR = {"Min-Hop Routing": "#DE8F05", "BATON": "#0173B2"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analytical-root",
        type=Path,
        help="Directory containing 16/results.csv, 32/results.csv, and 64/results.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory for CSV, SVG, and PDF artifacts.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def only(rows: list[dict[str, str]], **wanted: str) -> dict[str, str]:
    selected = [
        row
        for row in rows
        if all(row.get(field) == value for field, value in wanted.items())
    ]
    if len(selected) != 1:
        raise RuntimeError(f"expected one row for {wanted}, found {len(selected)}")
    return selected[0]


def analytical_time_ms(row: dict[str, str], system: str) -> float:
    if system == "Switch":
        # Switch uplinks are 100 GB/s. Both egress and ingress can be the bottleneck.
        bottleneck_mb = max(
            float(row["maximum_sender_total_mb"]),
            float(row["maximum_receiver_total_mb"]),
        )
        return bottleneck_mb / 100.0
    # Each physical expander cable is 100 Gb/s = 12.5 GB/s.
    return float(row["maximum_entry_mb"]) / 12.5


def astra_measurement(
    frontier: list[dict[str, str]],
    degree_comparison: list[dict[str, str]],
    size: int,
    top_k: int,
    system: str,
) -> tuple[float, int]:
    if size in (16, 32):
        row = only(
            frontier,
            size=str(size),
            top_k=str(top_k),
            category=FRONTIER_CATEGORY[system],
        )
        return float(row["astra_wall_time_ms_mean"]), int(row["seed_count"])

    row = only(degree_comparison, degree="8", top_k=str(top_k))
    if system == "Switch":
        return float(row["switch_wall_time_ms_mean"]), int(row["switch_samples"])
    if system == "Min-Hop Routing":
        return float(row["no_opt_wall_time_ms"]), 1
    return float(row["weighted_tree_wall_time_ms"]), 1


def plotted_rows() -> list[dict[str, float | int | str]]:
    frontier = read_csv(FRONTIER)
    degree_comparison = read_csv(DEGREE_COMPARISON)
    rows: list[dict[str, float | int | str]] = []

    for size in SIZES:
        analytical_path = ANALYTICAL[size]
        if size == 64 and not analytical_path.exists():
            analytical_path = LEGACY_ANALYTICAL_64
        analytical = read_csv(analytical_path)
        for top_k in TOP_KS:
            astra_reference, _ = astra_measurement(
                frontier, degree_comparison, size, top_k, "Switch"
            )

            analytical_times: dict[str, float] = {}
            for system in ("Switch", *SYSTEMS):
                _, seed_count = astra_measurement(
                    frontier, degree_comparison, size, top_k, system
                )
                selected_seeds = set(EVALUATION_SEEDS[:seed_count])
                selected = [
                    row
                    for row in analytical
                    if row["top_k"] == str(top_k)
                    and row["category"] == ANALYTICAL_CATEGORY[system]
                    and row["seed_hex"] in selected_seeds
                ]
                if len(selected) != seed_count:
                    raise RuntimeError(
                        f"expected {seed_count} analytical rows for "
                        f"size={size}, k={top_k}, system={system}; got {len(selected)}"
                    )
                analytical_times[system] = statistics.fmean(
                    analytical_time_ms(row, system) for row in selected
                )

            analytical_reference = analytical_times["Switch"]
            for model, reference in (
                ("ASTRA-Sim", astra_reference),
                ("Analytical", analytical_reference),
            ):
                for system in SYSTEMS:
                    if model == "ASTRA-Sim":
                        wall_ms, _ = astra_measurement(
                            frontier, degree_comparison, size, top_k, system
                        )
                    else:
                        wall_ms = analytical_times[system]
                    rows.append(
                        {
                            "size": size,
                            "top_k": top_k,
                            "system": system,
                            "model": model,
                            "dispatch_time_ms": wall_ms,
                            "switch_dispatch_time_ms": reference,
                            "overhead_percent_vs_switch": 100.0
                            * (wall_ms / reference - 1.0),
                        }
                    )
    return rows


def full_astra_measurement(
    full_rows: list[dict[str, str]], size: int, top_k: int, system: str
) -> tuple[float, int]:
    row = only(
        full_rows,
        size=str(size),
        top_k=str(top_k),
        category=FULL_FORWARD_CATEGORY[system],
    )
    return float(row["wall_time_ms_mean"]), int(row["samples"])


def analytical_compute_time_ms(
    row: dict[str, str], size: int, top_k: int
) -> float:
    saved = row.get("analytical_compute_ms_at_800_tflops", "")
    if saved:
        return float(saved)

    seed = row["seed_hex"].removeprefix("0x")
    trace_name = f"paper_file_both_T5120_K{top_k}_seed{seed}_switch/meta.json"
    candidates = []
    if size == 64:
        candidates.append(FULL_FORWARD_OUTPUT / "size64_switch/traces" / trace_name)
    candidates.append(FULL_FORWARD_OUTPUT / f"size{size}/traces" / trace_name)
    meta_path = next((path for path in candidates if path.exists()), None)
    if meta_path is None:
        raise RuntimeError(
            "analytical compute metadata is absent; rerun the analytical "
            f"experiment for size={size}, k={top_k}, seed=0x{seed}"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    flops_per_rank = meta["experts"]["flops_per_rank"]
    maximum_flops = max(int(value) for value in flops_per_rank.values())
    return maximum_flops / 800e12 * 1e3


def plotted_full_moe_rows() -> list[dict[str, float | int | str]]:
    full_rows = read_csv(FULL_FORWARD)
    rows: list[dict[str, float | int | str]] = []

    for size in SIZES:
        analytical_path = ANALYTICAL[size]
        if size == 64 and not analytical_path.exists():
            analytical_path = LEGACY_ANALYTICAL_64
        analytical = read_csv(analytical_path)
        for top_k in TOP_KS:
            astra_reference, _ = full_astra_measurement(
                full_rows, size, top_k, "Switch"
            )

            analytical_times: dict[str, float] = {}
            analytical_components: dict[str, tuple[float, float, float]] = {}
            for system in ("Switch", *SYSTEMS):
                _, seed_count = full_astra_measurement(
                    full_rows, size, top_k, system
                )
                selected_seeds = set(EVALUATION_SEEDS[:seed_count])
                selected = [
                    row
                    for row in analytical
                    if row["top_k"] == str(top_k)
                    and row["category"] == ANALYTICAL_CATEGORY[system]
                    and row["seed_hex"] in selected_seeds
                ]
                if len(selected) != seed_count:
                    raise RuntimeError(
                        f"expected {seed_count} full-MoE analytical rows for "
                        f"size={size}, k={top_k}, system={system}; got {len(selected)}"
                    )
                dispatch_values = [analytical_time_ms(row, system) for row in selected]
                compute_values = [
                    analytical_compute_time_ms(row, size, top_k) for row in selected
                ]
                dispatch_ms = statistics.fmean(dispatch_values)
                compute_ms = statistics.fmean(compute_values)
                combine_ms = dispatch_ms
                analytical_components[system] = (
                    dispatch_ms,
                    compute_ms,
                    combine_ms,
                )
                analytical_times[system] = dispatch_ms + compute_ms + combine_ms

            analytical_reference = analytical_times["Switch"]
            for model, reference in (
                ("ASTRA-Sim", astra_reference),
                ("Analytical", analytical_reference),
            ):
                for system in SYSTEMS:
                    if model == "ASTRA-Sim":
                        wall_ms, _ = full_astra_measurement(
                            full_rows, size, top_k, system
                        )
                        components: tuple[float | str, float | str, float | str] = (
                            "",
                            "",
                            "",
                        )
                    else:
                        wall_ms = analytical_times[system]
                        components = analytical_components[system]
                    rows.append(
                        {
                            "size": size,
                            "top_k": top_k,
                            "system": system,
                            "model": model,
                            "full_moe_time_ms": wall_ms,
                            "switch_full_moe_time_ms": reference,
                            "overhead_percent_vs_switch": 100.0
                            * (wall_ms / reference - 1.0),
                            "dispatch_component_ms": components[0],
                            "compute_component_ms": components[1],
                            "combine_component_ms": components[2],
                        }
                    )
    return rows


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_case(
    rows: list[dict[str, float | int | str]], size: int, top_k: int
) -> None:
    case_rows = [
        row for row in rows if row["size"] == size and row["top_k"] == top_k
    ]
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    x = range(len(SYSTEMS))
    maximum = 0.0
    for model in ("ASTRA-Sim", "Analytical"):
        values = [
            float(
                only(
                    [row for row in case_rows if row["model"] == model],
                    system=system,
                )["overhead_percent_vs_switch"]
            )
            for system in SYSTEMS
        ]
        maximum = max(maximum, *values)
        ax.plot(
            x,
            values,
            color=COLOR[model],
            marker=MARKER[model],
            markersize=7,
            linewidth=2.2,
            label=model,
        )
        for index, value in enumerate(values):
            x_offset = -18 if model == "ASTRA-Sim" else 18
            ax.annotate(
                f"{value:.1f}%",
                (index, value),
                xytext=(x_offset, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=13,
                color=COLOR[model],
            )

    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=0.9)
    ax.set_xticks(list(x), SYSTEMS)
    ax.set_xlabel("Routing Policy")
    ax.set_ylabel("Tail Time Overhead\nvs Switch [%]")
    ax.set_ylim(0.0, maximum + 13.0)
    ax.set_title(f"{size} GPUs, Top-k {top_k}: Analytical Validation")
    ax.legend(frameon=False, loc="upper right")

    stem = OUT / f"dispatch_overhead_astra_vs_analytical_{size}gpu_k{top_k}"
    fig.tight_layout(pad=0.5)
    fig.savefig(stem.with_suffix(".svg"), format="svg", bbox_inches="tight")
    ax.set_title("")
    fig.tight_layout(pad=0.5)
    fig.savefig(stem.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_combined(
    rows: list[dict[str, float | int | str]],
    *,
    stem_name: str = "dispatch_overhead_astra_vs_analytical_all_configurations",
    left_ylabel: str = "MoE Block Wall Time\nOverhead [%]",
    right_ylabel: str = "Maximum Link Load\nOverhead [%]",
) -> None:
    configurations = [(size, top_k) for size in SIZES for top_k in TOP_KS]
    x = list(range(len(configurations)))
    fig, ax = plt.subplots(figsize=(11.0, 3.7))
    analytical_ax = ax.twinx()
    maximum = 0.0

    for system in SYSTEMS:
        for model in ("Analytical", "ASTRA-Sim"):
            values = []
            for size, top_k in configurations:
                selected = [
                    row
                    for row in rows
                    if row["size"] == size
                    and row["top_k"] == top_k
                    and row["system"] == system
                    and row["model"] == model
                ]
                if len(selected) != 1:
                    raise RuntimeError(
                        f"expected one row for {size=}, {top_k=}, {system=}, "
                        f"{model=}; found {len(selected)}"
                    )
                values.append(float(selected[0]["overhead_percent_vs_switch"]))

            maximum = max(maximum, *values)
            target_ax = analytical_ax if model == "Analytical" else ax
            target_ax.plot(
                x,
                values,
                color=SYSTEM_COLOR[system],
                linestyle="--" if model == "ASTRA-Sim" else "-",
                marker="o" if model == "ASTRA-Sim" else "s",
                markersize=6.5,
                linewidth=2.2,
                label=f"{system} — {model}",
            )

    ax.axhline(0.0, color="#555555", linestyle=":", linewidth=0.9)
    ax.set_xticks(x, [f"{size}×{top_k}" for size, top_k in configurations])
    ax.set_xlabel("GPUs × Top-k", fontsize=23)
    ax.set_ylabel(left_ylabel, fontsize=23)
    analytical_ax.set_ylabel(right_ylabel, fontsize=23)
    ax.tick_params(axis="both", labelsize=21)
    analytical_ax.tick_params(axis="y", labelsize=21)
    upper = maximum * 1.08
    ax.set_ylim(0.0, upper)
    analytical_ax.set_ylim(0.0, upper)
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=SYSTEM_COLOR["Min-Hop Routing"],
            linewidth=2.4,
            label="Min-Hop Routing",
        ),
        Line2D(
            [0],
            [0],
            color="#333333",
            linestyle="--",
            marker="o",
            linewidth=2.4,
            label="ASTRA-Sim",
        ),
        Line2D(
            [0],
            [0],
            color=SYSTEM_COLOR["BATON"],
            linewidth=2.4,
            label="BATON",
        ),
        Line2D(
            [0],
            [0],
            color="#333333",
            linestyle="-",
            marker="s",
            linewidth=2.4,
            label="Analytical",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        columnspacing=1.0,
        fontsize=23,
    )

    stem = OUT / stem_name
    fig.tight_layout(pad=0.5)
    fig.savefig(stem.with_suffix(".svg"), format="svg", bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    global ANALYTICAL, LEGACY_ANALYTICAL_64, OUT
    args = parse_args()
    if args.analytical_root is not None:
        root = args.analytical_root.resolve()
        ANALYTICAL = {size: root / str(size) / "results.csv" for size in SIZES}
        LEGACY_ANALYTICAL_64 = ANALYTICAL[64]
    if args.output_dir is not None:
        OUT = args.output_dir.resolve()

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 14,
            "axes.titlesize": 18,
            "axes.labelsize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.22,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    rows = plotted_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "dispatch_overhead_astra_vs_analytical.csv", rows)
    for size in SIZES:
        for top_k in TOP_KS:
            case_rows = [
                row
                for row in rows
                if row["size"] == size and row["top_k"] == top_k
            ]
            write_csv(
                OUT / f"dispatch_overhead_astra_vs_analytical_{size}gpu_k{top_k}.csv",
                case_rows,
            )
            plot_case(rows, size, top_k)
    plot_combined(rows)
    full_moe_rows = plotted_full_moe_rows()
    write_csv(
        OUT / "full_moe_overhead_astra_vs_analytical_all_configurations.csv",
        full_moe_rows,
    )
    plot_combined(
        full_moe_rows,
        stem_name="full_moe_overhead_astra_vs_analytical_all_configurations",
        left_ylabel="MoE Block Wall Time\nOverhead [%]",
        right_ylabel="Analytical MoE Block\nTime Overhead [%]",
    )
    print(OUT)


if __name__ == "__main__":
    main()
