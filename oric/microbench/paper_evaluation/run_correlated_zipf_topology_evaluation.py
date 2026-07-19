#!/usr/bin/env python3
"""Run analytical-first and ASTRA evaluations for correlated smooth Zipf.

Runtime uses the six calibrated 5,120-token/GPU, top-8 workloads produced by
``run_correlated_zipf_distribution_study.py``.  BATON costs are trained on one
independent uniform 1,000-token/GPU workload; evaluated traffic is never used
for weight training.  Each synthetic workload and evaluation seed receives its
own traffic-optimized degree-8 topology.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
RUNNER = REPO / "oric/microbench/mixnet/run_astra_comparison.py"
DEFAULT_ROOT = HERE / "artifacts/correlated_zipf_topology/16n"
BASELINE_MC1_WEIGHT = REPO / (
    "oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected/"
    "baton_v5_5_16d8_K8_uniform_mc1_T1000_seed0badf00d.json"
)
DEFAULT_SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
AXIS_LABEL_SIZE = 22
X_TICK_LABEL_SIZE = 18
Y_TICK_LABEL_SIZE = 20
LEGEND_SIZE = 17
WALL_TEXT_SCALE = 3.4 / 4.2
DESIGNS = (
    ("shared_switch", "Switch", "#79706E", "o"),
    ("expander_weighted_tree_uniform_train", "BATON", "#4C78A8", "s"),
    ("expander_naive_routing", "Min-Hop", "#E45756", "^"),
    ("optimized_graph_8_naive", "Topology Optimized", "#F58518", "D"),
    ("topology_optimized_weighted_routing", "Topology Optimized, BATON", "#54A24B", "P"),
)
RECORDED_INPUTS = DEFAULT_ROOT / "recorded_analytical_inputs"
DSV3_RESULTS = RECORDED_INPUTS / "dsv3/results.csv"
DSV3_TRAFFIC = RECORDED_INPUTS / "dsv3/traffic"
QWEN3_ROOT = RECORDED_INPUTS / "qwen3"


def parse_ints(value: str) -> tuple[int, ...]:
    values = tuple(int(item, 0) for item in value.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return values


def load_calibration(root: Path) -> tuple[list[float], dict[float, float]]:
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    alphas = [float(point["alpha"]) for point in summary["points"]]
    cv_by_alpha = {
        float(point["alpha"]): float(point["mean_pair_cv_across_seeds"])
        for point in summary["points"]
    }
    return alphas, cv_by_alpha


def _matrix_cv(matrix: np.ndarray) -> float:
    values = matrix[~np.eye(matrix.shape[0], dtype=bool)]
    return float(values.std() / values.mean())


def load_recorded_points(backend: str, seeds: tuple[int, ...]) -> list[dict[str, object]]:
    specifications = (
        ("DSv3", "D", DSV3_RESULTS, "dsv3"),
        ("Qwen3", "s", QWEN3_ROOT / "results.csv", "qwen3"),
    )
    points: list[dict[str, object]] = []
    for label, marker, results_path, workload in specifications:
        rows = [
            row for row in csv.DictReader(results_path.open(encoding="utf-8"))
            if int(row["seed"]) in seeds
            and (workload != "dsv3" or float(row["skew_exponent"]) == 0.0)
        ]
        rows_by_case = {(int(row["seed"]), row["design"]): row for row in rows}
        cvs: list[float] = []
        values: dict[str, list[float]] = defaultdict(list)
        for seed in seeds:
            if workload == "dsv3":
                endpoint = np.asarray(json.loads(
                    (DSV3_TRAFFIC / f"endpoint_matrix_s0_seed{seed:08x}.json").read_text(encoding="utf-8")
                )["matrix_bytes"], dtype=np.float64)
                cvs.append(_matrix_cv(endpoint))
            else:
                endpoint_payload = json.loads(
                    (QWEN3_ROOT / f"inputs/seed{seed:08x}/endpoint_traffic.json").read_text(encoding="utf-8")
                )
                endpoint = np.asarray(endpoint_payload["matrix_bytes"], dtype=np.float64)
                cvs.append(float(endpoint_payload["off_diagonal_cv"]))
            for design, _policy_label, _color, _marker in DESIGNS:
                row = rows_by_case[(seed, design)]
                if backend == "analytical":
                    wall = (
                        max(float(endpoint.sum(axis=0).max()), float(endpoint.sum(axis=1).max())) / 100e6
                        if design == "shared_switch"
                        else float(row["max_link_bytes"]) / 12.5e6
                    )
                else:
                    wall = float(row["wall_time_ms"])
                values[design].append(wall)
        points.append({
            "label": label,
            "marker": marker,
            "cv": float(np.mean(cvs)),
            "values": {design: float(np.mean(items)) for design, items in values.items()},
        })
    return points


def common_command(args: argparse.Namespace, output: Path, alphas: list[float]) -> list[str]:
    return [
        str(PYTHON), str(RUNNER),
        "--output-dir", str(output),
        "--nodes", "16",
        "--skew-mode", "correlated_zipf_mandelbrot",
        "--skew-exponents", ",".join(f"{alpha:.12g}" for alpha in alphas),
        "--zipf-offset", "16",
        "--zipf-global-mixture", "0.85",
        "--zipf-head-plateau", "4",
        "--zipf-global-rank-seed", "0xC011AB1E",
        "--zipf-local-rank-seed", "0x0010CA1",
        "--endpoint-placement-seed", "0xC0FFEE",
        "--distribution-grouping", "runtime",
        "--tokens-per-rank", "5120",
        "--top-k", "8",
        "--seeds", ",".join(hex(seed) for seed in args.seeds),
        "--weight-training-tokens-per-rank", "1000",
        "--weight-training-monte-carlo-samples", "1",
        "--weight-training-seed", "0x0BADF00D",
        "--weight-training-iterations", "3",
        "--weight-training-maximum-refinements", "1",
        "--weighted-staged-path-policy", "source_local_weighted_edge_balance_lookahead",
        "--baseline-link-costs-file", str(BASELINE_MC1_WEIGHT),
        "--cleanup-traces",
        *( ["--force"] if args.force else [] ),
    ]


def invoke(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    environment = os.environ.copy()
    environment["PYTHONPYCACHEPREFIX"] = "/private/tmp/codex_pycache"
    subprocess.run(command, cwd=REPO, env=environment, check=True)


def run_backend(args: argparse.Namespace, backend: str) -> Path:
    alphas, _cv_by_alpha = load_calibration(args.root)
    output = args.root / "evaluation" / backend
    base = common_command(args, output, alphas)
    if backend == "analytical":
        base.append("--analytical-only")
    elif backend != "astra":
        raise ValueError(backend)

    for design in ("switch", "expander_weighted", "expander_naive", "direct", "weighted"):
        command = [*base, "--designs", design]
        if design == "weighted" and backend == "analytical":
            command.append("--reuse-optimized-graphs")
        if design in ("direct", "weighted") and backend == "astra":
            command.extend(("--reuse-optimized-graphs-from", str(args.root / "evaluation/analytical")))
        invoke(command)
    return output / "results.csv"


def plot_backend(
    root: Path, backend: str, seeds: tuple[int, ...], *, normalized: bool = False,
) -> tuple[Path, Path]:
    results_path = root / "evaluation" / backend / "results.csv"
    rows = list(csv.DictReader(results_path.open(encoding="utf-8")))
    alphas, cv_by_alpha = load_calibration(root)
    selected_rows: list[tuple[float, int, str, float]] = []
    for row in rows:
        if int(row["seed"]) not in seeds:
            continue
        realized_alpha = float(row["skew_exponent"])
        calibrated_alpha = min(alphas, key=lambda value: abs(value - realized_alpha))
        if abs(calibrated_alpha - realized_alpha) > 1e-8:
            raise ValueError(f"result alpha {realized_alpha} does not match the calibration")
        selected_rows.append((calibrated_alpha, int(row["seed"]), row["design"], float(row["wall_time_ms"])))

    switch_by_case = {
        (alpha, seed): wall
        for alpha, seed, design, wall in selected_rows
        if design == "shared_switch"
    }
    grouped: dict[tuple[float, str], list[float]] = defaultdict(list)
    for alpha, seed, design, wall in selected_rows:
        value = wall / switch_by_case[(alpha, seed)] - 1.0 if normalized else wall
        grouped[(alpha, design)].append(value)

    figure, axis = plt.subplots(figsize=(7.7, 3.4))
    x_values = [cv_by_alpha[alpha] for alpha in alphas]
    plotted_designs = [
        item for item in DESIGNS
        if not (normalized and item[0] == "shared_switch")
    ]
    for design, label, color, _marker in plotted_designs:
        values = [float(np.mean(grouped[(alpha, design)])) for alpha in alphas]
        axis.plot(
            x_values, values, label=label, color=color, marker="o",
            linewidth=2.0, markersize=5.5,
        )
    recorded_points = load_recorded_points(backend, seeds)
    switch_by_workload = {
        point["label"]: point["values"]["shared_switch"]
        for point in recorded_points
    }
    color_by_design = {design: color for design, _label, color, _marker in DESIGNS}
    for point in recorded_points:
        axis.axvline(
            float(point["cv"]), color="#79706E", linewidth=1.2,
            linestyle=":", alpha=0.65, zorder=0,
        )
        for design, _label, _color, _marker in plotted_designs:
            value = float(point["values"][design])
            if normalized:
                value = value / float(switch_by_workload[point["label"]]) - 1.0
            axis.scatter(
                [point["cv"]], [value], marker=point["marker"], s=62,
                color=color_by_design[design], edgecolor="#252525", linewidth=0.8,
                zorder=6,
            )
    axis.set_xlabel(
        r"Endpoint Traffic Coefficient of Variation ($\sigma/\mu$)",
        fontsize=AXIS_LABEL_SIZE * WALL_TEXT_SCALE,
    )
    axis.set_ylabel(
        (
            (
                "Analytical Time Overhead"
                if backend == "analytical"
                else "MoE Block Wall Time\nOverhead"
            )
            if normalized
            else ("Analytical Time (ms)" if backend == "analytical" else "MoE Block Wall Time\n(ms)")
        ),
        fontsize=AXIS_LABEL_SIZE * WALL_TEXT_SCALE,
    )
    if normalized:
        axis.set_ylim(bottom=0.0)
    else:
        lower_bound = 4.9 if backend == "astra" else 0.0
        axis.set_ylim(bottom=lower_bound, top=axis.get_ylim()[1] * 1.06)
    visible_ticks = np.asarray([
        x_values[0], x_values[2], x_values[3], x_values[4], x_values[-1],
        *(float(point["cv"]) for point in recorded_points),
    ])
    # Deduplicate positions that render to the same two-decimal paper label
    # (the first synthetic point and DSv3 are both approximately 0.06).
    visible_ticks = np.unique(np.round(visible_ticks, 2))
    axis.set_xticks(visible_ticks, [f"{value:.2f}" for value in visible_ticks])
    axis.tick_params(axis="x", labelsize=X_TICK_LABEL_SIZE * WALL_TEXT_SCALE)
    axis.tick_params(axis="y", labelsize=Y_TICK_LABEL_SIZE * WALL_TEXT_SCALE)
    axis.grid(alpha=0.25)
    policy_handles, policy_labels = axis.get_legend_handles_labels()
    workload_handles = [
        Line2D([], [], linestyle="none", marker=point["marker"], markersize=7,
               markerfacecolor="#B9B4B2", markeredgecolor="#252525", markeredgewidth=0.8,
               label=point["label"])
        for point in recorded_points
    ]
    axis.legend(
        handles=[*policy_handles, *workload_handles],
        labels=[*policy_labels, *(point["label"] for point in recorded_points)],
        frameon=False, ncol=3, columnspacing=0.8,
        fontsize=LEGEND_SIZE * WALL_TEXT_SCALE,
        loc="lower left", bbox_to_anchor=(-0.08, 1.02),
        borderaxespad=0.0, borderpad=0.1,
    )
    figure.subplots_adjust(left=0.105, right=0.985, bottom=0.15, top=0.79)

    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    stem = f"correlated_zipf_{backend}_{'relative_to_switch' if normalized else 'wall_time'}_vs_cv"
    svg = figures / f"{stem}.svg"
    pdf = figures / f"{stem}.pdf"
    figure.savefig(svg, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    figure.savefig(pdf, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)
    return svg, pdf


def plot_both(root: Path, backend: str, seeds: tuple[int, ...]) -> tuple[Path, ...]:
    absolute = plot_backend(root, backend, seeds, normalized=False)
    normalized = plot_backend(root, backend, seeds, normalized=True)
    return (*absolute, *normalized)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--mode",
        choices=("analytical", "plot-analytical", "astra", "plot-astra", "all"),
        default="all",
    )
    parser.add_argument("--seeds", type=parse_ints, default=DEFAULT_SEEDS)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not BASELINE_MC1_WEIGHT.is_file():
        raise FileNotFoundError(
            f"canonical fixed-expander BATON table is missing: {BASELINE_MC1_WEIGHT}"
        )
    if args.mode in ("analytical", "all"):
        run_backend(args, "analytical")
        print("\n".join(map(str, plot_both(args.root, "analytical", args.seeds))))
    elif args.mode == "plot-analytical":
        print("\n".join(map(str, plot_both(args.root, "analytical", args.seeds))))

    if args.mode in ("astra", "all"):
        if not (args.root / "evaluation/analytical/results.csv").is_file():
            raise FileNotFoundError("analytical stage must complete before ASTRA")
        run_backend(args, "astra")
        print("\n".join(map(str, plot_both(args.root, "astra", args.seeds))))
    elif args.mode == "plot-astra":
        print("\n".join(map(str, plot_both(args.root, "astra", args.seeds))))


if __name__ == "__main__":
    main()
