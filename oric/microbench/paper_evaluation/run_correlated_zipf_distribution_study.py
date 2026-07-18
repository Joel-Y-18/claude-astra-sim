#!/usr/bin/env python3
"""Calibrate and plot a reproducible correlated Zipf--Mandelbrot workload.

The ordinary smooth-Zipf study independently ranks experts for each source.
This variant retains those source-local preferences while adding a shared
global expert ranking, so hot experts remain hot for every source:

    p_s(e) = rho g(e) + (1-rho) l_s(e)
    g(e), l_s(e) proportional to (max(rank(e), h) + q)^(-alpha)

The head plateau h=4 prevents a single expert from dominating, and the global
rank assignment places one expert per destination GPU in every 16-rank block.

Alpha is calibrated against six realized 16x16 endpoint-pair CV targets after
top-8 sampling, expert placement, coalescing, and diagonal removal.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent


DEFAULT_OUTPUT = HERE / "artifacts/correlated_zipf_topology/16n"
DEFAULT_SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
TARGET_PAIR_CVS = (
    0.05902496,
    0.09683460,
    0.16132780,
    0.24237375,
    0.29076442,
    0.35520841,
)
NODES = 16
EXPERTS = 64
TOP_K = 8
TOKENS_PER_SOURCE = 5120
PLACEMENT_SEED = 0xC0FFEE
GLOBAL_RANK_SEED = 0xC011AB1E
LOCAL_RANK_SEED = 0x0010CA1
ZIPF_OFFSET = 16.0
ZIPF_HEAD_PLATEAU = 4
GLOBAL_MIXTURE = 0.85


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def off_diagonal_values(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=np.float64)[~np.eye(matrix.shape[0], dtype=bool)]


def matrix_metrics(matrix: np.ndarray) -> dict[str, float]:
    values = off_diagonal_values(matrix)
    destination_totals = np.asarray(matrix, dtype=np.float64).sum(axis=0)
    return {
        "pair_mean_tokens": float(values.mean()),
        "pair_stddev_tokens": float(values.std()),
        "pair_cv": float(values.std() / values.mean()),
        "destination_mean_tokens": float(destination_totals.mean()),
        "destination_stddev_tokens": float(destination_totals.std()),
        "destination_cv": float(destination_totals.std() / destination_totals.mean()),
        "hottest_destination_over_mean": float(destination_totals.max() / destination_totals.mean()),
    }


def correlated_distribution(alpha: float) -> tuple[np.ndarray, list[int], list[list[int]]]:
    # Stratify each block of 16 global ranks across destination GPUs.  This
    # preserves persistent globally hot experts without allowing a chance
    # cluster of several top-ranked experts on one GPU to create one dominant
    # destination column.
    placement = np.random.default_rng(PLACEMENT_SEED).permutation(EXPERTS)
    global_rng = np.random.default_rng(GLOBAL_RANK_SEED)
    expert_pools = placement.reshape(NODES, EXPERTS // NODES).copy()
    for destination in range(NODES):
        global_rng.shuffle(expert_pools[destination])
    global_order = np.asarray([
        expert_pools[destination, round_index]
        for round_index in range(EXPERTS // NODES)
        for destination in global_rng.permutation(NODES)
    ], dtype=np.int64)
    global_ranks = np.empty(EXPERTS, dtype=np.int64)
    global_ranks[global_order] = np.arange(1, EXPERTS + 1)
    global_weights = np.power(np.maximum(global_ranks, ZIPF_HEAD_PLATEAU) + ZIPF_OFFSET, -alpha)
    global_distribution = global_weights / global_weights.sum()

    local_rng = np.random.default_rng(LOCAL_RANK_SEED)
    local_distribution = np.empty((NODES, EXPERTS), dtype=np.float64)
    local_orders: list[list[int]] = []
    for source in range(NODES):
        local_order = local_rng.permutation(EXPERTS)
        local_orders.append(local_order.tolist())
        local_ranks = np.empty(EXPERTS, dtype=np.int64)
        local_ranks[local_order] = np.arange(1, EXPERTS + 1)
        local_weights = np.power(np.maximum(local_ranks, ZIPF_HEAD_PLATEAU) + ZIPF_OFFSET, -alpha)
        local_distribution[source] = local_weights / local_weights.sum()
    distribution = (
        GLOBAL_MIXTURE * global_distribution[None, :]
        + (1.0 - GLOBAL_MIXTURE) * local_distribution
    )
    distribution /= distribution.sum(axis=1, keepdims=True)
    return distribution, global_order.tolist(), local_orders


def sample_endpoint_matrix(distribution: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    permutation = np.random.default_rng(PLACEMENT_SEED).permutation(EXPERTS)
    expert_to_node = np.repeat(np.arange(NODES), EXPERTS // NODES)
    traffic = np.zeros((NODES, NODES), dtype=np.int64)
    for source in range(NODES):
        probabilities = distribution[source][permutation]
        gumbel = -np.log(-np.log(rng.uniform(1e-30, 1.0, size=(TOKENS_PER_SOURCE, EXPERTS))))
        scores = np.log(probabilities + 1e-30)[None, :] + gumbel
        picked_experts = np.argpartition(-scores, TOP_K - 1, axis=1)[:, :TOP_K]
        destinations = expert_to_node[picked_experts]
        for destination in range(NODES):
            if destination != source:
                traffic[source, destination] = np.any(destinations == destination, axis=1).sum()
    return traffic


def sample_alpha(alpha: float, work_dir: Path, seeds: tuple[int, ...]) -> tuple[list[np.ndarray], list[dict[str, float]]]:
    distribution, global_order, local_orders = correlated_distribution(alpha)
    write_json(work_dir / "distribution.json", {
        "model": "correlated_zipf_mandelbrot",
        "formula": "p_s(e) = rho*g(e) + (1-rho)*l_s(e), where g and l use (max(rank,h)+q)^(-alpha)",
        "alpha": alpha,
        "q": ZIPF_OFFSET,
        "head_plateau_experts": ZIPF_HEAD_PLATEAU,
        "rho": GLOBAL_MIXTURE,
        "global_rank_seed": f"0x{GLOBAL_RANK_SEED:08x}",
        "global_rank_assignment": "placement_stratified_one_expert_per_destination_in_each_16-rank_block",
        "local_rank_seed": f"0x{LOCAL_RANK_SEED:08x}",
        "global_expert_order_hottest_first": global_order,
        "local_expert_orders_hottest_first": local_orders,
        "probabilities": distribution.tolist(),
    })
    matrices = [
        sample_endpoint_matrix(distribution, seed)
        for seed in seeds
    ]
    return matrices, [matrix_metrics(matrix) for matrix in matrices]


def mean_metric(metrics: list[dict[str, float]], key: str) -> float:
    return float(np.mean([item[key] for item in metrics]))


def calibrate_alpha(target_cv: float, work_dir: Path, seeds: tuple[int, ...]) -> float:
    low, high = 0.0, 1.0
    while True:
        _matrices, metrics = sample_alpha(high, work_dir, seeds)
        if mean_metric(metrics, "pair_cv") >= target_cv:
            break
        high *= 2.0
        if high > 32.0:
            raise RuntimeError(f"could not bracket pair CV {target_cv}")
    for _ in range(16):
        middle = (low + high) / 2.0
        _matrices, metrics = sample_alpha(middle, work_dir, seeds)
        if mean_metric(metrics, "pair_cv") < target_cv:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def run_study(output_dir: Path, seeds: tuple[int, ...], target_pair_cvs: tuple[float, ...]) -> Path:
    calibration_dir = output_dir / "calibration"
    points: list[dict[str, object]] = []
    for index, target_cv in enumerate(target_pair_cvs):
        point_dir = output_dir / "points" / f"point_{index + 1}"
        alpha = calibrate_alpha(target_cv, calibration_dir, seeds)
        matrices, per_seed_metrics = sample_alpha(alpha, point_dir, seeds)
        mean_matrix = np.mean(matrices, axis=0)
        mean_matrix_metrics = matrix_metrics(mean_matrix)
        point = {
            "label": chr(ord("A") + index),
            "target_pair_cv": target_cv,
            "alpha": alpha,
            "q": ZIPF_OFFSET,
            "global_mixture_rho": GLOBAL_MIXTURE,
            "mean_pair_cv_across_seeds": mean_metric(per_seed_metrics, "pair_cv"),
            "mean_destination_cv_across_seeds": mean_metric(per_seed_metrics, "destination_cv"),
            "mean_hottest_destination_over_mean_across_seeds": mean_metric(
                per_seed_metrics, "hottest_destination_over_mean"
            ),
            "mean_matrix_metrics": mean_matrix_metrics,
            "per_seed": [
                {
                    "seed": seed,
                    "seed_hex": f"0x{seed:08x}",
                    "metrics": metrics,
                    "matrix_tokens": matrix.tolist(),
                }
                for seed, metrics, matrix in zip(seeds, per_seed_metrics, matrices)
            ],
            "mean_matrix_tokens": mean_matrix.tolist(),
        }
        write_json(point_dir / "summary.json", point)
        points.append(point)

    summary = {
        "model": "correlated_zipf_mandelbrot",
        "formula": "p_s(e) = rho*g(e) + (1-rho)*l_s(e), with g(e), l_s(e) proportional to (max(rank(e),h)+q)^(-alpha)",
        "nodes": NODES,
        "experts": EXPERTS,
        "experts_per_gpu": EXPERTS // NODES,
        "top_k": TOP_K,
        "tokens_per_source": TOKENS_PER_SOURCE,
        "placement_seed": f"0x{PLACEMENT_SEED:08x}",
        "global_rank_seed": f"0x{GLOBAL_RANK_SEED:08x}",
        "local_rank_seed": f"0x{LOCAL_RANK_SEED:08x}",
        "zipf_offset_q": ZIPF_OFFSET,
        "head_plateau_experts": ZIPF_HEAD_PLATEAU,
        "global_mixture_rho": GLOBAL_MIXTURE,
        "evaluation_seeds": [f"0x{seed:08x}" for seed in seeds],
        "calibration_statistic": "mean realized off-diagonal endpoint-pair CV across evaluation seeds",
        "points": points,
    }
    path = output_dir / "summary.json"
    write_json(path, summary)
    return path


def plot_study(summary_path: Path) -> tuple[Path, Path]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    points = summary["points"]
    matrices = [np.asarray(point["mean_matrix_tokens"], dtype=np.float64) for point in points]
    vmax = max(float(matrix.max()) for matrix in matrices)

    figure, axes = plt.subplots(2, 3, figsize=(13.4, 8.2), constrained_layout=True)
    image = None
    for axis, point, matrix in zip(axes.flat, points, matrices):
        image = axis.imshow(matrix, cmap="Reds", vmin=0.0, vmax=vmax, interpolation="nearest")
        metrics = point["mean_matrix_metrics"]
        axis.set_title(
            f"{point['label']}: α = {point['alpha']:.3f}\n"
            f"Pair CV {point['mean_pair_cv_across_seeds']:.3f} · "
            f"Dest. CV {point['mean_destination_cv_across_seeds']:.3f}",
            fontsize=13,
            pad=8,
        )
        axis.set_xticks((0, 5, 10, 15))
        axis.set_yticks((0, 5, 10, 15))
        axis.tick_params(labelsize=11)
        axis.set_xlabel("Destination GPU", fontsize=13)
        axis.set_ylabel("Source GPU", fontsize=13)
        # Keep the diagonal visibly excluded from remote endpoint traffic.
        for diagonal in range(NODES):
            if matrix[diagonal, diagonal] != 0:
                raise ValueError("runtime endpoint matrix diagonal must be zero")
    assert image is not None
    colorbar = figure.colorbar(image, ax=axes, shrink=0.92, pad=0.02)
    colorbar.set_label("Endpoint Traffic (Tokens)", fontsize=14)
    colorbar.ax.tick_params(labelsize=11)

    figures_dir = summary_path.parent / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    base = figures_dir / "correlated_zipf_runtime_distributions"
    svg = base.with_suffix(".svg")
    pdf = base.with_suffix(".pdf")
    figure.savefig(svg, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    return svg, pdf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--mode", choices=("run", "plot", "all"), default="all")
    parser.add_argument("--zipf-offset", type=float, default=ZIPF_OFFSET)
    parser.add_argument("--head-plateau", type=int, default=ZIPF_HEAD_PLATEAU)
    parser.add_argument("--global-mixture", type=float, default=GLOBAL_MIXTURE)
    parser.add_argument(
        "--target-pair-cvs",
        type=lambda value: tuple(float(item) for item in value.split(",") if item.strip()),
        default=TARGET_PAIR_CVS,
    )
    return parser.parse_args()


def main() -> None:
    global ZIPF_OFFSET, ZIPF_HEAD_PLATEAU, GLOBAL_MIXTURE
    args = parse_args()
    if args.zipf_offset < 0.0:
        raise ValueError("--zipf-offset must be non-negative")
    if not 1 <= args.head_plateau <= EXPERTS:
        raise ValueError(f"--head-plateau must be in [1, {EXPERTS}]")
    if not 0.0 <= args.global_mixture <= 1.0:
        raise ValueError("--global-mixture must be in [0, 1]")
    if not args.target_pair_cvs or any(value <= 0.0 for value in args.target_pair_cvs):
        raise ValueError("--target-pair-cvs must contain positive values")
    ZIPF_OFFSET = args.zipf_offset
    ZIPF_HEAD_PLATEAU = args.head_plateau
    GLOBAL_MIXTURE = args.global_mixture
    summary_path = args.output_dir / "summary.json"
    if args.mode in ("run", "all"):
        summary_path = run_study(args.output_dir, DEFAULT_SEEDS, args.target_pair_cvs)
    if args.mode in ("plot", "all"):
        if not summary_path.exists():
            raise FileNotFoundError(f"run the calibration first: {summary_path}")
        svg, pdf = plot_study(summary_path)
        print(svg)
        print(pdf)


if __name__ == "__main__":
    main()
