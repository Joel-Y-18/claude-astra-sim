#!/usr/bin/env python3
"""Run and plot the canonical 16-/32-node MixNet comparison."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List

# The system Python provides matplotlib on the desktop host.  Keep its cache
# writable when the user home directory is intentionally sandboxed.
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DRIVER = REPO / "oric/microbench/mixnet/run_astra_comparison.py"
PYTHON = REPO / "extern/MLSynth/mlsynth_venv/bin/python"
OUTPUT = HERE / "artifacts/mixnet"

DESIGNS = (
    ("switch", "Switch"),
    ("expander_weighted_tree", "Expander + routing"),
    ("optimized_graph_8_naive", "MixNet fully direct-connect"),
    ("mixnet_6_plus_switch", "MixNet hybrid"),
)
METRICS = (
    ("wall_time_ms", "ASTRA dispatch wall time (ms)", "mixnet_wall_time.svg"),
    ("bw_tax_vs_switch", "Bandwidth tax vs. switch", "mixnet_bw_tax.svg"),
    ("link_spread_max_over_avg", "Physical-link spread (max / avg)", "mixnet_spread.svg"),
)


def scale_dir(nodes: int) -> Path:
    return OUTPUT / f"{nodes}n"


def run_scale(args: argparse.Namespace, nodes: int) -> None:
    command = [
        str(PYTHON), str(DRIVER), "--nodes", str(nodes),
        "--output-dir", str(scale_dir(nodes)),
        "--skew-exponents", args.skew_exponents,
        "--optimizer-iterations", str(args.optimizer_iterations),
        "--optimizer-restarts", str(args.optimizer_restarts),
        "--weight-iterations", str(args.weight_iterations),
        "--weight-samples", str(args.weight_samples),
    ]
    if args.force:
        command.append("--force")
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO, check=True)


def read_rows(nodes: int) -> List[Dict[str, str]]:
    path = scale_dir(nodes) / "results.csv"
    if not path.is_file():
        raise RuntimeError(f"missing {path}; run with --mode run or --mode all first")
    return list(csv.DictReader(path.open(encoding="utf-8")))


def original_rows(nodes: int) -> Dict[str, Dict[str, str]]:
    rows = [row for row in read_rows(nodes) if float(row["skew_exponent"]) == 1.0]
    result = {row["design"]: row for row in rows}
    missing = [name for name, _label in DESIGNS if name not in result]
    if missing:
        raise RuntimeError(f"{nodes}n result is missing original-file rows: {missing}")
    return result


def plot_bars(figures: Path) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    rows = {nodes: original_rows(nodes) for nodes in (16, 32)}
    positions = np.arange(len(DESIGNS))
    width = 0.36
    for metric, ylabel, filename in METRICS:
        figure, axis = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
        for offset, nodes, color in ((-width / 2, 16, "#4C78A8"), (width / 2, 32, "#F58518")):
            values = [float(rows[nodes][name][metric]) for name, _label in DESIGNS]
            bars = axis.bar(positions + offset, values, width, label=f"{nodes}-node", color=color)
            axis.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=3, fontsize=8)
        axis.set_xticks(positions, [label for _name, label in DESIGNS], rotation=12, ha="right")
        axis.set_ylabel(ylabel)
        axis.set_title(f"Measured file distribution: 16 vs. 32 nodes — {ylabel}")
        axis.legend(frameon=False)
        axis.grid(axis="y", alpha=0.25)
        figure.savefig(figures / filename, dpi=220)
        plt.close(figure)


def load_summary(nodes: int) -> dict:
    path = scale_dir(nodes) / "summary.json"
    if not path.is_file():
        raise RuntimeError(f"missing {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def matrix_path(nodes: int, exponent: float) -> Path:
    tag = f"s{exponent:g}".replace(".", "p")
    return scale_dir(nodes) / "traffic" / f"endpoint_matrix_{tag}.json"


def match_matrices() -> Iterable[tuple[int, str, float, np.ndarray]]:
    # Yield row-major by scale: original, direct-match, hybrid-match.  The
    # figure then reads left-to-right as increasing skew for each node count.
    for nodes in (16, 32):
        original = json.loads(matrix_path(nodes, 1.0).read_text(encoding="utf-8"))
        yield nodes, "original measured file", 1.0, np.asarray(
            original["matrix_bytes"], dtype=np.float64
        )
        summary = load_summary(nodes)["closest_skewed_expander_wall_matches"]
        for design, label in (
            ("optimized_graph_8_naive", "direct-connect match"),
            ("mixnet_6_plus_switch", "hybrid match"),
        ):
            exponent = float(summary[design]["expander_skew_exponent"])
            payload = json.loads(matrix_path(nodes, exponent).read_text(encoding="utf-8"))
            yield nodes, label, exponent, np.asarray(payload["matrix_bytes"], dtype=np.float64)


def plot_match_matrices(figures: Path) -> None:
    entries = list(match_matrices())
    vmax = max(float(matrix.max()) for _nodes, _label, _s, matrix in entries)
    figure, axes = plt.subplots(2, 3, figsize=(14, 9.2), constrained_layout=True)
    image = None
    for axis, (nodes, label, exponent, matrix) in zip(axes.ravel(), entries):
        image = axis.imshow(matrix / 1e6, cmap="Reds", vmin=0.0, vmax=vmax / 1e6)
        if label == "original measured file":
            title = f"{nodes}-node original\nmeasured file (s={exponent:g})"
        else:
            title = f"{nodes}-node {label}\nexpander file s={exponent:g}"
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("Destination node")
        axis.set_ylabel("Source node")
        axis.set_xticks(range(nodes) if nodes == 16 else range(0, nodes, 4))
        axis.set_yticks(range(nodes) if nodes == 16 else range(0, nodes, 4))
    assert image is not None
    colorbar = figure.colorbar(image, ax=axes.ravel(), shrink=0.82)
    colorbar.set_label("Logical dispatch traffic (MB)")
    figure.savefig(figures / "mixnet_matching_distribution_matrices.svg")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("run", "plot", "all"), default="all")
    parser.add_argument("--skew-exponents", default="1,10,13,20")
    parser.add_argument("--optimizer-iterations", type=int, default=2_000)
    parser.add_argument("--optimizer-restarts", type=int, default=2)
    parser.add_argument("--weight-iterations", type=int, default=5)
    parser.add_argument("--weight-samples", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode in ("run", "all"):
        for nodes in (16, 32):
            run_scale(args, nodes)
    if args.mode in ("plot", "all"):
        figures = OUTPUT / "figures"
        plot_bars(figures)
        plot_match_matrices(figures)
        print(figures)


if __name__ == "__main__":
    main()
