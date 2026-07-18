#!/usr/bin/env python3
"""Plot mean absolute full-MoE wall time for the counter ablation."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.charts.textlabels import Label
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib.colors import HexColor


HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE / "results/raw_results.csv"
DEFAULT_OUTPUT = HERE / "results/figures"

TRAFFIC = (
    ("file", "Recorded File"),
    ("uniform", "Uniform"),
)
CATEGORIES = (
    ("expander_weighted_tree_load_balancer", ("BATON", "With Counters")),
    ("expander_weighted_tree_stateless_sampling", ("Statistical", "Sampling")),
)

# First two colors from Seaborn's colorblind categorical palette.
COLORS = (HexColor("#0173B2"), HexColor("#DE8F05"))
TEXT = HexColor("#202020")
GRID = HexColor("#D0D0D0")
WHITE = HexColor("#FFFFFF")


def load_results(path: Path) -> dict[tuple[str, str], dict[int, float]]:
    selected: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["engine"] != "astra" or row["category"] == "switch":
                continue
            key = (row["traffic"], row["category"])
            selected[key][int(row["seed"])] = float(row["wall_time_ms"])

    expected_keys = {
        (traffic, category)
        for traffic, _ in TRAFFIC
        for category, _ in CATEGORIES
    }
    if set(selected) != expected_keys:
        raise RuntimeError(
            f"incomplete result categories: missing={expected_keys - set(selected)}, "
            f"extra={set(selected) - expected_keys}"
        )

    reference_seeds: set[int] | None = None
    for key, seed_values in selected.items():
        seeds = set(seed_values)
        if len(seeds) != 3:
            raise RuntimeError(f"expected three seeds for {key}, found {sorted(seeds)}")
        if reference_seeds is None:
            reference_seeds = seeds
        elif seeds != reference_seeds:
            raise RuntimeError(f"seed mismatch for {key}: {sorted(seeds)}")
    return selected


def add_text(
    drawing: Drawing,
    x: float,
    y: float,
    text: str,
    *,
    size: float = 8.5,
    anchor: str = "middle",
    weight: str = "normal",
    angle: float = 0.0,
) -> None:
    if angle:
        label = Label()
        label.setOrigin(x, y)
        label.setText(text)
        label.angle = angle
        label.boxAnchor = "c"
        label.textAnchor = anchor
        label.fontName = "Helvetica-Bold" if weight == "bold" else "Helvetica"
        label.fontSize = size
        label.fillColor = TEXT
        drawing.add(label)
    else:
        drawing.add(String(
            x,
            y,
            text,
            fontName="Helvetica-Bold" if weight == "bold" else "Helvetica",
            fontSize=size,
            fillColor=TEXT,
            textAnchor=anchor,
        ))


def plot(
    values: dict[tuple[str, str], dict[int, float]],
    output_dir: Path,
) -> tuple[Path, Path]:
    width, height = 338.4, 190.8  # 4.7 x 2.65 inches, compact ACM layout.
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=WHITE, strokeColor=None))
    left, right = 43.0, width - 8.0
    bottom, top = 39.0, 154.0
    y_min, y_max = 15.0, 20.0
    y_ticks = (15.0, 16.0, 17.0, 18.0, 19.0, 20.0)

    def map_y(value: float) -> float:
        return bottom + (value - y_min) / (y_max - y_min) * (top - bottom)

    for tick in y_ticks:
        y = map_y(tick)
        drawing.add(Line(left, y, right, y, strokeColor=GRID, strokeWidth=0.45))
        add_text(drawing, left - 5.0, y - 3.5, f"{tick:.0f}", size=11.0, anchor="end")
    drawing.add(Line(left, bottom, left, top, strokeColor=TEXT, strokeWidth=0.65))
    drawing.add(Line(left, bottom, right, bottom, strokeColor=TEXT, strokeWidth=0.65))

    x_positions = (105.0, 256.0)
    category_means: dict[str, tuple[float, float]] = {}
    for category, _ in CATEGORIES:
        category_means[category] = tuple(
            mean(values[(traffic, category)].values())
            for traffic, _ in TRAFFIC
        )

    for (category, _), color in zip(CATEGORIES, COLORS):
        means = category_means[category]
        drawing.add(Line(
            x_positions[0],
            map_y(means[0]),
            x_positions[1],
            map_y(means[1]),
            strokeColor=color,
            strokeWidth=1.8,
        ))
        for x, value in zip(x_positions, means):
            drawing.add(Circle(
                x,
                map_y(value),
                3.4,
                fillColor=color,
                strokeColor=WHITE,
                strokeWidth=0.65,
            ))

    counter_category = CATEGORIES[0][0]
    sampling_category = CATEGORIES[1][0]
    for x, (traffic, traffic_label), traffic_index in zip(x_positions, TRAFFIC, range(2)):
        counter_mean = category_means[counter_category][traffic_index]
        sampling_mean = category_means[sampling_category][traffic_index]
        seeds = sorted(values[(traffic, counter_category)])
        paired_penalty = 100.0 * (
            mean(
                values[(traffic, sampling_category)][seed]
                / values[(traffic, counter_category)][seed]
                for seed in seeds
            )
            - 1.0
        )

        add_text(drawing, x, map_y(sampling_mean) + 5.0, f"{sampling_mean:.2f} ms", size=10.5)
        add_text(drawing, x, map_y(counter_mean) - 11.0, f"{counter_mean:.2f} ms", size=10.5)

        bracket_x = x + 14.0
        counter_y = map_y(counter_mean)
        sampling_y = map_y(sampling_mean)
        drawing.add(Line(bracket_x, counter_y, bracket_x, sampling_y, strokeColor=TEXT, strokeWidth=0.55))
        drawing.add(Line(bracket_x - 2.5, counter_y, bracket_x + 2.5, counter_y, strokeColor=TEXT, strokeWidth=0.55))
        drawing.add(Line(bracket_x - 2.5, sampling_y, bracket_x + 2.5, sampling_y, strokeColor=TEXT, strokeWidth=0.55))
        add_text(
            drawing,
            bracket_x + 4.0,
            (counter_y + sampling_y) / 2.0 - 2.5,
            f"+{paired_penalty:.2f}%",
            size=11.0,
            anchor="start",
        )
        add_text(drawing, x, bottom - 13.5, traffic_label, size=11.5)

    add_text(
        drawing,
        10.5,
        (bottom + top) / 2.0,
        "Collective Wall Time [ms]",
        size=12.5,
        angle=90.0,
    )
    add_text(drawing, (left + right) / 2.0, 6.0, "Traffic Distribution", size=12.5)

    legend_y = 178.0
    legend_items = (
        (82.0, COLORS[0], "BATON With Counters"),
        (214.0, COLORS[1], "Statistical Sampling"),
    )
    for x, color, label in legend_items:
        drawing.add(Line(x, legend_y, x + 12.0, legend_y, strokeColor=color, strokeWidth=1.8))
        drawing.add(Circle(x + 6.0, legend_y, 2.6, fillColor=color, strokeColor=WHITE, strokeWidth=0.5))
        add_text(drawing, x + 16.0, legend_y - 3.5, label, size=11.0, anchor="start")

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "counter_ablation_full_moe_mean"
    svg = stem.with_suffix(".svg")
    pdf = stem.with_suffix(".pdf")
    renderSVG.drawToFile(drawing, str(svg))
    renderPDF.drawToFile(drawing, str(pdf))
    return svg, pdf


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    svg, pdf = plot(load_results(args.results.resolve()), args.output_dir.resolve())
    print(svg)
    print(pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
