#!/usr/bin/env python3
"""Plot training and inference dispatch results in side-by-side panels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
TRAINING = HERE / "results/dispatch_5k"
INFERENCE = HERE / "results/inference_256"
OUTPUT = HERE / "results/dispatch_training_inference/figures"
TOP_K = (8, 10, 12)
CATEGORIES = (
    ("no_optimization", "Min-Hop Routing"),
    ("piggyback_only", "BW-Tax"),
    ("piggyback_weighted_tree", "BATON"),
)
WORKLOADS = (
    ("training", "Training", 5120),
    ("inference", "Inference", 256),
)
# Seaborn's colorblind categorical palette, matching the ACM full-MoE figures.
COLORS = {8: "#0173B2", 10: "#DE8F05", 12: "#029E73"}
WIDTH, HEIGHT = 1400, 560
LEFT, RIGHT, TOP, BOTTOM = 88, 30, 110, 98
PANEL_GAP = 48
Y_MAX = 1.12
TITLE = "Boardfly Dispatch: Training vs. Inference"
Y_LABEL = "Normalized Maximum Physical-Link Load"
PANELS = (("training", "Training"), ("inference", "Inference"))


def rgb(color: str) -> tuple[float, float, float]:
    color = color.lstrip("#")
    return tuple(int(color[index:index + 2], 16) / 255 for index in (0, 2, 4))


def read_case(root: Path, top_k: int) -> dict[str, dict[str, str]]:
    with (root / f"k{top_k}/results.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {row["category"]: row for row in rows}


def load_data(
    training_dir: Path = TRAINING,
    inference_dir: Path = INFERENCE,
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for workload, workload_label, tokens in WORKLOADS:
        root = training_dir if workload == "training" else inference_dir
        for top_k in TOP_K:
            rows = read_case(root, top_k)
            baseline = float(rows["no_optimization"]["maximum_per_cable_load"])
            for category, category_label in CATEGORIES:
                maximum = float(rows[category]["maximum_per_cable_load"])
                output.append({
                    "category": category,
                    "category_label": category_label,
                    "top_k": top_k,
                    "workload": workload,
                    "workload_label": workload_label,
                    "tokens_per_board": tokens,
                    "maximum_per_cable_load": maximum,
                    "no_optimization_maximum": baseline,
                    "normalized_maximum_load": maximum / baseline,
                })
    return output


def panel_geometry(
    data: list[dict[str, object]],
    categories: tuple[tuple[str, str], ...],
) -> list[dict[str, object]]:
    plot_width = WIDTH - LEFT - RIGHT
    panel_width = (plot_width - PANEL_GAP) / 2
    plot_height = HEIGHT - TOP - BOTTOM
    category_width = panel_width / len(categories)
    bar_width = 38
    bar_gap = 14
    lookup = {
        (row["workload"], row["category"], row["top_k"]): row
        for row in data
    }
    output: list[dict[str, object]] = []
    for panel_index, (workload, _panel_label) in enumerate(PANELS):
        panel_left = LEFT + panel_index * (panel_width + PANEL_GAP)
        for category_index, (category, _category_label) in enumerate(categories):
            center = panel_left + (category_index + 0.5) * category_width
            for k_index, top_k in enumerate(TOP_K):
                value = float(
                    lookup[(workload, category, top_k)]["normalized_maximum_load"]
                )
                x = center + (k_index - 1) * (bar_width + bar_gap) - bar_width / 2
                height = value / Y_MAX * plot_height
                output.append({
                    "x": x,
                    "y": HEIGHT - BOTTOM - height,
                    "width": bar_width,
                    "height": height,
                    "value": value,
                    "top_k": top_k,
                    "workload": workload,
                    "category": category,
                })
    return output


def write_svg(
    path: Path,
    data: list[dict[str, object]],
    categories: tuple[tuple[str, str], ...],
) -> None:
    plot_width = WIDTH - LEFT - RIGHT
    panel_width = (plot_width - PANEL_GAP) / 2
    plot_height = HEIGHT - TOP - BOTTOM
    category_width = panel_width / len(categories)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        f"<title>{escape(TITLE)}</title>",
        "<desc>Two aligned panels compare normalized dispatch-only bottleneck load for training and inference using top-k color coding.</desc>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.tick{font-size:25px}.category{font-size:26px;font-weight:600}.value{font-size:25px}.title{font-size:32px;font-weight:600}.panel{font-size:29px;font-weight:600}.legend{font-size:28px}.axis{font-size:28px}</style>',
        f'<text class="title" x="{WIDTH/2}" y="29" text-anchor="middle">{escape(TITLE)}</text>',
        '<text class="legend" x="510" y="58">Top-k:</text>',
    ]
    for index, top_k in enumerate(TOP_K):
        x = 600 + index * 110
        parts.append(f'<rect x="{x}" y="44" width="18" height="18" fill="{COLORS[top_k]}" stroke="#222222" stroke-width="0.65"/>')
        parts.append(f'<text class="legend" x="{x+26}" y="58">{top_k}</text>')
    for panel_index, (_workload, panel_label) in enumerate(PANELS):
        panel_left = LEFT + panel_index * (panel_width + PANEL_GAP)
        panel_center = panel_left + panel_width / 2
        parts.append(f'<text class="panel" x="{panel_center:.2f}" y="88" text-anchor="middle">{panel_label}</text>')
        for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            y = HEIGHT - BOTTOM - tick / Y_MAX * plot_height
            parts.append(f'<line x1="{panel_left:.2f}" y1="{y}" x2="{panel_left+panel_width:.2f}" y2="{y}" stroke="#b0b0b0" stroke-opacity="0.22" stroke-width="0.6"/>')
            if panel_index == 0:
                parts.append(f'<text class="tick" x="{LEFT-12}" y="{y+5}" text-anchor="end">{tick:.1f}</text>')
        y_one = HEIGHT - BOTTOM - 1.0 / Y_MAX * plot_height
        parts.append(f'<line x1="{panel_left:.2f}" y1="{y_one}" x2="{panel_left+panel_width:.2f}" y2="{y_one}" stroke="#444444" stroke-width="0.8" stroke-dasharray="3,1.3"/>')
        parts.append(f'<rect x="{panel_left:.2f}" y="{TOP}" width="{panel_width:.2f}" height="{plot_height}" fill="none" stroke="#000000" stroke-width="0.8"/>')
        for category_index, (_category, category_label) in enumerate(categories):
            center = panel_left + (category_index + 0.5) * category_width
            parts.append(f'<text class="category" x="{center:.2f}" y="{HEIGHT-BOTTOM+34}" text-anchor="middle">{escape(category_label)}</text>')
    for bar in panel_geometry(data, categories):
        parts.append(f'<rect x="{bar["x"]:.2f}" y="{bar["y"]:.2f}" width="{bar["width"]}" height="{bar["height"]:.2f}" fill="{COLORS[int(bar["top_k"])]}" stroke="#222222" stroke-width="0.65"/>')
        parts.append(f'<text class="value" x="{float(bar["x"])+float(bar["width"])/2:.2f}" y="{float(bar["y"])-7:.2f}" text-anchor="middle">{bar["value"]:.2f}</text>')
    parts.append(f'<line x1="{LEFT+panel_width+PANEL_GAP/2:.2f}" y1="78" x2="{LEFT+panel_width+PANEL_GAP/2:.2f}" y2="{HEIGHT-BOTTOM+44}" stroke="#bdbdbd" stroke-width="1"/>')
    parts.append(f'<text class="axis" transform="translate(25 {TOP+plot_height/2}) rotate(-90)" text-anchor="middle">{escape(Y_LABEL)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_pdf(
    path: Path,
    data: list[dict[str, object]],
    categories: tuple[tuple[str, str], ...],
) -> None:
    plot_width = WIDTH - LEFT - RIGHT
    panel_width = (plot_width - PANEL_GAP) / 2
    plot_height = HEIGHT - TOP - BOTTOM
    category_width = panel_width / len(categories)
    pdf = canvas.Canvas(str(path), pagesize=(WIDTH, HEIGHT), pageCompression=1)
    pdf.setTitle("")
    pdf.setFillColorRGB(1, 1, 1)
    pdf.rect(0, 0, WIDTH, HEIGHT, fill=1, stroke=0)
    pdf.setFillColorRGB(0.13, 0.13, 0.13)
    pdf.setFont("Helvetica", 28)
    pdf.drawString(510, HEIGHT - 44, "Top-k:")
    for index, top_k in enumerate(TOP_K):
        x = 600 + index * 110
        pdf.setFillColorRGB(*rgb(COLORS[top_k]))
        pdf.setStrokeColorRGB(*rgb("#222222"))
        pdf.setLineWidth(0.65)
        pdf.rect(x, HEIGHT - 48, 18, 18, fill=1, stroke=1)
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.drawString(x + 26, HEIGHT - 44, str(top_k))
    for panel_index, (_workload, panel_label) in enumerate(PANELS):
        panel_left = LEFT + panel_index * (panel_width + PANEL_GAP)
        panel_center = panel_left + panel_width / 2
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.setFont("Helvetica-Bold", 29)
        pdf.drawCentredString(panel_center, HEIGHT - 88, panel_label)
        for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            y_top = HEIGHT - BOTTOM - tick / Y_MAX * plot_height
            y = HEIGHT - y_top
            pdf.setStrokeColorRGB(*rgb("#b0b0b0"), alpha=0.22)
            pdf.setLineWidth(0.6)
            pdf.line(panel_left, y, panel_left + panel_width, y)
            if panel_index == 0:
                pdf.setFillColorRGB(0.13, 0.13, 0.13)
                pdf.setFont("Helvetica", 25)
                pdf.drawRightString(LEFT - 12, y - 5, f"{tick:.1f}")
        y = HEIGHT - (HEIGHT - BOTTOM - 1.0 / Y_MAX * plot_height)
        pdf.setStrokeAlpha(1.0)
        pdf.setStrokeColorRGB(*rgb("#444444"))
        pdf.setLineWidth(0.8)
        pdf.setDash(3, 1.3)
        pdf.line(panel_left, y, panel_left + panel_width, y)
        pdf.setDash()
        pdf.setStrokeColorRGB(0, 0, 0)
        pdf.setLineWidth(0.8)
        pdf.rect(panel_left, BOTTOM, panel_width, plot_height, fill=0, stroke=1)
        for category_index, (_category, category_label) in enumerate(categories):
            center = panel_left + (category_index + 0.5) * category_width
            pdf.setFillColorRGB(0.13, 0.13, 0.13)
            pdf.setFont("Helvetica-Bold", 26)
            pdf.drawCentredString(center, BOTTOM - 34, category_label)
    for bar in panel_geometry(data, categories):
        x = float(bar["x"])
        y = HEIGHT - (float(bar["y"]) + float(bar["height"]))
        pdf.setFillColorRGB(*rgb(COLORS[int(bar["top_k"])]))
        pdf.setStrokeColorRGB(*rgb("#222222"))
        pdf.setLineWidth(0.65)
        pdf.rect(x, y, float(bar["width"]), float(bar["height"]), fill=1, stroke=1)
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.setFont("Helvetica", 25)
        pdf.drawCentredString(x + float(bar["width"]) / 2, y + float(bar["height"]) + 7, f'{bar["value"]:.2f}')
    divider = LEFT + panel_width + PANEL_GAP / 2
    pdf.setStrokeColorRGB(0.74, 0.74, 0.74)
    pdf.line(divider, BOTTOM - 44, divider, HEIGHT - 78)
    pdf.saveState()
    pdf.setFillColorRGB(0.13, 0.13, 0.13)
    pdf.setFont("Helvetica", 28)
    pdf.translate(25, BOTTOM + plot_height / 2)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, Y_LABEL)
    pdf.restoreState()
    pdf.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=TRAINING)
    parser.add_argument("--inference-dir", type=Path, default=INFERENCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data = load_data(args.training_dir, args.inference_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_name = "training_inference_dispatch_side_by_side"
    svg = args.output_dir / f"{base_name}.svg"
    write_svg(svg, data, CATEGORIES)
    write_pdf(svg.with_suffix(".pdf"), data, CATEGORIES)
    with (args.output_dir / f"{base_name}.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(data[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(data)
    print(svg)
    print(svg.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
