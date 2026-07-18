#!/usr/bin/env python3
"""Plot normalized Boardfly dispatch + compute + combine time."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.pdfgen import canvas


HERE = Path(__file__).resolve().parent
TOP_K = (8, 10, 12)
CATEGORIES = (
    ("no_optimization", "No Optimization"),
    ("piggyback_only", "BW-Tax Relaying"),
    ("piggyback_weighted_tree", "Relay + Load Balancing"),
)
COLORS = {8: "#4C78A8", 10: "#F58518", 12: "#54A24B"}
WIDTH, HEIGHT = 920, 480
LEFT, RIGHT, TOP, BOTTOM = 92, 24, 72, 88
Y_MAX = 1.12
DEFAULT_TITLE = "Boardfly Dispatch + Compute + Combine"
Y_LABEL = "Normalized Full-Forward Time (No Optimization = 1)"


def load_data(results: Path) -> list[dict[str, object]]:
    with (results / "results.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    lookup = {(int(row["top_k"]), row["category"]): row for row in rows}
    data: list[dict[str, object]] = []
    for category, label in CATEGORIES:
        for top_k in TOP_K:
            row = lookup[(top_k, category)]
            data.append({
                "category": category,
                "label": label,
                "top_k": top_k,
                "full_forward_time_ms": float(row["full_forward_time_ms"]),
                "normalized_full_forward_time": float(
                    row["normalized_full_forward_time"]
                ),
            })
    return data


def geometry(data: list[dict[str, object]]) -> list[dict[str, float | int]]:
    plot_width = WIDTH - LEFT - RIGHT
    plot_height = HEIGHT - TOP - BOTTOM
    group_width = plot_width / len(CATEGORIES)
    bar_width = 54
    lookup = {(row["category"], row["top_k"]): row for row in data}
    bars: list[dict[str, float | int]] = []
    for category_index, (category, _label) in enumerate(CATEGORIES):
        center = LEFT + group_width * (category_index + 0.5)
        for k_index, top_k in enumerate(TOP_K):
            value = float(lookup[(category, top_k)]["normalized_full_forward_time"])
            x = center + (k_index - 1) * (bar_width + 6) - bar_width / 2
            height = value / Y_MAX * plot_height
            bars.append({
                "x": x,
                "y": HEIGHT - BOTTOM - height,
                "width": bar_width,
                "height": height,
                "value": value,
                "top_k": top_k,
            })
    return bars


def write_svg(path: Path, data: list[dict[str, object]], title: str) -> None:
    plot_height = HEIGHT - TOP - BOTTOM
    plot_width = WIDTH - LEFT - RIGHT
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        f"<title>{escape(title)}</title>",
        "<desc>Grouped columns compare normalized analytical full-forward time for three routing methods and top-k 8, 10, and 12.</desc>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.tick{font-size:12px}.label{font-size:13px}.value{font-size:11px}.title{font-size:18px;font-weight:600}.legend{font-size:12px}</style>',
        f'<text class="title" x="{WIDTH/2}" y="28" text-anchor="middle">{escape(title)}</text>',
    ]
    legend_x = WIDTH / 2 - 155
    for index, top_k in enumerate(TOP_K):
        x = legend_x + index * 115
        parts.append(f'<rect x="{x}" y="43" width="15" height="15" fill="{COLORS[top_k]}"/>')
        parts.append(f'<text class="legend" x="{x+21}" y="55">Top-k {top_k}</text>')
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = HEIGHT - BOTTOM - tick / Y_MAX * plot_height
        parts.append(f'<line x1="{LEFT}" y1="{y}" x2="{LEFT+plot_width}" y2="{y}" stroke="#d8d8d8" stroke-width="1"/>')
        parts.append(f'<text class="tick" x="{LEFT-10}" y="{y+4}" text-anchor="end">{tick:.1f}</text>')
    y_one = HEIGHT - BOTTOM - 1.0 / Y_MAX * plot_height
    parts.append(f'<line x1="{LEFT}" y1="{y_one}" x2="{LEFT+plot_width}" y2="{y_one}" stroke="#555" stroke-width="1.2"/>')
    for bar in geometry(data):
        parts.append(f'<rect x="{bar["x"]:.2f}" y="{bar["y"]:.2f}" width="{bar["width"]}" height="{bar["height"]:.2f}" fill="{COLORS[int(bar["top_k"])]}"/>')
        parts.append(f'<text class="value" x="{float(bar["x"])+float(bar["width"])/2:.2f}" y="{float(bar["y"])-6:.2f}" text-anchor="middle">{bar["value"]:.3f}×</text>')
    group_width = plot_width / len(CATEGORIES)
    for index, (_category, label) in enumerate(CATEGORIES):
        x = LEFT + group_width * (index + 0.5)
        parts.append(f'<text class="label" x="{x:.2f}" y="{HEIGHT-BOTTOM+27}" text-anchor="middle">{escape(label)}</text>')
    parts.append(f'<text class="label" transform="translate(22 {TOP+plot_height/2}) rotate(-90)" text-anchor="middle">{escape(Y_LABEL)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def rgb(value: str) -> tuple[float, float, float]:
    value = value.lstrip("#")
    return tuple(int(value[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def write_pdf(path: Path, data: list[dict[str, object]]) -> None:
    plot_height = HEIGHT - TOP - BOTTOM
    plot_width = WIDTH - LEFT - RIGHT
    pdf = canvas.Canvas(str(path), pagesize=(WIDTH, HEIGHT), pageCompression=1)
    pdf.setTitle("")
    pdf.setFillColorRGB(1, 1, 1)
    pdf.rect(0, 0, WIDTH, HEIGHT, fill=1, stroke=0)
    pdf.setFillColorRGB(0.13, 0.13, 0.13)
    legend_x = WIDTH / 2 - 155
    for index, top_k in enumerate(TOP_K):
        x = legend_x + index * 115
        pdf.setFillColorRGB(*rgb(COLORS[top_k]))
        pdf.rect(x, HEIGHT - 58, 15, 15, fill=1, stroke=0)
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.setFont("Helvetica", 12)
        pdf.drawString(x + 21, HEIGHT - 55, f"Top-k {top_k}")
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y_top = HEIGHT - BOTTOM - tick / Y_MAX * plot_height
        y = HEIGHT - y_top
        pdf.setStrokeColorRGB(0.85, 0.85, 0.85)
        pdf.line(LEFT, y, LEFT + plot_width, y)
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.setFont("Helvetica", 12)
        pdf.drawRightString(LEFT - 10, y - 4, f"{tick:.1f}")
    y = HEIGHT - (HEIGHT - BOTTOM - 1.0 / Y_MAX * plot_height)
    pdf.setStrokeColorRGB(0.33, 0.33, 0.33)
    pdf.line(LEFT, y, LEFT + plot_width, y)
    for bar in geometry(data):
        x = float(bar["x"])
        y = HEIGHT - (float(bar["y"]) + float(bar["height"]))
        pdf.setFillColorRGB(*rgb(COLORS[int(bar["top_k"])]))
        pdf.rect(x, y, float(bar["width"]), float(bar["height"]), fill=1, stroke=0)
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.setFont("Helvetica", 10)
        pdf.drawCentredString(x + float(bar["width"]) / 2, y + float(bar["height"]) + 6, f'{bar["value"]:.3f}x')
    group_width = plot_width / len(CATEGORIES)
    pdf.setFont("Helvetica", 13)
    for index, (_category, label) in enumerate(CATEGORIES):
        pdf.drawCentredString(LEFT + group_width * (index + 0.5), BOTTOM - 27, label)
    pdf.saveState()
    pdf.translate(22, BOTTOM + plot_height / 2)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, Y_LABEL)
    pdf.restoreState()
    pdf.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path,
        default=HERE / "results/full_forward_5k",
    )
    parser.add_argument("--base-name", default="normalized_full_forward_time")
    parser.add_argument("--svg-title", default=DEFAULT_TITLE)
    args = parser.parse_args()
    results = args.results_dir.resolve()
    figures = results / "figures"
    data = load_data(results)
    figures.mkdir(parents=True, exist_ok=True)
    svg = figures / f"{args.base_name}.svg"
    write_svg(svg, data, args.svg_title)
    write_pdf(svg.with_suffix(".pdf"), data)
    with (figures / f"{args.base_name}.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    print(svg)
    print(svg.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
