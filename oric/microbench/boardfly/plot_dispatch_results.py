#!/usr/bin/env python3
"""Plot normalized maximum physical-link load for Boardfly dispatch."""

from __future__ import annotations

import csv
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.pdfgen import canvas


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results/dispatch_5k"
FIGURES = RESULTS / "figures"
TOP_K = (8, 10, 12)
CATEGORIES = (
    ("no_optimization", "No optimization"),
    ("piggyback_only", "BW-tax relaying"),
    ("piggyback_weighted_tree", "Relay + load balancing"),
)
COLORS = {8: "#4C78A8", 10: "#F58518", 12: "#54A24B"}
WIDTH, HEIGHT = 920, 480
LEFT, RIGHT, TOP, BOTTOM = 92, 24, 72, 88
Y_MAX = 1.12


def load_rows() -> dict[tuple[int, str], dict[str, str]]:
    rows: dict[tuple[int, str], dict[str, str]] = {}
    for top_k in TOP_K:
        with (RESULTS / f"k{top_k}/results.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows[(int(row["top_k"]), row["category"])] = row
    expected = {(top_k, category) for top_k in TOP_K for category, _ in CATEGORIES}
    if set(rows) != expected:
        raise RuntimeError(f"result matrix mismatch: missing={expected - set(rows)}")
    return rows


def records(rows: dict[tuple[int, str], dict[str, str]]) -> list[dict]:
    output = []
    for category, label in CATEGORIES:
        for top_k in TOP_K:
            baseline = float(rows[(top_k, "no_optimization")]["maximum_per_cable_load"])
            maximum = float(rows[(top_k, category)]["maximum_per_cable_load"])
            output.append({
                "category": category,
                "label": label,
                "top_k": top_k,
                "maximum_per_cable_load": maximum,
                "no_optimization_maximum": baseline,
                "normalized_maximum_load": maximum / baseline,
            })
    return output


def geometry(data: list[dict]) -> list[dict]:
    plot_width = WIDTH - LEFT - RIGHT
    plot_height = HEIGHT - TOP - BOTTOM
    group_width = plot_width / len(CATEGORIES)
    bar_width = 54
    bars = []
    lookup = {(row["category"], row["top_k"]): row for row in data}
    for category_index, (category, _label) in enumerate(CATEGORIES):
        center = LEFT + group_width * (category_index + 0.5)
        for k_index, top_k in enumerate(TOP_K):
            value = lookup[(category, top_k)]["normalized_maximum_load"]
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


def write_svg(path: Path, data: list[dict]) -> None:
    plot_height = HEIGHT - TOP - BOTTOM
    plot_width = WIDTH - LEFT - RIGHT
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.tick{font-size:12px}.label{font-size:13px}.value{font-size:11px}.title{font-size:18px;font-weight:600}.legend{font-size:12px}</style>',
        f'<text class="title" x="{WIDTH/2}" y="28" text-anchor="middle">Boardfly dispatch bottleneck load</text>',
    ]
    legend_x = WIDTH / 2 - 155
    for index, top_k in enumerate(TOP_K):
        x = legend_x + index * 115
        parts.append(f'<rect x="{x}" y="43" width="15" height="15" fill="{COLORS[top_k]}"/>')
        parts.append(f'<text class="legend" x="{x+21}" y="55">top-k {top_k}</text>')
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = HEIGHT - BOTTOM - tick / Y_MAX * plot_height
        parts.append(f'<line x1="{LEFT}" y1="{y}" x2="{LEFT+plot_width}" y2="{y}" stroke="#d8d8d8" stroke-width="1"/>')
        parts.append(f'<text class="tick" x="{LEFT-10}" y="{y+4}" text-anchor="end">{tick:.1f}</text>')
    y_one = HEIGHT - BOTTOM - 1.0 / Y_MAX * plot_height
    parts.append(f'<line x1="{LEFT}" y1="{y_one}" x2="{LEFT+plot_width}" y2="{y_one}" stroke="#555" stroke-width="1.2"/>')
    for bar in geometry(data):
        parts.append(f'<rect x="{bar["x"]:.2f}" y="{bar["y"]:.2f}" width="{bar["width"]}" height="{bar["height"]:.2f}" fill="{COLORS[bar["top_k"]]}"/>')
        parts.append(f'<text class="value" x="{bar["x"]+bar["width"]/2:.2f}" y="{bar["y"]-6:.2f}" text-anchor="middle">{bar["value"]:.3f}×</text>')
    group_width = plot_width / len(CATEGORIES)
    for index, (_category, label) in enumerate(CATEGORIES):
        x = LEFT + group_width * (index + 0.5)
        parts.append(f'<text class="label" x="{x:.2f}" y="{HEIGHT-BOTTOM+27}" text-anchor="middle">{escape(label)}</text>')
    parts.append(f'<text class="label" transform="translate(22 {TOP+plot_height/2}) rotate(-90)" text-anchor="middle">Normalized maximum physical-link load (no optimization = 1)</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def hex_color(value: str) -> tuple[float, float, float]:
    value = value.lstrip("#")
    return tuple(int(value[index:index+2], 16) / 255.0 for index in (0, 2, 4))


def write_pdf(path: Path, data: list[dict]) -> None:
    plot_height = HEIGHT - TOP - BOTTOM
    plot_width = WIDTH - LEFT - RIGHT
    pdf = canvas.Canvas(str(path), pagesize=(WIDTH, HEIGHT), pageCompression=1)
    pdf.setTitle("Boardfly dispatch bottleneck load")
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawCentredString(WIDTH / 2, HEIGHT - 28, "Boardfly dispatch bottleneck load")
    legend_x = WIDTH / 2 - 155
    for index, top_k in enumerate(TOP_K):
        x = legend_x + index * 115
        pdf.setFillColorRGB(*hex_color(COLORS[top_k]))
        pdf.rect(x, HEIGHT - 58, 15, 15, fill=1, stroke=0)
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.setFont("Helvetica", 12)
        pdf.drawString(x + 21, HEIGHT - 55, f"top-k {top_k}")
    pdf.setFont("Helvetica", 12)
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y_top = HEIGHT - BOTTOM - tick / Y_MAX * plot_height
        y = HEIGHT - y_top
        pdf.setStrokeColorRGB(0.85, 0.85, 0.85)
        pdf.line(LEFT, y, LEFT + plot_width, y)
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.drawRightString(LEFT - 10, y - 4, f"{tick:.1f}")
    y = HEIGHT - (HEIGHT - BOTTOM - 1.0 / Y_MAX * plot_height)
    pdf.setStrokeColorRGB(0.33, 0.33, 0.33)
    pdf.line(LEFT, y, LEFT + plot_width, y)
    for bar in geometry(data):
        pdf_x = bar["x"]
        pdf_y = HEIGHT - (bar["y"] + bar["height"])
        pdf.setFillColorRGB(*hex_color(COLORS[bar["top_k"]]))
        pdf.rect(pdf_x, pdf_y, bar["width"], bar["height"], fill=1, stroke=0)
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.setFont("Helvetica", 10)
        pdf.drawCentredString(pdf_x + bar["width"] / 2, pdf_y + bar["height"] + 6, f'{bar["value"]:.3f}x')
    group_width = plot_width / len(CATEGORIES)
    pdf.setFont("Helvetica", 13)
    for index, (_category, label) in enumerate(CATEGORIES):
        x = LEFT + group_width * (index + 0.5)
        pdf.drawCentredString(x, BOTTOM - 27, label)
    pdf.saveState()
    pdf.translate(22, BOTTOM + plot_height / 2)
    pdf.rotate(90)
    pdf.drawCentredString(0, 0, "Normalized maximum physical-link load (no optimization = 1)")
    pdf.restoreState()
    pdf.save()


def main() -> None:
    rows = load_rows()
    data = records(rows)
    FIGURES.mkdir(parents=True, exist_ok=True)
    svg = FIGURES / "normalized_max_link_load.svg"
    write_svg(svg, data)
    write_pdf(svg.with_suffix(".pdf"), data)
    with (FIGURES / "normalized_max_link_load.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(data[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(data)
    print(svg)
    print(svg.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
