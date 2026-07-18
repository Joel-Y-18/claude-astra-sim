#!/usr/bin/env python3
"""Compare dispatch-only training and inference bottleneck loads."""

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
NO_BW_TAX_CATEGORIES = (CATEGORIES[0], CATEGORIES[2])
WORKLOADS = (
    ("training", "Training", 5120),
    ("inference", "Inference", 256),
)
# Seaborn's colorblind categorical palette, matching the ACM full-MoE figures.
COLORS = {8: "#0173B2", 10: "#DE8F05", 12: "#029E73"}
WIDTH, HEIGHT = 1260, 560
LEFT, RIGHT, TOP, BOTTOM = 105, 30, 88, 112
Y_MAX = 1.12
TITLE = "Boardfly Dispatch: Training vs. Inference"
Y_LABEL = "Normalized Maximum Physical-Link Load (No Optimization = 1)"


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


def bars(
    data: list[dict[str, object]],
    categories: tuple[tuple[str, str], ...],
) -> list[dict[str, object]]:
    plot_width = WIDTH - LEFT - RIGHT
    plot_height = HEIGHT - TOP - BOTTOM
    category_width = plot_width / len(categories)
    subgroup_width = category_width / len(TOP_K)
    bar_width = 36
    pair_gap = 5
    lookup = {
        (row["category"], row["top_k"], row["workload"]): row
        for row in data
    }
    output: list[dict[str, object]] = []
    for category_index, (category, _label) in enumerate(categories):
        for k_index, top_k in enumerate(TOP_K):
            center = (
                LEFT
                + category_index * category_width
                + (k_index + 0.5) * subgroup_width
            )
            for workload_index, (workload, _label, _tokens) in enumerate(WORKLOADS):
                value = float(
                    lookup[(category, top_k, workload)]["normalized_maximum_load"]
                )
                x = center + (workload_index - 0.5) * (bar_width + pair_gap) - bar_width / 2
                height = value / Y_MAX * plot_height
                output.append({
                    "x": x,
                    "y": HEIGHT - BOTTOM - height,
                    "width": bar_width,
                    "height": height,
                    "value": value,
                    "color": COLORS[top_k],
                    "top_k": top_k,
                    "workload": workload,
                })
    return output


def write_svg(
    path: Path,
    data: list[dict[str, object]],
    categories: tuple[tuple[str, str], ...],
) -> None:
    plot_width = WIDTH - LEFT - RIGHT
    plot_height = HEIGHT - TOP - BOTTOM
    category_width = plot_width / len(categories)
    subgroup_width = category_width / len(TOP_K)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        f"<title>{escape(TITLE)}</title>",
        f"<desc>Paired bars compare normalized dispatch-only bottleneck load for training and inference across {len(categories)} routing methods and top-k 8, 10, and 12.</desc>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<defs>',
        *[
            f'<pattern id="hatch-{top_k}" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="8" stroke="{color}" stroke-width="2.4"/></pattern>'
            for top_k, color in COLORS.items()
        ],
        '<pattern id="hatch-workload" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="8" stroke="#666" stroke-width="2.4"/></pattern>',
        '</defs>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222}.tick{font-size:16px}.subgroup{font-size:16px}.category{font-size:18px;font-weight:600}.value{font-size:14px}.title{font-size:24px;font-weight:600}.legend{font-size:16px}.axis{font-size:17px}</style>',
        f'<text class="title" x="{WIDTH/2}" y="29" text-anchor="middle">{escape(TITLE)}</text>',
    ]
    parts.append('<text class="legend" x="315" y="58">Top-k:</text>')
    for index, top_k in enumerate(TOP_K):
        x = 370 + index * 95
        color = COLORS[top_k]
        parts.append(f'<rect x="{x}" y="44" width="18" height="18" fill="{color}"/>')
        parts.append(f'<text class="legend" x="{x+26}" y="58">{top_k}</text>')
    parts.append('<rect x="705" y="44" width="18" height="18" fill="#666"/>')
    parts.append('<text class="legend" x="731" y="58">Training</text>')
    parts.append('<rect x="840" y="44" width="18" height="18" fill="white" stroke="#666" stroke-width="1.2"/>')
    parts.append('<rect x="840" y="44" width="18" height="18" fill="url(#hatch-workload)" stroke="#666" stroke-width="1.2"/>')
    parts.append('<text class="legend" x="866" y="58">Inference</text>')
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = HEIGHT - BOTTOM - tick / Y_MAX * plot_height
        parts.append(f'<line x1="{LEFT}" y1="{y}" x2="{LEFT+plot_width}" y2="{y}" stroke="#d8d8d8" stroke-width="1"/>')
        parts.append(f'<text class="tick" x="{LEFT-12}" y="{y+5}" text-anchor="end">{tick:.1f}</text>')
    y_one = HEIGHT - BOTTOM - 1.0 / Y_MAX * plot_height
    parts.append(f'<line x1="{LEFT}" y1="{y_one}" x2="{LEFT+plot_width}" y2="{y_one}" stroke="#555" stroke-width="1.3"/>')
    for bar in bars(data, categories):
        if bar["workload"] == "training":
            parts.append(f'<rect x="{bar["x"]:.2f}" y="{bar["y"]:.2f}" width="{bar["width"]}" height="{bar["height"]:.2f}" fill="{bar["color"]}"/>')
        else:
            parts.append(f'<rect x="{bar["x"]:.2f}" y="{bar["y"]:.2f}" width="{bar["width"]}" height="{bar["height"]:.2f}" fill="white" stroke="{bar["color"]}" stroke-width="1.2"/>')
            parts.append(f'<rect x="{bar["x"]:.2f}" y="{bar["y"]:.2f}" width="{bar["width"]}" height="{bar["height"]:.2f}" fill="url(#hatch-{bar["top_k"]})" stroke="{bar["color"]}" stroke-width="1.2"/>')
        parts.append(f'<text class="value" x="{float(bar["x"])+float(bar["width"])/2:.2f}" y="{float(bar["y"])-7:.2f}" text-anchor="middle">{bar["value"]:.2f}</text>')
    for category_index, (_category, category_label) in enumerate(categories):
        for k_index, top_k in enumerate(TOP_K):
            center = LEFT + category_index * category_width + (k_index + 0.5) * subgroup_width
            parts.append(f'<text class="subgroup" x="{center:.2f}" y="{HEIGHT-BOTTOM+29}" text-anchor="middle">Top-k {top_k}</text>')
        center = LEFT + (category_index + 0.5) * category_width
        parts.append(f'<text class="category" x="{center:.2f}" y="{HEIGHT-BOTTOM+61}" text-anchor="middle">{escape(category_label)}</text>')
        if category_index:
            x = LEFT + category_index * category_width
            parts.append(f'<line x1="{x:.2f}" y1="{TOP}" x2="{x:.2f}" y2="{HEIGHT-BOTTOM+70}" stroke="#bdbdbd" stroke-width="1"/>')
    parts.append(f'<text class="axis" transform="translate(25 {TOP+plot_height/2}) rotate(-90)" text-anchor="middle">{escape(Y_LABEL)}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def rgb(value: str) -> tuple[float, float, float]:
    value = value.lstrip("#")
    return tuple(int(value[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def draw_hatched_rect(
    pdf: canvas.Canvas,
    x: float,
    y: float,
    width: float,
    height: float,
    color: str,
) -> None:
    pdf.setFillColorRGB(1, 1, 1)
    pdf.setStrokeColorRGB(*rgb(color))
    pdf.setLineWidth(1.1)
    pdf.rect(x, y, width, height, fill=1, stroke=1)
    pdf.setLineWidth(1.25)
    offset = -height
    while offset < width:
        x0 = max(0.0, offset)
        y0 = x0 - offset
        x1 = min(width, offset + height)
        y1 = x1 - offset
        pdf.line(x + x0, y + y0, x + x1, y + y1)
        offset += 8.0
    pdf.setLineWidth(1.1)
    pdf.rect(x, y, width, height, fill=0, stroke=1)


def write_pdf(
    path: Path,
    data: list[dict[str, object]],
    categories: tuple[tuple[str, str], ...],
) -> None:
    plot_width = WIDTH - LEFT - RIGHT
    plot_height = HEIGHT - TOP - BOTTOM
    category_width = plot_width / len(categories)
    subgroup_width = category_width / len(TOP_K)
    pdf = canvas.Canvas(str(path), pagesize=(WIDTH, HEIGHT), pageCompression=1)
    pdf.setTitle("")
    pdf.setFillColorRGB(1, 1, 1)
    pdf.rect(0, 0, WIDTH, HEIGHT, fill=1, stroke=0)
    pdf.setFillColorRGB(0.13, 0.13, 0.13)
    pdf.setFont("Helvetica", 16)
    pdf.drawString(315, HEIGHT - 44, "Top-k:")
    for index, top_k in enumerate(TOP_K):
        x = 370 + index * 95
        color = COLORS[top_k]
        pdf.setFillColorRGB(*rgb(color))
        pdf.rect(x, HEIGHT - 48, 18, 18, fill=1, stroke=0)
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.setFont("Helvetica", 16)
        pdf.drawString(x + 26, HEIGHT - 44, str(top_k))
    pdf.setFillColorRGB(*rgb("#666666"))
    pdf.rect(705, HEIGHT - 48, 18, 18, fill=1, stroke=0)
    pdf.setFillColorRGB(0.13, 0.13, 0.13)
    pdf.drawString(731, HEIGHT - 44, "Training")
    draw_hatched_rect(pdf, 840, HEIGHT - 48, 18, 18, "#666666")
    pdf.setFillColorRGB(0.13, 0.13, 0.13)
    pdf.drawString(866, HEIGHT - 44, "Inference")
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y_top = HEIGHT - BOTTOM - tick / Y_MAX * plot_height
        y = HEIGHT - y_top
        pdf.setStrokeColorRGB(0.85, 0.85, 0.85)
        pdf.line(LEFT, y, LEFT + plot_width, y)
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.setFont("Helvetica", 16)
        pdf.drawRightString(LEFT - 12, y - 5, f"{tick:.1f}")
    y = HEIGHT - (HEIGHT - BOTTOM - 1.0 / Y_MAX * plot_height)
    pdf.setStrokeColorRGB(0.33, 0.33, 0.33)
    pdf.line(LEFT, y, LEFT + plot_width, y)
    for bar in bars(data, categories):
        x = float(bar["x"])
        y = HEIGHT - (float(bar["y"]) + float(bar["height"]))
        if bar["workload"] == "training":
            pdf.setFillColorRGB(*rgb(str(bar["color"])))
            pdf.rect(x, y, float(bar["width"]), float(bar["height"]), fill=1, stroke=0)
        else:
            draw_hatched_rect(
                pdf,
                x,
                y,
                float(bar["width"]),
                float(bar["height"]),
                str(bar["color"]),
            )
        pdf.setFillColorRGB(0.13, 0.13, 0.13)
        pdf.setFont("Helvetica", 14)
        pdf.drawCentredString(x + float(bar["width"]) / 2, y + float(bar["height"]) + 7, f'{bar["value"]:.2f}')
    for category_index, (_category, category_label) in enumerate(categories):
        for k_index, top_k in enumerate(TOP_K):
            center = LEFT + category_index * category_width + (k_index + 0.5) * subgroup_width
            pdf.setFont("Helvetica", 16)
            pdf.drawCentredString(center, BOTTOM - 29, f"Top-k {top_k}")
        center = LEFT + (category_index + 0.5) * category_width
        pdf.setFont("Helvetica-Bold", 18)
        pdf.drawCentredString(center, BOTTOM - 61, category_label)
        if category_index:
            x = LEFT + category_index * category_width
            pdf.setStrokeColorRGB(0.74, 0.74, 0.74)
            pdf.line(x, BOTTOM - 70, x, HEIGHT - TOP)
    pdf.saveState()
    pdf.setFillColorRGB(0.13, 0.13, 0.13)
    pdf.setFont("Helvetica", 17)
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
    for base_name, categories in (
        ("training_inference_dispatch", CATEGORIES),
        ("training_inference_dispatch_no_bw_tax", NO_BW_TAX_CATEGORIES),
    ):
        category_ids = {category for category, _label in categories}
        selected = [row for row in data if row["category"] in category_ids]
        svg = args.output_dir / f"{base_name}.svg"
        write_svg(svg, selected, categories)
        write_pdf(svg.with_suffix(".pdf"), selected, categories)
        with (args.output_dir / f"{base_name}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(selected[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(selected)
        print(svg)
        print(svg.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
