#!/usr/bin/env python3
"""Build the audited Figure-1 training-iteration figure set.

Every row records whether it is packet-level E2E or an E2E run whose MoE
collectives were replaced by measured microbenchmark waits. The common MoE
figure uses the requested four-system comparison and the accompanying manifest
preserves that provenance.
"""

from __future__ import annotations

import csv
import os
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-tlos-baton-fig1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "tlos+baton" / "results"
OUT = ROOT / "tlos+baton" / "figures" / "figure1"
MANIFEST = RESULTS / "figure1_iteration_time_manifest.csv"
LEGACY = RESULTS / "tlos_legacy_iteration_times.csv"
TLOS2_MAIN = ROOT / "tlos+baton" / "tlos2" / "results.csv"
TLOS2_VALIDATION = ROOT / "tlos+baton" / "tlos2" / "full_packet_validation.csv"
TLOS2_LLAMA4 = ROOT / "tlos+baton" / "tlos2" / "llama4_results.csv"

BWS = (800, 1600, 3200)
BW_LABELS = ("800", "1600", "3200")

# Seaborn colorblind palette used by the BATON paper. Every common-figure
# system has one stable color: Switch white, Torus green, TLOS + Min Hop
# orange, and TLOS + BATON blue.
STYLE = {
    "Switch": {"color": "#FFFFFF", "hatch": ""},
    "3D ring": {"color": "#DE8F05", "hatch": ""},
    "3D torus": {"color": "#029E73", "hatch": ""},
    "Min-hop expander": {"color": "#DE8F05", "hatch": ""},
    "FC EP8 expander": {"color": "#DE8F05", "hatch": ""},
    "BATON": {"color": "#0173B2", "hatch": ""},
    "BATON exact": {"color": "#0173B2", "hatch": ""},
    "BATON wait check": {"color": "#DE8F05", "hatch": ""},
    "BATON full": {"color": "#0173B2", "hatch": ""},
}

LEGEND_LABELS = {
    "3D ring": "TLOS 3D ring (8 ms)",
    "3D torus": "Torus",
    "Min-hop expander": "TLOS + Min Hop",
    "FC EP8 expander": "TLOS + Min Hop",
    "BATON": "TLOS + BATON",
    "BATON exact": "TLOS + BATON (full E2E)",
    "BATON wait check": "TLOS + BATON (wait E2E)",
    "BATON full": "TLOS + BATON (full E2E)",
}

MODEL_META = {
    "Llama3-8B": ("dense", 64, 256, 8192, "DP4-PP4-TP4", 1, 0, "none"),
    "Llama3-70B": ("dense", 64, 256, 8192, "DP4-PP4-TP4", 1, 0, "none"),
    "Mixtral-8x7B": ("moe", 64, 256, 8192, "DP16-PP4-TP1-EP8", 8, 2, "historical Mixtral traffic"),
    "Mixtral-8x22B": ("moe", 64, 256, 8192, "DP16-PP4-TP1-EP8", 8, 2, "historical Mixtral traffic"),
    "Qwen2-57B-A14B": ("moe", 64, 1024, 4096, "DP16-PP4-TP1-EP16", 16, 8, "file distribution"),
    "Qwen3.6-35B-A3B": ("moe", 64, 1024, 4096, "DP16-PP4-TP1-EP16", 16, 8, "DeepSeek-V3 256-expert proxy"),
    "DeepSeek-V3": ("moe", 64, 1024, 4096, "DP16-PP4-TP1-EP16", 16, 8, "DeepSeek-V3 file distribution"),
    "Llama4-Maverick": ("moe", 1024, 1024, 4096, "Dense DP16-PP8-TP8; MoE DP4-PP8-TP1-EP32", 32, 1, "128-expert traffic"),
}


@dataclass(frozen=True)
class Row:
    model: str
    model_family: str
    gpu_count: int
    global_batch: int
    sequence_length: int
    parallelism: str
    ep_size: int
    top_k: int
    traffic_distribution: str
    bandwidth_gbps: int
    topology: str
    routing_policy: str
    reconfiguration_ns: int
    ep_packet_kib: int
    abstraction: str
    iteration_max_ms: float
    source_path: str
    command_or_commit: str
    notes: str


def configure() -> None:
    """Match the compact BATON paper typography and editable-vector settings."""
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


def row(
    model: str,
    bandwidth_gbps: int,
    topology: str,
    iteration_max_ms: float,
    *,
    abstraction: str,
    source_path: str,
    routing_policy: str,
    reconfiguration_ns: int,
    ep_packet_kib: int,
    command_or_commit: str = "",
    notes: str = "",
    batch_override: int | None = None,
    sequence_override: int | None = None,
) -> Row:
    family, gpus, batch, sequence, parallelism, ep, top_k, traffic = MODEL_META[model]
    return Row(
        model=model,
        model_family=family,
        gpu_count=gpus,
        global_batch=batch if batch_override is None else batch_override,
        sequence_length=sequence if sequence_override is None else sequence_override,
        parallelism=parallelism,
        ep_size=ep,
        top_k=top_k,
        traffic_distribution=traffic,
        bandwidth_gbps=bandwidth_gbps,
        topology=topology,
        routing_policy=routing_policy,
        reconfiguration_ns=reconfiguration_ns,
        ep_packet_kib=ep_packet_kib,
        abstraction=abstraction,
        iteration_max_ms=iteration_max_ms,
        source_path=source_path,
        command_or_commit=command_or_commit,
        notes=notes,
    )


def legacy_rows() -> list[Row]:
    """Import audited historical and new-torus rows from the lightweight ledger."""
    imported: list[Row] = []
    accepted = {
        "Llama3-8B": {"Switch", "3D ring", "3D torus"},
        "Llama3-70B": {"Switch", "3D ring", "3D torus"},
        "Mixtral-8x7B": {"Switch", "3D torus", "FC EP8 expander"},
        "Mixtral-8x22B": {"Switch", "3D torus", "FC EP8 expander"},
    }
    with LEGACY.open(newline="", encoding="utf-8") as handle:
        for source in csv.DictReader(handle):
            model = source["model"]
            topology = source["topology"]
            if topology not in accepted.get(model, set()):
                continue
            imported.append(
                row(
                    model,
                    int(source["bandwidth_gbps"]),
                    topology,
                    float(source["iteration_max_ms"]),
                    abstraction="packet_e2e",
                    source_path=source["source_path"],
                    routing_policy=source["routing_policy"],
                    reconfiguration_ns=int(source["reconfiguration_ns"]),
                    ep_packet_kib=1000 if model in {
                        "Qwen2-57B-A14B", "Qwen3.6-35B-A3B", "DeepSeek-V3"
                    } else 0,
                    notes=source["notes"],
                )
            )
    return imported


def manual_rows() -> list[Row]:
    """Return auditable non-legacy results already verified in local logs/docs."""
    rows: list[Row] = []

    routing = {
        "Switch": "direct", "3D Torus": "dimension-order",
        "Min-Hop": "legacy-minhop", "BATON": "BATON",
    }
    topology = {
        "Switch": "Switch", "3D Torus": "3D torus",
        "Min-Hop": "Min-hop expander", "BATON": "BATON",
    }
    with TLOS2_MAIN.open(newline="", encoding="utf-8") as handle:
        for source in csv.DictReader(handle):
            rows.append(
                row(
                    source["model"], int(source["bandwidth_gbps"]), topology[source["system"]],
                    float(source["iteration_max_ms"]), abstraction=source["abstraction"],
                    source_path=source["source_log"], routing_policy=routing[source["system"]],
                    reconfiguration_ns=int(source["reconfiguration_ns"]),
                    ep_packet_kib=int(source["ep_packet_kib"]),
                    notes="canonical TLOS2 B1024 result; validated against 64 rank wall times",
                )
            )

    # Separate corrected-B1024 validation rows. A blank exact result is not
    # emitted into the generated figure manifest.
    with TLOS2_VALIDATION.open(newline="", encoding="utf-8") as handle:
        for source in csv.DictReader(handle):
            if not source["iteration_max_ms"]:
                continue
            if source["system"] == "Switch":
                validation_topology, routing_policy = "Switch validation", "direct"
            elif source["abstraction"] == "wait_e2e":
                validation_topology, routing_policy = "BATON validation", "BATON"
            else:
                validation_topology, routing_policy = "BATON exact", "BATON"
            rows.append(
                row(
                    source["model"], int(source["bandwidth_gbps"]), validation_topology,
                    float(source["iteration_max_ms"]), abstraction=source["abstraction"],
                    source_path=source["source_record"], routing_policy=routing_policy,
                    reconfiguration_ns=int(source["reconfiguration_ns"]),
                    ep_packet_kib=int(source["ep_packet_kib"]),
                    command_or_commit="remote exact result, 64 ranks"
                    if validation_topology == "BATON exact" else "",
                    notes=source["notes"], batch_override=int(source["global_batch"]),
                    sequence_override=int(source["sequence_length"]),
                )
            )
    with TLOS2_LLAMA4.open(newline="", encoding="utf-8") as handle:
        for source in csv.DictReader(handle):
            rows.append(
                row(
                    source["model"], int(source["bandwidth_gbps"]), source["system"],
                    float(source["iteration_max_ms"]), abstraction=source["abstraction"],
                    source_path=source["source_record"],
                    routing_policy="source_local_weighted_edge_balance_lookahead",
                    reconfiguration_ns=int(source["reconfiguration_ns"]),
                    ep_packet_kib=int(source["ep_packet_kib"]), notes=source["notes"],
                )
            )
    return rows


def build_rows() -> list[Row]:
    rows = legacy_rows() + manual_rows()
    keys = {(r.model, r.bandwidth_gbps, r.topology, r.abstraction) for r in rows}
    if len(rows) != len(keys):
        raise RuntimeError("duplicate Figure-1 manifest rows")
    return sorted(rows, key=lambda r: (r.model, r.abstraction, r.bandwidth_gbps, r.topology))


def write_manifest(rows: list[Row]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(asdict(rows[0]).keys()), lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(asdict(item) for item in rows)


def data_index(rows: list[Row]) -> dict[tuple[str, str, str, int], Row]:
    return {(r.model, r.abstraction, r.topology, r.bandwidth_gbps): r for r in rows}


def seconds(item: Row | None) -> float | None:
    return None if item is None else item.iteration_max_ms / 1000.0


def panel_label(ax: plt.Axes, text: str) -> None:
    ax.text(0.02, 0.98, text, transform=ax.transAxes, ha="left", va="top", fontsize=9, fontweight="bold")


def add_bars(
    ax: plt.Axes,
    values: dict[str, list[float | None]],
    systems: tuple[str, ...],
    *,
    labels: tuple[str, ...] = BW_LABELS,
    label_values: bool = False,
) -> None:
    x = np.arange(len(labels), dtype=float)
    present = [system for system in systems if any(value is not None for value in values.get(system, []))]
    width = 0.74 / max(len(present), 1)
    for index, system in enumerate(present):
        offset = (index - (len(present) - 1) / 2.0) * width
        for xpos, value in zip(x + offset, values[system]):
            if value is None:
                continue
            props = STYLE[system]
            bar = ax.bar(
                xpos, value, width * 0.94, color=props["color"], hatch=props["hatch"],
                edgecolor="#222222", linewidth=0.8, zorder=3,
            )
            if label_values:
                ax.annotate(
                    f"{value:.1f}", (xpos, value), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, rotation=90,
                )
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)
    ax.margins(x=0.08)


def finish_axis(ax: plt.Axes, ylabel: str | None = None) -> None:
    maximum = max((patch.get_height() for patch in ax.patches), default=1.0)
    ax.set_ylim(0, maximum * 1.22)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)


def legend(systems: tuple[str, ...]) -> list[Patch]:
    return [
        Patch(
            facecolor=STYLE[system]["color"], hatch=STYLE[system]["hatch"], edgecolor="#222222",
            linewidth=0.8, label=LEGEND_LABELS.get(system, system),
        )
        for system in systems
    ]


def save_pair(fig: plt.Figure, stem: str, svg_note: str | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if svg_note:
        fig.suptitle(svg_note, y=1.015, fontsize=10)
    fig.tight_layout(pad=0.45)
    svg = OUT / f"{stem}.svg"
    fig.savefig(svg, format="svg", bbox_inches="tight")
    # Matplotlib emits trailing spaces in multiline SVG paths. Normalize them
    # so regenerated figures remain clean in source control.
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n",
        encoding="utf-8",
    )
    # BATON paper convention: PDF is title-free for placement in LaTex.
    if fig._suptitle is not None:
        fig._suptitle.set_text("")
    fig.tight_layout(pad=0.45)
    fig.savefig(OUT / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def dense_figure(index: dict[tuple[str, str, str, int], Row]) -> None:
    models = ("Llama3-8B", "Llama3-70B")
    systems = ("Switch", "3D ring", "3D torus")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=False)
    for ax, model in zip(axes, models):
        values = {
            system: [seconds(index[(model, "packet_e2e", system, bw)]) for bw in BWS]
            for system in systems
        }
        add_bars(ax, values, systems)
        panel_label(ax, model)
        finish_axis(ax, "Iteration time (s)" if ax is axes[0] else None)
        ax.set_xlabel("Bandwidth (Gb/s)")
    fig.legend(handles=legend(systems), ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 1.20), frameon=False)
    save_pair(fig, "fig1_dense_tlos_topologies", "Dense-model TLOS baselines")


def moe_common_figure(index: dict[tuple[str, str, str, int], Row]) -> None:
    """Plot the common four-model topology comparison.

    For the routed MoE models, Switch, TLOS + Min Hop, and TLOS + BATON are
    matched wait-E2E runs; Torus is the physical-torus packet simulation.
    Mixtral predates the wait method, so its three available packet-E2E bars
    occupy the same logical slots and its BATON slot remains empty.
    """
    models = ("DeepSeek-V3", "Qwen2-57B-A14B", "Qwen3.6-35B-A3B", "Mixtral-8x7B")
    systems = ("Switch", "3D torus", "Min-hop expander", "BATON")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.15), constrained_layout=False)
    for ax, model in zip(axes.flat, models):
        values: dict[str, list[float | None]] = {}
        for system in systems:
            if model == "Mixtral-8x7B":
                source_system = "FC EP8 expander" if system == "Min-hop expander" else system
                values[system] = [
                    seconds(index.get((model, "packet_e2e", source_system, bw)))
                    if system != "BATON" else None
                    for bw in BWS
                ]
            else:
                abstraction = "packet_e2e" if system == "3D torus" else "wait_e2e"
                values[system] = [seconds(index.get((model, abstraction, system, bw))) for bw in BWS]
        add_bars(ax, values, systems)
        panel_label(ax, model.replace("-57B-A14B", "").replace("-35B-A3B", ""))
        finish_axis(ax, "Iteration time (s)" if ax in (axes[0, 0], axes[1, 0]) else None)
        ax.set_xlabel("Bandwidth (Gb/s)")
    fig.legend(handles=legend(systems), ncol=4, loc="upper center",
               bbox_to_anchor=(0.5, 1.10), frameon=False)
    save_pair(fig, "fig1_moe_common_topologies", "MoE topology comparison")


def deepseek_full_e2e_figure(index: dict[tuple[str, str, str, int], Row]) -> None:
    """Show corrected wait baselines while the corrected packet result is pending."""
    systems = ("Switch", "BATON wait check")
    values = {
        "Switch": [seconds(index[("DeepSeek-V3", "wait_e2e", "Switch validation", 800)])],
        "BATON wait check": [seconds(index[("DeepSeek-V3", "wait_e2e", "BATON validation", 800)])],
    }
    fig, ax = plt.subplots(figsize=(4.0, 2.65), constrained_layout=False)
    add_bars(ax, values, systems, labels=("800",))
    for patch in ax.patches:
        value = patch.get_height()
        ax.annotate(
            f"{value:.3f}",
            (patch.get_x() + patch.get_width() / 2.0, patch.get_height()),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=7,
        )
    ax.text(0.98, 0.96, "Full packet: pending", transform=ax.transAxes,
            ha="right", va="top", fontsize=8)
    panel_label(ax, "DeepSeek-V3")
    finish_axis(ax, "Iteration time (s)")
    ax.set_xlabel("Bandwidth (Gb/s)")
    fig.legend(handles=legend(systems), ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.20), frameon=False)
    save_pair(fig, "fig1_deepseek_wait_vs_full_e2e", "DeepSeek-V3 wait estimate vs full E2E")


def llama4_figure(index: dict[tuple[str, str, str, int], Row]) -> None:
    """Plot the three supplied max-over-rank Llama4 iteration times."""
    values = [seconds(index[("Llama4-Maverick", "wait_e2e", "BATON", bw)]) for bw in BWS]
    fig, ax = plt.subplots(figsize=(3.4, 2.65), constrained_layout=False)
    add_bars(ax, {"BATON": values}, ("BATON",), label_values=True)
    panel_label(ax, "Llama4 Maverick (1024 GPUs)")
    finish_axis(ax, "Iteration time (s)")
    ax.set_xlabel("Bandwidth (Gb/s)")
    fig.legend(handles=legend(("BATON",)), ncol=1, loc="upper center",
               bbox_to_anchor=(0.5, 1.20), frameon=False)
    save_pair(fig, "fig1_llama4_baton_wait_e2e", "Llama4 Maverick TLOS+BATON")


def main() -> None:
    configure()
    rows = build_rows()
    write_manifest(rows)
    index = data_index(rows)
    dense_figure(index)
    moe_common_figure(index)
    deepseek_full_e2e_figure(index)
    llama4_figure(index)


if __name__ == "__main__":
    main()
