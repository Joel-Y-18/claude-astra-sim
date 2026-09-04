#!/usr/bin/env python3
"""Render audited Qwen2/Qwen3.6/DeepSeek-V3 comparison figures as SVG and PDF."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "figures"
"""BATON paper palette: Seaborn colorblind, white shared-switch bars."""
MODE_COLORS = {"Switch": "#FFFFFF", "Legacy relay": "#DE8F05", "Legacy min-hop": "#DE8F05", "BATON": "#0173B2"}

# Full-trace E2E maxima in seconds.  A full packet-level switch/legacy trace
# cannot be compared directly with a collapsed empirical wait; it is shown
# separately from the matched-wait data below.
FULL_E2E = {
    "Qwen2-57B\n(b1024, S4k)": {
        "Switch": [14.304, 10.852, 9.436],
        "Legacy relay": [16.994, 11.984, 10.210],
    },
    "Qwen3.6-35B-A3B\n(b1024, S4k)": {
        "Switch": [6.557482, 3.724817, 2.333047],
        "Legacy relay": [9.613354, 5.204200, 3.336681],
    },
    "DeepSeek-V3\n(b256, S4k)": {
        "Switch": [19.842206, 12.322295, 8.727439],
        "Legacy relay": [21.801756, 13.893139, 9.909657],
    },
}

# Both series below use the same MLSynth wait replacement and 8-ms
# reconfiguration policy; they isolate the microbenchmark-derived EP time.
WAIT_E2E = {
    "Qwen3.6-35B-A3B\n(b1024, S4k)": {
        "Switch": [5.963943, 3.752977, 2.653429],
        "BATON": [5.990518, 3.770194, 2.660677],
    },
    "DeepSeek-V3\n(b256, S4k)": {
        "Switch": [18.448242, 12.416744, 9.411028],
        "BATON": [18.625323, 12.509394, 9.451430],
    },
}

# Symmetric 64-GPU E2E comparison at S=4k / 100 GB/s.  Every series replaces
# EP dispatch/combine with its own five-seed microbenchmark wait profile and
# retains the same uniform 8-ms reconfiguration policy.
SYMMETRIC_E2E = {
    "Qwen2-57B\n(b1024, S4k)": {
        "Switch": 15.814171,
        "BATON": 15.924004,
        "Legacy min-hop": 20.544392,
    },
    "Qwen3.6-35B-A3B\n(b1024, S4k)": {
        "Switch": 5.963421,
        "BATON": 5.993020,
        "Legacy min-hop": 8.935398,
    },
    "DeepSeek-V3\n(b256, S4k)": {
        "Switch": 18.450488,
        "BATON": 18.625721,
        "Legacy min-hop": 23.110964,
    },
}

# Paired, paper-style 16-GPU microbenchmarks at 100 GB/s.  Legacy min-hop is
# independently run with no tree reuse, retaining the full relay bandwidth tax.
MICROBENCH = {
    "Qwen2-57B\n(b1024, S4k)": {"dispatch": (10.268078, 10.477833, 19.087632), "combine": (10.242028, 10.477833, 19.087632)},
    "Qwen3.6-35B-A3B\n(b1024, S4k)": {"dispatch": (4.412193, 4.438478, 8.338526), "combine": (4.390648, 4.441599, 8.338526)},
    "DeepSeek-V3\n(b256, S4k)": {"dispatch": (4.834325, 4.992325, 9.157775), "combine": (4.799506, 5.002000, 9.157775)},
}


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("svg", "pdf"):
        fig.savefig(OUT / f"{stem}.{suffix}", bbox_inches="tight")


def label_bars(ax: plt.Axes, bars: list[plt.Rectangle], unit: str) -> None:
    for bar in bars:
        value = bar.get_height()
        ax.annotate(f"{value:.1f}", (bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)


def plot_full_e2e() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), constrained_layout=True)
    bandwidths = np.arange(3)
    width = 0.32
    for ax, (title, modes) in zip(axes, FULL_E2E.items()):
        for index, (mode, values) in enumerate(modes.items()):
            bars = ax.bar(bandwidths + (index - 0.5) * width, values, width, label=mode,
                          color=MODE_COLORS[mode], edgecolor="#222222", linewidth=0.8)
            label_bars(ax, list(bars), "s")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(bandwidths, ("100", "200", "400"))
        ax.set_xlabel("Bandwidth (GB/s)")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("E2E iteration wall time (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.suptitle("Full-trace E2E baselines: shared switch vs legacy relay", y=1.15, fontsize=13)
    save(fig, "e2e_full_switch_legacy")


def plot_wait_e2e() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.0), constrained_layout=True)
    bandwidths = np.arange(3)
    width = 0.34
    for ax, (title, modes) in zip(axes, WAIT_E2E.items()):
        for index, (mode, values) in enumerate(modes.items()):
            bars = ax.bar(bandwidths + (index - 0.5) * width, values, width, label=mode,
                          color=MODE_COLORS[mode], edgecolor="#222222", linewidth=0.8)
            label_bars(ax, list(bars), "s")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(bandwidths, ("100", "200", "400"))
        ax.set_xlabel("Bandwidth (GB/s)")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("E2E iteration wall time (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.suptitle("Matched E2E wait proxy: Switch microbenchmark vs BATON microbenchmark", y=1.15, fontsize=12)
    fig.text(0.5, -0.02, "Qwen2 is omitted pending a matched Switch-wait rerun; full-trace and wait-proxy values are never mixed.",
             ha="center", fontsize=8)
    save(fig, "e2e_matched_wait_switch_baton")


def plot_requested_three_way_e2e() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), constrained_layout=True)
    width = 0.23
    for ax, (title, modes) in zip(axes, SYMMETRIC_E2E.items()):
        for index, (mode, value) in enumerate(modes.items()):
            bars = ax.bar((index - 1) * width, value, width, label=mode,
                          color=MODE_COLORS[mode], edgecolor="#222222", linewidth=0.8)
            label_bars(ax, list(bars), "s")
        ax.set_title(title, fontsize=10)
        ax.set_xticks((0,), ("100 GB/s",))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("E2E iteration wall time (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.suptitle("Matched E2E at 100 GB/s: Switch, BATON, and legacy min-hop", y=1.15, fontsize=13)
    fig.text(0.5, -0.02, "64 GPUs; each series uses its measured five-seed EP wait profile and the same uniform 8-ms reconfiguration policy.",
             ha="center", fontsize=8)
    save(fig, "e2e_switch_minhops_baton")


def plot_microbench() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), constrained_layout=True)
    phases = np.arange(2)
    width = 0.25
    for ax, (title, phases_data) in zip(axes, MICROBENCH.items()):
        switch = [phases_data[phase][0] for phase in ("dispatch", "combine")]
        baton = [phases_data[phase][1] for phase in ("dispatch", "combine")]
        legacy = [phases_data[phase][2] for phase in ("dispatch", "combine")]
        bars_a = ax.bar(phases - width, switch, width, label="Switch", color=MODE_COLORS["Switch"], edgecolor="#222222", linewidth=0.8)
        bars_b = ax.bar(phases, baton, width, label="BATON", color=MODE_COLORS["BATON"], edgecolor="#222222", linewidth=0.8)
        bars_c = ax.bar(phases + width, legacy, width, label="Legacy min-hop", color=MODE_COLORS["Legacy min-hop"], edgecolor="#222222", linewidth=0.8)
        label_bars(ax, list(bars_a), "ms")
        label_bars(ax, list(bars_b), "ms")
        label_bars(ax, list(bars_c), "ms")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(phases, ("Dispatch", "Combine"))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("16-GPU collective wall time (ms)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.suptitle("Paired EP microbenchmark at 100 GB/s (five seeds, 1,000 KiB packets)", y=1.15, fontsize=13)
    fig.text(0.5, -0.02, "Legacy min-hop uses independent shortest paths (no token-tree reuse), retaining the full relay bandwidth tax.",
             ha="center", fontsize=8)
    save(fig, "microbenchmark_switch_baton")


if __name__ == "__main__":
    plot_requested_three_way_e2e()
    plot_microbench()
