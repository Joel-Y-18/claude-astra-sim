#!/usr/bin/env python3
"""Aggregate round-allreduce results into figures, tables and a LaTeX report.

Reads results/{main,topk,uniform}/cases/*.json and results/tuning.json and
writes report/figures/*.pdf, report/generated/*.tex and the report source.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REPORT = HERE / "report"
FIG = REPORT / "figures"
GEN = REPORT / "generated"

# Validated categorical palette (dataviz reference slots 1-3); the switch is a
# neutral reference line. Stacked components use a separately validated set.
C_V55, C_RAV55, C_STEINER = "#257de0", "#f47230", "#00b894"
C_SWITCH = "#666666"
C_TEXT, C_GRID = "#191919", "#e4e4e4"
COMPONENTS = [("All-reduce rounds", "#6a4ce2"), ("Dispatch", "#008a17"),
              ("Expert compute", "#f2a600"), ("Combine", "#ee7fac")]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.6, "axes.labelcolor": C_TEXT,
    "xtick.color": "#666666", "ytick.color": "#666666", "text.color": C_TEXT,
    "axes.grid": True, "grid.color": C_GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


# ---------------------------------------------------------------------------
# Loading and aggregation
# ---------------------------------------------------------------------------


def load_cases(group: str) -> List[dict]:
    return [json.loads(p.read_text()) for p in sorted((RESULTS / group / "cases").glob("*.json"))]


def key_of(c: dict):
    k = c["case"]
    return (k["traffic"], k["ep_size"], k["top_k"], k["tokens_per_rank"])


class Agg:
    """Per (traffic, size, K, T): per-seed metrics and helpers."""

    def __init__(self, cases: List[dict]):
        self.cases = cases
        self.ar = {int(r): v for r, v in cases[0]["ar_only_ms"].items()}

    @property
    def seeds(self) -> int:
        return len(self.cases)

    def _sim(self, c, name) -> Optional[float]:
        s = c["sims"].get(name)
        return s["wall_ms"] if s else None

    def switch(self, c):
        return self._sim(c, "switch_moe")

    def v55(self, c):
        return self._sim(c, "v55round1_moe")

    def v55_rounds(self, c) -> List[int]:
        return sorted(int(r) for r in c["ra_v55_choice"])

    def steiner_rounds(self, c) -> List[int]:
        return sorted(int(r) for r in c["analytic"]["ra_steiner_max"])

    def rav55_moe(self, c, R):
        return self._sim(c, f"v55round{c['ra_v55_choice'][str(R)]}_moe")

    def steiner_moe(self, c, R):
        return self._sim(c, f"steiner{R}_moe")

    def total(self, c, variant: str, R: int) -> Optional[float]:
        moe = self.rav55_moe(c, R) if variant == "rav55" else self.steiner_moe(c, R)
        if moe is None:
            return None
        return moe + self.ar[R]

    def measured_total(self, c, variant, R):
        name = f"rav55_total{R}" if variant == "rav55" else f"steiner_total{R}"
        return self._sim(c, name)

    def dispatch(self, c, variant, R):
        if variant == "switch":
            return self._sim(c, "switch_dispatch")
        if variant == "v55":
            return self._sim(c, "v55round1_dispatch")
        if variant == "rav55":
            return self._sim(c, f"v55round{c['ra_v55_choice'][str(R)]}_dispatch")
        return self._sim(c, f"steiner{R}_dispatch")


_PORT_CACHE_FILE = RESULTS / "port_bounds.json"
_PORT_CACHE: Dict[str, float] = (json.loads(_PORT_CACHE_FILE.read_text())
                                 if _PORT_CACHE_FILE.exists() else {})


def port_bound_ms(c: dict) -> float:
    """Lower bound for any network with 100 GB/s per rank: a rank must receive all
    its dispatch copies before its experts run and send the same number of combine
    copies afterwards, so wall >= max_v (2 * in_v * B / 100 GB/s + compute_v)."""
    name = c["case"]["name"]
    if name in _PORT_CACHE:
        return _PORT_CACHE[name]
    import sys
    sys.path.insert(0, str(HERE))
    import numpy as np
    import ra_core as rc
    k = c["case"]
    case = rc.Case(k["ep_size"], k["top_k"], k["tokens_per_rank"], k["seed"], traffic=k["traffic"])
    picks = rc.sample_expert_picks(case)
    dests = rc.destination_sets(case, picks)
    apps = rc.expert_apps_per_rank(case, picks)
    incoming = np.zeros(case.ep_size)
    for src in range(case.ep_size):
        for dset in dests[src]:
            for v in dset:
                incoming[v] += 1
    per_app = 6 * case.hidden_size * case.intermediate_size / 800e12
    bound = max(2 * incoming[v] * case.bytes_per_token / 100e9 + apps[v] * per_app
                for v in range(case.ep_size)) * 1e3
    _PORT_CACHE[name] = float(bound)
    _PORT_CACHE_FILE.write_text(json.dumps(_PORT_CACHE, indent=1, sort_keys=True))
    return float(bound)


_FLOOR_CACHE_FILE = RESULTS / "link_floors.json"
_FLOOR_CACHE: Dict[str, float] = (json.loads(_FLOOR_CACHE_FILE.read_text())
                                  if _FLOOR_CACHE_FILE.exists() else {})


def link_floor(c: dict, degree: int = 8) -> float:
    """Lower bound on the busiest directed link's load (token copies) for any routing:
    every copy destined to rank v enters v through one of its `degree` incoming links."""
    name = c["case"]["name"]
    if name in _FLOOR_CACHE:
        return _FLOOR_CACHE[name]
    import sys
    sys.path.insert(0, str(HERE))
    import numpy as np
    import ra_core as rc
    k = c["case"]
    case = rc.Case(k["ep_size"], k["top_k"], k["tokens_per_rank"], k["seed"], traffic=k["traffic"])
    dests = rc.destination_sets(case, rc.sample_expert_picks(case))
    incoming = np.zeros(case.ep_size)
    for src in range(case.ep_size):
        for dset in dests[src]:
            for v in dset:
                incoming[v] += 1
    _FLOOR_CACHE[name] = float(incoming.max() / degree)
    _FLOOR_CACHE_FILE.write_text(json.dumps(_FLOOR_CACHE, indent=1, sort_keys=True))
    return _FLOOR_CACHE[name]


def floor_gaps(g: "Agg", R: int = 8):
    """(V5.5, RA-V5.5 after min(R, max evaluated) rounds) busiest link relative to the floor."""
    R = min(R, max(g.v55_rounds(g.cases[0])))
    v5 = mean([c["analytic"]["v55_max"] / link_floor(c) for c in g.cases]) - 1
    ra = mean([c["analytic"]["ra_v55_max"][str(R)] / link_floor(c) for c in g.cases]) - 1
    return v5, ra


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def spread(values):
    values = [v for v in values if v is not None]
    return (min(values), max(values)) if values else (None, None)


def grouped(cases: List[dict]) -> Dict[tuple, Agg]:
    by = defaultdict(list)
    for c in cases:
        by[key_of(c)].append(c)
    return {k: Agg(v) for k, v in sorted(by.items())}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def style_axis(ax, rounds):
    ax.set_xscale("symlog", base=2, linthresh=1)
    ax.set_xticks(rounds)
    ax.set_xticklabels([str(r) for r in rounds])
    ax.minorticks_off()


def fig_total_vs_rounds(groups: Dict[tuple, Agg], traffic: str, top_k: int, path: Path,
                        normalized: bool = False) -> bool:
    keys = [k for k in groups if k[0] == traffic and k[2] == top_k]
    sizes = sorted({k[1] for k in keys})
    tokens = sorted({k[3] for k in keys})
    if not keys:
        return False
    fig, axes = plt.subplots(len(sizes), len(tokens), figsize=(1.9 * len(tokens) + 0.6,
                                                                 1.75 * len(sizes) + 0.7),
                             squeeze=False)
    for i, size in enumerate(sizes):
        for j, T in enumerate(tokens):
            ax = axes[i][j]
            g = groups.get((traffic, size, top_k, T))
            if g is None:
                ax.set_visible(False)
                continue
            norm = (lambda c, v: v / g.switch(c)) if normalized else (lambda c, v: v)
            sw = mean([norm(c, g.switch(c)) for c in g.cases])
            v5 = mean([norm(c, g.v55(c)) for c in g.cases])
            pb = mean([norm(c, port_bound_ms(c)) for c in g.cases])
            ax.axhline(pb, color=C_SWITCH, lw=0.9, ls=(0, (1, 1.5)), zorder=1)
            rr = sorted(set(g.v55_rounds(g.cases[0])) | {0})
            sr = g.steiner_rounds(g.cases[0])
            allr = sorted(set(rr) | set(sr))
            ax.axhline(sw, color=C_SWITCH, lw=1.0, ls=(0, (4, 2)), zorder=1)
            ax.axhline(v5, color=C_V55, lw=1.2, zorder=2)
            plotted = {"rav55": [], "steiner": []}
            for variant, color, rounds, marker in (("rav55", C_RAV55, rr, "o"),
                                                   ("steiner", C_STEINER, sr, "s")):
                xs, ys, lo, hi = [], [], [], []
                for R in rounds:
                    if variant == "rav55" and R == 0:
                        vals = [norm(c, g.v55(c)) for c in g.cases]
                    else:
                        vals = [None if g.total(c, variant, R) is None else norm(c, g.total(c, variant, R))
                                for c in g.cases]
                    m = mean(vals)
                    if m is None:
                        continue
                    a, b = spread(vals)
                    xs.append(R), ys.append(m), lo.append(a), hi.append(b)
                plotted[variant] = ys
                ax.fill_between(xs, lo, hi, color=color, alpha=0.15, lw=0, zorder=3)
                ax.plot(xs, ys, color=color, lw=1.3, marker=marker, ms=3.2,
                        mec="white", mew=0.6, zorder=4)
            # Focus each panel on the switch / V5.5 / RA-V5.5 region; RA-Steiner points far
            # above it are clipped (stated in the caption).
            low = min([pb, sw] + plotted["rav55"])
            top = max([v5] + plotted["rav55"] + ([min(plotted["steiner"])] if plotted["steiner"] else []))
            pad = 0.12 * (top - low)
            ax.set_ylim(low - pad, top + 2 * pad)
            style_axis(ax, [r for r in allr if r in (0, 1, 2, 4, 8, 16, 32)])
            ax.set_title(f"{size} ranks, T={T}", pad=3)
            if i == len(sizes) - 1:
                ax.set_xlabel("all-reduce rounds R")
            if j == 0:
                ax.set_ylabel("time / switch" if normalized else "completion time (ms)")
    handles = [Line2D([], [], color=C_SWITCH, lw=1.0, ls=(0, (4, 2)), label="Ideal switch"),
               Line2D([], [], color=C_SWITCH, lw=0.9, ls=(0, (1, 1.5)), label="Port-bandwidth bound"),
               Line2D([], [], color=C_V55, lw=1.2, label="V5.5 (no rounds)"),
               Line2D([], [], color=C_RAV55, lw=1.3, marker="o", ms=3.2, label="RA-V5.5"),
               Line2D([], [], color=C_STEINER, lw=1.3, marker="s", ms=3.2, label="RA-Steiner")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_moe_vs_rounds(groups, traffic, top_k, path) -> bool:
    """Routing quality only: MoE-block time without all-reduce cost / switch."""
    keys = [k for k in groups if k[0] == traffic and k[2] == top_k]
    if not keys:
        return False
    sizes = sorted({k[1] for k in keys})
    tokens = sorted({k[3] for k in keys})
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.3 * len(sizes), 2.3), squeeze=False)
    markers = ["o", "s", "^", "D"]
    for i, size in enumerate(sizes):
        ax = axes[0][i]
        for t_idx, T in enumerate(tokens):
            g = groups.get((traffic, size, top_k, T))
            if g is None:
                continue
            rr = [0] + g.v55_rounds(g.cases[0])
            ys = []
            for R in rr:
                vals = [(g.v55(c) if R == 0 else g.rav55_moe(c, R)) / g.switch(c) for c in g.cases]
                ys.append(mean(vals))
            ax.plot(rr, ys, color=C_RAV55, lw=1.0 + 0.25 * t_idx, marker=markers[t_idx % 4],
                    ms=3, mec="white", mew=0.5, alpha=0.55 + 0.15 * t_idx)
            ax.annotate(f"T={T}", (rr[-1], ys[-1]), xytext=(3, 0), textcoords="offset points",
                        fontsize=6.5, va="center", color=C_TEXT)
        ax.axhline(1.0, color=C_SWITCH, lw=1.0, ls=(0, (4, 2)))
        style_axis(ax, [0, 1, 2, 4, 8, 16])
        ax.set_title(f"{size} ranks: RA-V5.5 routing only (no all-reduce cost)", pad=3)
        ax.set_xlabel("all-reduce rounds R")
        ax.set_ylabel("MoE block time / switch")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def breakdown_rows(g: Agg, r_ra: int, r_st: int):
    rows = []
    for label, variant, R in (("Switch", "switch", 0), ("V5.5", "v55", 0),
                              (f"RA-V5.5 (R={r_ra})", "rav55", r_ra),
                              (f"RA-Steiner (R={r_st})", "steiner", r_st)):
        moe_vals, disp_vals, ar_vals = [], [], []
        for c in g.cases:
            if variant == "switch":
                moe = g.switch(c)
            elif variant == "v55":
                moe = g.v55(c)
            elif variant == "rav55":
                moe = g.rav55_moe(c, R)
            else:
                moe = g.steiner_moe(c, R)
            disp = g.dispatch(c, variant, R)
            moe_vals.append(moe)
            disp_vals.append(disp)
            ar_vals.append(g.ar.get(R, 0.0) if variant in ("rav55", "steiner") else 0.0)
        moe, disp, ar = mean(moe_vals), mean(disp_vals), mean(ar_vals)
        if moe is None or disp is None:
            continue
        compute = mean([c["compute_ms"] for c in g.cases])
        combine = max(0.0, moe - disp - compute)
        rows.append((label, [ar, disp, compute, combine], ar + moe))
    return rows


def fig_breakdown(groups, traffic, top_k, configs, path, r_ra=4, r_st=16) -> bool:
    panels = [(s, t) for (s, t) in configs if (traffic, s, top_k, t) in groups]
    if not panels:
        return False
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.4, 1.15 * len(panels) + 0.6),
                             squeeze=False)
    for i, (size, T) in enumerate(panels):
        ax = axes[i][0]
        g = groups[(traffic, size, top_k, T)]
        rows = breakdown_rows(g, r_ra, r_st)
        labels = [r[0] for r in rows][::-1]
        for y, (label, parts, total) in enumerate(rows[::-1]):
            left = 0.0
            for (name, color), width in zip(COMPONENTS, parts):
                ax.barh(y, width, left=left, color=color, height=0.62, edgecolor="white",
                        linewidth=1.0)
                left += width
            ax.text(left, y, f" {total:.3f} ms", va="center", fontsize=6.5, color=C_TEXT)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_title(f"{size} ranks, T={T} tokens/rank", pad=3, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(r[2] for r in rows) * 1.18)
        if i == len(panels) - 1:
            ax.set_xlabel("time on the critical path (ms)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in COMPONENTS]
    fig.legend(handles, [n for n, _ in COMPONENTS], loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_link_load(groups, traffic, top_k, path) -> bool:
    keys = sorted(k for k in groups if k[0] == traffic and k[2] == top_k)
    if not keys:
        return False
    sizes = sorted({k[1] for k in keys})
    T = max(k[3] for k in keys if k[3] <= 1024) if any(k[3] <= 1024 for k in keys) else keys[-1][3]
    fig, axes = plt.subplots(1, len(sizes), figsize=(3.4 * len(sizes), 3.0), squeeze=False)
    for i, size in enumerate(sizes):
        ax = axes[0][i]
        g = groups.get((traffic, size, top_k, T))
        if g is None:
            continue
        base = [c["analytic"]["v55_max"] for c in g.cases]
        n_v = len(g.cases[0]["v55_records"])
        rounds = list(range(1, n_v + 1))
        per_round = [mean([c["v55_records"][r - 1]["max_load"] / b for c, b in zip(g.cases, base)])
                     for r in rounds]
        best = [mean([min(rec["max_load"] for rec in c["v55_records"][:r]) / b
                      for c, b in zip(g.cases, base)]) for r in rounds]
        ax.plot(rounds, per_round, color=C_RAV55, lw=0.8, alpha=0.6, ls=(0, (2, 1.5)))
        ax.plot(rounds, best, color=C_RAV55, lw=1.4, marker="o", ms=3, mec="white", mew=0.5)
        n_s = len(g.cases[0]["steiner_records"])
        srounds = list(range(1, n_s + 1))
        s_round = [mean([c["steiner_records"][r - 1]["max_load"] / b for c, b in zip(g.cases, base)])
                   for r in srounds]
        ax.plot(srounds, s_round, color=C_STEINER, lw=0.8, alpha=0.6, ls=(0, (2, 1.5)))
        sr = g.steiner_rounds(g.cases[0])
        realized = [mean([c["analytic"]["ra_steiner_max"][str(R)] / b for c, b in zip(g.cases, base)])
                    for R in sr]
        frac = [mean([c["analytic"]["ra_steiner_fractional"][str(R)] / b
                      for c, b in zip(g.cases, base)]) for R in sr]
        ax.plot([R + 1 for R in sr], realized, color=C_STEINER, lw=1.4, marker="s", ms=3,
                mec="white", mew=0.5)
        ax.plot([R + 1 for R in sr], frac, color=C_STEINER, lw=1.0, ls=(0, (5, 2)))
        ax.axhline(1.0, color=C_V55, lw=1.0)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
        ax.minorticks_off()
        ax.set_xlabel("tree-building round")
        ax.set_ylabel("max link load / V5.5")
        ax.set_title(f"{size} ranks, T={T}", pad=3)
    handles = [Line2D([], [], color=C_V55, lw=1.0, label="V5.5"),
               Line2D([], [], color=C_RAV55, lw=1.4, marker="o", ms=3, label="RA-V5.5 (chosen)"),
               Line2D([], [], color=C_RAV55, lw=0.8, ls=(0, (2, 1.5)), label="RA-V5.5 (per round)"),
               Line2D([], [], color=C_STEINER, lw=1.4, marker="s", ms=3, label="RA-Steiner (sampled)"),
               Line2D([], [], color=C_STEINER, lw=1.0, ls=(0, (5, 2)), label="RA-Steiner (average)"),
               Line2D([], [], color=C_STEINER, lw=0.8, ls=(0, (2, 1.5)), label="RA-Steiner (per round)")]
    fig.legend(handles=handles, loc="lower center", ncol=3 if len(sizes) > 1 else 2, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return True


def fig_allreduce(ar_by_size: Dict[int, Dict[int, float]], path) -> bool:
    if not ar_by_size:
        return False
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    for size, color, marker in ((16, C_V55, "o"), (32, C_RAV55, "s")):
        data = ar_by_size.get(size)
        if not data:
            continue
        rs = sorted(r for r in data if r > 0)
        ys = [data[r] * 1e3 for r in rs]
        ax.plot(rs, ys, color=color, lw=1.3, marker=marker, ms=3, mec="white", mew=0.5)
        ax.annotate(f"{size} ranks: {ys[0]:.2f} µs/round", (rs[-1], ys[-1]), xytext=(-4, 4),
                    textcoords="offset points", ha="right", fontsize=6.5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xlabel("all-reduce rounds R")
    ax.set_ylabel("simulated time (µs)")
    ax.minorticks_off()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def fmt(v, digits=3):
    return "--" if v is None else f"{v:.{digits}f}"


def spct(v: float) -> str:
    """Signed percentage with a typographic minus sign (valid in text mode and tables)."""
    digits = 2 if round(v, 1) == 0 else 1   # keep the sign of small non-zero changes visible
    r = round(v, digits)
    sign = "$-$" if r < 0 else ("$\\pm$" if r == 0 else "+")
    return f"{sign}{abs(r):.{digits}f}\\%"


def pct(a, b):
    return "--" if a is None or b is None else spct(100 * (a / b - 1))


def best_total(g: Agg, variant: str):
    rounds = g.v55_rounds(g.cases[0]) if variant == "rav55" else [r for r in g.steiner_rounds(g.cases[0]) if r > 0]
    best = None
    for R in rounds:
        m = mean([g.total(c, variant, R) for c in g.cases])
        if m is not None and (best is None or m < best[1]):
            best = (R, m)
    return best


def main_table(groups, traffic, top_k) -> str:
    lines = [r"\begin{tabular}{@{}rr r r r rr rr rr@{}}", r"\toprule",
             r"Ranks & $T$ & Bound & Switch & V5.5 & \multicolumn{2}{c}{RA-V5.5 best total} & "
             r"\multicolumn{2}{c}{RA-Steiner best total} & \multicolumn{2}{c}{vs.\ V5.5} \\",
             r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}",
             r" & & (ms) & (ms) & (ms) & $R$ & (ms) & $R$ & (ms) & RA-V5.5 & RA-Steiner \\", r"\midrule"]
    for key in sorted(k for k in groups if k[0] == traffic and k[2] == top_k):
        g = groups[key]
        sw = mean([g.switch(c) for c in g.cases])
        v5 = mean([g.v55(c) for c in g.cases])
        ra = best_total(g, "rav55")
        st = best_total(g, "steiner")
        pb = mean([port_bound_ms(c) for c in g.cases])
        lines.append(
            f"{key[1]} & {key[3]} & {fmt(pb)} & {fmt(sw)} & {fmt(v5)} & {ra[0] if ra else '--'} & "
            f"{fmt(ra[1] if ra else None)} & {st[0] if st else '--'} & {fmt(st[1] if st else None)} & "
            f"{pct(ra[1] if ra else None, v5)} & {pct(st[1] if st else None, v5)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def rounds_table(groups, traffic, top_k, size, T) -> str:
    g = groups.get((traffic, size, top_k, T))
    if g is None:
        return "% missing"
    sw = mean([g.switch(c) for c in g.cases])
    rows = [r"\begin{tabular}{@{}r r rrr rrr@{}}", r"\toprule",
            r"$R$ & all-reduce & \multicolumn{3}{c}{RA-V5.5} & \multicolumn{3}{c}{RA-Steiner} \\",
            r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
            r" & ($\mu$s) & max load & MoE (ms) & total/switch & max load & MoE (ms) & total/switch \\",
            r"\midrule"]
    rr = set(g.v55_rounds(g.cases[0])) | {0}
    sr = set(g.steiner_rounds(g.cases[0]))
    for R in sorted(rr | sr):
        ar = g.ar.get(R, 0.0) * 1e3
        if R in rr:
            if R == 0:
                ml = mean([c["analytic"]["v55_max"] for c in g.cases])
                moe = mean([g.v55(c) for c in g.cases])
            else:
                ml = mean([c["analytic"]["ra_v55_max"][str(R)] for c in g.cases])
                moe = mean([g.rav55_moe(c, R) for c in g.cases])
            ra_cells = f"{ml:.0f} & {fmt(moe)} & {fmt((moe + g.ar.get(R, 0.0)) / sw)}"
        else:
            ra_cells = "& &"
        if R in sr:
            ml = mean([c["analytic"]["ra_steiner_max"][str(R)] for c in g.cases])
            moe = mean([g.steiner_moe(c, R) for c in g.cases])
            st_cells = f"{ml:.0f} & {fmt(moe)} & {fmt((moe + g.ar.get(R, 0.0)) / sw) if moe else '--'}"
        else:
            st_cells = "& &"
        rows.append(f"{R} & {ar:.1f} & {ra_cells} & {st_cells} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(rows)


def secondary_table(blocks) -> str:
    """Best-R comparison for the top-k and uniform-traffic runs, one block per group."""
    lines = [r"\begin{tabular}{@{}rrrr rrr rr rr@{}}", r"\toprule",
             r"$k$ & Ranks & $T$ & Seeds & Switch & Bound & V5.5 & "
             r"\multicolumn{2}{c}{RA-V5.5 best} & \multicolumn{2}{c}{RA-Steiner best} \\",
             r"\cmidrule(lr){8-9}\cmidrule(l){10-11}",
             r" & & & & (ms) & \multicolumn{2}{c}{(rel.\ switch)} & $R$ & vs.\ V5.5 & $R$ & vs.\ V5.5 \\"]
    for title, groups in blocks:
        if not groups:
            continue
        lines += [r"\midrule", rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
        for key in sorted(groups, key=lambda k: (k[2], k[1], k[3])):
            g = groups[key]
            sw = mean([g.switch(c) for c in g.cases])
            v5 = mean([g.v55(c) for c in g.cases])
            pb = mean([port_bound_ms(c) for c in g.cases])
            ra = best_total(g, "rav55")
            st = best_total(g, "steiner")
            lines.append(
                f"{key[2]} & {key[1]} & {key[3]} & {g.seeds} & {fmt(sw)} & {pb / sw:.3f} & {v5 / sw:.3f} & "
                f"{ra[0] if ra else '--'} & {pct(ra[1] if ra else None, v5)} & "
                f"{st[0] if st else '--'} & {pct(st[1] if st else None, v5)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def additivity(groups) -> dict:
    worst, n = 0.0, 0
    for g in groups.values():
        for c in g.cases:
            for name, sim in c["sims"].items():
                if "_total" not in name:
                    continue
                if name.startswith("rav55_total"):
                    variant, R = "rav55", int(name[len("rav55_total"):])
                else:
                    variant, R = "steiner", int(name[len("steiner_total"):])
                pred = g.total(c, variant, R)
                if pred is None:
                    continue
                worst = max(worst, abs(sim["wall_ms"] / pred - 1))
                n += 1
    return {"checked": n, "worst_rel_error": worst}


def v55_imbalance(g: "Agg") -> float:
    return mean([c["v55_records"][0]["max_load"] / c["v55_records"][0]["mean_load"] for c in g.cases])


def ra_load_change(g: "Agg", R: int) -> float:
    return mean([c["analytic"]["ra_v55_max"][str(R)] / c["analytic"]["v55_max"] for c in g.cases]) - 1


def write_numbers(groups, ar_by_size, add, tuning, path: Path, secondary=()) -> None:
    """Key numbers as \\val{key} macros used by the report text."""
    vals = {}
    for size, d in ar_by_size.items():
        if 1 in d:
            vals[f"ar-{size}"] = f"{d[1] * 1e3:.2f}"
        if 4 in d:
            vals[f"ar4-{size}"] = f"{d[4] * 1e3:.1f}"
        if 16 in d:
            vals[f"ar16-{size}"] = f"{d[16] * 1e3:.1f}"
    for key, g in groups.items():
        traffic, size, k, T = key
        if traffic != "file" or k != 8:
            continue
        tag = f"{size}-{T}"
        sw = mean([g.switch(c) for c in g.cases])
        v5 = mean([g.v55(c) for c in g.cases])
        vals[f"seeds-{tag}"] = str(g.seeds)
        vals[f"switch-{tag}"] = fmt(sw)
        vals[f"v55-{tag}"] = fmt(v5)
        vals[f"v55sw-{tag}"] = pct(v5, sw)
        pb = mean([port_bound_ms(c) for c in g.cases])
        vals[f"bound-{tag}"] = fmt(pb)
        vals[f"swbound-{tag}"] = pct(sw, pb)
        vals[f"v55bound-{tag}"] = pct(v5, pb)
        for name, variant in (("ra", "rav55"), ("st", "steiner")):
            best = best_total(g, variant)
            if best:
                vals[f"{name}R-{tag}"] = str(best[0])
                vals[f"{name}-{tag}"] = fmt(best[1])
                vals[f"{name}v55-{tag}"] = pct(best[1], v5)
                vals[f"{name}sw-{tag}"] = pct(best[1], sw)
                vals[f"{name}bound-{tag}"] = pct(best[1], pb)
        rr = g.v55_rounds(g.cases[0])
        Rmax = max(rr)
        moe = mean([g.rav55_moe(c, Rmax) for c in g.cases])
        vals[f"raRmax-{tag}"] = str(Rmax)
        vals[f"imb-{tag}"] = f"{v55_imbalance(g):.2f}"
        if T <= 1024:
            fv, fr = floor_gaps(g)
            vals[f"floorv5-{tag}"] = spct(100 * fv)
            vals[f"floorra-{tag}"] = spct(100 * fr)
        if "8" in g.cases[0]["analytic"]["ra_v55_max"]:
            vals[f"raload8-{tag}"] = spct(100 * ra_load_change(g, 8))
        vals[f"ramoe-{tag}"] = pct(moe, v5)
        vals[f"ramoesw-{tag}"] = pct(moe, sw)
        ml = mean([c["analytic"]["ra_v55_max"][str(Rmax)] / c["analytic"]["v55_max"] for c in g.cases])
        vals[f"raload-{tag}"] = spct(100 * (ml - 1))
        sr = g.steiner_rounds(g.cases[0])
        Smax = max(sr)
        sml = mean([c["analytic"]["ra_steiner_max"][str(Smax)] / c["analytic"]["v55_max"] for c in g.cases])
        sfr = mean([c["analytic"]["ra_steiner_fractional"][str(Smax)] / c["analytic"]["v55_max"]
                    for c in g.cases])
        s0 = mean([c["analytic"]["ra_steiner_max"]["0"] / c["analytic"]["v55_max"] for c in g.cases
                   if "0" in c["analytic"]["ra_steiner_max"]])
        vals[f"stSmax-{tag}"] = str(Smax)
        vals[f"stload-{tag}"] = spct(100 * (sml - 1))
        vals[f"stfrac-{tag}"] = spct(100 * (sfr - 1))
        if s0 is not None:
            vals[f"stloadzero-{tag}"] = spct(100 * (s0 - 1))
        stmoe = mean([g.steiner_moe(c, Smax) for c in g.cases])
        vals[f"stmoe-{tag}"] = pct(stmoe, v5)
        v55_edges = mean([c["v55_records"][0]["total_edges"] for c in g.cases])
        st_edges = mean([statistics.fmean(r["total_edges"] for r in c["steiner_records"]) for c in g.cases])
        st0_edges = mean([c["steiner_records"][0]["total_edges"] for c in g.cases])
        vals[f"sttax-{tag}"] = pct(st_edges, v55_edges)
        vals[f"sttaxabs-{tag}"] = f"{abs(100 * (st_edges / v55_edges - 1)):.1f}\\%"
        vals[f"sttaxzero-{tag}"] = pct(st0_edges, v55_edges)
        ra_moe_best = mean([min(g.rav55_moe(c, R) for R in rr) for c in g.cases])
        ar_share = mean([g.ar[4] / (g.ar[4] + g.rav55_moe(c, 4)) for c in g.cases]) if 4 in g.ar and 4 in rr else None
        if ar_share is not None:
            vals[f"arshare4-{tag}"] = f"{100 * ar_share:.1f}\\%"
        del ra_moe_best
    vals["additivity"] = f"{100 * add['worst_rel_error']:.2f}"
    vals["additivity-n"] = str(add["checked"])
    if tuning:
        for size, entry in tuning.get("sizes", {}).items():
            r = entry["ra_v55"].get("1.0")
            if r:
                vals[f"tune-ra-{size}"] = spct(100 * (r['best_so_far'][7] / r['best_so_far'][0] - 1))
            st = entry["ra_steiner"].get("eps=1.0,sigma=0.25")
            if st and r:
                base = r["best_so_far"][0]
                vals[f"tune-st8-{size}"] = spct(100 * (st['realized'][8] / base - 1))
                vals[f"tune-st32-{size}"] = spct(100 * (st['realized'][32] / base - 1))
                vals[f"tune-stfrac32-{size}"] = spct(100 * (st['fractional'][32] / base - 1))
                vals[f"tune-st0-{size}"] = spct(100 * (st['realized'][0] / base - 1))
    st0 = [mean([g.total(c, "steiner", 0) for c in g.cases]) / mean([g.v55(c) for c in g.cases]) - 1
           for key, g in groups.items()
           if key[0] == "file" and key[2] == 8 and 0 in g.steiner_rounds(g.cases[0])]
    if st0:
        vals["st0-lo"] = f"{100 * min(st0):.0f}"
        vals["st0-hi"] = f"{100 * max(st0):.0f}"
    for tag, sec_groups in secondary:
        for (traffic, size, k, T), g in sec_groups.items():
            name = f"{tag}-{k}-{size}-{T}"
            sw = mean([g.switch(c) for c in g.cases])
            v5 = mean([g.v55(c) for c in g.cases])
            pb = mean([port_bound_ms(c) for c in g.cases])
            vals[f"{name}-v5sw"] = pct(v5, sw)
            vals[f"{name}-v5pb"] = pct(v5, pb)
            vals[f"{name}-swpb"] = pct(sw, pb)
            vals[f"{name}-imb"] = f"{v55_imbalance(g):.2f}"
            fv, fr = floor_gaps(g)
            vals[f"{name}-floorv5"] = spct(100 * fv)
            vals[f"{name}-floorra"] = spct(100 * fr)
            vals[f"{name}-raload8"] = spct(100 * ra_load_change(g, max(g.v55_rounds(g.cases[0]))))
            for variant, short in (("rav55", "ra"), ("steiner", "st")):
                best = best_total(g, variant)
                if best:
                    vals[f"{name}-{short}"] = pct(best[1], v5)
                    vals[f"{name}-{short}R"] = str(best[0])
    lines = ["% generated by make_report.py"]
    for key, value in sorted(vals.items()):
        lines.append(f"\\expandafter\\def\\csname val@{key}\\endcsname{{{value}}}")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    GEN.mkdir(parents=True, exist_ok=True)
    main_cases = load_cases("main")
    groups = grouped(main_cases)
    topk = grouped(load_cases("topk")) if (RESULTS / "topk/cases").exists() else {}
    uniform = grouped(load_cases("uniform")) if (RESULTS / "uniform/cases").exists() else {}
    made = {
        "total_vs_rounds": fig_total_vs_rounds(groups, "file", 8, FIG / "total_vs_rounds.pdf"),
        "total_vs_rounds_norm": fig_total_vs_rounds(groups, "file", 8, FIG / "total_vs_rounds_norm.pdf",
                                                    normalized=True),
        "moe_vs_rounds": fig_moe_vs_rounds(groups, "file", 8, FIG / "moe_vs_rounds.pdf"),
        "breakdown": fig_breakdown(groups, "file", 8, [(16, 256), (32, 256), (16, 1024), (32, 1024),
                                                      (16, 5120), (32, 5120)],
                                   FIG / "breakdown.pdf"),
        "link_load": fig_link_load(groups, "file", 8, FIG / "link_load_vs_rounds.pdf"),
    }
    ar = json.loads((RESULTS / "main/ar_only.json").read_text())
    ar_by_size = {int(s): {int(r): v for r, v in d.items()} for s, d in ar.items()}
    made["allreduce"] = fig_allreduce(ar_by_size, FIG / "allreduce_cost.pdf")
    (GEN / "main_table.tex").write_text(main_table(groups, "file", 8))
    for size in (16, 32):
        for T in (64, 256, 1024, 5120):
            (GEN / f"rounds_{size}_{T}.tex").write_text(rounds_table(groups, "file", 8, size, T))
    sec_blocks = [("Recorded traffic, larger top-$k$", topk), ("Uniform traffic, top-$k=8$", uniform)]
    (GEN / "secondary_tables.tex").write_text(secondary_table(sec_blocks) if (topk or uniform) else "% none")
    add = additivity({**groups, **topk, **uniform})
    tuning_path = RESULTS / "tuning.json"
    tuning = json.loads(tuning_path.read_text()) if tuning_path.exists() else None
    write_numbers(groups, ar_by_size, add, tuning, GEN / "numbers.tex",
                  secondary=[("topk", topk), ("unif", uniform)])
    summary = {"figures": made, "additivity": add,
               "cases": {"main": len(main_cases), "topk": sum(g.seeds for g in topk.values()),
                         "uniform": sum(g.seeds for g in uniform.values())},
               "ar_only_ms": ar_by_size}
    (GEN / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
