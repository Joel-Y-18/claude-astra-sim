#!/usr/bin/env python3
"""Figures, tables and number macros for the routing-baselines report.

Two normalisations of a routing's maximum relative link load:
  gap   = load / certified lower bound  (max of in-degree floor and LP dual bound)
  slow  = load / in-degree floor         (= dispatch time relative to the port limit of
                                          an ideal switch with the same per-GPU bandwidth,
                                          because every GPU's bandwidth is split evenly
                                          over its links)
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional

import numpy as np

import topologies as tp

import sys
sys.path.insert(0, str(tp.RA))
import make_report as mr  # noqa: E402  (shared rcParams, palette, spct)
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
REPORT = HERE / "report"
FIG, GEN = REPORT / "figures", REPORT / "generated"
KS = (1, 2, 4, 8, 16)
N_RA = 32           # all-reduces at which RA-Steiner is read (available everywhere)

ORDER = [("expander16", 1024), ("expander32", 1024), ("expander16", 256), ("expander32", 256),
         ("expander64", 1024), ("expander64", 256), ("expander128", 256), ("boardfly256", 256),
         ("dragonfly114", 256),
         ("slimfly50", 256), ("torus4x4", 256), ("torus4x8", 256), ("torus4x4x4", 256),
         ("hypercube64", 256)]
SHORT = {"expander16": "Exp-16", "expander32": "Exp-32", "expander64": "Exp-64", "expander128": "Exp-128",
         "boardfly256": "BoardFly-256", "dragonfly114": "Dragonfly-114", "slimfly50": "SlimFly-50",
         "torus4x4": "Torus 4x4", "torus4x8": "Torus 4x8", "torus4x4x4": "Torus 4x4x4",
         "hypercube64": "Hypercube-64"}

# Families and colours (dataviz categorical order; MoX/RA colours as in the RA report).
C_UNI, C_OBL, C_MC = "#008a17", "#ee7fac", "#6a4ce2"
C_V55, C_RA, C_ST, C_EX = mr.C_V55, mr.C_RAV55, mr.C_STEINER, "#f2a600"
ALGS = [  # key, label, family colour
    ("min_hop", "Min-hop (ECMP round-robin)", C_UNI),
    ("ksp_best_ucast", "KSP-K random, best K", C_UNI),
    ("static_lp", "Optimal static unicast, best K", C_UNI),
    ("valiant", "Valiant", C_OBL),
    ("ugal", "UGAL-L", C_OBL),
    ("ksp_best_mcast", "KSP-K multicast, best K", C_MC),
    ("v55", "V5.5 (MoX)", C_V55),
    ("ra4", "RA-V5.5, 4 all-reduces", C_RA),
    ("ra16", "RA-V5.5, 16 all-reduces", C_RA),
    ("st_fast", f"RA-Steiner fast, {N_RA} all-reduces", C_ST),
    ("st_exact", f"RA-Steiner exact, {N_RA} all-reduces", C_EX),
]
BOUND_UNICAST = ("ucast_opt", "Unicast optimum (per-call, fractional)")


class Case:
    def __init__(self, d: dict):
        self.d = d
        self.c = d["case"]
        self.floor = d["floor"]
        dual = [r[k] for key in ("steiner_exact", "steiner_kmb") for r in d.get(key, {}).get("rows", [])
                for k in ("lb_price", "lb_avgprice") if k in r]
        self.dual = max(dual) if dual else float("nan")
        self.lb = max([self.floor] + dual)

    # raw maximum relative loads -------------------------------------------------
    def raw(self, key: str) -> Optional[float]:
        b = self.d.get("baselines", {})
        if key in ("min_hop", "valiant", "ugal"):
            return b.get(key, {}).get("max_rel")
        if key.startswith("ksp") and key[3:].split("_")[0].isdigit():
            return b.get(key, {}).get("max_rel")
        if key == "ksp_best_ucast":
            vals = [b[f"ksp{K}_ucast"]["max_rel"] for K in KS if f"ksp{K}_ucast" in b]
            return min(vals) if vals else None
        if key == "ksp_best_mcast":
            vals = [b[f"ksp{K}_mcast"]["max_rel"] for K in KS if f"ksp{K}_mcast" in b]
            return min(vals) if vals else None
        lp = self.d.get("static_lp", {})
        if key == "static_lp":            # best static split over the evaluated K
            vals = [lp[k]["routing"]["max_rel"] for k in lp if "routing" in lp[k] and k != "1"]
            return min(vals) if vals else None
        if key.startswith("static_lp_"):
            e = lp.get(key.split("_")[-1], {})
            return e.get("routing", {}).get("max_rel")
        if key == "ucast_opt":            # best per-call fractional split over the evaluated K
            vals = [lp[k]["realised_lambda"] for k in lp if "realised_lambda" in lp[k]]
            return min(vals) if vals else None
        if key.startswith("ucast_opt_"):
            return lp.get(key.split("_")[-1], {}).get("realised_lambda")
        rows = self.d.get("ra_v55", {}).get("rows")
        if key == "v55":
            return rows[0]["max_rel"] if rows else None
        if key in ("ra4", "ra16"):
            N = int(key[2:])
            return rows[min(N, len(rows)) - 1]["best_rel"] if rows else None
        if key in ("st_fast", "st_exact"):
            rows = self.d.get("steiner_kmb" if key == "st_fast" else "steiner_exact", {}).get("rows", [])
            hit = [r["sampled_max_rel"] for r in rows if r["round"] == N_RA and "sampled_max_rel" in r]
            return hit[0] if hit else None
        raise KeyError(key)

    def gap(self, key):
        v = self.raw(key)
        return None if v is None else v / self.lb

    def slow(self, key):
        v = self.raw(key)
        return None if v is None else v / self.floor

    def tax(self, key) -> Optional[float]:
        b = self.d.get("baselines", {})
        dc = self.c["dest_copies"]
        if key in b:
            return b[key]["tax"]
        if key == "v55":
            rows = self.d.get("ra_v55", {}).get("rows")
            return rows[0]["copies"] / dc - 1 if rows else None
        if key in ("st_fast", "st_exact"):
            rows = self.d.get("steiner_kmb" if key == "st_fast" else "steiner_exact", {}).get("rows")
            return mean(r["copies"] for r in rows) / dc - 1 if rows else None
        return None


def load_groups():
    groups = defaultdict(list)
    for p in sorted(RES.glob("*.json")):
        d = json.loads(p.read_text())
        if "baselines" not in d:
            continue
        groups[(d["case"]["topology"], d["case"]["tokens"])].append(Case(d))
    return groups


def agg(cases: List[Case], fn) -> Optional[float]:
    vals = [fn(c) for c in cases]
    return None if any(v is None for v in vals) else mean(vals)


def label(key):
    topo, T = key
    return f"{SHORT[topo]}" + (f", T={T}" if topo.startswith("expander") else "")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig_expander_dots(groups, path):
    keys = [k for k in [("expander16", 1024), ("expander32", 1024), ("expander64", 1024),
                        ("expander128", 256)] if k in groups]
    ncol = 2
    nrow = -(-len(keys) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 2.5 * nrow), sharey=True, squeeze=False)
    ys = np.arange(len(ALGS) + 1)[::-1]
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    for ax, key in zip(axes.ravel(), keys):
        cases = groups[key]
        for y, (k, lab, col) in zip(ys[1:], ALGS):
            v = agg(cases, lambda c: c.gap(k))
            if v is not None:
                ax.plot([1, v], [y, y], color=col, lw=0.8, alpha=0.5)
                ax.plot(v, y, "o", color=col, ms=4.5, mec="white", mew=0.6, zorder=3)
        u = agg(cases, lambda c: c.gap("ucast_opt"))
        if u is not None:
            ax.plot(u, ys[0], marker="D", color="#666666", ms=4, ls="none")
        ax.axvline(1.0, color=mr.C_TEXT, lw=0.8, ls=(0, (1, 1.5)))
        ax.set_title(label(key), fontsize=7, pad=3)
        ax.set_xscale("log")
        ax.set_xlim(0.95, 5.3)
        ax.set_xticks([1, 1.5, 2, 3, 4, 5])
        ax.set_xticklabels(["1", "1.5", "2", "3", "4", "5"])
        ax.minorticks_off()
        ax.tick_params(axis="x", labelsize=6.5)
    for ax in axes[:, 0]:
        ax.set_yticks(ys)
        ax.set_yticklabels([BOUND_UNICAST[1]] + [lab for _, lab, _ in ALGS], fontsize=6.5)
    fig.supxlabel("max link load / certified lower bound (log scale)", fontsize=7.5, y=0.01)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fig_ksweep(groups, path):
    keys = [k for k in [("expander16", 1024), ("expander32", 1024), ("expander64", 1024),
                        ("expander128", 256), ("dragonfly114", 256), ("torus4x4x4", 256)] if k in groups]
    fig, axes = plt.subplots(1, len(keys), figsize=(7.2, 2.4), sharey=False)
    for ax, key in zip(np.atleast_1d(axes), keys):
        cases = groups[key]
        series = [("KSP-K random (unicast)", C_UNI, "-", lambda c, K: c.gap(f"ksp{K}_ucast")),
                  ("Static LP over K paths", C_UNI, (0, (4, 2)), lambda c, K: c.gap(f"static_lp_{K}")),
                  ("Unicast optimum over K paths", "#666666", (0, (1, 1.5)), lambda c, K: c.gap(f"ucast_opt_{K}")),
                  ("KSP-K multicast", C_MC, "-", lambda c, K: c.gap(f"ksp{K}_mcast"))]
        for lab, col, ls, fn in series:
            pts = [(K, agg(cases, lambda c: fn(c, K))) for K in KS]
            pts = [(K, v) for K, v in pts if v is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, lw=1.4, marker="o", ms=3,
                    mec="white", mew=0.5, label=lab)
        v = agg(cases, lambda c: c.gap("v55"))
        if v is not None:
            ax.axhline(v, color=C_V55, lw=1.0, label="V5.5 (MoX)")
        ax.axhline(1.0, color=mr.C_TEXT, lw=0.8, ls=(0, (1, 1.5)))
        ax.set_xscale("log", base=2)
        ax.set_xticks(KS)
        ax.set_xticklabels([str(k) for k in KS])
        ax.minorticks_off()
        ax.set_title(label(key), fontsize=7, pad=3)
        ax.set_xlabel("paths per pair K", fontsize=7)
        ax.tick_params(labelsize=6.5)
    np.atleast_1d(axes)[0].set_ylabel("max load / lower bound", fontsize=7)
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fig_heatmap(groups, path):
    keys = [k for k in ORDER if k in groups]
    rows = ALGS + [BOUND_UNICAST + ("#666666",)]
    M = np.full((len(rows), len(keys)), np.nan)
    for j, key in enumerate(keys):
        for i, (k, _, _) in enumerate(rows):
            v = agg(groups[key], lambda c: c.gap(k))
            if v is not None:
                M[i, j] = v
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#f3f3f3")
    ax.grid(False)
    ax.imshow(np.log(M), cmap=cmap, vmin=0, vmax=np.log(3.0), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=5.5, color="#9c9c9c")
            else:
                best = np.nanmin(M[:-1, j])
                weight = "bold" if i < len(rows) - 1 and M[i, j] <= best + 1e-9 else "normal"
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=5.8, weight=weight,
                        color="white" if M[i, j] > 1.55 else mr.C_TEXT)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([label(k) for k in keys], rotation=40, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows], fontsize=6.5)
    ax.axhline(len(rows) - 1.5, color="white", lw=2)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_topology_bars(groups, path):
    keys = [k for k in ORDER if k in groups and (not k[0].startswith("expander") or k[1] == 256)]
    fams = [("min_hop", "Min-hop", C_UNI), ("ucast_opt", "Unicast optimum (bound)", "#9c9c9c"),
            ("best_mc", "Best multicast routing", C_ST)]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    x = np.arange(len(keys))
    w = 0.26
    for i, (k, lab, col) in enumerate(fams):
        vals = []
        for key in keys:
            cases = groups[key]
            if k == "best_mc":
                cands = [agg(cases, lambda c, a=a: c.slow(a)) for a in ("v55", "ra16", "st_fast", "st_exact",
                                                                       "ksp_best_mcast")]
                cands = [v for v in cands if v is not None]
                vals.append(min(cands) if cands else np.nan)
            else:
                v = agg(cases, lambda c: c.slow(k))
                vals.append(np.nan if v is None else v)
        ax.bar(x + (i - 1) * w, vals, w * 0.92, color=col, label=lab)
    lb = [mean(c.lb / c.floor for c in groups[key]) for key in keys]
    ax.scatter(x, lb, marker="_", s=220, color=mr.C_TEXT, zorder=4, label="Certified lower bound")
    ax.axhline(1.0, color=mr.C_TEXT, lw=0.8, ls=(0, (1, 1.5)))
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[k[0]] for k in keys], rotation=30, ha="right", fontsize=6.5)
    ax.set_ylabel("dispatch time / ideal port limit", fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Tables and macros
# ---------------------------------------------------------------------------


def setup_table(groups) -> str:
    lines = [r"\begin{tabular}{@{}l rrrr r l@{}}", r"\toprule",
             r"Topology & Nodes & Degree & Diam. & Arcs & Seeds$\times T$ & V5.5 / RA-V5.5 \\", r"\midrule"]
    for key in ORDER:
        if key not in groups:
            continue
        c = groups[key][0].c
        deg = c["degree"][0] if c["degree"][0] == c["degree"][1] else f"{c['degree'][0]}--{c['degree'][1]}"
        if key[0] == "boardfly256":
            deg = "16 cables"
        v55 = "yes" if "ra_v55" in groups[key][0].d else "omitted"
        lines.append(f"{label(key)} & {c['n']} & {deg} & {c['diameter']} & {c['links']} & "
                     f"{len(groups[key])}$\\times${key[1]} & {v55} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def tax_table(groups) -> str:
    cols = [("min_hop", "Min-hop"), ("ksp4_ucast", "KSP-4"), ("ksp16_ucast", "KSP-16"), ("valiant", "Valiant"),
            ("ugal", "UGAL-L"), ("ksp4_mcast", "KSP-4 mc."), ("v55", "V5.5"), ("st_fast", "RA-St. fast"),
            ("st_exact", "RA-St. exact")]
    lines = [r"\begin{tabular}{@{}l " + "r" * len(cols) + r"@{}}", r"\toprule",
             "Topology & " + " & ".join(c[1] for c in cols) + r" \\", r"\midrule"]
    for key in ORDER:
        if key not in groups or (key[0] in ("expander16", "expander32") and key[1] == 256):
            continue
        cells = []
        for k, _ in cols:
            v = agg(groups[key], lambda c: c.tax(k))
            cells.append("--" if v is None else f"{100 * v:.0f}\\%")
        lines.append(f"{label(key)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def numbers(groups) -> dict:
    vals = {}
    for key, cases in groups.items():
        tag = f"{key[0]}-{key[1]}"
        keys = [a[0] for a in ALGS] + ["ucast_opt"] + [f"ksp{K}_{m}" for K in KS for m in ("ucast", "mcast")] \
            + [f"static_lp_{K}" for K in KS] + [f"ucast_opt_{K}" for K in KS]
        for k in keys:
            v = agg(cases, lambda c: c.gap(k))
            if v is not None:
                vals[f"g-{k}-{tag}"] = f"{v:.2f}"
                vals[f"gp-{k}-{tag}"] = f"{100 * (v - 1):.0f}\\%"
            s = agg(cases, lambda c: c.slow(k))
            if s is not None:
                vals[f"s-{k}-{tag}"] = f"{s:.2f}"
            t = agg(cases, lambda c: c.tax(k))
            if t is not None:
                vals[f"t-{k}-{tag}"] = f"{100 * t:.0f}\\%"
        vals[f"lbfloor-{tag}"] = f"{mean(c.lb / c.floor for c in cases):.2f}"
        mh = agg(cases, lambda c: c.gap("min_hop"))
        for k in ("static_lp", "ksp_best_ucast", "ugal", "ucast_opt", "ksp_best_mcast"):
            v = agg(cases, lambda c: c.gap(k))
            if v is not None and mh:
                vals[f"vsmh-{k}-{tag}"] = f"{100 * (1 - v / mh):.0f}\\%"
        u = agg(cases, lambda c: c.raw("ugal"))
        if u is not None:
            vals[f"ugalmin-{tag}"] = f"{100 * mean(c.d['baselines']['ugal']['minimal_fraction'] for c in cases):.0f}\\%"
        best_b = []
        for k in ("min_hop", "ksp_best_ucast", "static_lp", "valiant", "ugal", "ksp_best_mcast"):
            v = agg(cases, lambda c: c.gap(k))
            if v is not None:
                best_b.append(v)
        if best_b:
            vals[f"bestbase-{tag}"] = f"{min(best_b):.2f}"
        mc = {}
        for k in ("v55", "ra16", "st_fast", "st_exact", "ksp_best_mcast"):
            v = agg(cases, lambda c: c.gap(k))
            if v is not None:
                mc[k] = v
        if mc:
            kbest = min(mc, key=mc.get)
            names = {"v55": "V5.5", "ra16": "RA-V5.5", "st_fast": "RA-Steiner (fast)",
                     "st_exact": "RA-Steiner (exact)", "ksp_best_mcast": "KSP multicast"}
            vals[f"g-bestmc-{tag}"] = f"{mc[kbest]:.2f}"
            vals[f"s-bestmc-{tag}"] = f"{agg(cases, lambda c: c.slow(kbest)):.2f}"
            vals[f"n-bestmc-{tag}"] = names[kbest]
    return vals


def main() -> int:
    groups = load_groups()
    FIG.mkdir(parents=True, exist_ok=True)
    GEN.mkdir(parents=True, exist_ok=True)
    fig_expander_dots(groups, FIG / "expander_dots.pdf")
    fig_ksweep(groups, FIG / "ksweep.pdf")
    fig_heatmap(groups, FIG / "heatmap.pdf")
    fig_topology_bars(groups, FIG / "topology_bars.pdf")
    (GEN / "setup_table.tex").write_text(setup_table(groups))
    (GEN / "tax_table.tex").write_text(tax_table(groups))
    vals = numbers(groups)
    lines = ["% generated by make_report.py"] + [
        f"\\expandafter\\def\\csname val@{k}\\endcsname{{{v}}}" for k, v in sorted(vals.items())]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n")
    for key in ORDER:
        if key in groups:
            cs = groups[key]
            print(f"{label(key):22s} seeds={len(cs)} LB/floor={mean(c.lb / c.floor for c in cs):.2f} " + " ".join(
                f"{k}={agg(cs, lambda c: c.gap(k)):.2f}" for k, _, _ in ALGS + [BOUND_UNICAST + ('',)]
                if agg(cs, lambda c: c.gap(k)) is not None))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
