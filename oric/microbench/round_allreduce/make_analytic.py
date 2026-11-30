#!/usr/bin/env python3
"""Figures, tables and number macros for the analytical (planner-only) section.

Reads results/analytic/*.json (written by analytic_eval.py) and writes
report/figures/analytic_*.pdf and report/generated/analytic_*.tex.
Every routing's maximum relative link load is divided by the case's best
certified lower bound: max(in-degree floor, best LP dual bound).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

import make_report as mr  # shared rcParams and palette
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RES = HERE / "results/analytic"
FIG, GEN = mr.FIG, mr.GEN
C_EXACT = "#f2a600"
ORDER = [("expander16", 1024), ("expander32", 1024), ("expander16", 256), ("expander32", 256),
         ("expander64", 1024), ("expander128", 256), ("boardfly256", 256)]
TITLE = {"expander16": "16-node expander", "expander32": "32-node expander",
         "expander64": "64-node expander", "expander128": "128-node expander",
         "boardfly256": "BoardFly (256 boards)"}


def lower_bound(d: dict) -> tuple[float, float]:
    """(best certified lower bound, best LP dual bound)."""
    dual = [r[k] for key in ("steiner_exact", "steiner_kmb") for r in d.get(key, {}).get("rows", [])
            for k in ("lb_price", "lb_avgprice") if k in r]
    best_dual = max(dual) if dual else float("nan")
    return max([d["floor"]] + dual), best_dual


class Case:
    def __init__(self, d: dict):
        self.d = d
        self.lb, self.dual = lower_bound(d)
        self.floor = d["floor"]

    def v55(self):
        return self.d["ra_v55"]["rows"][0]["max_rel"] / self.lb

    def ra_v55(self, N: int):
        rows = self.d["ra_v55"]["rows"]
        if N <= 0:
            return rows[0]["max_rel"] / self.lb
        return rows[min(N, len(rows)) - 1]["best_rel"] / self.lb if N <= len(rows) else None

    def steiner(self, key: str, field: str):
        rows = self.d.get(key, {}).get("rows", [])
        return {r["round"]: r[field] / self.lb for r in rows if field in r}

    def width(self, key: str):
        rows = self.d.get(key, {}).get("rows", [])
        return max(r["max_rel"] for r in rows) / self.lb if rows else None

    def tax(self, key: str) -> float:
        """Mean extra token copies over the rounds, relative to the destinations."""
        c = self.d["case"]
        flat = c["requests"] * c["terminals_mean"]
        rows = self.d["ra_v55"]["rows"][:1] if key == "v55" else self.d[key]["rows"]
        return mean(r["copies"] for r in rows) / flat - 1

    def ra_width(self) -> float:
        return max(r["max_rel"] for r in self.d["ra_v55"]["rows"]) / self.lb

    def lp_upper(self):
        """Best known upper bound on the LP optimum (any computed routing or average)."""
        values = [self.v55()]
        values += [r["best_rel"] / self.lb for r in self.d["ra_v55"]["rows"]]
        for key in ("steiner_exact", "steiner_kmb"):
            values += list(self.steiner(key, "avg_max_rel").values())
            values += list(self.steiner(key, "sampled_max_rel").values())
        return min(values)


def has(cases, key: str) -> bool:
    return all(key in c.d for c in cases)


def nmax(cases, key: str) -> int:
    return min(max(c.steiner(key, "sampled_max_rel")) for c in cases)


def load_groups():
    groups = defaultdict(list)
    for path in sorted(RES.glob("*.json")):
        d = json.loads(path.read_text())
        if "ra_v55" not in d or "steiner_kmb" not in d:
            continue
        c = d["case"]
        groups[(c["topology"], c["tokens"])].append(Case(d))
    return groups


def agg(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None, None
    return mean(values), min(values), max(values)


def fig_vs_rounds(groups, path: Path):
    keys = [k for k in ORDER if k in groups]
    ncols = 4
    nrows = (len(keys) + 1 + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, 2.05 * nrows + 0.2), squeeze=False)
    flat = axes.ravel()
    handles = None
    for ax, key in zip(flat, keys):
        cases = groups[key]
        Ns = sorted(set.intersection(*[set(c.steiner("steiner_kmb", "sampled_max_rel")) for c in cases]))
        Nmax = max(Ns)
        x = np.array(Ns) + 1
        v55 = mean(c.v55() for c in cases)
        ax.axhline(1.0, color=mr.C_TEXT, lw=0.8, ls=(0, (1, 1.5)), label="Lower bound (certified)")
        ax.axhline(v55, color=mr.C_V55, lw=1.3, label="V5.5")
        ra_N = [N for N in Ns if N <= len(cases[0].d["ra_v55"]["rows"])]
        ra = [agg([c.ra_v55(N) for c in cases]) for N in ra_N]
        ax.plot(np.array(ra_N) + 1, [a[0] for a in ra], color=mr.C_RAV55, lw=1.5, marker="o", ms=3,
                mec="white", mew=0.5, label="RA-V5.5 (best round)", zorder=4)
        for key_s, colour, label in (("steiner_kmb", mr.C_STEINER, "RA-Steiner, fast oracle"),
                                     ("steiner_exact", C_EXACT, "RA-Steiner, exact oracle")):
            if not has(cases, key_s):
                continue
            samp = [agg([c.steiner(key_s, "sampled_max_rel").get(N) for c in cases]) for N in Ns]
            avg = [agg([c.steiner(key_s, "avg_max_rel").get(N) for c in cases]) for N in Ns]
            ax.plot(x, [a[0] for a in samp], color=colour, lw=1.5, label=f"{label} (sampled)", zorder=3)
            ax.plot(x, [a[0] for a in avg], color=colour, lw=1.0, ls=(0, (4, 2)),
                    label=f"{label} (time average)", zorder=3)
        ax.set_xscale("log", base=2)
        ticks = [N for N in (0, 1, 2, 4, 8, 16, 32, 64) if N <= Nmax]
        ax.set_xticks(np.array(ticks) + 1)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.minorticks_off()
        top = max(v55, 1.0) + 0.02
        fast = [agg([c.steiner("steiner_kmb", "sampled_max_rel").get(N) for c in cases])[0] for N in Ns]
        hi = max(top + 0.03, min(1.30, max(fast) + 0.02))
        ax.set_ylim(0.98, hi if key[0] != "boardfly256" else max(hi, v55 + 0.05))
        short = {"expander16": "16-node expander", "expander32": "32-node expander",
                 "expander64": "64-node expander", "expander128": "128-node expander",
                 "boardfly256": "BoardFly, 256 boards"}[key[0]]
        ax.set_title(f"{short}, T={key[1]}", pad=3, fontsize=7.2)
        if ax in axes[:, 0]:
            ax.set_ylabel("max load / lower bound")
        if ax in axes[-1, :] or key == keys[-1]:
            ax.set_xlabel("all-reduces N")
        h, l = ax.get_legend_handles_labels()
        if handles is None or len(l) > len(handles[1]):
            handles = (h, l)
    for ax in flat[len(keys):]:
        ax.axis("off")
    if handles:
        flat[len(keys)].legend(*handles, loc="center", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def table(groups) -> str:
    lines = [r"\begin{tabular}{@{}l r r rrrr rr rr r@{}}", r"\toprule",
             r" & & & \multicolumn{4}{c}{RA-V5.5, $N=$} & \multicolumn{2}{c}{RA-St.\ fast} & "
             r"\multicolumn{2}{c}{RA-St.\ exact} & LP$^*\le$ \\",
             r"\cmidrule(lr){4-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
             r"Topology, $T$ & LB & V5.5 & 1 & 2 & 4 & 16 & 16 & $N_{\max}$ & 16 & $N_{\max}$ & \\",
             r"\midrule"]
    for key in [k for k in ORDER if k in groups]:
        cases = groups[key]
        lb = mean(c.lb for c in cases)
        cells = [f"{TITLE[key[0]].replace(' expander', '').replace('BoardFly (256 boards)', 'BoardFly')}, {key[1]}",
                 f"{lb:.0f}", f"{mean(c.v55() for c in cases):.3f}"]
        for N in (1, 2, 4, 16):
            cells.append(f"{mean(c.ra_v55(N) for c in cases):.3f}")
        for k in ("steiner_kmb", "steiner_exact"):
            if not has(cases, k):
                cells += ["--", "--"]
                continue
            Nk = nmax(cases, k)
            cells.append(f"{mean(c.steiner(k, 'sampled_max_rel')[16] for c in cases):.3f}")
            cells.append(f"{mean(c.steiner(k, 'sampled_max_rel')[Nk] for c in cases):.3f}")
        cells.append(f"{mean(c.lp_upper() for c in cases):.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def setup_table(groups) -> str:
    lines = [r"\begin{tabular}{@{}l rrr rr l rrr@{}}", r"\toprule",
             r" & & & & & & V5.5 & \multicolumn{3}{c}{Extra copies (tax)} \\",
             r"\cmidrule(l){8-10}",
             r"Topology, $T$ & Nodes & Arcs & Diam. & Tokens & Dest. & costs & V5.5 & fast & exact \\",
             r"\midrule"]
    for key in [k for k in ORDER if k in groups]:
        cases = groups[key]
        c0 = cases[0].d["case"]
        lines.append(" & ".join([
            f"{TITLE[key[0]].replace(' expander', '').replace('BoardFly (256 boards)', 'BoardFly')}, {key[1]}",
            str(c0["n"]), str(c0["links"]), str(c0["diameter"]), f"{c0['requests']:,}".replace(",", "{,}"),
            f"{mean(c.d['case']['terminals_mean'] for c in cases):.2f}", c0["v55_costs"],
            f"{100 * mean(c.tax('v55') for c in cases):.1f}\\%",
            f"{100 * mean(c.tax('steiner_kmb') for c in cases):.1f}\\%",
            (f"{100 * mean(c.tax('steiner_exact') for c in cases):.1f}\\%" if has(cases, "steiner_exact") else "--")]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def numbers(groups) -> dict:
    vals = {}
    for key, cases in groups.items():
        tag = f"{key[0]}-{key[1]}"
        vals[f"an-nmax-{tag}"] = str(nmax(cases, "steiner_kmb"))
        vals[f"an-v55-{tag}"] = mr.spct(100 * (mean(c.v55() for c in cases) - 1))
        for N in (1, 2, 4, 8, 16):
            v = [c.ra_v55(N) for c in cases]
            if all(x is not None for x in v):
                vals[f"an-ra{N}-{tag}"] = mr.spct(100 * (mean(v) - 1))
        for k, short in (("steiner_kmb", "kmb"), ("steiner_exact", "ex")):
            if not has(cases, k):
                continue
            Nmax = nmax(cases, k)
            for N in sorted({4, 8, 16, 32, Nmax}):
                s = [c.steiner(k, "sampled_max_rel").get(N) for c in cases]
                a = [c.steiner(k, "avg_max_rel").get(N) for c in cases]
                if all(x is not None for x in s):
                    vals[f"an-{short}s{N}-{tag}"] = mr.spct(100 * (mean(s) - 1))
                    vals[f"an-{short}a{N}-{tag}"] = mr.spct(100 * (mean(a) - 1))
            vals[f"an-{short}width-{tag}"] = f"{mean(c.width(k) for c in cases):.2f}"
            vals[f"an-{short}zero-{tag}"] = mr.spct(100 * (mean(c.steiner(k, 'sampled_max_rel')[0] for c in cases) - 1))
        vals[f"an-lpup-{tag}"] = mr.spct(100 * (mean(c.lp_upper() for c in cases) - 1))
        for k, short in (("v55", "v55"), ("steiner_kmb", "kmb"), ("steiner_exact", "ex")):
            if k != "v55" and not has(cases, k):
                continue
            vals[f"an-tax{short}-{tag}"] = f"{100 * mean(c.tax(k) for c in cases):.1f}\\%"
        vals[f"an-rawidth-{tag}"] = f"{mean(c.ra_width() for c in cases):.2f}"
        v5 = mean(c.v55() for c in cases)
        ra_vs = 100 * (mean(c.ra_v55(16) for c in cases) / v5 - 1)
        vals[f"an-ra16vs-{tag}"] = mr.spct(ra_vs)
        vals[f"an-ra16vsabs-{tag}"] = f"{abs(ra_vs):.1f}\\%"
        for k, short in (("steiner_kmb", "kmb"), ("steiner_exact", "ex")):
            if has(cases, k):
                Nk = nmax(cases, k)
                vs = 100 * (mean(c.steiner(k, "sampled_max_rel")[Nk] for c in cases) / v5 - 1)
                vals[f"an-{short}vs-{tag}"] = mr.spct(vs)
                vals[f"an-{short}vsabs-{tag}"] = f"{abs(vs):.1f}\\%"
        vals[f"an-dualfrac-{tag}"] = f"{100 * mean(c.dual / c.floor for c in cases):.0f}\\%"
        vals[f"an-dualgap-{tag}"] = mr.spct(100 * (mean(c.dual / c.floor for c in cases) - 1))
        vals[f"an-dualratio-{tag}"] = f"{mean(c.dual / c.floor for c in cases):.2f}"
        vals[f"an-binding-{tag}"] = "floor" if all(c.floor >= c.dual for c in cases) else "dual"
        vals[f"an-lb-{tag}"] = f"{mean(c.lb for c in cases):.0f}"
        vals[f"an-seeds-{tag}"] = str(len(cases))
        c0 = cases[0].d["case"]
        vals[f"an-diam-{tag}"] = str(c0["diameter"])
        vals[f"an-links-{tag}"] = str(c0["links"])
        vals[f"an-req-{tag}"] = f"{c0['requests']:,}".replace(",", "{,}")
    return vals


def global_numbers(groups) -> dict:
    widths, zeros = [], []
    for cases in groups.values():
        for k in ("steiner_exact", "steiner_kmb"):
            if not has(cases, k):
                continue
            widths.append(mean(c.width(k) for c in cases))
            zeros.append(mean(c.steiner(k, "sampled_max_rel")[0] for c in cases))
    arcs = [cases[0].d["case"]["links"] for cases in groups.values()]
    return {"an-width-lo": f"{min(widths):.1f}", "an-width-hi": f"{max(widths):.1f}",
            "an-zero-lo": f"{min(zeros):.1f}", "an-zero-hi": f"{max(zeros):.1f}",
            "an-arcs-lo": f"{min(arcs):,}".replace(",", "{,}"), "an-arcs-hi": f"{max(arcs):,}".replace(",", "{,}")}


def main() -> int:
    groups = load_groups()
    if not groups:
        print("no complete analytic cases yet")
        return 0
    FIG.mkdir(parents=True, exist_ok=True)
    GEN.mkdir(parents=True, exist_ok=True)
    fig_vs_rounds(groups, FIG / "analytic_vs_rounds.pdf")
    (GEN / "analytic_table.tex").write_text(table(groups))
    (GEN / "analytic_setup.tex").write_text(setup_table(groups))
    vals = numbers(groups)
    vals.update(global_numbers(groups))
    lines = ["% generated by make_analytic.py"]
    lines += [f"\\expandafter\\def\\csname val@{k}\\endcsname{{{v}}}" for k, v in sorted(vals.items())]
    (GEN / "analytic_numbers.tex").write_text("\n".join(lines) + "\n")
    for key in [k for k in ORDER if k in groups]:
        cases = groups[key]
        print(key, len(cases), "LB", round(mean(c.lb for c in cases), 1),
              "dual/floor", round(mean(c.dual / c.floor for c in cases), 3),
              "V5.5", round(mean(c.v55() for c in cases), 3),
              "RA16", round(mean(c.ra_v55(16) for c in cases), 3),
              "LP<=", round(mean(c.lp_upper() for c in cases), 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
