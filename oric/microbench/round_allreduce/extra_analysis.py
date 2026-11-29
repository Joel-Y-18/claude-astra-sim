#!/usr/bin/env python3
"""Planner-only analyses that complement the ASTRA-sim results.

1. Planning-overhead projection: net gain of RA-V5.5 over online V5.5 when every
   extra round also costs a planning pass (estimated, three implementations).
2. RA-Steiner long horizon: up to 64 all-reduces on 16/32 ranks (max link load).
3. Scale projection: relaying overhead, imbalance and RA-V5.5's load reduction at
   16/32/64 ranks.

Writes results/extra_analysis.json, report/generated/extra_*.tex and
report/figures/steiner_long_horizon.pdf. Parts 2-3 take a few CPU minutes.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ra_core as rc  # noqa: E402
import ra_traces as rt  # noqa: E402

RESULTS = HERE / "results"
GEN = HERE / "report/generated"
FIG = HERE / "report/figures"
OUT = RESULTS / "extra_analysis.json"

# Planning-time model (per planning pass at one rank, microseconds), see report.
US_PER_TOKEN = 0.5                     # optimised single-thread C++ (range 0.2-1)
CPU_CORES, CPU_FORK_US = 16, 5.0       # persistent thread pool
GPU_US = 8.0                           # one kernel wave incl. launch (range 5-15)


def planning_us(scenario: str, tokens: int) -> float:
    if scenario == "sequential":
        return US_PER_TOKEN * tokens
    if scenario == "cpu":
        return US_PER_TOKEN * tokens / CPU_CORES + CPU_FORK_US
    if scenario == "gpu":
        return GPU_US
    return 0.0


def planning_projection() -> dict:
    groups = defaultdict(list)
    for path in (RESULTS / "main/cases").glob("*.json"):
        c = json.loads(path.read_text())
        groups[(c["case"]["ep_size"], c["case"]["tokens_per_rank"])].append(c)
    ar = json.loads((RESULTS / "main/ar_only.json").read_text())
    out = {}
    for (size, T), cases in sorted(groups.items()):
        ar1 = ar[str(size)]["1"] * 1e3
        v55 = statistics.fmean(c["sims"]["v55round1_moe"]["wall_ms"] for c in cases) * 1e3
        rounds = sorted(int(r) for r in cases[0]["ra_v55_choice"])
        gain = {}
        for R in rounds:
            vals = [c["sims"]["v55round1_moe"]["wall_ms"]
                    - c["sims"][f"v55round{c['ra_v55_choice'][str(R)]}_moe"]["wall_ms"] for c in cases]
            gain[R] = statistics.fmean(vals) * 1e3
        row = {"v55_us": v55, "gross_gain_us": gain, "allreduce_us": ar1}
        for scenario in ("free", "gpu", "cpu", "sequential"):
            plan = planning_us(scenario, T)
            # Online V5.5 = 1 planning pass + 1 (count) all-reduce; RA-V5.5 with R
            # rounds = R passes + R all-reduces (the last doubles as the count
            # exchange). Net advantage = gross gain - (R-1)(plan + all-reduce).
            best_R, best_net = 1, 0.0
            for R in rounds:
                net = gain[R] - (R - 1) * (plan + ar1)
                if net > best_net:
                    best_R, best_net = R, net
            base = v55 + plan + ar1
            row[scenario] = {"planning_us": plan, "best_R": best_R, "net_us": best_net,
                             "net_pct": -100 * best_net / base}
        out[f"{size}-{T}"] = row
    return out


def steiner_long_horizon(max_allreduces: int = 64) -> dict:
    out = {}
    for size in (16, 32):
        case = rc.Case(size, 8, 1024, 0xDEADBEEF)
        adj = rc.load_topology(size)
        links = rc.LinkIndex.build(adj)
        picks = rc.sample_expert_picks(case)
        dests = rc.destination_sets(case, picks)
        v55_recs, _ = rc.run_ra_v55(case, adj, picks, 8, 1.0, log=lambda *a, **k: None)
        v55 = v55_recs[0].max_load
        _, per_round = rc.run_ra_steiner(case, adj, dests, max_allreduces, 1.0,
                                         log=lambda *a, **k: None, sigma=0.25)
        loads = np.array([rc.tree_link_loads(t, links) for t in per_round], dtype=float)
        rng = np.random.default_rng(1)
        u = {s: rng.random(case.tokens_per_rank) for s in range(size)}
        rows = []
        for R in range(max_allreduces + 1):
            frac = loads[:R + 1].mean(0).max()
            sampled = rc.tree_link_loads(rc.steiner_final_trees(case, per_round, R, u), links).max()
            rows.append({"R": R, "time_average": frac / v55 - 1, "sampled": sampled / v55 - 1,
                         "round": loads[R].max() / v55 - 1})
        best = np.minimum.accumulate([r.max_load for r in v55_recs])
        out[str(size)] = {"rows": rows, "ra_v55_best": [float(b / v55 - 1) for b in best],
                          "steiner_copies_vs_v55": float(loads.sum(1).mean() / v55_recs[0].total_edges - 1)}
        print(f"steiner long horizon {size} ranks done", flush=True)
    return out


def scale_projection() -> dict:
    rc.ROUTES[64] = rc.GENERALIZED / (
        "generated/optimized_64n_8d_swaps50000_seed20260626/"
        "optimized_64n_8d_swaps50000_seed20260626_routes.json")
    rc.DISTRIBUTION[64] = rc.REPO / "tlos+baton/mlsynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
    out = {}
    for size in (16, 32, 64):
        case = rc.Case(size, 8, 1024, 0xDEADBEEF)
        adj = rc.load_topology(size)
        _, _, depth = rt.bfs_tree(adj)
        picks = rc.sample_expert_picks(case)
        dests = rc.destination_sets(case, picks)
        flat = sum(len(d) for row in dests for d in row)
        recs, _ = rc.run_ra_v55(case, adj, picks, 8, 1.0, log=lambda *a, **k: None)
        maxima = [r.max_load for r in recs]
        best = np.minimum.accumulate(maxima)
        out[str(size)] = {"bfs_depth": depth, "tax": recs[0].total_edges / flat - 1,
                          "v55_imbalance": maxima[0] / recs[0].mean_load,
                          "ra_reduction": {R: float(best[R - 1] / maxima[0] - 1) for R in (2, 4, 8)},
                          "ra_imbalance_R8": float(best[7] / recs[0].mean_load)}
        print(f"scale projection {size} ranks done", flush=True)
    return out


from make_report import spct  # noqa: E402


def write_tables(data: dict) -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    plan = data["planning"]
    lines = [r"\begin{tabular}{@{}rr r rrr@{}}", r"\toprule",
             r"Ranks & $T$ & Free planning & GPU & Parallel CPU & Sequential CPU \\",
             r"\midrule"]
    for key in sorted(plan, key=lambda k: tuple(int(x) for x in k.split("-"))):
        size, T = key.split("-")
        row = plan[key]
        cells = []
        for scenario in ("free", "gpu", "cpu", "sequential"):
            s = row[scenario]
            if s["best_R"] == 1:
                cells.append(r"$\pm0$ ($R{=}1$)")
            elif abs(s["net_pct"]) < 0.05:   # break-even: the extra rounds just pay for themselves
                cells.append(f"$\\approx0$ ($R{{=}}{s['best_R']}$)")
            else:
                cells.append(spct(s['net_pct']) + f" ($R{{=}}{s['best_R']}$)")
        lines.append(f"{size} & {T} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "extra_planning.tex").write_text("\n".join(lines))

    plan_us = [r"\begin{tabular}{@{}r rrr@{}}", r"\toprule",
               r"$T$ & Sequential CPU & Parallel CPU (16 cores) & GPU \\", r"\midrule"]
    for T in (64, 256, 1024, 5120):
        plan_us.append(f"{T} & {planning_us('sequential', T):.0f}\\,$\\mu$s & "
                       f"{planning_us('cpu', T):.0f}\\,$\\mu$s & {planning_us('gpu', T):.0f}\\,$\\mu$s \\\\")
    plan_us += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "extra_planning_us.tex").write_text("\n".join(plan_us))

    sc = data["scale"]
    lines = [r"\begin{tabular}{@{}l rrr@{}}", r"\toprule", r" & 16 ranks & 32 ranks & 64 ranks \\",
             r"\midrule",
             "BFS-tree depth (diameter) & " + " & ".join(str(sc[s]["bfs_depth"]) for s in ("16", "32", "64")) + r" \\",
             "Extra token copies (relaying) & " + " & ".join(f"{100*sc[s]['tax']:.1f}\\%" for s in ("16", "32", "64")) + r" \\",
             "V5.5 max / mean link load & " + " & ".join(f"{sc[s]['v55_imbalance']:.3f}" for s in ("16", "32", "64")) + r" \\"]
    for R in ("2", "4", "8"):
        lines.append(f"RA-V5.5 max load, $R={R}$ & " + " & ".join(
            spct(100*sc[s]['ra_reduction'][R]) for s in ("16", "32", "64")) + r" \\")
    lines.append("RA-V5.5 max / mean, $R=8$ & " + " & ".join(
        f"{sc[s]['ra_imbalance_R8']:.3f}" for s in ("16", "32", "64")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "extra_scale.tex").write_text("\n".join(lines))

    st = data["steiner"]
    lines = [r"\begin{tabular}{@{}r rr rr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{16 ranks} & \multicolumn{2}{c}{32 ranks} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"$R$ & time average & sampled & time average & sampled \\", r"\midrule"]
    for R in (0, 4, 8, 16, 32, 64):
        cells = []
        for s in ("16", "32"):
            row = st[s]["rows"][R]
            cells += [spct(100*row['time_average']), spct(100*row['sampled'])]
        lines.append(f"{R} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append("RA-V5.5, $R=8$ & \\multicolumn{2}{c}{" + spct(100*st['16']['ra_v55_best'][7]) + "} & "
                 "\\multicolumn{2}{c}{" + spct(100*st['32']['ra_v55_best'][7]) + r"} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "extra_steiner.tex").write_text("\n".join(lines))


def plot_steiner(data: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import make_report as mr  # noqa: F401  (shared rcParams and palette)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
    for ax, size in zip(axes, ("16", "32")):
        rows = data["steiner"][size]["rows"]
        R = [r["R"] + 1 for r in rows]
        ax.plot(R, [100 * r["sampled"] for r in rows], color=mr.C_STEINER, lw=1.3, label="RA-Steiner (sampled)")
        ax.plot(R, [100 * r["time_average"] for r in rows], color=mr.C_STEINER, lw=1.0,
                ls=(0, (5, 2)), label="RA-Steiner (average)")
        best = data["steiner"][size]["ra_v55_best"]
        ax.plot(range(1, len(best) + 1), [100 * b for b in best], color=mr.C_RAV55, lw=1.3, marker="o",
                ms=3, mec="white", mew=0.5, label="RA-V5.5 (chosen)")
        ax.axhline(0, color=mr.C_V55, lw=1.0, label="V5.5")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 65])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "65"])
        ax.minorticks_off()
        ax.set_ylim(-8, 25)
        ax.set_xlabel("tree-building rounds (R+1)")
        ax.set_ylabel("max link load vs V5.5 (%)")
        ax.set_title(f"{size} ranks, T=1024", pad=3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "steiner_long_horizon.pdf")
    plt.close(fig)


def main() -> int:
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    data["planning"] = planning_projection()
    if "steiner" not in data:
        data["steiner"] = steiner_long_horizon()
    if "scale" not in data:
        data["scale"] = scale_projection()
    OUT.write_text(json.dumps(data, indent=1, default=float))
    write_tables(json.loads(OUT.read_text()))
    plot_steiner(json.loads(OUT.read_text()))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
