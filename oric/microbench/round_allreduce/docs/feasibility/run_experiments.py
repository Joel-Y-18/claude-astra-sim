#!/usr/bin/env python3
"""Driver for the experiments reported in REPORT.md. Writes results/*.json and
results/summary.md. Usage: python run_experiments.py [--quick]"""
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mcp_sim as M  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


def base_args(**kw):
    d = dict(topo="torus", side=8, N=4, K=4, seed=0, T=600, eps=0.3,
             oracles=["directed"], samples=20, log_every=200, naive_T=40,
             naive_beta=1.0, skip_baselines=False, skip_lp=False, skip_milp=False,
             milp_time=120, out=None)
    d.update(kw)
    return SimpleNamespace(**d)


def rounds_to(curve, target):
    for t, ub, lb, cur in curve:
        if ub <= target:
            return t
    return None


def run(name, **kw):
    path = os.path.join(RES, name + ".json")
    if os.path.exists(path):
        print(f"[skip] {name} (cached)")
        with open(path) as f:
            return json.load(f)
    print(f"\n######## {name} ########", flush=True)
    t = time.time()
    out = M.experiment_main(base_args(**kw))
    out["wall_secs"] = time.time() - t
    lp = out.get("lp")
    if lp:
        for orc, r in out["mwu"].items():
            r["rounds_to"] = {str(x): rounds_to(r["curve"], (1 + x) * lp) for x in (0.10, 0.05, 0.02)}
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def naive_beta_sweep():
    path = os.path.join(RES, "naive_beta_sweep.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    G, roots, terms, rng = M.build("torus", 8, 4, 4, 0)
    out = {}
    for beta in (0.05, 0.2, 1.0):
        out[str(beta)] = [float(x) for x in M.naive_simultaneous_br(G, roots, terms, 30, beta)]
        print(f"naive BR beta={beta}: {[int(x) for x in out[str(beta)][:20]]}")
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def eps_sweep():
    path = os.path.join(RES, "eps_sweep.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    G, roots, terms, rng = M.build("torus", 8, 4, 4, 0)
    out = {}
    for eps in (0.1, 0.3, 1.0, 3.0):
        h = M.run_mwu(G, roots, terms, 400, eps)
        out[str(eps)] = h["curve"]
        print(f"eps={eps}: avg-max@50={h['curve'][49][1]:.3f} @100={h['curve'][99][1]:.3f} "
              f"@400={h['curve'][-1][1]:.3f}  LB={h['lb']:.3f}")
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    T = 150 if a.quick else 600

    results = {}
    # E1: main instance, both oracles
    results["E1_torus8_N4_K4"] = run("E1_torus8_N4_K4", T=T, oracles=["directed", "symmetrized"])
    # E2: demand density sweep (high-congestion regime)
    for N in (1, 2, 4, 8, 16):
        nm = f"E2_torus8_K4_N{N}"
        results[nm] = run(nm, N=N, T=(T if N <= 8 else T // 2), skip_milp=(N >= 8))
    # E3/E4: other topologies
    results["E3_rr4_N4_K4"] = run("E3_rr4_N4_K4", topo="rr4", T=T)
    results["E4_cgy2_N4_K4"] = run("E4_cgy2_N4_K4", topo="cgy2", T=T)
    # E5: larger K
    results["E5_torus8_N2_K8"] = run("E5_torus8_N2_K8", N=2, K=8, T=max(100, T // 3), skip_milp=True)
    # E6: larger network (does the round count grow with n?)
    results["E6_torus12_N4_K4"] = run("E6_torus12_N4_K4", side=12, T=(T * 2) // 3, skip_milp=True)
    # extra sweeps
    nb = naive_beta_sweep()
    es = eps_sweep()

    # summary table
    lines = ["| experiment | n | arcs | N | K | min-hop | seq. greedy | CGY LS | LP* | ceil(LP*) | restricted IP | MWU avg (T) | cert. LB | rounded median | rounded best/20 | polished | rounds to 10% / 5% / 2% |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for nm, o in results.items():
        r = o["mwu"]["directed"]
        T_used = r["curve"][-1][0]
        lp = o.get("lp", float("nan"))
        rt = r.get("rounds_to", {})
        rb = r["round_samples_burn"]
        lines.append(
            f"| {nm} | {o['n']} | {o['arcs']} | {o['N']} | {o['K']} | {o.get('min_hop_max', '')} | "
            f"{o.get('seq_greedy_max', '')} | {o.get('cgy_max', '')} | {lp:.3f} | {math.ceil(lp - 1e-9)} | "
            f"{o.get('restricted_ip', '')} | {r['avg_max']:.3f} ({T_used}) | {r['lb']:.3f} | "
            f"{float(np.median(rb)):.0f} | {min(rb):.0f} | {r['polished']:.0f} | "
            f"{rt.get('0.1')} / {rt.get('0.05')} / {rt.get('0.02')} |")
    if "symmetrized" in results["E1_torus8_N4_K4"]["mwu"]:
        s = results["E1_torus8_N4_K4"]["mwu"]["symmetrized"]
        lines.append("")
        lines.append(f"E1 symmetrized oracle: MWU avg {s['avg_max']:.3f}, its (weaker) certified LB {s['lb']:.3f}, "
                     f"rounded median {np.median(s['round_samples_burn']):.0f}, polished {s['polished']:.0f}, "
                     f"rounds to 10%/5%/2% of LP*: {s.get('rounds_to')}")
    lines.append("")
    lines.append("naive simultaneous best response (torus8, N=4, K=4), max load per round:")
    for beta, ser in nb.items():
        lines.append(f"  beta={beta}: {[int(x) for x in ser[:20]]}")
    lines.append("")
    lines.append("eps sweep (torus8, N=4, K=4): avg-max-load at rounds 25/50/100/200/400, final LB")
    for eps, cur in es.items():
        pts = [cur[i - 1][1] for i in (25, 50, 100, 200, 400)]
        lines.append(f"  eps={eps}: " + ", ".join(f"{p:.3f}" for p in pts) + f"  (LB {cur[-1][2]:.3f})")
    with open(os.path.join(RES, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
