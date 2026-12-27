#!/usr/bin/env python3
"""Self-test of the lab: (1) the V5.5 port and the floor reproduce the committed study on two FLAME
calls; (2) every planner returns valid trees (each destination reached, one parent per node, all
arcs connected to the token's source, no arc repeated) on several graphs; (3) with unit costs the
planners' copy counts are within 5% of the exact optimum where the exact oracle is affordable
(measured: 0.2-1.8% on expanders; on the 3D torus 4.1% for safe-first lookahead, 1.8% for hop-lookahead).
Run: ../../../.venv-mox/bin/python selftest.py   (about a minute, 2 threads)"""
import json
import sys
import numpy as np
import lab, topos

TH = 2
ok_all = True


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {detail}")


def trees_valid(g, b, arcs, na, step=7):
    for r in range(0, b.R, step):
        a = arcs[r, :na[r]]
        h, t = g.heads[a], g.tails[a]
        if len(set(h.tolist())) != len(h) or b.roots[r] in h:
            return False
        par = dict(zip(h.tolist(), t.tolist()))
        for x0 in h.tolist():                      # every tree node hangs off the source
            x, steps = x0, 0
            while x != b.roots[r]:
                if x not in par or steps > g.n:
                    return False
                x, steps = par[x], steps + 1
        if not set(b.dests[r, :b.kcount[r]].tolist()) <= set(h.tolist()):
            return False
    return True


# (1) reference numbers
for G in (32, 64):
    g = lab.Graph.named(f"expander{G}")
    ref = json.load(open(lab.MB / f"ra_training/results/bc/flame_layer_10_G{G}_T4096.json"))["rows"]
    mox = lab.MoX(g, TH)
    prior = mox.prior(64, 6)
    for t, (lbl, gp) in enumerate(lab.Flame("layer_10", G)):
        if t >= 2:
            break
        b = lab.Batch(gp)
        L = mox.loads(b, prior)
        check(f"MoX and floor match the committed study, {G} GPUs call {t}",
              abs(L.max() - ref[t]["mox_fixed_max"]) < 0.5 and abs(b.floor(g) - ref[t]["floor"]) < 0.5,
              f"{L.max():.0f} vs {ref[t]['mox_fixed_max']:.0f}")

# (2) valid trees, (3) copy efficiency
rng = np.random.default_rng(7)
for gname, T in (("expander32", 512), ("expander64", 512), ("expander128", 256), ("hgx128", 256), ("boardfly256", 64),
                 ("torus4x4x4", 256), ("dragonfly114", 256)):
    g = topos.load(gname)
    b = lab.Batch(lab.uniform_gp(g.n, 4 * g.n, 8, T, 11))
    planners = {"safe-first lookahead": lab.Greedy(g, TH, mode=2, safe_first=1.3), "hop-lookahead": lab.Hop(g, TH),
                "TM": lab.Greedy(g, TH)}
    for wname, W in (("unit costs", np.ones((1, g.m)) / g.cap), ("random costs", np.exp(0.5 * rng.standard_normal((4, g.m))) / g.cap)):
        choice = b.choice(0, W.shape[0])
        exact = None
        if wname == "unit costs" and g.n <= 64 and (g.cap == 1).all():
            exact = lab.Exact(g, TH).route(b, W, choice)[0].sum()
        for pname, p in planners.items():
            L, _, arcs, na = p.route(b, W, choice, trees=True)
            check(f"valid trees: {pname} on {gname}, {wname}", trees_valid(g, b, arcs, na) and L.sum() == na.sum())
            if exact is not None and pname != "TM":
                check(f"copies within 5% of the exact optimum: {pname} on {gname}", L.sum() <= 1.05 * exact,
                      f"{L.sum() / exact:.4f}")
print("ALL PASS" if ok_all else "SOME FAILED")
sys.exit(0 if ok_all else 1)
