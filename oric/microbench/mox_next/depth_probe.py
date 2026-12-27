#!/usr/bin/env python3
"""Tree shape of MoX (V5.5) vs MoX-T on the same call: copies per destination (tax), depth of copies."""
import sys
import numpy as np
import lab, methods as M, topos

def depths(n, roots, tails, heads, counts):
    """tails/heads: (R, S) arrays padded; counts (R,). Returns mean copy depth, max depth, 99th pct of max depth."""
    R, S = tails.shape
    depth = np.zeros((R, n), dtype=np.int16)
    done = np.zeros((R, n), dtype=bool)
    done[np.arange(R), roots] = True
    valid = np.arange(S)[None, :] < counts[:, None]
    pending = valid.copy()
    rows = np.repeat(np.arange(R), S).reshape(R, S)
    for _ in range(64):
        ok = pending & done[rows, tails]
        if not ok.any():
            break
        depth[rows[ok], heads[ok]] = depth[rows[ok], tails[ok]] + 1
        done[rows[ok], heads[ok]] = True
        pending &= ~ok
    d = depth[rows[valid], heads[valid]]
    mx = np.where(valid, depth[rows, np.where(valid, heads, 0)], 0).max(axis=1)
    return float(d.mean()), int(mx.max()), float(np.percentile(mx, 99)), float(mx.mean()), int(pending.sum())

def main(spec, gname, G, T, call=3, th=2):
    g = topos.load(gname)
    parts = spec.split(":")
    inst = lab.Flame(parts[1], G, T) if parts[0] == "flame" else lab.Isca(parts[1], int(parts[2]), G, T)
    plan = lab.Greedy(g, th, mode=2, safe_first=1.3)
    mt = M.Trained(g, plan, plan, inst, R=32, split=1, name="MT")
    mox = lab.MoX(g, th)
    prior = mox.prior(inst.E, inst.K, inst.slot)
    for t, (lbl, gp) in enumerate(inst):
        b = lab.Batch(gp)
        if t == call:
            break
        mt.step(b, t)
    L, _, arcs, na = plan.route(b, np.array(mt.pool) / g.cap, b.choice(call, len(mt.pool)), trees=True)
    a = np.where(arcs >= 0, arcs, 0)
    dT = depths(g.n, b.roots, g.tails[a], g.heads[a], na)
    Mx = np.ones((g.n, g.n)); Mx[g.tails, g.heads] = np.exp(prior)
    edges, counts = mox.p.route(b.gp, 1, Mx, 3)
    e = edges.reshape(-1, edges.shape[2], 2); c = counts.reshape(-1)
    keep = c > 0
    src = np.repeat(np.arange(g.n), b.gp.shape[1])[keep]
    dM = depths(g.n, src, e[keep][:, :, 0].astype(np.int64), e[keep][:, :, 1].astype(np.int64), c[keep])
    Lm = mox.loads(b, prior)
    ndest = b.kcount.sum()
    print(f"{spec} on {gname}, T={T}, call {call}: destinations per token {b.kcount.mean():.2f}")
    for name, Lx, d in (("MoX", Lm, dM), ("MoX-T", L, dT)):
        print(f"  {name:6s} busiest link {Lx.max():6.0f} ({Lx.max() / b.floor(g):.2f}x floor)  copies per destination {Lx.sum() / ndest:.3f}"
              f"  mean copy depth {d[0]:.2f}  deepest copy: mean {d[3]:.2f}, 99th pct {d[2]:.0f}, max {d[1]}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
