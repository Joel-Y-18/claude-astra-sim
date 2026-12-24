#!/usr/bin/env python3
"""Bracket the LP optimum for one batch: a dedicated exact-oracle MWU run gives a tight dual
lower bound (prices at round t and their average) and a fractional time-averaged upper bound."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_rounds as tr  # noqa: E402


def calibrate(model, layer, G, ckpt, batch, rounds=48, T=4096, eps=0.5, threads=4):
    net = tr.Net(G, threads)
    ids = np.load(tr.DATA / model / f"iter_{ckpt:04d}" / f"{layer}_rg0.npy")
    picks = ids[batch * G * T:(batch + 1) * G * T].astype(np.int32).reshape(G, T, tr.K)
    req = tr.requests(picks, net.epg)
    rows = tr.ae.run_ra_steiner(net.topo, req, rounds, eps, 0.0, "exact", 0xC0FFEE, [rounds], 8, net.exact,
                                lambda m: None)
    lb = max([tr.ae.floor_bound(net.topo, req)] + [r[k] for r in rows for k in ("lb_price", "lb_avgprice") if k in r])
    frac = rows[-1]["avg_max_rel"]
    prior = tr.uniform_prior(net)
    static = net.mox_loads(picks, prior).max()
    return {"model": model, "layer": layer, "G": G, "ckpt": ckpt, "batch": batch, "rounds": rounds,
            "lb": lb, "frac_ub": frac, "static": float(static)}


if __name__ == "__main__":
    out = []
    for G in (32, 64):
        r = calibrate("flame-moe-721m", "layer_06", G, 8815, 3)
        out.append(r)
        print(f"G={G}: tight LB {r['lb']:.0f}, fractional UB {r['frac_ub']:.0f} -> optimum within "
              f"[{r['lb']:.0f}, {r['frac_ub']:.0f}]; static MoX {r['static']:.0f} = {r['static']/r['lb']:.3f}x LB, "
              f"{r['static']/r['frac_ub']:.3f}x UB", flush=True)
    (tr.OUT / "calib_721m_layer06.json").write_text(json.dumps(out, indent=1))
