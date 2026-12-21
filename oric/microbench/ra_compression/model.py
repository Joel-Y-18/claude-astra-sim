#!/usr/bin/env python3
"""Analytical model: does compressing the all-reduce tree pay off for RA-V5.5?

Routing quality per round is RA-V5.5's (with per-source counters; compression does not
change the trees). Only the time before dispatch changes:
  tree        R*(c + 2*radius*(h + vec))
  allgather   R*(c + sum over D flooding steps of (h + sphere*vec))
  hybrid k    gather_k + R*(c*waves_k + 2k*(h + vec)) + scatter_k     (k = 1: root+children)
  central     gather_0 + R*c*waves_0 + scatter_0
Baseline: online V5.5 = one planning pass + one all-gather exchange.
Gains: 16/32 ranks from the stored ASTRA-sim MoE times; 64/128 ranks from the stored
analytical max loads times a fitted ms-per-copy slope, scaled linearly in T.
"""
from __future__ import annotations

import glob
import json
import math
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MB = HERE.parent
sys.path.insert(0, str(MB / "routing_baselines"))
import topologies as tp  # noqa: E402

LINK_BPS = 12.5e9          # per directed link (1D_*_fc.yml)
THREADS = 150_000          # tokens one GPU plans in one wave
TREE_BYTES = 16            # per token, trees sent back to leaves


def bfs(adj, root):
    depth, parent, q = {root: 0}, {root: None}, deque([root])
    while q:
        u = q.popleft()
        for v in sorted(adj[u]):
            if v not in depth:
                depth[v], parent[v] = depth[u] + 1, u
                q.append(v)
    return depth, parent


def topo_params(name):
    t = tp.load(name)
    adj, n = t.adjacency, t.n
    ecc = {}
    for r in range(n):
        d, _ = bfs(adj, r)
        ecc[r] = max(d.values())
    root = min(ecc, key=lambda r: (ecc[r], r))
    depth, parent = bfs(adj, root)
    sub = {v: 1 for v in range(n)}
    for v in sorted(range(n), key=lambda v: -depth[v]):
        if parent[v] is not None:
            sub[parent[v]] += sub[v]
    spheres = []  # max sphere size at each radius, for flooding message sizes
    dists = [bfs(adj, r)[0] for r in range(n)]
    D = max(max(d.values()) for d in dists)
    for s in range(D):
        spheres.append(max(sum(1 for x in d.values() if x == s) for d in dists))
    return dict(n=n, arcs=len(t.links), radius=ecc[root], D=D, depth=depth, parent=parent,
                sub=sub, spheres=spheres)


def schedule(p, T, R, h, c):
    """Time (us) before dispatch for each scheme with R planning rounds."""
    n, depth, sub = p["n"], p["depth"], p["sub"]
    vec = 4 * p["arcs"] / LINK_BPS * 1e6               # one load vector over one link (us)
    mask = max(4, math.ceil(n / 8))
    flood = sum(h + (p["spheres"][s] * vec) for s in range(p["D"]))
    out = {"tree": R * (c + 2 * p["radius"] * (h + vec)),
           "allgather": R * (c + flood)}
    for k in (1, 0):
        compute = [v for v in range(n) if depth[v] <= k]
        movers = [v for v in range(n) if depth[v] == k + 1]  # subtrees entering the core
        hops = p["radius"] - k
        gather = hops * h + max((sub[v] * T * mask for v in movers), default=0) / LINK_BPS * 1e6
        scatter = hops * h + max((sub[v] * T * TREE_BYTES for v in movers), default=0) / LINK_BPS * 1e6
        load = max(T * (1 + sum(sub[v] for v in range(n) if p["parent"][v] == u and depth[v] == k + 1))
                   for u in compute) if k == 1 else n * T
        waves = math.ceil(load / THREADS)
        out[f"hybrid{k}"] = gather + R * (c * waves + 2 * k * (h + vec)) + scatter
    out["_base"] = c + flood
    return out


def astra_gains():
    """(ranks, T) -> {R: (gain_ms, v55_moe_ms)} averaged over seeds; also the ms/copy slope."""
    agg, pts = {}, []
    for f in sorted(glob.glob(str(MB / "round_allreduce/results/main/cases/*_file_K8_*.json"))):
        d = json.load(open(f))
        cs, s, ch = d["case"], d["sims"], d["ra_v55_choice"]
        key = (cs["ep_size"], cs["tokens_per_rank"])
        base = s["v55round1_moe"]["wall_ms"]
        lmax = d["analytic"]["ra_v55_max"]
        row = {}
        for R, rnd in ch.items():
            k = f"v55round{rnd}_moe"
            if k in s:
                row[int(R)] = base - s[k]["wall_ms"]
                pts.append((cs["tokens_per_rank"], lmax["1"] - lmax[str(rnd)] if str(rnd) in lmax else None,
                            base - s[k]["wall_ms"]))
        agg.setdefault(key, []).append((base, row))
    out = {}
    for key, rows in agg.items():
        Rs = sorted(set.intersection(*[set(r) for _, r in rows]))
        out[key] = {R: (float(np.mean([r[R] for _, r in rows])), float(np.mean([b for b, _ in rows])))
                    for R in Rs}
    return out


def fitted_slope():
    """ms of MoE time per copy of max load (dispatch + combine), from 32-rank cases."""
    xs, ys = [], []
    for f in glob.glob(str(MB / "round_allreduce/results/main/cases/ep32_file_K8_*.json")):
        d = json.load(open(f))
        s, lmax = d["sims"], d["analytic"]["ra_v55_max"]
        base = s["v55round1_moe"]["wall_ms"]
        for R, rnd in d["ra_v55_choice"].items():
            k = f"v55round{rnd}_moe"
            if k in s and R in lmax:
                xs.append(lmax["1"] - lmax[R])
                ys.append(base - s[k]["wall_ms"])
    xs, ys = np.array(xs), np.array(ys)
    return float((xs @ ys) / (xs @ xs)), len(xs)


def analytic_gains(topology, T_an, slope, Ts, compute_ms):
    f = MB / f"round_allreduce/results/analytic/{topology}_file_K8_T{T_an}_seeddeadbeef.json"
    rows = json.load(open(f))["ra_v55"]["rows"]
    out = {}
    for T in Ts:
        scale = T / T_an
        v55_moe = compute_ms[T] + slope * rows[0]["max_rel"] * scale
        out[T] = {R: (slope * (rows[0]["max_rel"] - rows[R - 1]["best_rel"]) * scale, v55_moe)
                  for R in (1, 2, 3, 4, 6, 8)}
    return out


def main():
    h_us, c_us = (float(x) for x in (sys.argv[1:3] if len(sys.argv) > 2 else (5.0, 20.0)))
    slope, npts = fitted_slope()
    print(f"h={h_us}us/hop, c={c_us}us/planning wave, {THREADS} tokens/wave, link 12.5 GB/s; "
          f"fitted {slope*1e3:.3f} us per copy of max load ({npts} points)")
    compute_ms = {}
    for f in glob.glob(str(MB / "round_allreduce/results/main/cases/ep32_file_K8_*.json")):
        d = json.load(open(f))
        compute_ms[d["case"]["tokens_per_rank"]] = d["compute_ms"]
    gains = {(n, T): v for (n, T), v in astra_gains().items() if T >= 256}
    for name, T_an in (("expander64", 1024), ("expander128", 256)):
        n = int(name[8:])
        for T, v in analytic_gains(name, T_an, slope, (1024, 5120), compute_ms).items():
            gains[(n, T)] = v
    params = {n: topo_params(f"expander{n}") for n in (16, 32, 64, 128)}
    schemes = ["tree", "allgather", "hybrid1", "hybrid0"]
    print("net benefit vs online V5.5 (negative = faster), best R in brackets; per-scheme pre-dispatch "
          "overhead at R=4 in us")
    print(f"{'ranks':>5} {'T':>5} {'V5.5 ms':>8} | " + " | ".join(f"{s:>16}" for s in schemes)
          + " | overhead@R4 " + "/".join(schemes))
    for (n, T) in sorted(gains):
        p = params[n]
        g = gains[(n, T)]
        cells, over = [], []
        for s in schemes:
            best = None
            for R, (gain, v55) in g.items():
                sch = schedule(p, T, R, h_us, c_us)
                net_ms = (sch[s] - sch["_base"]) / 1e3 - gain
                total = v55 + sch["_base"] / 1e3
                if best is None or net_ms < best[0]:
                    best = (net_ms, R, total)
            cells.append(f"{100 * best[0] / best[2]:+6.2f}% (R={best[1]:>1})")
            over.append(f"{schedule(p, T, 4, h_us, c_us)[s]:.0f}")
        src = "astra" if n <= 32 else "anlyt"
        print(f"{n:>5} {T:>5} {g[min(g)][1]:8.3f} | " + " | ".join(f"{x:>16}" for x in cells)
              + f" | {'/'.join(over)} ({src})")


if __name__ == "__main__":
    main()
