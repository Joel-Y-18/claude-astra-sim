#!/usr/bin/env python3
"""MoX with rounds across training iterations, on FLAME-MoE routing traces.

For one MoE layer and one GPU count, the rounds are training iterations: 4 distinct
batches (G GPUs x T tokens, whole sequences per GPU) at each captured checkpoint, in
order. Per round, with analytical max link load (copies on the busiest directed link):

  static      MoX (V5.5 trees) with weights trained offline on a uniform prior, exactly as
              MoX's trainer does (1 Monte Carlo sample, T=1000/rank, 30 iterations, lr 0.05,
              costs clamped to [0.1, 10], best iteration kept). Fixed for all rounds.
  round_eta*  MoX with the same starting weights, updated after every iteration with MoX's
              own update on that iteration's loads (lr = eta). No extra rounds at runtime.
  incall*     reference: RA-V5.5 within the iteration (R in-call rounds, eta 1, best round), starting
              from the static or from the round-based (first eta) weights. Costs R-1 extra rounds.
  rs, lb      optional (--rs): RA-Steiner (exact oracle) across iterations and the certified bound
              max(in-degree floor, LP dual at its prices). The floor is always recorded.

Trees come from the exact C port of V5.5 (v55c/, validated against the Python policy).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "v55c"))
sys.path.insert(0, str(HERE.parent / "round_allreduce"))
import analytic_eval as ae  # noqa: E402
from steiner_exact import ExactSteiner  # noqa: E402
from v55c import MAXE, V55C  # noqa: E402

DATA = HERE / "data"
OUT = HERE / "results"
CKPTS = {
    "flame-moe-1.7b": [1100, 2200, 3300, 4400, 5500, 6600, 7700, 8800, 9900, 11000, 11029],
    "flame-moe-721m": [8800, 8815],
}
E, K = 64, 6
LO, HI = math.log(0.1), math.log(10.0)


class Net:
    def __init__(self, G: int, threads: int):
        self.G, self.epg = G, E // G
        self.topo = ae.load_topology(f"expander{G}", 8)
        self.arcs = self.topo.links.links
        self.us = np.array([u for u, _ in self.arcs])
        self.vs = np.array([v for _, v in self.arcs])
        self.planner = V55C(self.topo.adjacency, G, threads)
        self.exact = ExactSteiner(G, self.topo.tails, self.topo.heads, threads=threads)

    def cost_matrix(self, logc: np.ndarray) -> np.ndarray:
        M = np.ones((self.G, self.G))
        M[self.us, self.vs] = np.exp(logc)
        return M

    def mox_loads(self, picks: np.ndarray, logc: np.ndarray) -> np.ndarray:
        edges, counts = self.planner.route(picks, self.epg, self.cost_matrix(logc))
        return self.planner.loads(edges, counts)[self.us, self.vs].astype(np.float64)


def mox_update(logc: np.ndarray, load: np.ndarray, lr: float) -> np.ndarray:
    """MoX trainer update (train_weighted_lookahead_costs.py): log c += lr (L/mean - 1),
    re-centred to geometric mean one, clamped to [0.1, 10]."""
    logc = logc + lr * (load / load.mean() - 1.0)
    return np.clip(logc - logc.mean(), LO, HI)


def uniform_prior(net: Net, T: int = 1000, iters: int = 30, lr: float = 0.05, seed: int = 0x0BADF00D):
    cache = OUT / f"prior_G{net.G}_K{K}_E{E}.json"
    if cache.exists():
        return np.array(json.loads(cache.read_text())["logc"])
    rng = np.random.default_rng(seed)
    picks = np.argsort(rng.random((net.G, T, E)), axis=2)[:, :, :K]
    logc, best, hist = np.zeros(len(net.arcs)), None, []
    for it in range(iters + 1):
        L = net.mox_loads(picks, logc)
        key = (float(L.max()), float(L.max() / L.mean()))
        hist.append(key)
        if best is None or key < best[0]:
            best = (key, logc.copy(), it)
        if it == iters:
            break
        logc = mox_update(logc, L, lr)
    OUT.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"logc": best[1].tolist(), "best_iteration": best[2], "history": hist}))
    return best[1]


def incall(net: Net, picks: np.ndarray, logc: np.ndarray, rounds: int, eta: float = 1.0) -> float:
    """RA-V5.5 within one iteration: best max load over `rounds` in-call rounds."""
    best = math.inf
    for _ in range(rounds):
        L = net.mox_loads(picks, logc)
        best = min(best, float(L.max()))
        logc = mox_update(logc, L, eta)
    return best


def floor_fast(net: Net, picks: np.ndarray) -> float:
    """In-degree floor: copies addressed to each GPU over its incoming capacity."""
    G = net.G
    gpus = (picks // net.epg).astype(np.int64)
    onehot = np.zeros((G, picks.shape[1], G), dtype=bool)
    s_idx = np.arange(G)[:, None, None]
    t_idx = np.arange(picks.shape[1])[None, :, None]
    onehot[s_idx, t_idx, gpus] = True
    onehot[np.arange(G), :, np.arange(G)] = False  # local experts need no transfer
    incoming = onehot.sum(axis=(0, 1)).astype(np.float64)
    cap_in = np.zeros(G)
    np.add.at(cap_in, net.topo.heads, net.topo.capvec)
    return float((incoming / cap_in).max())


def requests(picks: np.ndarray, epg: int) -> ae.Requests:
    gpus = picks // epg
    dests = [[tuple(sorted(set(row.tolist()) - {s})) for row in gpus[s]] for s in range(gpus.shape[0])]
    return ae.Requests.build(dests)


def run(model: str, layer: str, G: int, T: int, batches: int, etas, eps: float, threads: int, log,
        use_rs: bool = False, incall_rounds: int = 4):
    net = Net(G, threads)
    prior = uniform_prior(net)
    logc = {eta: prior.copy() for eta in etas}
    m = len(net.arcs)
    rs_cum, rs_width = np.zeros(m), 1.0
    rows = []
    for c in CKPTS[model]:
        ids = np.load(DATA / model / f"iter_{c:04d}" / f"{layer}_rg0.npy")
        for b in range(batches):
            t0 = time.monotonic()
            chunk = ids[b * G * T:(b + 1) * G * T].astype(np.int32)
            if len(chunk) < G * T:
                raise SystemExit(f"not enough tokens for batch {b} at {c}")
            picks = chunk.reshape(G, T, K)
            row = {"ckpt": c, "batch": b}
            L = net.mox_loads(picks, prior)
            row["static_max"], row["static_copies"] = float(L.max()), float(L.sum())
            logc_used_first = logc[etas[0]].copy()
            for eta in etas:
                L = net.mox_loads(picks, logc[eta])
                row[f"round_{eta}_max"], row[f"round_{eta}_copies"] = float(L.max()), float(L.sum())
                logc[eta] = mox_update(logc[eta], L, eta)
            row[f"incall{incall_rounds}_static_max"] = incall(net, picks, prior.copy(), incall_rounds)
            row[f"incall{incall_rounds}_round_max"] = incall(net, picks, logc_used_first, incall_rounds)
            row["floor"] = floor_fast(net, picks)
            row["lb"] = row["floor"]
            row["seconds"] = time.monotonic() - t0
            if not use_rs:
                rows.append(row)
                log(f"{c:>5}/{b} floor {row['floor']:.0f} static {row['static_max']:.0f} "
                    + " ".join(f"eta{e} {row[f'round_{e}_max'] / row['static_max']:.3f}" for e in etas)
                    + f" incall-static {row[f'incall{incall_rounds}_static_max'] / row['static_max']:.3f}"
                    + f" incall-round {row[f'incall{incall_rounds}_round_max'] / row['static_max']:.3f}"
                    + f" ({row['seconds']:.1f}s)")
                continue
            req = requests(picks, net.epg)
            logits = eps * rs_cum / rs_width
            p = np.exp(logits - logits.max())
            p /= p.sum()
            arcs, narcs, cost = net.exact.solve(p, req.roots, packed=(req.kcount, req.packed))
            row["dual"] = float(cost.sum())
            valid = np.arange(arcs.shape[1])[None, :] < narcs[:, None]
            rs = np.bincount(arcs[valid], minlength=m).astype(np.float64)
            row["rs_max"], row["rs_copies"] = float(rs.max()), float(rs.sum())
            rs_cum += rs
            rs_width = max(rs_width, float(rs.max()))
            row["lb"] = max(row["floor"], row["dual"])
            row["seconds"] = time.monotonic() - t0
            rows.append(row)
            log(f"{c:>5}/{b} lb {row['lb']:.0f} static {row['static_max'] / row['lb']:.3f} "
                + " ".join(f"eta{e} {row[f'round_{e}_max'] / row['lb']:.3f}" for e in etas)
                + f" rs {row['rs_max'] / row['lb']:.3f} ({row['seconds']:.1f}s)")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="flame-moe-1.7b", choices=sorted(CKPTS))
    ap.add_argument("--layers", nargs="+", required=True)
    ap.add_argument("--gpus", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--etas", type=float, nargs="+", default=[0.05, 0.25, 1.0])
    ap.add_argument("--rs", action="store_true", help="also run RA-Steiner and the LP dual bound")
    ap.add_argument("--incall-rounds", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--eps", type=float, default=0.5, help="RA-Steiner step (reference only)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for G in args.gpus:
        for layer in args.layers:
            name = f"{args.model}_{layer}_G{G}_T{args.tokens}{args.tag}"
            path = OUT / f"{name}.json"
            if path.exists():
                print(f"[{name}] exists, skipping", flush=True)
                continue
            t0 = time.monotonic()
            rows = run(args.model, layer, G, args.tokens, args.batches, args.etas, args.eps, args.threads,
                       lambda msg: print(f"[{name}] {msg}", flush=True), args.rs, args.incall_rounds)
            path.write_text(json.dumps({"model": args.model, "layer": layer, "G": G, "T": args.tokens,
                                        "etas": args.etas, "eps": args.eps, "rows": rows}, indent=1))
            print(f"[{name}] done in {time.monotonic() - t0:.0f}s", flush=True)
    print("TRAIN_ROUNDS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
