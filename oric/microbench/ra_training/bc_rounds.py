#!/usr/bin/env python3
"""Across-call routing: RA-Steiner variants B and C vs MoX, with optimum bounds, on identical batches.

B    Price-vector mixture, epoch form (memory 2H price vectors). MWU (eps, learned width W) runs in
     epochs of H calls; each epoch is warm-started from the previous epoch's average price (mixed 10%
     with uniform). Every call, each token draws one vector uniformly from {previous epoch} +
     {current epoch so far} and takes its exact cheapest tree under it (deployed). A shadow pass gives
     every token's cheapest tree under the newest vector: those loads feed MWU (the theorem needs
     best-response loads, not the mixture's), and their total price is a certified dual lower bound on
     this batch's LP optimum (weak duality; prices normalised to sum 1).
C    Smooth fictitious play. State: average relative loads Lbar (EMA with constant step alpha).
     Prices p ~ exp(beta * (Lbar / max Lbar - 1)). Each token takes its exact cheapest tree under one of
     V perturbed copies, fresh every call: by default each copy has its own congestion sensitivity
     beta*u, u ~ U(0,2), plus a small per-arc jitter sigma (per-arc noise alone adds relay copies).
MoX  V5.5 trees with the uniform-prior weights (fixed), and with MoX's update applied after every call
     (eta 0.25 and 1.0).
All methods start from offline training on uniform-random tokens: MoX's prior (30 iterations), B's
epoch -1 (H MWU rounds), C's initial Lbar (H rounds). Hot loops are C: V5.5 trees (v55c) and the
exact Dreyfus-Wagner oracle (round_allreduce/steiner_exact); Python only loops over <= 2H or V vectors.

Datasets: flame (FLAME-1.7B, 11 checkpoints x 4 batches, contiguous experts) and isca (DeepSeek-R1
context stream, random even placement). Output: results/bc/<dataset>_<layer>_G<G>_T<T><tag>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_rounds as tr  # noqa: E402  (puts v55c and round_allreduce on sys.path)
import isca_rounds as ir  # noqa: E402
from steiner_exact import ExactSteiner  # noqa: E402

OUT = HERE / "results" / "bc"
FLAME = "flame-moe-1.7b"


class Setup:
    def __init__(self, dataset: str, G: int, threads: int):
        self.dataset, self.G = dataset, G
        if dataset == "flame":
            self.net, self.E, self.K = tr.Net(G, threads), tr.E, tr.K
            self.place = lambda picks: picks
            self.prior = tr.uniform_prior(self.net)
        else:
            self.net, self.E, self.K = ir.Net(G, threads), ir.E, ir.K
            self.place = self.net.place
            self.prior = ir.uniform_prior(self.net)
        self.m = len(self.net.arcs)
        self.cap = np.asarray(self.net.topo.capvec, dtype=np.float64)
        self.exact = ExactSteiner(G, self.net.topo.tails, self.net.topo.heads, threads=threads)

    def requests(self, placed):
        req = tr.requests(placed, self.net.epg)
        return req, np.asarray(req.sources, dtype=np.int64), np.asarray(req.tokens, dtype=np.int64)

    def route(self, req, weights, choice):
        """Exact cheapest trees; request r uses weights[choice[r]]. Returns (loads, copies, total cost)."""
        loads, cost = np.zeros(self.m), 0.0
        for j, w in enumerate(weights):
            idx = np.flatnonzero(choice == j)
            if idx.size == 0:
                continue
            arcs, _, c = self.exact.solve(w, req.roots[idx], packed=(req.kcount[idx], req.packed[idx]))
            loads += np.bincount(arcs[arcs >= 0], minlength=self.m)
            cost += float(c.sum())
        return loads, float(loads.sum()), cost

    def offline_tokens(self, T0: int, seed: int):
        rng = np.random.default_rng(seed)
        picks = np.argsort(rng.random((self.G, T0, self.E)), axis=2)[:, :, :self.K].astype(np.int32)
        return self.place(picks)


def draw(src, tok, t, n, salt):
    return (src * 7919 + tok * 104729 + t * 131 + salt) % n


class MethodB:
    def __init__(self, s: Setup, H: int, eps: float, T0: int):
        self.s, self.H, self.eps, self.W = s, H, eps, 1.0
        req, _, _ = s.requests(s.offline_tokens(T0, 0xB0B))
        zero = np.zeros(len(req.roots), dtype=np.int64)
        logq, C, pool = np.zeros(s.m), np.zeros(s.m), []
        for _ in range(H):                       # offline epoch -1 on uniform-random tokens
            p = self.price(logq, C)
            pool.append(p)
            L, _, _ = s.route(req, [p / s.cap], zero)
            C += L / s.cap
            self.W = max(self.W, float((L / s.cap).max()))
        self.prev, self.cur = pool, []
        self.logq, self.C = self.warm(pool), np.zeros(s.m)

    def price(self, logq, C):
        x = logq + self.eps * C / self.W
        p = np.exp(x - x.max())
        return p / p.sum()

    def warm(self, pool):
        q = 0.9 * np.mean(pool, axis=0) + 0.1 / self.s.m
        return np.log(q / q.sum())

    def step(self, req, src, tok, t):
        s = self.s
        p_new = self.price(self.logq, self.C)
        self.cur.append(p_new)
        pool = self.prev + self.cur
        L_dep, copies, _ = s.route(req, [p / s.cap for p in pool], draw(src, tok, t, len(pool), 17))
        L_br, _, dual = s.route(req, [p_new / s.cap], np.zeros(len(req.roots), dtype=np.int64))
        self.C += L_br / s.cap
        self.W = max(self.W, float((L_br / s.cap).max()))
        if len(self.cur) == self.H:
            self.prev, self.cur = self.cur, []
            self.logq, self.C = self.warm(self.prev), np.zeros(s.m)
        return {"B_max": float((L_dep / s.cap).max()), "B_copies": copies,
                "B_br_max": float((L_br / s.cap).max()), "lb_dual": dual, "B_pool": len(pool)}


class MethodC:
    def __init__(self, s: Setup, beta: float, sigma: float, V: int, alpha_min: float, R0: int, T0: int,
                 perturb: str = "beta"):
        self.s, self.beta, self.sigma, self.V, self.alpha_min, self.perturb = s, beta, sigma, V, alpha_min, perturb
        self.rng = np.random.default_rng(0xC0C)
        self.Lbar = np.zeros(s.m)
        for r in range(R0):                      # offline warm start on fresh uniform-random tokens
            req, src, tok = s.requests(s.offline_tokens(T0, 0xC0C + r))
            L, _ = self.deploy(req, src, tok, -1 - r)
            self.Lbar += (L / s.cap - self.Lbar) / (r + 1)

    def prices(self, beta):
        top = self.Lbar.max()
        z = self.Lbar / top if top > 0 else self.Lbar
        p = np.exp(beta * (z - 1.0))
        return p / p.sum()

    def deploy(self, req, src, tok, t):
        """Perturbed best response. 'beta': each variant gets its own congestion sensitivity
        beta * u, u ~ U(0, 2) (random-coefficient smoothing: prices stay smooth in the loads, so trees
        keep minimal copies), plus a small per-arc jitter sigma. 'arc': log-normal sigma per arc."""
        s = self.s
        u = self.rng.uniform(0.0, 2.0, self.V) if self.perturb == "beta" else np.ones(self.V)
        variants = [self.prices(self.beta * u[v]) * np.exp(self.sigma * self.rng.standard_normal(s.m)) / s.cap
                    for v in range(self.V)]
        L, copies, _ = s.route(req, variants, draw(src, tok, t, self.V, 29))
        return L, copies

    def step(self, req, src, tok, t):
        L, copies = self.deploy(req, src, tok, t)
        alpha = self.alpha_min                   # constant EMA step (offline warm start supplies history)
        self.Lbar = (1 - alpha) * self.Lbar + alpha * (L / self.s.cap)
        return {"C_max": float((L / self.s.cap).max()), "C_copies": copies}


def batches(s: Setup, layer: str, T: int, stream):
    G = s.G
    if s.dataset == "flame":
        for c in tr.CKPTS[FLAME]:
            ids = np.load(tr.DATA / FLAME / f"iter_{c:04d}" / f"{layer}_rg0.npy")
            for b in range(4):
                yield f"{c}/{b}", ids[b * G * T:(b + 1) * G * T].astype(np.int32).reshape(G, T, s.K)
    else:
        tokens, layers = stream
        for b, picks in ir.batches(tokens, layers.index(int(layer)), G, T):
            yield str(b), picks


def run_layer(s: Setup, layer: str, T: int, args, stream, log):
    B = None if args.no_b else MethodB(s, args.H, args.eps, args.offline_tokens)
    Cm = None if args.no_c else MethodC(s, args.beta, args.sigma, args.V, args.alpha_min, args.H, args.offline_tokens,
                                         args.perturb)
    mox = {eta: s.prior.copy() for eta in (0.25, 1.0)}
    rows = []
    for t, (label, picks) in enumerate(batches(s, layer, T, stream)):
        if args.max_calls and t >= args.max_calls:
            break
        t0 = time.monotonic()
        placed = s.place(picks)
        req, src, tok = s.requests(placed)
        row = {"call": t, "label": label, "floor": float(tr.floor_fast(s.net, placed))}
        L = s.net.mox_loads(placed, s.prior)
        row.update({"mox_fixed_max": float(L.max()), "mox_fixed_copies": float(L.sum()), "mean": float(L.mean())})
        for eta in (0.25, 1.0):
            L = s.net.mox_loads(placed, mox[eta])
            row[f"mox_{eta}_max"] = float(L.max())
            mox[eta] = tr.mox_update(mox[eta], L, eta)
        if B:
            row.update(B.step(req, src, tok, t))
        if Cm:
            row.update(Cm.step(req, src, tok, t))
        row["seconds"] = time.monotonic() - t0
        rows.append(row)
        f = row["mox_fixed_max"]
        log(f"call {t} ({label}): MoX fixed {f:.0f}, eta1 {row['mox_1.0_max'] / f:.3f}"
            + (f", B {row['B_max'] / f:.3f} (LB {max(row['floor'], row['lb_dual']) / f:.3f})" if B else "")
            + (f", C {row['C_max'] / f:.3f}" if Cm else "") + f" [{row['seconds']:.1f}s]")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["flame", "isca"], required=True)
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=None, help="tokens per GPU (default 4096 flame, 2048 isca)")
    ap.add_argument("--layers", nargs="+", default=None)
    ap.add_argument("--H", type=int, default=8, help="B epoch length (memory 2H vectors); offline rounds")
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=6.0)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--V", type=int, default=32)
    ap.add_argument("--perturb", choices=["beta", "arc"], default="beta", help="C smoothing")
    ap.add_argument("--alpha-min", type=float, default=0.2, help="C: EMA step")
    ap.add_argument("--offline-tokens", type=int, default=512)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-b", action="store_true")
    ap.add_argument("--no-c", action="store_true")
    ap.add_argument("--max-calls", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    T = args.tokens or (4096 if args.dataset == "flame" else 2048)
    layers = args.layers or (["layer_02", "layer_06", "layer_10", "layer_12", "layer_14", "layer_18"]
                             if args.dataset == "flame" else ["3", "13", "33", "60"])
    OUT.mkdir(parents=True, exist_ok=True)
    s = Setup(args.dataset, args.gpus, args.threads)
    stream = ir.stream("deepseek-r1", "context") if args.dataset == "isca" else None
    for layer in layers:
        name = f"{args.dataset}_{layer}_G{args.gpus}_T{T}{args.tag}"
        path = OUT / f"{name}.json"
        if path.exists():
            continue
        t0 = time.monotonic()
        rows = run_layer(s, layer, T, args, stream, lambda msg, name=name: print(f"[{name}] {msg}", flush=True))
        params = {k: getattr(args, k) for k in ("H", "eps", "beta", "sigma", "V", "alpha_min", "offline_tokens", "perturb")}
        path.write_text(json.dumps({"dataset": args.dataset, "layer": layer, "G": args.gpus, "T": T,
                                    "params": params, "rows": rows}, indent=1))
        print(f"[{name}] done in {time.monotonic() - t0:.0f}s", flush=True)
    print("BC_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
