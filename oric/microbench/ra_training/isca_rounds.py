#!/usr/bin/env python3
"""MoX on DeepSeek-R1 serving traces (ISCA'26 dataset, core12345/MoE_expert_selection_trace).

Streams (fetch_isca.py): `prefill` (prompt tokens only) and `context` (each query's prompt followed by
its generated tokens, a proxy for re-prefilling a multi-turn conversation). Queries are shuffled (fixed
seed), concatenated and cut into chunks of T tokens per GPU, as in the batching report; G consecutive
chunks form one batch. Experts are placed randomly and evenly across GPUs (fixed seed), as in the MoX
paper. Topologies: the 64- and 128-node random 8-regular expanders.

  --control   for every MoE layer, one batch: MoX (uniform-prior weights) on the real per-token routing
              vs the MoX-paper methodology (each token's experts drawn independently from its source
              GPU's expert counts).
  --rounds    for selected layers, rounds across consecutive batches: MoX with fixed uniform-prior
              weights vs weights updated after every batch (MoX's update), plus 4 in-call RA-V5.5 rounds.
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
from v55c import V55C  # noqa: E402

DATA = HERE / "data" / "isca"
OUT = HERE / "results" / "isca"
E, K = 256, 8
LO, HI = math.log(0.1), math.log(10.0)


class Net:
    def __init__(self, G: int, threads: int, placement_seed: int = 0x51ACE):
        self.G, self.epg = G, E // G
        self.topo = ae.load_topology(f"expander{G}", 8)
        self.arcs = self.topo.links.links
        self.us = np.array([u for u, _ in self.arcs])
        self.vs = np.array([v for _, v in self.arcs])
        self.planner = V55C(self.topo.adjacency, G, threads)
        # Random even placement: expert e sits on GPU slot[e] // epg.
        self.slot = np.random.default_rng(placement_seed).permutation(E).astype(np.int32)

    def place(self, picks: np.ndarray) -> np.ndarray:
        return self.slot[picks.astype(np.int64)]

    def cost_matrix(self, logc):
        M = np.ones((self.G, self.G))
        M[self.us, self.vs] = np.exp(logc)
        return M

    def mox_loads(self, placed, logc):
        edges, counts = self.planner.route(placed, self.epg, self.cost_matrix(logc))
        return self.planner.loads(edges, counts)[self.us, self.vs].astype(np.float64)

    def floor(self, placed) -> float:
        G, T = placed.shape[0], placed.shape[1]
        oh = np.zeros((G, T, G), dtype=bool)
        oh[np.arange(G)[:, None, None], np.arange(T)[None, :, None], placed // self.epg] = True
        oh[np.arange(G), :, np.arange(G)] = False
        incoming = oh.sum(axis=(0, 1)).astype(np.float64)
        cap_in = np.zeros(G)
        np.add.at(cap_in, self.topo.heads, self.topo.capvec)
        return float((incoming / cap_in).max())


def mox_update(logc, load, lr):
    logc = logc + lr * (load / load.mean() - 1.0)
    return np.clip(logc - logc.mean(), LO, HI)


def uniform_prior(net: Net, T: int = 1000, iters: int = 30, lr: float = 0.05, seed: int = 0x0BADF00D):
    """MoX's offline trainer recipe (1 Monte Carlo sample of T tokens/rank from a uniform prior)."""
    cache = OUT / f"prior_G{net.G}_K{K}_E{E}.json"
    if cache.exists():
        return np.array(json.loads(cache.read_text())["logc"])
    rng = np.random.default_rng(seed)
    picks = np.argsort(rng.random((net.G, T, E)), axis=2)[:, :, :K].astype(np.int32)
    logc, best = np.zeros(len(net.arcs)), None
    for it in range(iters + 1):
        L = net.mox_loads(picks, logc)  # uniform prior: placement irrelevant
        key = (float(L.max()), float(L.max() / L.mean()))
        if best is None or key < best[0]:
            best = (key, logc.copy(), it)
        if it == iters:
            break
        logc = mox_update(logc, L, lr)
    OUT.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"logc": best[1].tolist(), "best_iteration": best[2]}))
    return best[1]


def stream(model: str, kind: str, seed: int = 0xD5EE4):
    """Token stream (tokens, layers, K) in shuffled query order, plus the MoE layer ids."""
    meta = json.loads((DATA / model / "meta.json").read_text())
    pre = np.load(DATA / model / "prefill.npy", mmap_mode="r")
    dec = np.load(DATA / model / "decode.npy", mmap_mode="r") if kind == "context" else None
    order = np.random.default_rng(seed).permutation(len(meta["queries"]))
    parts = []
    for i in order:
        q = meta["queries"][i]
        parts.append(pre[q["start"]:q["start"] + q["tokens"]])
        if dec is not None:
            parts.append(dec[q["decode_start"]:q["decode_start"] + q["decode_tokens"]])
    return np.concatenate(parts, axis=0), meta["moe_layers"]


def batches(tokens: np.ndarray, layer_idx: int, G: int, T: int):
    n = len(tokens) // (G * T)
    for b in range(n):
        yield b, np.ascontiguousarray(tokens[b * G * T:(b + 1) * G * T, layer_idx, :]).astype(np.int32).reshape(G, T, K)


def resample(picks: np.ndarray, rng) -> np.ndarray:
    G, T, _ = picks.shape
    out = np.empty_like(picks)
    for s in range(G):
        p = np.bincount(picks[s].ravel(), minlength=E).astype(np.float64)
        p /= p.sum()
        scores = np.log(p + 1e-30)[None, :] - np.log(-np.log(rng.uniform(1e-30, 1.0, size=(T, E))))
        out[s] = np.argpartition(-scores, K - 1, axis=1)[:, :K]
    return out


def lift(placed: np.ndarray, epg: int, G: int) -> float:
    D = np.zeros((placed.shape[0] * placed.shape[1], G), dtype=bool)
    gp = (placed // epg).reshape(-1, K)
    D[np.arange(len(gp))[:, None], gp] = True
    pv = D.mean(axis=0)
    co = (D.T.astype(np.float64) @ D.astype(np.float64)) / np.maximum(D.sum(axis=0)[:, None], 1)
    np.fill_diagonal(co, 0)
    return float((co / np.maximum(pv[None, :], 1e-12)).max())


def incall(net, placed, logc, rounds=4, eta=1.0):
    best = math.inf
    for _ in range(rounds):
        L = net.mox_loads(placed, logc)
        best = min(best, float(L.max()))
        logc = mox_update(logc, L, eta)
    return best


def control(model, kind, G, T, threads, log):
    net = Net(G, threads)
    prior = uniform_prior(net)
    tokens, layers = stream(model, kind)
    rng = np.random.default_rng(0x5EED)
    rows = []
    for li, layer in enumerate(layers):
        _, picks = next(batches(tokens, li, G, T))
        real = net.place(picks)
        synth = resample(real, rng).astype(np.int32)
        r = {"layer": layer}
        for name, p in (("real", real), ("resampled", synth)):
            L = net.mox_loads(p, prior)
            r[name] = {"max": float(L.max()), "mean": float(L.mean()), "floor": net.floor(p), "lift": lift(p, net.epg, G)}
        rows.append(r)
        log(f"layer {layer}: MoX max/mean real {r['real']['max'] / r['real']['mean']:.2f} vs resampled "
            f"{r['resampled']['max'] / r['resampled']['mean']:.2f}; lift {r['real']['lift']:.1f}x vs "
            f"{r['resampled']['lift']:.1f}x")
    return rows


def rounds(model, kind, G, T, layers_sel, etas, threads, log):
    net = Net(G, threads)
    prior = uniform_prior(net)
    tokens, layers = stream(model, kind)
    out = {}
    for layer in layers_sel:
        li = layers.index(layer)
        logc = {eta: prior.copy() for eta in etas}
        rows = []
        for b, picks in batches(tokens, li, G, T):
            placed = net.place(picks)
            row = {"batch": b, "floor": net.floor(placed)}
            L = net.mox_loads(placed, prior)
            row["static_max"], row["mean"] = float(L.max()), float(L.mean())
            first = logc[etas[0]].copy()
            for eta in etas:
                L = net.mox_loads(placed, logc[eta])
                row[f"round_{eta}_max"] = float(L.max())
                logc[eta] = mox_update(logc[eta], L, eta)
            row["incall4_static_max"] = incall(net, placed, prior.copy())
            row["incall4_round_max"] = incall(net, placed, first)
            rows.append(row)
            log(f"layer {layer} batch {b}: static/mean {row['static_max'] / row['mean']:.2f} "
                + " ".join(f"eta{e} {row[f'round_{e}_max'] / row['static_max']:.3f}" for e in etas)
                + f" in-call {row['incall4_static_max'] / row['static_max']:.3f}")
        out[str(layer)] = rows
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="deepseek-r1")
    ap.add_argument("--stream", choices=["prefill", "context"], default="context")
    ap.add_argument("--gpus", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--rounds", action="store_true")
    ap.add_argument("--layers", type=int, nargs="*", default=[3, 13, 23, 33, 43, 60])
    ap.add_argument("--etas", type=float, nargs="+", default=[0.05, 0.25, 1.0])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for G in args.gpus:
        tag = f"{args.model}_{args.stream}_G{G}_T{args.tokens}"
        log = lambda m, tag=tag: print(f"[{tag}] {m}", flush=True)  # noqa: E731
        if args.control:
            path = OUT / f"control_{tag}.json"
            if not path.exists():
                t0 = time.monotonic()
                path.write_text(json.dumps(control(args.model, args.stream, G, args.tokens, args.threads, log), indent=1))
                log(f"control done in {time.monotonic() - t0:.0f}s")
        if args.rounds:
            path = OUT / f"rounds_{tag}.json"
            if not path.exists():
                t0 = time.monotonic()
                res = rounds(args.model, args.stream, G, args.tokens, args.layers, args.etas, args.threads, log)
                path.write_text(json.dumps({"etas": args.etas, "layers": res}, indent=1))
                log(f"rounds done in {time.monotonic() - t0:.0f}s")
    print("ISCA_DONE", flush=True)


if __name__ == "__main__":
    main()
