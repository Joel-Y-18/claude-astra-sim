#!/usr/bin/env python3
"""RA-Steiner with rounds across training iterations (FLAME-MoE traces), exact oracle.

RA-Steiner's guarantee is for the time-averaged routing. With new tokens every iteration, a token
cannot sample from its own history, so we play the time-averaged *price* strategy instead: keep the
last H price vectors; each token draws one (hash of source, token, iteration) and takes its exact
min-price tree under it. Prices follow MWU on the cumulative relative loads of the realised routing
(eta = eps / W, W the running maximum load), optionally discounted (C <- gamma C + L) so the
exponent stays bounded and old routing is forgotten. Variants: mix (H=16) and cur (H=1, current prices only).
Same batch sequence as train_rounds.py, so results join with the MoX runs by (ckpt, batch).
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
import train_rounds as tr  # noqa: E402


def run(model, layer, G, T, batches, H_list, eps, threads, log, gamma=1.0):
    net = tr.Net(G, threads)
    m = len(net.arcs)
    state = {H: {"cum": np.zeros(m), "W": 1.0, "hist": []} for H in H_list}
    rows = []
    it = 0
    for c in tr.CKPTS[model]:
        ids = np.load(tr.DATA / model / f"iter_{c:04d}" / f"{layer}_rg0.npy")
        for b in range(batches):
            t0 = time.monotonic()
            picks = ids[b * G * T:(b + 1) * G * T].astype(np.int32).reshape(G, T, tr.K)
            req = tr.requests(picks, net.epg)
            src = np.asarray(req.sources, dtype=np.int64)
            tok = np.asarray(req.tokens, dtype=np.int64)
            row = {"ckpt": c, "batch": b}
            for H in H_list:
                s = state[H]
                logits = eps * s["cum"] / s["W"]
                p = np.exp(logits - logits.max())
                s["hist"] = (s["hist"] + [p / p.sum()])[-H:]
                n = len(s["hist"])
                pick = (7919 * src + tok + 131 * it) % n
                loads = np.zeros(m)
                for j in range(n):
                    idx = np.flatnonzero(pick == j)
                    if idx.size == 0:
                        continue
                    arcs, narcs, _ = net.exact.solve(s["hist"][j], req.roots[idx],
                                                     packed=(req.kcount[idx], req.packed[idx]))
                    valid = np.arange(arcs.shape[1])[None, :] < narcs[:, None]
                    loads += np.bincount(arcs[valid], minlength=m)
                row[f"rs_H{H}_max"], row[f"rs_H{H}_copies"] = float(loads.max()), float(loads.sum())
                s["cum"] = gamma * s["cum"] + loads
                s["W"] = max(s["W"], float(loads.max()))
            row["seconds"] = time.monotonic() - t0
            rows.append(row)
            it += 1
            log(f"{c:>5}/{b} " + " ".join(f"H{H} max {row[f'rs_H{H}_max']:.0f}" for H in H_list)
                + f" ({row['seconds']:.1f}s)")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="flame-moe-1.7b")
    ap.add_argument("--layers", nargs="+", default=["layer_02", "layer_06", "layer_10", "layer_12", "layer_14", "layer_18"])
    ap.add_argument("--gpus", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--H", type=int, nargs="+", default=[16, 1])
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=1.0, help="discount on cumulative loads (1 = plain MWU)")
    ap.add_argument("--out", default="ra_across", help="results subdirectory")
    args = ap.parse_args()
    out = tr.OUT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for G in args.gpus:
        for layer in args.layers:
            name = f"{args.model}_{layer}_G{G}_T{args.tokens}"
            path = out / f"{name}.json"
            if path.exists():
                continue
            t0 = time.monotonic()
            rows = run(args.model, layer, G, args.tokens, args.batches, args.H, args.eps, args.threads,
                       lambda msg, name=name: print(f"[{name}] {msg}", flush=True), gamma=args.gamma)
            path.write_text(json.dumps({"model": args.model, "layer": layer, "G": G, "H": args.H,
                                        "eps": args.eps, "gamma": args.gamma, "rows": rows}, indent=1))
            print(f"[{name}] done in {time.monotonic() - t0:.0f}s", flush=True)
    print("RA_ACROSS_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
