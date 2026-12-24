#!/usr/bin/env python3
"""Control: real per-token FLAME routing vs the MoX-paper methodology (each token's experts drawn
independently from its source GPU's recorded expert counts, Gumbel top-k without replacement)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_rounds as tr  # noqa: E402


def resample(picks: np.ndarray, rng) -> np.ndarray:
    G, T, K = picks.shape
    out = np.empty_like(picks)
    for s in range(G):
        p = np.bincount(picks[s].ravel(), minlength=tr.E).astype(np.float64)
        p /= p.sum()
        scores = np.log(p + 1e-30)[None, :] - np.log(-np.log(rng.uniform(1e-30, 1.0, size=(T, tr.E))))
        out[s] = np.argpartition(-scores, K - 1, axis=1)[:, :K]
    return out


def top_pair_lift(picks: np.ndarray, epg: int) -> float:
    """Largest P(v | u) / P(v) over GPU pairs (how strongly destinations are co-selected)."""
    G = picks.shape[0]
    D = np.zeros((picks.shape[0] * picks.shape[1], G), dtype=bool)
    gpus = (picks // epg).reshape(-1, picks.shape[2])
    D[np.arange(len(gpus))[:, None], gpus] = True
    pv = D.mean(axis=0)
    co = (D.T.astype(np.float64) @ D.astype(np.float64)) / D.sum(axis=0)[:, None]
    np.fill_diagonal(co, 0)
    return float((co / pv[None, :]).max())


def main():
    rng = np.random.default_rng(0x5EED)
    rows = []
    for G in (32, 64):
        net = tr.Net(G, 2)
        prior = tr.uniform_prior(net)
        for layer in ("layer_02", "layer_10", "layer_18"):
            ids = np.load(tr.DATA / "flame-moe-1.7b" / "iter_11029" / f"{layer}_rg0.npy")
            real = ids[3 * G * 4096:4 * G * 4096].astype(np.int32).reshape(G, 4096, tr.K)
            synth = resample(real, rng).astype(np.int32)
            r = {"G": G, "layer": layer}
            for name, picks in (("real", real), ("resampled", synth)):
                L = net.mox_loads(picks, prior)
                r[name] = {"max": float(L.max()), "mean": float(L.mean()), "floor": tr.floor_fast(net, picks),
                           "lift": top_pair_lift(picks, net.epg)}
            rows.append(r)
            a, b = r["real"], r["resampled"]
            print(f"G={G} {layer}: MoX max/mean real {a['max'] / a['mean']:.2f} vs resampled {b['max'] / b['mean']:.2f}"
                  f" | max/floor {a['max'] / a['floor']:.2f} vs {b['max'] / b['floor']:.2f}"
                  f" | top co-selection lift {a['lift']:.1f}x vs {b['lift']:.1f}x", flush=True)
    (tr.OUT / "control_resampled.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
