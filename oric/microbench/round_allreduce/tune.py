#!/usr/bin/env python3
"""Tune the free step parameters of both RA variants on a held-out seed.

Analytical only (maximum directed-link load), never on evaluation seeds:
uses seed 0x0badf00d, the V5.5 training seed. Writes results/tuning.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ra_core as rc  # noqa: E402

TUNE_SEED = 0x0BADF00D


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--etas", type=float, nargs="+", default=[0.05, 0.2, 0.5, 1.0])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results/tuning.json")
    args = ap.parse_args()

    quiet = lambda *a, **k: None  # noqa: E731
    report = {"seed": TUNE_SEED, "tokens": args.tokens, "top_k": args.top_k, "sizes": {}}
    for size in args.sizes:
        case = rc.Case(size, args.top_k, args.tokens, TUNE_SEED)
        adj = rc.load_topology(size)
        links = rc.LinkIndex.build(adj)
        picks = rc.sample_expert_picks(case)
        dests = rc.destination_sets(case, picks)
        entry = {"ra_v55": {}, "ra_steiner": {}}
        for eta in args.etas:
            records, _ = rc.run_ra_v55(case, adj, picks, args.rounds, eta, log=quiet)
            maxima = [r.max_load for r in records]
            best_so_far = [int(x) for x in np.minimum.accumulate(maxima)]
            entry["ra_v55"][str(eta)] = {"round_max": maxima, "best_so_far": best_so_far}
            print(f"size={size} RA-V5.5 eta={eta}: rounds {maxima} -> best {best_so_far[-1]}",
                  flush=True)
        rng = np.random.default_rng(TUNE_SEED ^ 0x5A3)
        u = {s: rng.random(args.tokens) for s in range(size)}
        for eps, sigma in itertools.product(args.eps, args.sigmas):
            records, per_round = rc.run_ra_steiner(case, adj, dests, args.rounds, eps,
                                                   log=quiet, sigma=sigma)
            realized, fractional = [], []
            for allreduces in range(args.rounds + 1):
                trees = rc.steiner_final_trees(case, per_round, allreduces, u)
                realized.append(int(rc.tree_link_loads(trees, links).max()))
                fractional.append(rc.fractional_max_load(per_round, allreduces, links))
            key = f"eps={eps},sigma={sigma}"
            entry["ra_steiner"][key] = {"round_max": [r.max_load for r in records],
                                        "realized": realized, "fractional": fractional}
            print(f"size={size} RA-Steiner {key}: rounds {[r.max_load for r in records]} "
                  f"realized {realized}", flush=True)
        report["sizes"][str(size)] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=float))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
