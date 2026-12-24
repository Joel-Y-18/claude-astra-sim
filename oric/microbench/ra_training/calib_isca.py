#!/usr/bin/env python3
"""How far is MoX above the optimal max link load on DeepSeek-R1 (ISCA'26 traces)?

For one batch per layer (same batches as isca_rounds.py --rounds), a dedicated exact-oracle MWU run
(RA-Steiner, eps 0.5, no noise) brackets the LP optimum: the best dual bound (prices at checkpoints and
their average, plus the in-degree floor) is a certified lower bound; the time-averaged fractional
routing's max load is an upper bound on the LP optimum. Compared with MoX (fixed uniform-prior weights,
the across-batch eta=0.25 result read from the rounds file, and 4 in-call rounds).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import isca_rounds as ir  # noqa: E402
import train_rounds as tr  # noqa: E402
from steiner_exact import ExactSteiner  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="deepseek-r1")
    ap.add_argument("--stream", default="context")
    ap.add_argument("--gpus", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--layers", type=int, nargs="+", default=[3, 33, 60])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=48)
    ap.add_argument("--lb-every", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    G, T = args.gpus, args.tokens
    out_path = ir.OUT / f"calib_{args.model}_{args.stream}_G{G}_T{T}.json"
    done = json.loads(out_path.read_text()) if out_path.exists() else {}
    rounds_path = ir.OUT / f"rounds_{args.model}_{args.stream}_G{G}_T{T}.json"
    rounds_rows = json.loads(rounds_path.read_text())["layers"] if rounds_path.exists() else {}
    net = ir.Net(G, args.threads)
    exact = ExactSteiner(G, net.topo.tails, net.topo.heads, threads=args.threads)
    prior = ir.uniform_prior(net)
    tokens, layers = ir.stream(args.model, args.stream)
    for layer in args.layers:
        if str(layer) in done:
            continue
        t0 = time.monotonic()
        picks = next(p for b, p in ir.batches(tokens, layers.index(layer), G, T) if b == args.batch)
        placed = net.place(picks)
        req = tr.requests(placed, net.epg)
        rows = tr.ae.run_ra_steiner(net.topo, req, args.rounds, 0.5, 0.0, "exact", 0xC0FFEE, [args.rounds],
                                    args.lb_every, exact,
                                    lambda m, layer=layer: print(f"[G{G} layer {layer}] {m}", flush=True))
        lb = max([tr.ae.floor_bound(net.topo, req)] + [r[k] for r in rows for k in ("lb_price", "lb_avgprice") if k in r])
        res = {"layer": layer, "batch": args.batch, "rounds": args.rounds, "floor": tr.ae.floor_bound(net.topo, req),
               "lb": float(lb), "frac_ub": float(rows[-1]["avg_max_rel"]),
               "mox_fixed": float(net.mox_loads(placed, prior).max()),
               "mox_incall4": float(ir.incall(net, placed, prior.copy())), "seconds": time.monotonic() - t0}
        rr = [r for r in rounds_rows.get(str(layer), []) if r["batch"] == args.batch]
        if rr:
            res["mox_across_0.25"] = rr[0]["round_0.25_max"]
            assert abs(rr[0]["static_max"] - res["mox_fixed"]) < 1e-6, "batch mismatch with the rounds run"
        done[str(layer)] = res
        out_path.write_text(json.dumps(done, indent=1))
        print(f"[G{G} layer {layer}] optimum in [{res['lb']:.0f}, {res['frac_ub']:.0f}] (floor {res['floor']:.0f}); "
              f"MoX fixed {res['mox_fixed']:.0f} = {res['mox_fixed'] / res['frac_ub']:.2f}-{res['mox_fixed'] / res['lb']:.2f}x optimum; "
              f"in-call {res['mox_incall4'] / res['frac_ub']:.2f}-{res['mox_incall4'] / res['lb']:.2f}x "
              f"({res['seconds']:.0f}s)", flush=True)
    print("CALIB_ISCA_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
