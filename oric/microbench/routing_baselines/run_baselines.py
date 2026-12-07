#!/usr/bin/env python3
"""Analytical comparison of routing baselines, V5.5, RA-V5.5 and RA-Steiner.

For expanders and BoardFly the V5.5 / RA-V5.5 / RA-Steiner results and lower
bounds of the round-allreduce study are reused (same graphs, same tokens);
only the path-based baselines are computed. On the other topologies everything
is computed here (V5.5 and RA-V5.5 only where the V5.5 tree builder applies).

Output: results/<topology>_K<k>_T<T>_seed<seed>.json (resumable per section).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import baselines as bl
import topologies as tp

ae, rc = tp.ae, tp.rc
HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
RA_RESULTS = tp.RA / "results/analytic"
KS = (1, 2, 4, 8, 16)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0xDEADBEEF)
    ap.add_argument("--rounds", type=int, default=32)
    ap.add_argument("--v55-rounds", type=int, default=16)
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--lb-every", type=int, default=1)
    ap.add_argument("--skip-lp", action="store_true")
    ap.add_argument("--lp-time-limit", type=float, default=900.0)
    ap.add_argument("--lp-ks", type=int, nargs="*", default=list(KS), help="path counts for the LPs")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these sections")
    ap.add_argument("--tag", default="", help="suffix of the output file (tuning runs)")
    args = ap.parse_args()

    name = f"{args.topology}_K{args.top_k}_T{args.tokens}_seed{args.seed:08x}{args.tag}"
    out_path = OUT / f"{name}.json"
    payload = json.loads(out_path.read_text()) if out_path.exists() else {}

    def log(msg):
        print(f"[{name}] {msg}", flush=True)

    def save():
        OUT.mkdir(parents=True, exist_ok=True)
        current = json.loads(out_path.read_text()) if out_path.exists() else {}
        current.update(payload)
        out_path.write_text(json.dumps(current, indent=1))

    def want(section):
        return (args.only is None or section in args.only) and section not in payload

    t0 = time.monotonic()
    topo = tp.load(args.topology, args.top_k)
    fam = tp.family(args.topology)
    case = rc.Case(topo.n, args.top_k, args.tokens, args.seed)
    picks = tp.sample_picks(topo, case)
    req = ae.Requests.build(rc.destination_sets(case, picks))
    dest_copies = int(req.kcount.sum())
    lo, hi = tp.degree_stats(topo)
    payload["case"] = {"topology": args.topology, "family": fam, "label": topo.label, "n": topo.n,
                       "links": len(topo.links), "degree": [lo, hi], "diameter": topo.diameter,
                       "tokens": args.tokens, "top_k": args.top_k, "seed": args.seed,
                       "requests": len(req), "dest_copies": dest_copies,
                       "terminals_mean": float(req.kcount.mean())}
    payload["floor"] = ae.floor_bound(topo, req)
    log(f"{len(req)} tokens, {dest_copies} destination copies, floor {payload['floor']:.2f}")

    # Results of the round-allreduce study for the same case, if any.
    ra_name = f"{args.topology}_file_K{args.top_k}_T{args.tokens}_seed{args.seed:08x}.json"
    ra_path = RA_RESULTS / ra_name
    if ra_path.exists():
        prior = json.loads(ra_path.read_text())
        assert abs(prior["floor"] - payload["floor"]) < 1e-9, "token sample differs from the RA study"
        for key in ("ra_v55", "steiner_kmb", "steiner_exact"):
            if key in prior and key not in payload:
                payload[key] = prior[key]
        payload["reused_from"] = str(ra_path.relative_to(tp.RA.parents[2]))
        log(f"reused {sorted(k for k in ('ra_v55', 'steiner_kmb', 'steiner_exact') if k in prior)}")
    save()

    table = None
    rng_seed = args.seed ^ 0xB45E

    def get_table():
        nonlocal table
        if table is None:
            t = time.monotonic()
            table = bl.PathTable(topo, K=max(KS), seed=0x5EED)
            log(f"path table K={max(KS)} built in {time.monotonic() - t:.1f}s")
        return table

    if want("baselines"):
        res = {}
        t = time.monotonic()
        res["min_hop"] = bl.summarise(topo, bl.min_hop(topo, req), dest_copies)
        log(f"min-hop {res['min_hop']['max_rel']:.1f} ({time.monotonic() - t:.1f}s)")
        tab = get_table()
        for K in KS:
            for mc in (False, True):
                rng = np.random.default_rng(rng_seed + K)
                key = f"ksp{K}_{'mcast' if mc else 'ucast'}"
                res[key] = bl.summarise(topo, bl.ksp(topo, req, tab, K, rng, mc), dest_copies)
            log(f"KSP-{K}: unicast {res[f'ksp{K}_ucast']['max_rel']:.1f}, "
                f"multicast {res[f'ksp{K}_mcast']['max_rel']:.1f}")
        res["valiant"] = bl.summarise(topo, bl.valiant(topo, req, tab, np.random.default_rng(rng_seed + 101)),
                                      dest_copies)
        loads, frac_min = bl.ugal_local(topo, req, tab, np.random.default_rng(rng_seed + 102))
        res["ugal"] = bl.summarise(topo, loads, dest_copies)
        res["ugal"]["minimal_fraction"] = frac_min
        log(f"Valiant {res['valiant']['max_rel']:.1f}, UGAL-L {res['ugal']['max_rel']:.1f} "
            f"({100 * frac_min:.0f}% minimal)")
        payload["baselines"] = res
        save()

    lp_missing = any(str(K) not in payload.get("static_lp", {}) for K in args.lp_ks)
    if (args.only is None or "static_lp" in args.only) and lp_missing and not args.skip_lp:
        tab = get_table()
        train_case = rc.Case(topo.n, args.top_k, 4 * args.tokens, 0x0BADF00D)
        train_req = ae.Requests.build(rc.destination_sets(train_case, tp.sample_picks(topo, train_case)))
        expected = {k: v / 4.0 for k, v in bl.pair_demand(train_req).items()}
        realised_demand = bl.pair_demand(req)
        lp_entry = payload.get("static_lp", {})
        for K in args.lp_ks:
            if str(K) in lp_entry:
                continue
            entry = {}
            sol = bl.solve_static_lp(topo, tab, expected, K=K, time_limit=args.lp_time_limit)
            if sol is not None:
                loads = bl.static_lp_routing(topo, req, tab, sol["split"],
                                             np.random.default_rng(rng_seed + 103 + K), K=K)
                entry["routing"] = bl.summarise(topo, loads, dest_copies)
                entry["expected_lambda"] = sol["lambda"]
                entry["seconds"] = sol["seconds"]
                entry["variables"] = sol["variables"]
            realised = bl.solve_static_lp(topo, tab, realised_demand, K=K, time_limit=args.lp_time_limit)
            if realised is not None:
                entry["realised_lambda"] = realised["lambda"]
                entry["realised_seconds"] = realised["seconds"]
            lp_entry[str(K)] = entry
            payload["static_lp"] = lp_entry
            save()
            log(f"LP K={K}: static routing {entry.get('routing', {}).get('max_rel', float('nan')):.1f}, "
                f"per-call optimum {entry.get('realised_lambda', float('nan')):.1f} "
                f"({entry.get('seconds', float('nan')):.0f}s + {entry.get('realised_seconds', float('nan')):.0f}s)")
        payload["static_lp"] = lp_entry
        save()

    exact = ae.ExactSteiner(topo.n, topo.tails, topo.heads, threads=args.threads)
    cps = ae.checkpoints_upto(args.rounds)
    if fam in tp.V55_FAMILIES and want("ra_v55"):
        payload["ra_v55"] = {"eta": args.eta, "rows": ae.run_ra_v55(topo, case, picks, args.v55_rounds,
                                                                      args.eta, log)}
        save()
    if want("steiner_exact"):
        payload["steiner_exact"] = {"eps": 0.5, "sigma": 0.0, "rows": ae.run_ra_steiner(
            topo, req, args.rounds, 0.5, 0.0, "exact", args.seed, cps, args.lb_every, exact, log)}
        save()
    if want("steiner_kmb"):
        payload["steiner_kmb"] = {"eps": 1.0, "sigma": 0.25, "rows": ae.run_ra_steiner(
            topo, req, args.rounds, 1.0, 0.25, "kmb", args.seed, cps, 0, exact, log)}
        save()
    log(f"done in {time.monotonic() - t0:.0f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
