#!/usr/bin/env python3
"""Summarise a results file: median busiest-link load per phase, relative to the in-degree floor,
to a lower bound taken from a reference file (--ref, the committed B/C study: LB = max(floor, dual)),
or to another method (--vs).   summ.py results/x.json [--ref ../ra_training/results/bc/y.json] [--only a b]"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("file")
ap.add_argument("--ref")
ap.add_argument("--vs")
ap.add_argument("--only", nargs="*")
ap.add_argument("--phases", type=int, nargs="*", default=None, help="phase boundaries (call indices)")
a = ap.parse_args()
rows = json.load(open(a.file))["rows"]
ref = {r["call"]: r for r in json.load(open(a.ref))["rows"]} if a.ref else {}
names = [n for n in sorted({k[:-4] for r in rows for k in r if k.endswith("_max") and not k.endswith("_br_max")})
         if not a.only or n in a.only]
n = len(rows)
bounds = a.phases or sorted({0, min(8, n), min(24, n), n})
has_lb = bool(ref) or any("lb_dual" in r for r in rows)
print(f"{a.file.split('/')[-1]}: {n} calls; median of load / " + (a.vs or ("LB" if has_lb else "floor")))
print(f"  {'method':22s}" + "".join(f"{f'calls {lo}-{hi - 1}':>14s}" for lo, hi in zip(bounds[:-1], bounds[1:])) + f"{'all':>10s}")
for nm in names:
    cells = []
    for lo, hi in list(zip(bounds[:-1], bounds[1:])) + [(0, n)]:
        v = []
        for r in rows[lo:hi]:
            if f"{nm}_max" not in r:
                continue
            den = r[f"{a.vs}_max"] if a.vs else max(r["floor"], ref[r["call"]]["lb_dual"]) if r["call"] in ref \
                else max(r["floor"], r.get("lb_dual", 0.0))
            v.append(r[f"{nm}_max"] / den)
        cells.append(f"{np.median(v):.3f}" if v else "-")
    print(f"  {nm:22s}" + "".join(f"{c:>14s}" for c in cells[:-1]) + f"{cells[-1]:>10s}")
