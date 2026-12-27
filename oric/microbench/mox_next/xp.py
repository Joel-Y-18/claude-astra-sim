#!/usr/bin/env python3
"""Run across-call methods on one instance and print/save per-call busiest-link loads.

  xp.py --inst flame:layer_10 --G 64 --methods mox moxu1 B:oracle=greedy B:oracle=exact
  xp.py --inst isca:deepseek-r1:3 --G 64 --T 2048 --methods mox moxu0.25 B:oracle=greedy
  xp.py --inst uniform:E=256:K=8 --G 64 --T 1024 --calls 24 --methods ...

Method specs: mox | moxu<eta> | <Class>:key=value:... where Class is any method class registered in
REGISTRY (see below); `oracle=greedy|exact|<name in ORACLES>`. Output: results/<tag>.json (merged).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import lab
import methods as M

HERE = Path(__file__).resolve().parent
ORACLES = {"greedy": lambda g, th: lab.Greedy(g, th), "tm": lambda g, th: lab.Greedy(g, th), "spt": lambda g, th: lab.Greedy(g, th, mode=1),
           "lg": lambda g, th: lab.Greedy(g, th, mode=2), "tmp": lambda g, th: lab.Greedy(g, th, mode=0, polish=1),
           "lgp": lambda g, th: lab.Greedy(g, th, mode=2, polish=1),
           "sf": lambda g, th: lab.Greedy(g, th, mode=2, polish=1, safe_first=1.3),
           "sfn": lambda g, th: lab.Greedy(g, th, mode=2, polish=0, safe_first=1.3),
           "lgh": lambda g, th: lab.Greedy(g, th, mode=2, polish=0, gamma=0.5),
           "hl": lambda g, th: lab.Hop(g, th), "hl0": lambda g, th: lab.Hop(g, th, theta=-1.0),
           "hlh": lambda g, th: lab.Hop(g, th, gamma=0.5),
           "exact": lambda g, th: lab.Exact(g, th)}
REGISTRY = {"B": M.Pool, "Q": M.Quantal, "T": M.Trained, "W": M.Waves, "G": M.GWaves}


def parse_value(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def make_instance(spec, G, T, args):
    parts = spec.split(":")
    kind, kw = parts[0], dict(p.split("=") for p in parts[1:] if "=" in p)
    pos = [p for p in parts[1:] if "=" not in p]
    kw = {k: parse_value(v) for k, v in kw.items()}
    if kind == "flame":
        return lab.Flame(pos[0], G, T or 4096, **kw)
    if kind == "isca":
        return lab.Isca(pos[0], int(pos[1]), G, T or 2048, **kw)
    if kind == "uniform":
        return lab.Uniform(G, kw.get("E", 4 * G), kw.get("K", 8), T or 1024, args.calls or 24)
    raise SystemExit(f"unknown instance {spec}")


def make_graph(name, G):
    """Any name topos.load knows (expander*, exp64d16, hgx<n>, rr<n>d<d>, boardfly256, dragonfly114, ...)."""
    import topos
    return topos.load(name or f"expander{G}")


def make_methods(specs, g, inst, threads):
    mox = prior = None
    out = []
    for spec in specs:
        parts = spec.split(":")
        head, kw = parts[0], {k: parse_value(v) for k, v in (p.split("=") for p in parts[1:])}
        label = kw.pop("name", spec.replace("oracle=", "").replace(":", "-"))
        if head.startswith("mox"):
            if mox is None:
                mox = lab.MoX(g, threads)
                prior = mox.prior(inst.E, inst.K, inst.slot)
            out.append(M.MoXFixed(g, mox, prior, "mox") if head == "mox"
                       else M.MoXUpdated(g, mox, prior, float(head[4:]), head))
        else:
            if head == "MW":     # MoX-T with in-call waves: hop-lookahead planner, 32 sample-split rounds
                head = "W"
                for k_, v_ in (("train", "hl"), ("plan", "hl"), ("R", 32), ("split", 1)):
                    kw.setdefault(k_, v_)
            if head == "MG":     # MoX-T with in-call all-reduce waves
                head = "G"
                for k_, v_ in (("train", "sfn"), ("plan", "sfn"), ("R", 32), ("split", 1)):
                    kw.setdefault(k_, v_)
            if head == "MT":     # MoX-T defaults: safe-first lookahead greedy, 32 sample-split rounds
                head = "T"
                for k_, v_ in (("train", "sfn"), ("plan", "sfn"), ("R", 32), ("split", 1)):
                    kw.setdefault(k_, v_)
                label = spec.replace(":", "-") if "name=" not in spec else label
            if head == "Q":      # Q:beta=8:theta=0.3:polish=1:gamma=1 -> soft-min lookahead greedy
                kw["oracle"] = lab.Greedy(g, threads, mode=2, polish=int(kw.pop("polish", 1)),
                                          safe_first=1.0 + float(kw.pop("theta", 0.3)) if kw.get("theta", 0.3) >= 0 else 0.0,
                                          beta=float(kw.pop("beta", 8.0)), gamma=float(kw.pop("gamma", 1.0)))
                kw.pop("theta", None)
            for key in ("oracle", "deploy", "train", "plan"):
                if key in kw:
                    nm = str(kw[key])
                    if nm.startswith("sft"):      # sft<theta>: safe-first tolerance
                        kw[key] = lab.Greedy(g, threads, mode=2, safe_first=1.0 + float(nm[3:]))
                    elif nm.startswith("sfg"):    # sfg<gamma>: weight of the lookahead gain
                        kw[key] = lab.Greedy(g, threads, mode=2, safe_first=1.3, gamma=float(nm[3:]))
                    elif nm.startswith("sfq"):      # sfq<delta>: safe-first lookahead greedy, prices rounded to e^delta
                        kw[key] = lab.Greedy(g, threads, mode=2, safe_first=1.3, quant=float(nm[3:]))
                    elif nm.startswith("sfb"):      # sfb<beta>: safe-first lookahead greedy with soft-min step choice
                        kw[key] = lab.Greedy(g, threads, mode=2, safe_first=1.3, beta=float(nm[3:]))
                    else:
                        kw[key] = ORACLES[nm](g, threads)
            out.append(REGISTRY[head](g=g, inst=inst, name=label, **kw))
    return out


def run(inst, g, meths, calls=0, lb_exact=None, log=lambda s: print(s, flush=True)):
    rows = []
    for t, (label, gp) in enumerate(inst):
        if calls and t >= calls:
            break
        b = lab.Batch(gp)
        row = {"call": t, "label": label, "floor": b.floor(g), "R": b.R}
        for m in meths:
            t0 = time.monotonic()
            row.update(m.step(b, t))
            row[f"{m.name}_sec"] = time.monotonic() - t0
        rows.append(row)
        f = row["floor"]
        log(f"call {t:3d} {label:>8s} floor {f:6.0f} | " + "  ".join(f"{m.name} {row[m.name + '_max'] / f:.3f}" for m in meths))
    return rows


def summarise(rows, names, skip=0):
    """Median ratio to the in-degree floor per method, over calls >= skip."""
    out = {}
    for n in names:
        r = [row[f"{n}_max"] / row["floor"] for row in rows[skip:]]
        out[n] = float(np.median(r)) if r else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inst", required=True)
    ap.add_argument("--G", type=int, required=True)
    ap.add_argument("--T", type=int, default=0)
    ap.add_argument("--graph", default="")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--calls", type=int, default=0)
    ap.add_argument("--threads", type=int, default=lab.THREADS)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    g = make_graph(a.graph, a.G)
    inst = make_instance(a.inst, a.G, a.T, a)
    meths = make_methods(a.methods, g, inst, a.threads)
    t0 = time.monotonic()
    rows = run(inst, g, meths, a.calls)
    names = [m.name for m in meths]
    half = len(rows) // 2
    print(f"-- {inst.tag} on {g.name}: median load / floor, all calls | second half ({time.monotonic() - t0:.0f}s)")
    s_all, s_late = summarise(rows, names), summarise(rows, names, half)
    for n in names:
        print(f"   {n:28s} {s_all[n]:.3f} | {s_late[n]:.3f}")
    if not a.no_save:
        out = HERE / "results" / f"{inst.tag}_{g.name}{a.tag}.json"
        out.parent.mkdir(exist_ok=True)
        old = json.loads(out.read_text()) if out.exists() else {"rows": []}
        merged = {r["call"]: r for r in old["rows"]}
        for r in rows:
            merged.setdefault(r["call"], {}).update(r)
        out.write_text(json.dumps({"inst": inst.tag, "graph": g.name, "rows": [merged[k] for k in sorted(merged)]}, indent=1))


if __name__ == "__main__":
    main()
