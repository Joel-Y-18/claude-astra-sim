#!/usr/bin/env python3
"""Prototype: a parallel, load-responsive MoX ("excess-proportional migration").

Every round, after an all-reduce of the per-arc loads, each token independently
re-parents tree edges that sit on overloaded arcs (probability beta*(l_a - tau)/l_a)
to an in-tree in-neighbour of the same child, chosen with probability proportional
to the headroom (tau - l_b)+ of the new arc. tau = mean + alpha*(max - mean).
Re-parenting keeps the copy count (no extra bandwidth tax); with --tax a token may
also detour through one new relay (+1 copy) when no tax-free move has headroom.
Round 1 is either V5.5 (canonical, sequential counters) or a fully parallel
randomised tax-first builder weighted by MoX's offline weights. See
oric/microbench/routing_baselines/design.md, section 10.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "round_allreduce"))
import analytic_eval as ae  # noqa: E402
import ra_core as rc  # noqa: E402

OUT = HERE / "results"


def saved_reference(topology: str, tokens: int, seed: int):
    """Certified lower bound and RA-V5.5 rows from the round-allreduce analytic study."""
    path = ae.OUT / f"{topology}_file_K8_T{tokens}_seed{seed:08x}.json"
    if not path.exists():
        return None, None
    d = json.loads(path.read_text())
    lb = d["floor"]
    for key in ("steiner_exact", "steiner_kmb"):
        for row in d.get(key, {}).get("rows", []):
            for k in ("lb_price", "lb_avgprice"):
                if k in row:
                    lb = max(lb, row[k])
    return lb, d.get("ra_v55", {}).get("rows")


class Forest:
    """One parent map (child -> parent) per token."""

    def __init__(self, topo, tokens):
        self.topo = topo
        self.idx = topo.links.index
        self.cap = topo.capvec
        self.roots = [r for r, _ in tokens]
        self.dests = [d for _, d in tokens]
        self.parent: list[dict] = []

    def loads(self) -> np.ndarray:
        load = np.zeros(len(self.cap))
        idx = self.idx
        for par in self.parent:
            for v, u in par.items():
                load[idx[(u, v)]] += 1
        return load

    def check(self):
        for root, dests, par in zip(self.roots, self.dests, self.parent):
            for d in dests:
                v, hops = d, 0
                while v != root:
                    v = par[v]
                    hops += 1
                    assert hops <= len(par) + 1, "cycle"


def _subtree(par: dict, v) -> set:
    out = {v}
    for x in par:
        y = x
        while y in par:
            if y == v:
                out.add(x)
                break
            y = par[y]
    return out


def _prune(par: dict, dests) -> None:
    while True:
        has_child = set(par.values())
        dead = [x for x in par if x not in has_child and x not in dests]
        if not dead:
            return
        for x in dead:
            del par[x]


PHI = 0.6180339887498949
PLASTIC = 0.7548776662466927


class LowDiscrepancy:
    """u(i, k) = frac(i*phi + k*plastic): token i's k-th decision. Fully parallel (a pure
    function of the token index), yet consecutive tokens of a source split evenly."""

    def __init__(self, salt: float = 0.0):
        self.salt = salt
        self.i = 0
        self.k = 0

    def token(self, i: int) -> None:
        self.i, self.k = i, 0

    def random(self) -> float:
        self.k += 1
        return (self.i * PHI + self.k * PLASTIC + self.salt) % 1.0


class Iid:
    def __init__(self, rng: random.Random):
        self.rng = rng

    def token(self, i: int) -> None:
        pass

    def random(self) -> float:
        return self.rng.random()


def _pick(rng, items, weights):
    total = sum(weights)
    if total <= 0:
        return None
    r = rng.random() * total
    for item, w in zip(items, weights):
        r -= w
        if r <= 0:
            return item
    return items[-1]


def migrate(forest: Forest, rel: np.ndarray, alpha: float, beta: float,
            rng: random.Random, tax: bool) -> dict:
    """One parallel migration round against the loads `rel` of the previous round."""
    cap, idx, adj = forest.cap, forest.idx, forest.topo.adjacency
    mean, peak = float(rel.mean()), float(rel.max())
    tau = mean + alpha * (peak - mean)
    pmove = np.clip(beta * (rel - tau) / np.maximum(rel, 1e-12), 0.0, 1.0)
    head = np.maximum(tau - rel, 0.0) * cap
    moved = detours = 0
    for i, par in enumerate(forest.parent):
        changed = False
        rng.token(i)
        for v, u in list(par.items()):
            a = idx[(u, v)]
            if pmove[a] <= 0.0 or rng.random() >= pmove[a]:
                continue
            nodes = set(par) | {forest.roots[i]}
            sub = _subtree(par, v)
            cands = [w for w in adj[v] if w in nodes and w not in sub and w != u]
            w = _pick(rng, cands, [head[idx[(x, v)]] for x in cands])
            if w is not None:
                par[v] = w
                moved += 1
                changed = True
                continue
            if tax:
                pairs = [(w, x) for x in adj[v] if x not in nodes
                         for w in adj[x] if w in nodes and w not in sub]
                pair = _pick(rng, pairs, [min(head[idx[(w, x)]], head[idx[(x, v)]]) for w, x in pairs])
                if pair is not None:
                    w, x = pair
                    par[x] = w
                    par[v] = x
                    detours += 1
                    changed = True
        if changed:
            _prune(par, forest.dests[i])
    return {"tau": tau, "moved": moved, "detours": detours}


def build_tree(adj, root, dests, weight, rng) -> dict:
    """Tax-first greedy tree; parents drawn with probability proportional to weight(arc)."""
    if True:
        par, nodes, rem = {}, {root}, set(dests)
        while rem:
            ready = sorted(d for d in rem if any(x in nodes for x in adj[d]))
            if ready:
                # One destination at a time (as V5.5), so later ones can hang off earlier
                # destinations; visit the one with the fewest in-tree parents first.
                fewest = min(sum(1 for x in adj[d] if x in nodes) for d in ready)
                ready = [d for d in ready if sum(1 for x in adj[d] if x in nodes) == fewest]
                d = ready[min(int(rng.random() * len(ready)), len(ready) - 1)]
                cands = [x for x in adj[d] if x in nodes]
                par[d] = _pick(rng, cands, [weight((x, d)) for x in cands])
                nodes.add(d)
                rem.discard(d)
                continue
            frontier = sorted({x for n in nodes for x in adj[n]} - nodes)
            score = {x: len(adj[x] & rem) for x in frontier}
            best = max(score.values())
            relays = [x for x in frontier if score[x] == best]
            x = relays[min(int(rng.random() * len(relays)), len(relays) - 1)]
            cands = [w for w in adj[x] if w in nodes]
            par[x] = _pick(rng, cands, [weight((w, x)) for w in cands])
            nodes.add(x)
        return par


def build_random(forest: Forest, costs: dict, rng) -> None:
    """Fully parallel round 1: tax-first greedy, parents weighted by MoX's 1/cost."""
    adj = forest.topo.adjacency
    for i, (root, dests) in enumerate(zip(forest.roots, forest.dests)):
        rng.token(i)
        forest.parent.append(build_tree(adj, root, dests, lambda e: 1.0 / costs[e], rng))


def replan(forest: Forest, rel: np.ndarray, alpha: float, beta: float, rng) -> dict:
    """Parallel round: a token touching an overloaded arc is re-planned with probability
    beta*max_a (l_a - tau)/l_a; the new tree prefers arcs with headroom (tau - l_b)+."""
    idx, adj = forest.idx, forest.topo.adjacency
    mean, peak = float(rel.mean()), float(rel.max())
    tau = mean + alpha * (peak - mean)
    pmove = np.clip(beta * (rel - tau) / np.maximum(rel, 1e-12), 0.0, 1.0)
    head = np.maximum(tau - rel, 0.0) * forest.cap + 1e-3
    weight = lambda e: head[idx[e]]  # noqa: E731
    moved = 0
    for i, par in enumerate(forest.parent):
        q = max((pmove[idx[(u, v)]] for v, u in par.items()), default=0.0)
        rng.token(i)
        if q <= 0.0 or rng.random() >= q:
            continue
        forest.parent[i] = build_tree(adj, forest.roots[i], forest.dests[i], weight, rng)
        moved += 1
    return {"tau": tau, "moved": moved, "detours": 0}


def cost_update(topo, costs: dict, rel: np.ndarray, load: np.ndarray, eta: float) -> dict:
    """RA-V5.5's capacity-aware V5.5 trainer update (analytic_eval.run_ra_v55)."""
    import math
    cap = topo.capvec
    weights = cap / cap.sum()
    lo, hi = math.log(topo.cost_clamp[0]), math.log(topo.cost_clamp[1])
    average = load.sum() / cap.sum()
    logc = np.array([math.log(costs[e]) for e in topo.links.links]) + eta * (rel / average - 1.0)
    logc -= float(np.dot(weights, logc))
    return {e: math.exp(min(hi, max(lo, c))) for e, c in zip(topo.links.links, logc)}


def adopt(forest: Forest, rel: np.ndarray, alpha: float, beta: float, rng, candidate) -> dict:
    """Token i switches to its V5.5 re-plan with probability beta*max_a (l_a - tau)/l_a."""
    idx = forest.idx
    mean, peak = float(rel.mean()), float(rel.max())
    tau = mean + alpha * (peak - mean)
    pmove = np.clip(beta * (rel - tau) / np.maximum(rel, 1e-12), 0.0, 1.0)
    moved = 0
    for i, par in enumerate(forest.parent):
        q = 1.0 if alpha < 0 else max((pmove[idx[(u, v)]] for v, u in par.items()), default=0.0)
        rng.token(i)
        if q > 0.0 and rng.random() < q:
            forest.parent[i] = candidate[i]
            moved += 1
    return {"tau": tau, "moved": moved, "detours": 0}


def setup(topology: str, tokens: int, seed: int):
    topo = ae.load_topology(topology, 8)
    case = rc.Case(topo.n, 8, tokens, seed, traffic="file")
    picks = ae.sample_picks(topo, case)
    dsets = rc.destination_sets(case, picks)
    toks = [(s, frozenset(d)) for s in range(topo.n) for d in dsets[s] if d]
    keys = [(s, t) for s in range(topo.n) for t, d in enumerate(dsets[s]) if d]
    costs = dict(topo.v55_costs) if topo.v55_costs else {e: 1.0 / topo.cap[e] for e in topo.links.links}
    return topo, case, picks, toks, keys, costs


def run(topology: str, tokens: int, seed: int, rounds: int, grid, inits, tax: bool, log,
        sampler: str = "ld", mode: str = "replan", eta: float = 1.0):
    topo, case, picks, toks, keys, costs = setup(topology, tokens, seed)
    t0 = time.monotonic()
    v55 = rc.route_v55(case, topo.adjacency, picks, costs).token_tree_edges
    log(f"V5.5 round 1 in {time.monotonic() - t0:.1f}s, {len(toks)} tokens")
    results = {}
    for init in inits:
        for alpha, beta in grid:
            rng = LowDiscrepancy() if sampler == "ld" else Iid(random.Random(seed ^ 0x316))
            forest = Forest(topo, toks)
            if init == "v55":
                forest.parent = [{v: u for u, v in v55[s][t]} for s, t in keys]
            else:
                build_random(forest, costs, rng)
            rows = []
            ccost = dict(costs)
            for r in range(1, rounds + 1):
                load = forest.loads()
                rel = load / topo.capvec
                row = {"round": r, "max_rel": float(rel.max()), "copies": float(load.sum())}
                if r < rounds:
                    if isinstance(rng, LowDiscrepancy):
                        rng.salt = (r * 0.41421356237309515) % 1.0  # fresh points every round
                    if mode == "adopt":
                        ccost = cost_update(topo, ccost, rel, load, eta)
                        new = rc.route_v55(case, topo.adjacency, picks, ccost).token_tree_edges
                        cand = [{v: u for u, v in new[s][t]} for s, t in keys]
                        row.update(adopt(forest, rel, alpha, beta, rng, cand))
                    elif mode == "replan":
                        row.update(replan(forest, rel, alpha, beta, rng))
                    else:
                        row.update(migrate(forest, rel, alpha, beta, rng, tax))
                rows.append(row)
            forest.check()
            best = np.minimum.accumulate([row["max_rel"] for row in rows])
            for row, b in zip(rows, best):
                row["best_rel"] = float(b)
            key = f"{init}_{mode}{'_eta' + str(eta) if mode == 'adopt' else ''}_{sampler}_a{alpha}_b{beta}{'_tax' if tax else ''}"
            results[key] = rows
            log(f"{key}: max " + " ".join(f"{row['max_rel']:.0f}" for row in rows)
                + " | copies " + " ".join(f"{row['copies']:.0f}" for row in rows[:1]))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0xDEADBEEF)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.5])
    ap.add_argument("--beta", type=float, nargs="+", default=[1.0])
    ap.add_argument("--init", nargs="+", default=["v55", "random"])
    ap.add_argument("--tax", action="store_true")
    ap.add_argument("--sampler", choices=["ld", "iid"], default="ld")
    ap.add_argument("--mode", choices=["replan", "edge", "adopt"], default="replan")
    ap.add_argument("--eta", type=float, default=1.0, help="V5.5 cost step in adopt mode")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    name = f"{args.topology}_T{args.tokens}_seed{args.seed:08x}{args.tag}"

    def log(msg):
        print(f"[{name}] {msg}", flush=True)

    grid = [(a, b) for a in args.alpha for b in args.beta]
    res = run(args.topology, args.tokens, args.seed, args.rounds, grid, args.init, args.tax, log,
              args.sampler, args.mode, args.eta)
    lb, ra = saved_reference(args.topology, args.tokens, args.seed)
    payload = {"lb": lb, "ra_v55": ra, "variants": res}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.setdefault("variants", {}).update(res)
    old.update({"lb": lb, "ra_v55": ra})
    path.write_text(json.dumps(old, indent=1))
    if lb:
        log(f"gap to certified bound {lb:.1f}, best-so-far after R all-reduces (R=1..{args.rounds}):")
        if ra:
            log("  RA-V5.5    " + " ".join(f"{row['best_rel'] / lb:.3f}" for row in ra[:args.rounds]))
        for key, rows in res.items():
            log(f"  {key:30s}" + " ".join(f"{row['best_rel'] / lb:.3f}" for row in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
