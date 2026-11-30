#!/usr/bin/env python3
"""Planner-only evaluation: maximum link load over N rounds (no ASTRA-sim).

For one case (topology, traffic, top-k, tokens per rank, seed) it runs

  RA-V5.5            V5.5 trees with the online cost update; the routing used
                     after N all-reduces is the best of rounds 1..N.
  RA-Steiner (KMB)   multiplicative weights with the symmetrised KMB oracle
                     (ra_core.SteinerOracle), as in the ASTRA-sim study.
  RA-Steiner (exact) the same algorithm with the exact Dreyfus-Wagner oracle
                     (steiner_exact.c); not meant to run online, it shows what
                     the price-coordination algorithm can reach.

and computes certified lower bounds on the optimal (fractional, hence also
integral) maximum relative link load:

  floor    max_v in_v / (capacity into v)       (copies addressed to v must enter v)
  LP dual  sum_i min_T p(T)/cap  for a price vector p >= 0 with sum p = 1
           (weak LP duality; exact best responses at the MWU prices and at
           their running average)

All loads are relative to link capacity (cables per board pair on BoardFly,
1 on the expanders).  Results go to results/analytic/<case>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ra_core as rc  # noqa: E402
from steiner_exact import ExactSteiner  # noqa: E402

gen = rc.gen
Edge = Tuple[int, int]
OUT = HERE / "results/analytic"
TOPO_DIR = OUT / "topologies"
DIST = rc.REPO / "tlos+baton/mlsynth/distribution_files"


# ---------------------------------------------------------------------------
# Topologies
# ---------------------------------------------------------------------------


@dataclass
class Topology:
    name: str
    label: str
    n: int
    adjacency: Dict[int, Set[int]]
    cap: Dict[Edge, float]            # per directed link
    v55_costs: Optional[Dict[Edge, float]]
    traffic_file: Path
    cost_clamp: Tuple[float, float]

    def __post_init__(self):
        self.links = rc.LinkIndex.build(self.adjacency)
        self.capvec = np.array([self.cap[e] for e in self.links.links], dtype=np.float64)
        self.tails = np.array([u for u, _ in self.links.links], dtype=np.int32)
        self.heads = np.array([v for _, v in self.links.links], dtype=np.int32)

    @property
    def diameter(self) -> int:
        best = 0
        for s in range(self.n):
            dist = {s: 0}
            frontier = [s]
            while frontier:
                nxt = []
                for u in frontier:
                    for v in self.adjacency[u]:
                        if v not in dist:
                            dist[v] = dist[u] + 1
                            nxt.append(v)
                frontier = nxt
            best = max(best, max(dist.values()))
        return best


def _uniform_cap(adjacency) -> Dict[Edge, float]:
    return {(u, v): 1.0 for u in adjacency for v in adjacency[u]}


def _v55_weights(tag: str, top_k: int) -> Optional[Dict[Edge, float]]:
    path = rc.WEIGHTS_DIR / f"baton_v5_5_{tag}_K{top_k}_uniform_mc1_T1000_seed0badf00d.json"
    return gen.load_link_costs(str(path)) if path.exists() else None


def _random_regular(n: int, d: int, seed: int) -> Dict[int, Set[int]]:
    import networkx as nx
    TOPO_DIR.mkdir(parents=True, exist_ok=True)
    path = TOPO_DIR / f"expander_{n}n_{d}d_seed{seed}.json"
    if path.exists():
        edges = json.loads(path.read_text())["edges"]
    else:
        for attempt in range(100):
            g = nx.random_regular_graph(d, n, seed=seed + attempt)
            if nx.is_connected(g):
                break
        edges = sorted([min(u, v), max(u, v)] for u, v in g.edges())
        path.write_text(json.dumps({"n": n, "degree": d, "seed": seed + attempt,
                                    "generator": "networkx.random_regular_graph",
                                    "edges": edges}))
    adjacency = {v: set() for v in range(n)}
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
    return adjacency


def load_topology(name: str, top_k: int) -> Topology:
    if name in ("expander16", "expander32"):
        n = int(name[len("expander"):])
        adj = rc.load_topology(n)
        return Topology(name, f"{n}-node expander (degree 8)", n, adj, _uniform_cap(adj),
                        _v55_weights(f"{n}d8", top_k), rc.DISTRIBUTION[n], (0.1, 10.0))
    if name == "expander64":
        routes = rc.GENERALIZED / ("generated/optimized_64n_8d_swaps50000_seed20260626/"
                                   "optimized_64n_8d_swaps50000_seed20260626_routes.json")
        adj = gen.load_adjacency(str(routes), 64)
        return Topology(name, "64-node expander (degree 8)", 64, adj, _uniform_cap(adj),
                        _v55_weights("64d8", top_k),
                        DIST / "traffic_matrix_256experts_per_iteration.json", (0.1, 10.0))
    if name == "expander128":
        adj = _random_regular(128, 8, 20261130)
        return Topology(name, "128-node random 8-regular graph", 128, adj, _uniform_cap(adj),
                        None, DIST / "traffic_matrix_256experts_per_iteration.json", (0.1, 10.0))
    if name == "boardfly256":
        path = rc.REPO / "oric/microbench/boardfly/generated/boardfly_256b_32g_seedb04df17.json"
        payload = json.loads(path.read_text())
        n = int(payload["metadata"]["board_count"])
        adj = {v: set() for v in range(n)}
        cap: Dict[Edge, float] = {}
        for e in payload["edges"]:
            u, v, mult = int(e["u"]), int(e["v"]), float(e["multiplicity"])
            adj[u].add(v)
            adj[v].add(u)
            cap[(u, v)] = cap[(v, u)] = mult
        weights = rc.REPO / f"oric/microbench/boardfly/results/dispatch_5k/k{top_k}/weights/weighted_tree_k{top_k}.json"
        costs = None
        if weights.exists():
            raw = json.loads(weights.read_text())["link_costs"]
            costs = {tuple(int(x) for x in k.split("->")): float(c) for k, c in raw.items()}
        return Topology(name, "BoardFly, 256 boards in 32 groups", n, adj, cap, costs,
                        DIST / "traffic_matrix_256experts_per_iteration.json", (0.05, 20.0))
    raise SystemExit(f"unknown topology {name}")


# ---------------------------------------------------------------------------
# Workload
# ---------------------------------------------------------------------------


def sample_picks(topo: Topology, case: rc.Case) -> np.ndarray:
    """ra_core.sample_expert_picks with the generator's tile extrapolation."""
    rng = np.random.default_rng(case.seed)
    external = None
    if case.traffic == "file":
        external = gen.load_external_matrix(str(topo.traffic_file), case.num_experts,
                                            allow_expert_extrapolation=True)
        if external is None:
            raise SystemExit(f"traffic file did not load: {topo.traffic_file}")
    permutation = rng.permutation(case.num_experts) if external is not None else None
    picks = np.empty((case.ep_size, case.tokens_per_rank, case.top_k), dtype=np.int64)
    for source in range(case.ep_size):
        probs = gen._per_source_distribution(source, case.ep_size, case.num_experts, case.traffic,
                                             rng, external, permutation, 1e6, True)
        gumbel = -np.log(-np.log(rng.uniform(low=1e-30, high=1.0,
                                             size=(case.tokens_per_rank, case.num_experts))))
        scores = np.log(probs + 1e-30)[None, :] + gumbel
        picks[source] = np.argpartition(-scores, case.top_k - 1, axis=1)[:, :case.top_k]
    return picks


@dataclass
class Requests:
    roots: np.ndarray          # [R]
    sources: List[int]         # per request
    tokens: List[int]
    dests: List[Tuple[int, ...]]
    kcount: np.ndarray
    packed: np.ndarray

    @classmethod
    def build(cls, dests_by_source) -> "Requests":
        roots, sources, tokens, dests = [], [], [], []
        for s, rows in enumerate(dests_by_source):
            for t, d in enumerate(rows):
                if d:
                    roots.append(s)
                    sources.append(s)
                    tokens.append(t)
                    dests.append(d)
        kcount = np.array([len(d) for d in dests], dtype=np.int32)
        packed = np.zeros((len(dests), max(1, int(kcount.max()))), dtype=np.int32)
        for i, d in enumerate(dests):
            packed[i, :len(d)] = d
        return cls(np.array(roots, dtype=np.int32), sources, tokens, dests, kcount, packed)

    def __len__(self):
        return len(self.dests)


def floor_bound(topo: Topology, req: Requests) -> float:
    incoming = np.zeros(topo.n)
    for d in req.dests:
        for v in d:
            incoming[v] += 1
    cap_in = np.zeros(topo.n)
    np.add.at(cap_in, topo.heads, topo.capvec)
    return float((incoming / cap_in).max())


# ---------------------------------------------------------------------------
# Tree storage: flat arc arrays per round
# ---------------------------------------------------------------------------


class RoundTrees:
    def __init__(self, flat: np.ndarray, counts: np.ndarray):
        self.flat = flat.astype(np.int32)
        self.counts = counts.astype(np.int32)
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)]).astype(np.int64)

    @classmethod
    def from_matrix(cls, arcs: np.ndarray, narcs: np.ndarray) -> "RoundTrees":
        mask = np.arange(arcs.shape[1])[None, :] < narcs[:, None]
        return cls(arcs[mask], narcs)

    def loads(self, m: int) -> np.ndarray:
        return np.bincount(self.flat, minlength=m).astype(np.float64)

    def subset_loads(self, sel: np.ndarray, m: int) -> np.ndarray:
        if sel.size == 0:
            return np.zeros(m)
        lens = self.counts[sel].astype(np.int64)
        starts = self.offsets[sel]
        total = int(lens.sum())
        within = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
        return np.bincount(self.flat[np.repeat(starts, lens) + within], minlength=m).astype(np.float64)


def sampled_loads(history: List[RoundTrees], upto: int, uniform: np.ndarray, m: int) -> np.ndarray:
    """Every request samples one of rounds 0..upto uniformly (coupled draws)."""
    rounds = upto + 1
    choice = np.minimum((uniform * rounds).astype(np.int64), rounds - 1)
    total = np.zeros(m)
    for r in range(rounds):
        total += history[r].subset_loads(np.flatnonzero(choice == r), m)
    return total


# ---------------------------------------------------------------------------
# Algorithms
# ---------------------------------------------------------------------------


def run_ra_v55(topo: Topology, case: rc.Case, picks: np.ndarray, rounds: int, eta: float, log):
    links, cap = topo.links, topo.capvec
    costs = dict(topo.v55_costs) if topo.v55_costs else {e: 1.0 / topo.cap[e] for e in links.links}
    weights = cap / cap.sum()
    lo, hi = math.log(topo.cost_clamp[0]), math.log(topo.cost_clamp[1])
    rows = []
    for r in range(1, rounds + 1):
        t0 = time.monotonic()
        result = rc.route_v55(case, topo.adjacency, picks, costs)
        loads = rc.tree_link_loads(result.token_tree_edges, links).astype(np.float64)
        rel = loads / cap
        rows.append({"round": r, "max_rel": float(rel.max()), "copies": float(loads.sum()),
                     "seconds": time.monotonic() - t0})
        log(f"    RA-V5.5 round {r}: max={rel.max():.2f} ({rows[-1]['seconds']:.1f}s)")
        # V5.5 trainer update on this call's per-cable loads, centred with capacity weights.
        average = loads.sum() / cap.sum()
        logc = np.array([math.log(costs[e]) for e in links.links]) + eta * (rel / average - 1.0)
        logc -= float(np.dot(weights, logc))
        costs = {e: math.exp(min(hi, max(lo, c))) for e, c in zip(links.links, logc)}
        del result
    best = np.minimum.accumulate([row["max_rel"] for row in rows])
    for row, b in zip(rows, best):
        row["best_rel"] = float(b)
    return rows


def _variant_of(req: Requests, variants: int) -> np.ndarray:
    return np.array([(7919 * s + t) % variants for s, t in zip(req.sources, req.tokens)])


def run_ra_steiner(topo: Topology, req: Requests, rounds: int, eps: float, sigma: float,
                   oracle: str, seed: int, checkpoints: Sequence[int], lb_every: int,
                   exact: ExactSteiner, log, variants: int = 16, lb_rounds: Sequence[int] = ()):
    links, cap, m = topo.links, topo.capvec, len(topo.links)
    rng = np.random.default_rng(seed ^ 0x57E1E5)
    uniform = np.random.default_rng(seed ^ 0x5A3913).random(len(req))
    var_of = _variant_of(req, variants)
    groups = [np.flatnonzero(var_of == j) for j in range(variants)]
    cumulative = np.zeros(m)
    price_sum = np.zeros(m)
    width = 1.0
    history: List[RoundTrees] = []
    rows = []

    def lower_bound(p: np.ndarray) -> float:
        p = p / p.sum()
        _, _, cost = exact.solve(p / cap, req.roots, packed=(req.kcount, req.packed))
        return float(cost.sum())

    for r in range(rounds + 1):
        t0 = time.monotonic()
        eta = eps / width
        logits = eta * cumulative
        p = np.exp(logits - logits.max())
        p /= p.sum()
        price_sum += p
        w = p / cap
        if oracle == "exact":
            flat_parts, counts = [None] * len(req), np.zeros(len(req), dtype=np.int32)
            arcs_all = None
            for j, idx in enumerate(groups):
                if idx.size == 0:
                    continue
                noise = np.exp(sigma * rng.standard_normal(m)) if sigma > 0 else 1.0
                wj = w * noise * (1.0 + 1e-9 * rng.random(m))
                arcs, narcs, _ = exact.solve(wj, req.roots[idx], packed=(req.kcount[idx], req.packed[idx]))
                if arcs_all is None:
                    arcs_all = np.full((len(req), arcs.shape[1]), -1, dtype=np.int32)
                arcs_all[idx] = arcs
                counts[idx] = narcs
            trees = RoundTrees.from_matrix(arcs_all, counts)
        else:
            orc = rc.SteinerOracle(topo.n, links, w, rng, variants, sigma)
            flat, counts = [], np.zeros(len(req), dtype=np.int32)
            index = links.index
            for i in range(len(req)):
                tree = orc.tree(req.sources[i], req.dests[i], req.tokens[i])
                counts[i] = len(tree)
                flat.extend(index[e] for e in tree)
            trees = RoundTrees(np.array(flat, dtype=np.int32), counts)
        loads = trees.loads(m)
        rel = loads / cap
        history.append(trees)
        row = {"round": r, "max_rel": float(rel.max()), "copies": float(loads.sum()),
               "seconds": time.monotonic() - t0}
        if exact is not None and ((lb_every and (r % lb_every == 0 or r in checkpoints)) or r in lb_rounds):
            row["lb_price"] = lower_bound(p)
        if r in checkpoints:
            avg = np.zeros(m)
            for h in history:
                avg += h.loads(m)
            avg /= len(history)
            row["avg_max_rel"] = float((avg / cap).max())
            row["sampled_max_rel"] = float((sampled_loads(history, r, uniform, m) / cap).max())
            if exact is not None and (lb_every or r in lb_rounds):
                row["lb_avgprice"] = lower_bound(price_sum.copy())
        rows.append(row)
        extra = "".join(f" {k}={row[k]:.2f}" for k in ("avg_max_rel", "sampled_max_rel", "lb_price", "lb_avgprice") if k in row)
        log(f"    RA-Steiner/{oracle} round {r}: max={rel.max():.2f}{extra} ({row['seconds']:.1f}s)")
        if r < rounds:
            cumulative += rel
            width = max(width, float(rel.max()))
    return rows


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def checkpoints_upto(rounds: int) -> List[int]:
    cps = {0, rounds}
    r = 1
    while r <= rounds:
        cps.add(r)
        r *= 2
    for extra in (3, 6, 12, 24, 48):
        if extra <= rounds:
            cps.add(extra)
    return sorted(cps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0xDEADBEEF)
    ap.add_argument("--traffic", default="file", choices=["file", "uniform"])
    ap.add_argument("--rounds", type=int, default=64, help="max all-reduces for RA-Steiner")
    ap.add_argument("--v55-rounds", type=int, default=16)
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--exact-eps", type=float, default=None)
    ap.add_argument("--exact-sigma", type=float, default=None)
    ap.add_argument("--lb-every", type=int, default=1)
    ap.add_argument("--lb-rounds", type=int, nargs="*", default=[],
                    help="rounds at which the fast-oracle run also computes exact LP dual bounds")
    ap.add_argument("--algorithms", nargs="*", default=["v55", "kmb", "exact"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    topo = load_topology(args.topology, args.top_k)
    case = rc.Case(topo.n, args.top_k, args.tokens, args.seed, traffic=args.traffic)
    name = f"{args.topology}_{args.traffic}_K{args.top_k}_T{args.tokens}_seed{args.seed:08x}{args.tag}"
    out_path = OUT / f"{name}.json"
    payload = json.loads(out_path.read_text()) if out_path.exists() else {}

    def log(msg):
        print(f"[{name}] {msg}", flush=True)

    t0 = time.monotonic()
    picks = sample_picks(topo, case)
    req = Requests.build(rc.destination_sets(case, picks))
    exact = ExactSteiner(topo.n, topo.tails, topo.heads, threads=args.threads)
    payload.update({
        "case": {"topology": args.topology, "label": topo.label, "n": topo.n,
                 "links": len(topo.links), "diameter": topo.diameter, "tokens": args.tokens,
                 "top_k": args.top_k, "seed": args.seed, "traffic": args.traffic,
                 "requests": len(req), "terminals_mean": float(req.kcount.mean()),
                 "v55_costs": "trained" if topo.v55_costs else "uniform"},
        "floor": floor_bound(topo, req),
    })
    log(f"{len(req)} requests, mean {req.kcount.mean():.2f} destinations, floor {payload['floor']:.2f}, "
        f"diameter {payload['case']['diameter']} ({time.monotonic() - t0:.1f}s)")
    cps = checkpoints_upto(args.rounds)

    def save():
        # Merge with what other processes may have written to the same case meanwhile
        # (they run different algorithms; this process's keys win).
        OUT.mkdir(parents=True, exist_ok=True)
        current = json.loads(out_path.read_text()) if out_path.exists() else {}
        current.update(payload)
        out_path.write_text(json.dumps(current, indent=1))

    if "v55" in args.algorithms and "ra_v55" not in payload:
        payload["ra_v55"] = {"eta": args.eta, "rows": run_ra_v55(topo, case, picks, args.v55_rounds, args.eta, log)}
        save()
    if "exact" in args.algorithms and "steiner_exact" not in payload:
        eps = args.exact_eps if args.exact_eps is not None else args.eps
        sigma = args.exact_sigma if args.exact_sigma is not None else args.sigma
        payload["steiner_exact"] = {"eps": eps, "sigma": sigma, "rows": run_ra_steiner(
            topo, req, args.rounds, eps, sigma, "exact", args.seed, cps, args.lb_every, exact, log)}
        save()
    if "kmb" in args.algorithms and "steiner_kmb" not in payload:
        payload["steiner_kmb"] = {"eps": args.eps, "sigma": args.sigma, "rows": run_ra_steiner(
            topo, req, args.rounds, args.eps, args.sigma, "kmb", args.seed, cps, 0, exact, log,
            lb_rounds=args.lb_rounds)}
        save()
    save()
    log(f"done in {time.monotonic() - t0:.0f}s -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
