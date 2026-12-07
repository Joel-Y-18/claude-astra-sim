#!/usr/bin/env python3
"""Path-based routing baselines for MoE dispatch (analytical, per token).

Every baseline sends ONE copy of a token to every destination rank (not one
per destination expert; the source's own rank needs no copy). Loads are
counted per directed link (arc), relative to the arc's capacity.

  min-hop        the repository's unicast baseline (``regular_generalized``):
                 round-robin over all equal-length shortest paths of the pair,
                 interleaved by first hop (ECMP-like)
  KSP-K          static k-shortest paths: every ordered pair keeps a table of
                 its K shortest loopless paths (by hop count, equal-length paths
                 in random order); every copy uses a uniformly random path of
                 the table (Jellyfish-style k-shortest-path spreading)
  KSP-K mcast    the same random path choices, but shared links are used once:
                 the union of the token's paths, reduced to a tree from the source
  Valiant        via a uniformly random intermediate rank (shortest paths to and
                 from it, loops removed)
  UGAL-L         per copy, the minimal path or a Valiant path, whichever has the
                 smaller (source-local first-link counter x hops), as in UGAL
                 with local information
  static-LP      the load-optimal static split of every pair's traffic over its
                 K=16 paths for the EXPECTED traffic matrix (estimated from a
                 separate sample), then sampled per copy; the same LP on the
                 call's realised traffic is reported as the K-path unicast optimum
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import topologies as tp

gen = tp.gen


# ---------------------------------------------------------------------------
# Path tables
# ---------------------------------------------------------------------------


def all_pairs_hops(topo) -> np.ndarray:
    n = topo.n
    dist = np.full((n, n), 10 ** 6, dtype=np.int64)
    for s in range(n):
        dist[s, s] = 0
        frontier = [s]
        while frontier:
            nxt = []
            for u in frontier:
                for v in topo.adjacency[u]:
                    if dist[s, v] > dist[s, u] + 1:
                        dist[s, v] = dist[s, u] + 1
                        nxt.append(v)
            frontier = nxt
    return dist


class PathTable:
    """Up to K shortest loopless paths per ordered pair, by hop count.

    Paths of each length are enumerated in random neighbour order (capped at
    ``cap`` per length) and shuffled, so ties are broken randomly; longer
    lengths are added until K paths exist or ``slack`` extra hops are used.
    """

    def __init__(self, topo, K: int = 16, seed: int = 0x5EED, slack: int = 2, cap: int = 256):
        self.topo, self.K = topo, K
        self.dist = all_pairs_hops(topo)
        rng = np.random.default_rng(seed)
        adj = {v: sorted(topo.adjacency[v]) for v in range(topo.n)}
        index = topo.links.index
        self.paths: Dict[Tuple[int, int], List[np.ndarray]] = {}
        self.nodes: Dict[Tuple[int, int], List[Tuple[int, ...]]] = {}
        self.short_idx: Dict[Tuple[int, int], List[int]] = {}
        for s in range(topo.n):
            for d in range(topo.n):
                if s == d:
                    continue
                found: List[Tuple[int, ...]] = []
                base = int(self.dist[s, d])
                for L in range(base, base + slack + 1):
                    layer = self._paths_of_length(s, d, L, adj, rng, cap)
                    rng.shuffle(layer)
                    found.extend(layer[:K - len(found)])
                    if len(found) >= K:
                        break
                self.nodes[(s, d)] = found
                self.paths[(s, d)] = [np.array([index[(u, v)] for u, v in zip(p, p[1:])], dtype=np.int64)
                                      for p in found]
                self.short_idx[(s, d)] = [i for i, p in enumerate(found) if len(p) - 1 == base]

    def _paths_of_length(self, s, d, L, adj, rng, cap) -> List[Tuple[int, ...]]:
        out: List[Tuple[int, ...]] = []
        dist_d = self.dist[:, d]
        stack = [(s, (s,))]
        while stack and len(out) < cap:
            u, path = stack.pop()
            hops = len(path) - 1
            if u == d:
                if hops == L:
                    out.append(path)
                continue
            nbrs = list(adj[u])
            rng.shuffle(nbrs)
            for v in nbrs:
                if v in path:
                    continue
                if hops + 1 + dist_d[v] > L:
                    continue
                stack.append((v, path + (v,)))
        return out

    def shortest(self, s, d) -> List[int]:
        """Indices (into the table) of the pair's minimum-length paths."""
        return self.short_idx[(s, d)]

    def random_shortest(self, s, d, rng) -> Tuple[int, ...]:
        idx = self.short_idx[(s, d)]
        return self.nodes[(s, d)][idx[int(rng.integers(len(idx)))]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def tree_from_union(topo, source: int, dests: Sequence[int], arc_lists: Sequence[np.ndarray]) -> List[int]:
    """Union of arcs, reduced to a BFS out-tree from the source, pruned to dests."""
    tails, heads = topo.tails, topo.heads
    arcs = set()
    for a in arc_lists:
        arcs.update(int(x) for x in a)
    out = defaultdict(list)
    for a in arcs:
        out[int(tails[a])].append(a)
    parent = {source: None}
    order = [source]
    for u in order:
        for a in sorted(out[u]):
            v = int(heads[a])
            if v not in parent:
                parent[v] = a
                order.append(v)
    keep = set()
    for t in dests:
        v = t
        while v != source and parent[v] not in keep:
            a = parent[v]
            keep.add(a)
            v = int(tails[a])
    return sorted(keep)


def remove_loops(path: List[int]) -> List[int]:
    out: List[int] = []
    pos: Dict[int, int] = {}
    for v in path:
        if v in pos:
            cut = pos[v]
            for w in out[cut + 1:]:
                pos.pop(w, None)
            out = out[:cut + 1]
        else:
            pos[v] = len(out)
            out.append(v)
    return out


def summarise(topo, loads: np.ndarray, dest_copies: int) -> dict:
    rel = loads / topo.capvec
    return {"max_rel": float(rel.max()), "copies": float(loads.sum()),
            "tax": float(loads.sum() / dest_copies - 1.0)}


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def min_hop(topo, req) -> np.ndarray:
    """The repository's regular_generalized routing (one copy per destination rank)."""
    m = len(topo.links)
    loads = np.zeros(m)
    index = topo.links.index
    diam = topo.diameter
    ordered_cache: Dict[Tuple[int, int], List[List[int]]] = {}
    rr: Dict[Tuple[int, int], int] = defaultdict(int)
    for s, dests in zip(req.sources, req.dests):
        for d in dests:
            key = (s, d)
            ordered = ordered_cache.get(key)
            if ordered is None:
                ordered = gen.interleave_by_first_hop(gen.shortest_paths_up_to(topo.adjacency, s, d, diam))
                ordered_cache[key] = ordered
            path = ordered[rr[key] % len(ordered)]
            rr[key] += 1
            for u, v in zip(path, path[1:]):
                loads[index[(u, v)]] += 1
    return loads


def ksp(topo, req, table: PathTable, K: int, rng: np.random.Generator, multicast: bool) -> np.ndarray:
    m = len(topo.links)
    loads = np.zeros(m)
    for s, dests in zip(req.sources, req.dests):
        chosen = []
        for d in dests:
            options = table.paths[(s, d)][:K]
            chosen.append(options[int(rng.integers(len(options)))])
        if multicast:
            for a in tree_from_union(topo, s, dests, chosen):
                loads[a] += 1
        else:
            for arcs in chosen:
                np.add.at(loads, arcs, 1)
    return loads


def _valiant_path(table: PathTable, s: int, d: int, n: int, rng) -> List[int]:
    w = s
    while w == s or w == d:
        w = int(rng.integers(n))
    first = table.random_shortest(s, w, rng)
    second = table.random_shortest(w, d, rng)
    return remove_loops(list(first) + list(second[1:]))


def valiant(topo, req, table: PathTable, rng) -> np.ndarray:
    loads = np.zeros(len(topo.links))
    index = topo.links.index
    for s, dests in zip(req.sources, req.dests):
        for d in dests:
            path = _valiant_path(table, s, d, topo.n, rng)
            for u, v in zip(path, path[1:]):
                loads[index[(u, v)]] += 1
    return loads


def ugal_local(topo, req, table: PathTable, rng) -> Tuple[np.ndarray, float]:
    loads = np.zeros(len(topo.links))
    index = topo.links.index
    counter = np.zeros(len(topo.links))      # source-local: only the source's own first links
    minimal = 0
    total = 0
    for s, dests in zip(req.sources, req.dests):
        for d in dests:
            pmin = list(table.random_shortest(s, d, rng))
            pval = _valiant_path(table, s, d, topo.n, rng)
            amin, aval = index[(pmin[0], pmin[1])], index[(pval[0], pval[1])]
            cmin = (counter[amin] + 1) * (len(pmin) - 1)
            cval = (counter[aval] + 1) * (len(pval) - 1)
            path = pmin if cmin <= cval else pval
            minimal += path is pmin
            total += 1
            counter[index[(path[0], path[1])]] += 1
            for u, v in zip(path, path[1:]):
                loads[index[(u, v)]] += 1
    return loads, minimal / max(1, total)


# ---------------------------------------------------------------------------
# Optimal static unicast (LP over the K-path tables)
# ---------------------------------------------------------------------------


def pair_demand(req) -> Dict[Tuple[int, int], float]:
    demand: Dict[Tuple[int, int], float] = defaultdict(float)
    for s, dests in zip(req.sources, req.dests):
        for d in dests:
            demand[(s, d)] += 1.0
    return demand


def solve_static_lp(topo, table: PathTable, demand: Dict[Tuple[int, int], float],
                    K: int = 16, time_limit: float = 900.0) -> Optional[dict]:
    """min lambda s.t. every pair's demand is split over its K paths and every
    arc carries at most lambda * capacity. Returns the split and lambda."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    m = len(topo.links)
    pairs = sorted(p for p, v in demand.items() if v > 0)
    cols_pair, cols_path = [], []
    ub_rows, ub_cols, ub_vals = [], [], []
    eq_rows, eq_cols = [], []
    col = 0
    for pi, (s, d) in enumerate(pairs):
        for k, arcs in enumerate(table.paths[(s, d)][:K]):
            for a in arcs:
                ub_rows.append(int(a))
                ub_cols.append(col)
                ub_vals.append(demand[(s, d)] / topo.capvec[a])
            eq_rows.append(pi)
            eq_cols.append(col)
            cols_pair.append(pi)
            cols_path.append(k)
            col += 1
    nvar = col + 1                                   # last variable: lambda
    ub_rows += list(range(m))
    ub_cols += [col] * m
    ub_vals += [-1.0] * m
    A_ub = coo_matrix((ub_vals, (ub_rows, ub_cols)), shape=(m, nvar)).tocsr()
    A_eq = coo_matrix((np.ones(len(eq_rows)), (eq_rows, eq_cols)), shape=(len(pairs), nvar)).tocsr()
    c = np.zeros(nvar)
    c[-1] = 1.0
    t0 = time.monotonic()
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(m), A_eq=A_eq, b_eq=np.ones(len(pairs)),
                  bounds=(0, None), method="highs", options={"time_limit": time_limit})
    if res.status != 0:
        return None
    split: Dict[Tuple[int, int], np.ndarray] = {}
    x = res.x[:-1]
    for pi, (s, d) in enumerate(pairs):
        split[(s, d)] = np.zeros(min(K, len(table.paths[(s, d)])))
    for j, (pi, k) in enumerate(zip(cols_pair, cols_path)):
        split[pairs[pi]][k] = max(0.0, x[j])
    for key in split:
        tot = split[key].sum()
        split[key] = split[key] / tot if tot > 0 else np.full(len(split[key]), 1.0 / len(split[key]))
    return {"lambda": float(res.x[-1]), "split": split, "seconds": time.monotonic() - t0,
            "variables": nvar}


def static_lp_routing(topo, req, table: PathTable, split, rng, K: int = 16) -> np.ndarray:
    loads = np.zeros(len(topo.links))
    for s, dests in zip(req.sources, req.dests):
        for d in dests:
            options = table.paths[(s, d)][:K]
            probs = split.get((s, d))
            if probs is None:                        # pair unseen in the training sample
                k = int(rng.integers(len(options)))
            else:
                k = int(rng.choice(len(probs), p=probs))
            np.add.at(loads, options[k], 1)
    return loads
