#!/usr/bin/env python3
"""Topologies and workloads for the routing-baselines study.

Every node is a GPU (rank) with a fixed total bandwidth split evenly over its
links, as in the round-allreduce study. Expanders and BoardFly come from the
round-allreduce harness (same graphs, same tokens); the other families are
generated here with their textbook constructions:

  dragonfly114   balanced dragonfly (Kim et al. 2008): groups of a=6 fully
                 connected routers, h=3 global links per router, g=a*h+1=19
                 groups, one global link per group pair (consecutive
                 arrangement); 114 nodes, degree 8, diameter 3
  torus4x4, torus4x8, torus4x4x4
                 2D/3D tori; degree 4 or 6
  hypercube64    6-dimensional hypercube; degree 6
  slimfly50      Slim Fly MMS graph for q=5 (Besta and Hoefler 2014);
                 50 nodes, degree 7, diameter 2
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
RA = HERE.parent / "round_allreduce"
sys.path.insert(0, str(RA))

import analytic_eval as ae  # noqa: E402
import ra_core as rc  # noqa: E402

gen = rc.gen
DIST = ae.DIST
TRAFFIC_256 = DIST / "traffic_matrix_256experts_per_iteration.json"

# Families on which the V5.5 tree builder is run (it enumerates relay paths of at
# most three hops and is tuned for degree-8 expanders; tori and hypercubes have
# diameter 4-6 and degree 4-6, which it cannot handle).
V55_FAMILIES = {"expander", "boardfly", "dragonfly", "slimfly"}


def _adjacency(n: int, edges) -> Dict[int, Set[int]]:
    adj = {v: set() for v in range(n)}
    for u, v in edges:
        if u == v:
            raise ValueError("self loop")
        adj[u].add(v)
        adj[v].add(u)
    return adj


def dragonfly(a: int = 6, h: int = 3) -> Dict[int, Set[int]]:
    g = a * h + 1
    node = lambda G, j: G * a + j  # noqa: E731
    edges = set()
    for G in range(g):
        for j1, j2 in itertools.combinations(range(a), 2):
            edges.add((node(G, j1), node(G, j2)))
        for port in range(a * h):           # port i of group G -> group G+i+1
            off = port + 1
            G2 = (G + off) % g
            port2 = g - off - 1              # the matching port in group G2
            u, v = node(G, port // h), node(G2, port2 // h)
            edges.add((min(u, v), max(u, v)))
    return _adjacency(g * a, edges)


def torus(dims: Tuple[int, ...]) -> Dict[int, Set[int]]:
    coords = list(itertools.product(*[range(d) for d in dims]))
    index = {c: i for i, c in enumerate(coords)}
    edges = set()
    for c in coords:
        for axis, d in enumerate(dims):
            for step in (1, -1):
                nb = list(c)
                nb[axis] = (nb[axis] + step) % d
                u, v = index[c], index[tuple(nb)]
                if u != v:
                    edges.add((min(u, v), max(u, v)))
    return _adjacency(len(coords), edges)


def hypercube(dim: int) -> Dict[int, Set[int]]:
    n = 1 << dim
    edges = {(v, v ^ (1 << b)) for v in range(n) for b in range(dim) if v < v ^ (1 << b)}
    return _adjacency(n, edges)


def slimfly(q: int = 5, xi: int = 2) -> Dict[int, Set[int]]:
    """MMS graph for a prime q = 4w + 1 with primitive element xi."""
    assert q == 5, "only q=5 (delta=+1) is used here"
    X = {pow(xi, e, q) for e in range(0, q - 1, 2)}    # even powers: {1, 4}
    Xp = {pow(xi, e, q) for e in range(1, q - 1, 2)}   # odd powers:  {2, 3}
    idx = {}
    for s in (0, 1):
        for a_ in range(q):
            for b in range(q):
                idx[(s, a_, b)] = len(idx)
    edges = set()
    for x in range(q):
        for y in range(q):
            for y2 in range(q):
                if (y - y2) % q in X:
                    u, v = idx[(0, x, y)], idx[(0, x, y2)]
                    edges.add((min(u, v), max(u, v)))
    for m in range(q):
        for c in range(q):
            for c2 in range(q):
                if (c - c2) % q in Xp:
                    u, v = idx[(1, m, c)], idx[(1, m, c2)]
                    edges.add((min(u, v), max(u, v)))
    for x in range(q):
        for y in range(q):
            for m in range(q):
                c = (y - m * x) % q
                u, v = idx[(0, x, y)], idx[(1, m, c)]
                edges.add((min(u, v), max(u, v)))
    return _adjacency(2 * q * q, edges)


GENERATED = {
    "dragonfly114": ("dragonfly", "Dragonfly, 19 groups of 6 (114 nodes)", lambda: dragonfly(6, 3)),
    "torus4x4": ("torus", "2D torus 4x4 (16 nodes)", lambda: torus((4, 4))),
    "torus4x8": ("torus", "2D torus 4x8 (32 nodes)", lambda: torus((4, 8))),
    "torus4x4x4": ("torus", "3D torus 4x4x4 (64 nodes)", lambda: torus((4, 4, 4))),
    "hypercube64": ("hypercube", "Hypercube, 6 dimensions (64 nodes)", lambda: hypercube(6)),
    "slimfly50": ("slimfly", "Slim Fly MMS q=5 (50 nodes)", lambda: slimfly(5)),
}


def family(name: str) -> str:
    if name.startswith("expander"):
        return "expander"
    if name.startswith("boardfly"):
        return "boardfly"
    return GENERATED[name][0]


def load(name: str, top_k: int = 8) -> ae.Topology:
    if name in GENERATED:
        fam, label, build = GENERATED[name]
        adj = build()
        n = len(adj)
        traffic = {16: DIST / "traffic_matrix_64experts_per_iteration.json",
                   32: rc.DISTRIBUTION[32]}.get(n, TRAFFIC_256)
        return ae.Topology(name, label, n, adj, {(u, v): 1.0 for u in adj for v in adj[u]},
                           None, traffic, (0.1, 10.0))
    return ae.load_topology(name, top_k)


def degree_stats(topo: ae.Topology) -> Tuple[int, int]:
    degs = [len(topo.adjacency[v]) for v in range(topo.n)]
    return min(degs), max(degs)


def sample_picks(topo: ae.Topology, case: rc.Case) -> np.ndarray:
    """Expert picks; identical to analytic_eval.sample_picks whenever the traffic
    profile tiles exactly (all expanders, BoardFly, tori, hypercube), and
    tile-then-truncate (MLSynth's extrapolation) otherwise."""
    import json
    meta = json.loads(Path(topo.traffic_file).read_text())
    if case.num_experts % int(meta["num_experts"]) == 0:
        return ae.sample_picks(topo, case)
    # Tile the measured profile past the needed count, then truncate.
    matrix = _raw_matrix(topo.traffic_file)
    reps = -(-case.num_experts // matrix.shape[1])
    tiled = np.tile(matrix, (1, reps))[:, :case.num_experts]
    tiled = tiled / tiled.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(case.seed)
    permutation = rng.permutation(case.num_experts)
    picks = np.empty((case.ep_size, case.tokens_per_rank, case.top_k), dtype=np.int64)
    for source in range(case.ep_size):
        row = tiled[source % tiled.shape[0]][permutation]
        probs = row / row.sum()
        gumbel = -np.log(-np.log(rng.uniform(low=1e-30, high=1.0,
                                             size=(case.tokens_per_rank, case.num_experts))))
        scores = np.log(probs + 1e-30)[None, :] + gumbel
        picks[source] = np.argpartition(-scores, case.top_k - 1, axis=1)[:, :case.top_k]
    return picks


def _raw_matrix(path: Path) -> np.ndarray:
    import json
    data = json.loads(Path(path).read_text())
    tm = data["traffic_matrices"]
    if "all_iterations" in tm:
        m = np.array(tm["all_iterations"], dtype=np.float64)
    else:
        m = np.mean([np.array(v, dtype=np.float64) for k, v in tm.items() if k.startswith("iteration_")], axis=0)
    s = m.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return m / s


if __name__ == "__main__":
    for name in ["expander16", "expander32", "expander64", "expander128", "boardfly256", *GENERATED]:
        t = load(name)
        lo, hi = degree_stats(t)
        print(f"{name:14s} n={t.n:4d} arcs={len(t.links):5d} degree={lo}-{hi} diameter={t.diameter} "
              f"family={family(name)}")
