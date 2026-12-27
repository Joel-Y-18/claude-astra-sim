#!/usr/bin/env python3
"""Topologies for mox_next as lab.Graph objects: load(name), describe(g), check(g).

Names
  expander16/32/64/128, boardfly256   the earlier studies' graphs (lab.Graph.named)
  rr<n>d<d>, rr<n>d<d>s<seed>         random d-regular graph (lab.Graph.regular; default seed 20261130);
                                      load() refuses a disconnected draw
  exp64d16                            the repo's 64-node degree-16 optimised expander
  hgx128/256/512/1024/2048            degree-64 diameter-2 graphs (rook graph plus Cayley generators,
                                      swap-optimised); the lowest seed present is used (HGX_FILES)
  dragonfly114, slimfly50, torus4x4, torus4x8, torus4x4x4, hypercube64
                                      textbook constructions, copied from routing_baselines/topologies.py
                                      (that module imports the BATON generator, so it is not imported)

Arcs are taken exactly as the files list them (nothing is symmetrised here); check() reports any
arc without its reverse. Capacity is 1 per arc except on boardfly256 (cable multiplicity 1 or 2).

  python topos.py [--all] [name ...]    one line per name; hgx2048 only with --all
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

from lab import Graph

GEN = Path(__file__).resolve().parent.parent / "generalized_expander" / "generated"
EXP64D16 = GEN / "optimized_64n_16d_swaps50000_seed20260626" / "optimized_64n_16d_swaps50000_seed20260626_graph.json"
HGX_SIZES = (128, 256, 512, 1024, 2048)
NAMED = ("expander16", "expander32", "expander64", "expander128", "boardfly256")
RR = re.compile(r"rr(\d+)d(\d+)(?:s(\d+))?")


def hgx_file(n: int) -> Path:
    """The degree-64 graph file for n nodes: the lowest seed present."""
    files = sorted((GEN / "hgx_degree64_optimized").glob(f"optimized_{n}n_64d_seed6400*.json"))
    if not files:
        raise FileNotFoundError(f"no hgx file for n={n}")
    return files[0]


# ---------------------------------------------------------------------------
# Generators (undirected edge sets), as in routing_baselines/topologies.py

def dragonfly(a: int = 6, h: int = 3):
    """Balanced dragonfly (Kim et al. 2008): g = a*h + 1 groups, each a clique of a routers with h
    global links per router; port i of group G goes to group G+i+1 (one link per group pair)."""
    g = a * h + 1
    node = lambda G, j: G * a + j  # noqa: E731
    edges = set()
    for G in range(g):
        for j1, j2 in itertools.combinations(range(a), 2):
            edges.add((node(G, j1), node(G, j2)))
        for port in range(a * h):
            off = port + 1
            G2 = (G + off) % g
            port2 = g - off - 1              # the matching port in group G2
            u, v = node(G, port // h), node(G2, port2 // h)
            edges.add((min(u, v), max(u, v)))
    return g * a, edges


def torus(dims):
    """Wrap-around torus; nodes numbered in itertools.product order of the coordinates."""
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
    return len(coords), edges


def hypercube(dim: int):
    n = 1 << dim
    return n, {(v, v ^ (1 << b)) for v in range(n) for b in range(dim) if v < v ^ (1 << b)}


def slimfly(q: int = 5, xi: int = 2):
    """Slim Fly MMS graph (Besta and Hoefler 2014) for a prime q = 4w + 1 with primitive element xi."""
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
    return 2 * q * q, edges


GENERATED = {
    "dragonfly114": lambda: dragonfly(6, 3),
    "slimfly50": lambda: slimfly(5),
    "torus4x4": lambda: torus((4, 4)),
    "torus4x8": lambda: torus((4, 8)),
    "torus4x4x4": lambda: torus((4, 4, 4)),
    "hypercube64": lambda: hypercube(6),
}
NAMES = [*NAMED, "exp64d16", *GENERATED, *(f"hgx{n}" for n in HGX_SIZES)]

# name: (n, arcs, out-degree, diameter, total capacity); routing_baselines/design.md section 9.3, and
# the metadata of the exp64d16 and hgx files. boardfly256: 12 neighbours, 16 cables per board.
EXPECTED = {
    "expander16": (16, 128, 8, 2, 128), "expander32": (32, 256, 8, 2, 256),
    "expander64": (64, 512, 8, 3, 512), "expander128": (128, 1024, 8, 4, 1024),
    "boardfly256": (256, 3072, 12, 3, 4096), "exp64d16": (64, 1024, 16, 2, 1024),
    "dragonfly114": (114, 912, 8, 3, 912), "slimfly50": (50, 350, 7, 2, 350),
    "torus4x4": (16, 64, 4, 4, 64), "torus4x8": (32, 128, 4, 6, 128),
    "torus4x4x4": (64, 384, 6, 6, 384), "hypercube64": (64, 384, 6, 6, 384),
    **{f"hgx{n}": (n, 64 * n, 64, 2, 64 * n) for n in HGX_SIZES},
}


# ---------------------------------------------------------------------------
# Loading

def load(name: str) -> Graph:
    if name in NAMED:
        return Graph.named(name)
    if name in GENERATED:
        n, edges = GENERATED[name]()
        return Graph(n, [(u, v) for u, v in edges] + [(v, u) for u, v in edges], None, name)
    if name == "exp64d16":
        adj = json.loads(EXP64D16.read_text())["adjacency"]
        return Graph(len(adj), [(int(u), int(v)) for u, nb in adj.items() for v in nb], None, name)
    if name.startswith("hgx") and name[3:].isdigit() and int(name[3:]) in HGX_SIZES:
        p = json.loads(hgx_file(int(name[3:])).read_text())
        return Graph(int(p["node_count"]), [(u, int(v)) for u, nb in enumerate(p["adjacency"]) for v in nb], None, name)
    m = RR.fullmatch(name)
    if m:
        n, d, seed = int(m[1]), int(m[2]), m[3]
        g = Graph.regular(n, d) if seed is None else Graph.regular(n, d, int(seed))
        g.name = name
        if eccentricities(g) is None:
            raise ValueError(f"{name}: this draw is disconnected; use another seed")
        return g
    raise ValueError(f"unknown topology {name!r}")


# ---------------------------------------------------------------------------
# Properties

def eccentricities(g: Graph):
    """Hop eccentricity of every node (array of n), or None if g is not strongly connected.

    BFS from all nodes at once on bitsets: row v holds, one bit per source, the sources that have
    reached v; a level ORs every arc's tail frontier into its head. Cost per level is
    arcs * n / 8 bytes of work (and of memory: 34 MB for n=2048, degree 64)."""
    n = g.n
    order = np.argsort(g.heads, kind="stable")
    tails = g.tails[order]
    has_in = np.flatnonzero(np.bincount(g.heads, minlength=n))
    starts = np.searchsorted(g.heads[order], has_in)
    reach = np.packbits(np.eye(n, dtype=bool), axis=1)
    frontier = reach.copy()
    ecc = np.zeros(n, dtype=np.int64)
    for level in range(1, n):
        new = np.zeros_like(reach)
        if len(tails):
            new[has_in] = np.bitwise_or.reduceat(frontier[tails], starts, axis=0)
        frontier = new & ~reach
        advanced = np.unpackbits(np.bitwise_or.reduce(frontier, axis=0), count=n).astype(bool)
        if not advanced.any():
            break
        ecc[advanced] = level
        reach |= frontier
    return ecc if np.unpackbits(reach, axis=1, count=n).all() else None


def describe(g: Graph) -> dict:
    """n, arcs, min/max out-degree, hop diameter (None if not strongly connected), total capacity."""
    deg = np.bincount(g.tails, minlength=g.n)
    ecc = eccentricities(g)
    return {"name": g.name, "n": g.n, "arcs": g.m, "deg_min": int(deg.min()), "deg_max": int(deg.max()),
            "diameter": None if ecc is None else int(ecc.max()), "capacity": float(g.cap.sum())}


def check(g: Graph, d: dict | None = None) -> list:
    """Problems found (empty list = fine): self-loops, arcs without an equal-capacity reverse,
    not strongly connected, and any difference from EXPECTED[g.name]."""
    d = d or describe(g)
    bad = []
    loops = int((g.tails == g.heads).sum())
    if loops:
        bad.append(f"{loops} self-loops")
    back = g.arc[g.heads, g.tails]
    if (back < 0).any():
        bad.append(f"{int((back < 0).sum())} arcs without a reverse arc")
    uneven = int((g.cap[back[back >= 0]] != g.cap[back >= 0]).sum())
    if uneven:
        bad.append(f"{uneven} arcs whose reverse has another capacity")
    if d["diameter"] is None:
        bad.append("not strongly connected")
    if g.name in EXPECTED:
        n, arcs, deg, diam, cap = EXPECTED[g.name]
        want = {"n": n, "arcs": arcs, "deg_min": deg, "deg_max": deg, "diameter": diam, "capacity": cap}
        bad += [f"{k}={d[k]} (expected {v})" for k, v in want.items() if d[k] != v]
    return bad


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--all"]
    for name in args or [x for x in NAMES if x != "hgx2048" or "--all" in sys.argv]:
        g = load(name)
        d = describe(g)
        bad = check(g, d)
        caps = ",".join(f"{c:g}" for c in np.unique(g.cap))
        print(f"{name:13s} n={d['n']:4d} arcs={d['arcs']:6d} degree={d['deg_min']}-{d['deg_max']} "
              f"diameter={d['diameter']} capacity={d['capacity']:g} (per arc {caps})  "
              f"{'ok' if not bad else 'PROBLEM: ' + '; '.join(bad)}")
