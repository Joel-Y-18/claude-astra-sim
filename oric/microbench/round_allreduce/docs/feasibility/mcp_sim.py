#!/usr/bin/env python3
"""
Simulation of a distributed (all-reduce) multiplicative-weights algorithm for the
directed multicast packing / multicast congestion problem on bidirected graphs.

Model (matches the feasibility study):
  * bidirected topology: every undirected link {u,v} gives two arcs u->v, v->u,
    each with its own load;
  * every node r owns N requests, each a set of K destinations (r not included);
  * a request is served by an out-arborescence rooted at r spanning its K
    destinations; every tree adds 1 to the load of every arc it uses;
  * objective: minimise the maximum arc load.

Distributed algorithm simulated here (one all-reduce per round):
  prices y_a  ~  exp(eta * cumulative_load_a)         (identical at every node)
  every node: best-response arborescence per request (local computation)
  all-reduce(sum): [arc loads ..., sum of tree prices]  (|A|+1 numbers)
Time-averaged loads converge; the per-round sum of tree prices is a certified
lower bound on the LP optimum (Lagrangian bound, = Chen-Gunluk-Yener eq. (11)).
Final integral solution: every request samples one of its historical trees.

Everything else (column-generation LP, MILP, centralised heuristics) is only for
validation and is NOT part of the distributed algorithm.
"""
import argparse
import json
import math
import time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

# ----------------------------------------------------------------------------
# Topologies
# ----------------------------------------------------------------------------

def _connected(n, edges):
    adj = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return len(seen) == n


def torus(a, b):
    edges = set()
    for i in range(a):
        for j in range(b):
            u = i * b + j
            for di, dj in ((1, 0), (0, 1)):
                v = ((i + di) % a) * b + (j + dj) % b
                if u != v:
                    edges.add((min(u, v), max(u, v)))
    return a * b, sorted(edges)


def random_regular(n, d, rng):
    while True:
        stubs = np.repeat(np.arange(n), d)
        rng.shuffle(stubs)
        edges = set()
        ok = True
        for u, v in stubs.reshape(-1, 2):
            u, v = int(u), int(v)
            e = (min(u, v), max(u, v))
            if u == v or e in edges:
                ok = False
                break
            edges.add(e)
        if ok and _connected(n, edges):
            return n, sorted(edges)


def random_sparse(n, mult, rng):
    """Chen-Gunluk-Yener style: random connected graph with |E| = mult*n."""
    while True:
        edges = set()
        # random spanning tree first (guarantees connectivity)
        perm = rng.permutation(n)
        for i in range(1, n):
            u, v = int(perm[i]), int(perm[rng.integers(0, i)])
            edges.add((min(u, v), max(u, v)))
        while len(edges) < mult * n:
            u, v = map(int, rng.integers(0, n, size=2))
            if u != v:
                edges.add((min(u, v), max(u, v)))
        return n, sorted(edges)


class Graph:
    def __init__(self, n, edges):
        self.n = n
        self.edges = edges
        tail, head = [], []
        for u, v in edges:
            tail += [u, v]
            head += [v, u]
        self.tail = np.array(tail)
        self.head = np.array(head)
        self.m = len(tail)
        self.arc_id = -np.ones((n, n), dtype=np.int64)
        self.arc_id[self.tail, self.head] = np.arange(self.m)
        self.rev = self.arc_id[self.head, self.tail]  # reverse arc of each arc

    def apsp(self, w):
        """All-pairs shortest paths for arc weights w (len m, > 0)."""
        M = sp.csr_matrix((w, (self.tail, self.head)), shape=(self.n, self.n))
        D, P = dijkstra(M, directed=True, return_predecessors=True)
        return D, P


def make_requests(n, N, K, rng):
    roots = np.repeat(np.arange(n), N)
    terms = np.empty((n * N, K), dtype=np.int64)
    for i, r in enumerate(roots):
        cand = np.delete(np.arange(n), r)
        terms[i] = rng.choice(cand, size=K, replace=False)
    return roots, terms


# ----------------------------------------------------------------------------
# Oracle: exact minimum-price Steiner arborescence (Dreyfus-Wagner), vectorised
# over all requests. Directed: works with asymmetric arc prices.
# ----------------------------------------------------------------------------

def _popcount(x):
    return bin(x).count("1")


def steiner_arborescences(G, w, roots, terms, chunk_elems=12_000_000):
    """Return list of arc-index arrays, one optimal arborescence per request,
    for arc weights w (directed). Exact for any K (cost O(3^K n R + 2^K n^2 R))."""
    D, P = G.apsp(w)
    R, K = terms.shape
    n = G.n
    out = [None] * R
    rows_per_chunk = max(1, chunk_elems // (n * n))
    for s in range(0, R, rows_per_chunk):
        idx = np.arange(s, min(R, s + rows_per_chunk))
        out_chunk = _dw_chunk(G, D, P, roots[idx], terms[idx])
        for k, i in enumerate(idx):
            out[i] = out_chunk[k]
    return out


def _dw_chunk(G, D, P, roots, terms):
    R, K = terms.shape
    n = G.n
    full = (1 << K) - 1
    if K == 1:
        trees = []
        for r in range(R):
            trees.append(_path_arcs(G, P, roots[r], terms[r, 0]))
        return [_to_arborescence(G, a, roots[r], terms[r]) for r, a in enumerate(trees)]
    dp = {}
    arg_u = {}
    arg_split = {}
    for j in range(K):
        dp[1 << j] = D[:, terms[:, j]].T.copy()  # (R, n): D[v, t_rj]
    masks = sorted(range(1, full + 1), key=_popcount)
    ar = np.arange(R)
    for mask in masks:
        if _popcount(mask) < 2:
            continue
        low = mask & -mask
        best = None
        best_sub = None
        sub = (mask - 1) & mask
        while sub > 0:
            if sub & low:
                val = dp[sub] + dp[mask ^ sub]
                if best is None:
                    best = val
                    best_sub = np.full(val.shape, sub, dtype=np.int32)
                else:
                    better = val < best
                    best = np.where(better, val, best)
                    best_sub = np.where(better, sub, best_sub)
            sub = (sub - 1) & mask
        arg_split[mask] = best_sub
        if mask == full:
            tot = D[roots, :] + best  # (R, n), only v = root needed
            arg_u[mask] = tot.argmin(axis=1)
        else:
            tot = D[None, :, :] + best[:, None, :]  # (R, v, u)
            u_star = tot.argmin(axis=2)
            dp[mask] = np.take_along_axis(tot, u_star[:, :, None], axis=2)[:, :, 0]
            arg_u[mask] = u_star
    trees = []
    for r in range(R):
        arcs = []
        stack = [(full, int(roots[r]))]
        while stack:
            mask, v = stack.pop()
            if _popcount(mask) == 1:
                j = mask.bit_length() - 1
                arcs.extend(_path_arcs(G, P, v, int(terms[r, j])))
                continue
            u = int(arg_u[mask][r]) if mask == full else int(arg_u[mask][r, v])
            arcs.extend(_path_arcs(G, P, v, u))
            s1 = int(arg_split[mask][r, u])
            stack.append((s1, u))
            stack.append((mask ^ s1, u))
        trees.append(_to_arborescence(G, arcs, int(roots[r]), terms[r]))
    return trees


def _path_arcs(G, P, s, t):
    arcs = []
    v = t
    while v != s:
        u = P[s, v]
        if u < 0:
            raise RuntimeError("unreachable")
        arcs.append(G.arc_id[u, v])
        v = u
    return arcs


def _to_arborescence(G, arcs, root, terms):
    """Turn a union of root->terminal paths into a pruned out-arborescence."""
    arcs = set(int(a) for a in arcs)
    out = defaultdict(list)
    for a in arcs:
        out[G.tail[a]].append(a)
    parent_arc = {root: None}
    order = [root]
    i = 0
    while i < len(order):
        u = order[i]
        i += 1
        for a in sorted(out[u]):
            v = G.head[a]
            if v not in parent_arc:
                parent_arc[v] = a
                order.append(v)
    need = set(int(t) for t in terms)
    keep = set()
    for t in need:
        v = t
        while v != root and parent_arc[v] not in keep:
            a = parent_arc[v]
            keep.add(a)
            v = G.tail[a]
    return np.array(sorted(keep), dtype=np.int64)


def loads_of(G, trees):
    return np.bincount(np.concatenate(trees), minlength=G.m).astype(float)


# ----------------------------------------------------------------------------
# Oracles used by the distributed algorithm
# ----------------------------------------------------------------------------

def oracle_directed(G, y, roots, terms):
    """Exact best response to directed prices y (rho_eff = 1)."""
    w = np.maximum(y, y.max() * 1e-12)
    trees = steiner_arborescences(G, w, roots, terms)
    lb_terms = np.array([y[t].sum() for t in trees])  # sum = Lagrangian bound
    return trees, lb_terms.sum()


def oracle_symmetrized(G, y, roots, terms):
    """Best undirected Steiner tree for z_e = y_uv + y_vu, oriented from the root.
    rho_eff = 2 relative to the directed LP (exact undirected tree used here)."""
    z = y + y[G.rev]
    w = np.maximum(z, z.max() * 1e-12)
    trees = steiner_arborescences(G, w, roots, terms)
    zc = np.array([z[t].sum() for t in trees])
    return trees, zc.sum() / 2.0  # valid lower bound on directed LP*


# ----------------------------------------------------------------------------
# Distributed MWU
# ----------------------------------------------------------------------------

def run_mwu(G, roots, terms, T, eps, oracle="directed", log_every=0):
    R = len(roots)
    C = np.zeros(G.m)           # cumulative loads (known to all nodes)
    sumL = np.zeros(G.m)
    W = 1.0
    best_lb = 0.0
    tree_ids = np.zeros((R, T), dtype=np.int32)
    catalog = [dict() for _ in range(R)]   # per request: key -> id
    arcs_of = [[] for _ in range(R)]       # per request: id -> arcs
    curve = []
    orc = oracle_directed if oracle == "directed" else oracle_symmetrized
    t0 = time.time()
    for t in range(T):
        eta = eps / W
        logit = eta * C
        y = np.exp(logit - logit.max())
        y /= y.sum()
        trees, lb = orc(G, y, roots, terms)             # local computation
        L = loads_of(G, trees)                          # all-reduce (sum)
        best_lb = max(best_lb, lb)                      # same all-reduce, 1 extra scalar
        C += L
        sumL += L
        W = max(W, L.max())
        for r, tr in enumerate(trees):
            key = tr.tobytes()
            d = catalog[r]
            if key not in d:
                d[key] = len(arcs_of[r])
                arcs_of[r].append(tr)
            tree_ids[r, t] = d[key]
        ub = (sumL / (t + 1)).max()
        curve.append((t + 1, float(ub), float(best_lb), float(L.max())))
        if log_every and (t + 1) % log_every == 0:
            print(f"  round {t+1:5d}  avg-max-load {ub:8.3f}  cert-LB {best_lb:8.3f}"
                  f"  ratio {ub/max(best_lb,1e-9):6.3f}  this-round-max {L.max():5.0f}"
                  f"  ({time.time()-t0:5.1f}s)", flush=True)
    return dict(curve=curve, tree_ids=tree_ids, arcs_of=arcs_of,
                avg_loads=sumL / T, lb=best_lb)


def sample_rounding(G, hist, rng, samples=20, burn_frac=0.0):
    """Each request independently picks one of its historical trees (uniform over
    rounds after burn-in). Purely local; one all-reduce to evaluate."""
    tree_ids, arcs_of = hist["tree_ids"], hist["arcs_of"]
    R, T = tree_ids.shape
    start = int(burn_frac * T)
    res = []
    best = None
    for _ in range(samples):
        cols = rng.integers(start, T, size=R)
        trees = [arcs_of[r][tree_ids[r, cols[r]]] for r in range(R)]
        L = loads_of(G, trees)
        res.append(L.max())
        if best is None or L.max() < best[0]:
            best = (L.max(), trees)
    return np.array(res), best


def polish(G, trees, hist, rng, iters=60, frac=0.05, beta=2.0):
    """Damped distributed local search restricted to each request's history:
    each round a random `frac` of requests re-pick the historical tree that
    minimises sum_a exp(beta*(load_a)) given everyone else's current trees."""
    arcs_of = hist["arcs_of"]
    R = len(trees)
    trees = list(trees)
    L = loads_of(G, trees)
    best = (L.max(), list(trees))
    for _ in range(iters):
        movers = np.nonzero(rng.random(R) < frac)[0]
        new = {}
        for r in movers:
            base = L.copy()
            base[trees[r]] -= 1
            cands = arcs_of[r]
            costs = [np.exp(beta * (base[c] + 1 - L.max())).sum() for c in cands]
            new[r] = cands[int(np.argmin(costs))]
        for r, c in new.items():
            trees[r] = c
        L = loads_of(G, trees)
        if L.max() < best[0]:
            best = (L.max(), list(trees))
    return best


# ----------------------------------------------------------------------------
# Baselines (centralised / naive) -- for comparison only
# ----------------------------------------------------------------------------

def min_hop_trees(G, roots, terms):
    return steiner_arborescences(G, np.ones(G.m), roots, terms)


def naive_simultaneous_br(G, roots, terms, T, beta=1.0):
    """Every round every node re-optimises against LAST round's loads
    (prices exp(beta*L_prev)). Shows flapping/oscillation."""
    trees = min_hop_trees(G, roots, terms)
    L = loads_of(G, trees)
    hist = [L.max()]
    for _ in range(T):
        w = np.exp(beta * (L - L.max()))
        trees = steiner_arborescences(G, np.maximum(w, 1e-12), roots, terms)
        L = loads_of(G, trees)
        hist.append(L.max())
    return hist


def sequential_greedy(G, roots, terms, rng, base=2.0):
    """Online/sequential greedy with exponential prices (Aspnes et al. style).
    Centralised: requests are routed one at a time."""
    R = len(roots)
    order = rng.permutation(R)
    L = np.zeros(G.m)
    trees = [None] * R
    for r in order:
        w = np.power(base, L - L.max())
        tr = steiner_arborescences(G, np.maximum(w, 1e-12), roots[r:r + 1], terms[r:r + 1])[0]
        trees[r] = tr
        L[tr] += 1
    return trees


def cgy_local_search(G, roots, terms, trees=None, max_moves=20000):
    """Chen-Gunluk-Yener (2000) style heuristic, centralised, no dilation limit:
    repeatedly take a max-load arc, try to rebuild a tree using it inside the
    sub-network of arcs with load <= Z-2 (after removing that tree)."""
    if trees is None:
        trees = min_hop_trees(G, roots, terms)
    trees = list(trees)
    L = loads_of(G, trees)
    users = defaultdict(set)
    for r, tr in enumerate(trees):
        for a in tr:
            users[int(a)].add(r)
    moves = 0
    while moves < max_moves:
        Z = L.max()
        hot = np.nonzero(L == Z)[0]
        moved = False
        for a in hot:
            for r in sorted(users[int(a)]):
                base = L.copy()
                base[trees[r]] -= 1
                allowed = base <= Z - 2
                if not allowed.any():
                    continue
                w = np.where(allowed, 1.0, 1e9)
                tr = steiner_arborescences(G, w, roots[r:r + 1], terms[r:r + 1])[0]
                if np.all(allowed[tr]):
                    for b in trees[r]:
                        users[int(b)].discard(r)
                    for b in tr:
                        users[int(b)].add(r)
                    L = base
                    L[tr] += 1
                    trees[r] = tr
                    moved = True
                    moves += 1
                    break
            if moved:
                break
        if not moved:
            break
    return trees, L.max(), moves


# ----------------------------------------------------------------------------
# Validation: exact LP by column generation, restricted-master MILP
# ----------------------------------------------------------------------------

def solve_lp_cg(G, roots, terms, init_cols, max_iter=200, tol=1e-7, verbose=False):
    R = len(roots)
    cols = []
    seen = set()
    for r, tr in init_cols:
        key = (r, tr.tobytes())
        if key not in seen:
            seen.add(key)
            cols.append((r, tr))
    for it in range(max_iter):
        J = len(cols)
        rows_ub, cols_ub = [], []
        rows_eq = []
        for j, (r, tr) in enumerate(cols):
            rows_ub.extend(tr.tolist())
            cols_ub.extend([j] * len(tr))
            rows_eq.append(r)
        A_ub = sp.csr_matrix((np.ones(len(rows_ub)), (rows_ub, cols_ub)), shape=(G.m, J + 1)).tolil()
        A_ub[:, J] = -1.0
        A_eq = sp.csr_matrix((np.ones(J), (rows_eq, np.arange(J))), shape=(R, J + 1))
        c = np.zeros(J + 1)
        c[J] = 1.0
        res = linprog(c, A_ub=A_ub.tocsr(), b_ub=np.zeros(G.m), A_eq=A_eq, b_eq=np.ones(R),
                      bounds=(0, None), method="highs")
        assert res.status == 0, res.message
        y = np.maximum(-res.ineqlin.marginals, 0.0)
        pi = res.eqlin.marginals
        trees = steiner_arborescences(G, np.maximum(y, 1e-12), roots, terms)
        added = 0
        lag = 0.0
        for r, tr in enumerate(trees):
            rc = y[tr].sum() - pi[r]
            lag += y[tr].sum()
            if rc < -tol:
                key = (r, tr.tobytes())
                if key not in seen:
                    seen.add(key)
                    cols.append((r, tr))
                    added += 1
        if verbose:
            print(f"   CG iter {it}: LP={res.fun:.4f}  lagrangian LB={lag/ max(y.sum(),1e-12):.4f} cols={len(cols)} added={added}")
        if added == 0:
            return res.fun, cols, res.x
    return res.fun, cols, res.x


def solve_restricted_milp(G, R, cols, time_limit=120):
    J = len(cols)
    rows_ub, cols_ub, rows_eq = [], [], []
    for j, (r, tr) in enumerate(cols):
        rows_ub.extend(tr.tolist())
        cols_ub.extend([j] * len(tr))
        rows_eq.append(r)
    A_ub = sp.csr_matrix((np.ones(len(rows_ub)), (rows_ub, cols_ub)), shape=(G.m, J + 1)).tolil()
    A_ub[:, J] = -1.0
    A_eq = sp.csr_matrix((np.ones(J), (rows_eq, np.arange(J))), shape=(R, J + 1))
    c = np.zeros(J + 1)
    c[J] = 1.0
    integrality = np.ones(J + 1)
    integrality[J] = 0
    cons = [LinearConstraint(A_ub.tocsr(), -np.inf, 0.0), LinearConstraint(A_eq, 1.0, 1.0)]
    ub = np.ones(J + 1)
    ub[J] = np.inf
    res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(np.zeros(J + 1), ub),
               options={"time_limit": time_limit, "disp": False})
    return res.fun if res.x is not None else None, res.status, getattr(res, "mip_dual_bound", None)


# ----------------------------------------------------------------------------
# Sanity check of the oracle against brute force on tiny graphs
# ----------------------------------------------------------------------------

def brute_force_check(trials=30, seed=1):
    import itertools
    rng = np.random.default_rng(seed)
    for trial in range(trials):
        n, edges = random_sparse(6, 1.5, rng)
        G = Graph(n, edges)
        w = rng.uniform(0.1, 3.0, size=G.m)
        root = int(rng.integers(0, n))
        K = 3
        terms = rng.choice(np.delete(np.arange(n), root), size=K, replace=False)
        tr = steiner_arborescences(G, w, np.array([root]), terms[None, :])[0]
        got = w[tr].sum()
        best = math.inf
        for k in range(1, n):
            for sub in itertools.combinations(range(G.m), k):
                indeg = defaultdict(int)
                for a in sub:
                    indeg[G.head[a]] += 1
                if any(c > 1 for c in indeg.values()) or indeg[root] > 0:
                    continue
                # reachability from root using sub
                out = defaultdict(list)
                for a in sub:
                    out[G.tail[a]].append(G.head[a])
                seen = {root}
                st = [root]
                while st:
                    u = st.pop()
                    for v in out[u]:
                        if v not in seen:
                            seen.add(v)
                            st.append(v)
                if all(int(t) in seen for t in terms):
                    best = min(best, w[list(sub)].sum())
        assert abs(best - got) < 1e-9, (trial, best, got)
    print(f"oracle brute-force check passed on {trials} random instances")


# ----------------------------------------------------------------------------
# Experiments
# ----------------------------------------------------------------------------

def build(topo, n_side, N, K, seed):
    rng = np.random.default_rng(seed)
    if topo == "torus":
        n, edges = torus(n_side, n_side)
    elif topo == "rr4":
        n, edges = random_regular(n_side * n_side, 4, rng)
    elif topo == "cgy2":
        n, edges = random_sparse(n_side * n_side, 2, rng)
    else:
        raise ValueError(topo)
    G = Graph(n, edges)
    roots, terms = make_requests(n, N, K, rng)
    return G, roots, terms, rng


def experiment_main(args):
    G, roots, terms, rng = build(args.topo, args.side, args.N, args.K, args.seed)
    R = len(roots)
    out = dict(topo=args.topo, n=G.n, arcs=G.m, N=args.N, K=args.K, R=R, seed=args.seed)
    print(f"== {args.topo}: n={G.n} arcs={G.m} N={args.N} K={args.K} requests={R}")
    lower_avg = R * args.K / G.m
    out["avg_load_lower_bound"] = lower_avg

    t = time.time()
    mh = min_hop_trees(G, roots, terms)
    out["min_hop_max"] = float(loads_of(G, mh).max())
    print(f"independent min-hop trees: max load {out['min_hop_max']:.0f}  ({time.time()-t:.1f}s)")

    if not args.skip_baselines:
        t = time.time()
        _, cgy_max, moves = cgy_local_search(G, roots, terms, mh)
        out["cgy_max"] = float(cgy_max)
        print(f"CGY-style local search (centralised): max load {cgy_max:.0f} after {moves} moves ({time.time()-t:.1f}s)")
        t = time.time()
        sg = sequential_greedy(G, roots, terms, np.random.default_rng(args.seed + 7))
        out["seq_greedy_max"] = float(loads_of(G, sg).max())
        print(f"sequential exp-price greedy (centralised): max load {out['seq_greedy_max']:.0f} ({time.time()-t:.1f}s)")
        t = time.time()
        nb = naive_simultaneous_br(G, roots, terms, T=args.naive_T, beta=args.naive_beta)
        out["naive_br_series"] = [float(x) for x in nb]
        print(f"naive simultaneous best-response, max load per round: {[int(x) for x in nb[:16]]} ... ({time.time()-t:.1f}s)")

    res = {}
    for orc in args.oracles:
        t = time.time()
        print(f"MWU ({orc} oracle), T={args.T}, eps={args.eps}")
        hist = run_mwu(G, roots, terms, args.T, args.eps, oracle=orc, log_every=args.log_every)
        samples, best = sample_rounding(G, hist, np.random.default_rng(args.seed + 11), samples=args.samples)
        samples_b, best_b = sample_rounding(G, hist, np.random.default_rng(args.seed + 12), samples=args.samples, burn_frac=0.5)
        pol = polish(G, best_b[1], hist, np.random.default_rng(args.seed + 13))
        res[orc] = dict(curve=hist["curve"], lb=hist["lb"], avg_max=float(hist["avg_loads"].max()),
                        round_samples=samples.tolist(), round_samples_burn=samples_b.tolist(),
                        polished=float(pol[0]), secs=time.time() - t,
                        distinct_trees_per_req=float(np.mean([len(a) for a in hist["arcs_of"]])))
        print(f"  avg-load max {res[orc]['avg_max']:.3f}, certified LB {hist['lb']:.3f}; "
              f"rounded: median {np.median(samples):.0f} min {samples.min():.0f}; "
              f"rounded(2nd half) median {np.median(samples_b):.0f} min {samples_b.min():.0f}; "
              f"polished {pol[0]:.0f}  ({time.time()-t:.1f}s)")
        if orc == args.oracles[0]:
            hist_keep = hist
    out["mwu"] = res

    if not args.skip_lp:
        t = time.time()
        init = []
        for r in range(R):
            for tr in hist_keep["arcs_of"][r]:
                init.append((r, tr))
        lp, cols, _ = solve_lp_cg(G, roots, terms, init, verbose=False)
        out["lp"] = float(lp)
        out["lp_cols"] = len(cols)
        print(f"exact LP optimum (column generation): {lp:.4f}  [{len(cols)} columns] ({time.time()-t:.1f}s)")
        if not args.skip_milp:
            t = time.time()
            ip, status, dual = solve_restricted_milp(G, R, cols, time_limit=args.milp_time)
            out["restricted_ip"] = ip
            out["restricted_ip_status"] = int(status)
            print(f"restricted-master MILP: {ip} (status {status}) ; ceil(LP) = {math.ceil(lp - 1e-9)} ({time.time()-t:.1f}s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--topo", default="torus")
    ap.add_argument("--side", type=int, default=8)
    ap.add_argument("--N", type=int, default=4)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=600)
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--oracles", nargs="+", default=["directed"])
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--naive_T", type=int, default=40)
    ap.add_argument("--naive_beta", type=float, default=1.0)
    ap.add_argument("--skip_baselines", action="store_true")
    ap.add_argument("--skip_lp", action="store_true")
    ap.add_argument("--skip_milp", action="store_true")
    ap.add_argument("--milp_time", type=float, default=120)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.check:
        brute_force_check()
        return
    out = experiment_main(args)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
