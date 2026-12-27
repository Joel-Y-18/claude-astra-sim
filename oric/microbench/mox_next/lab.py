#!/usr/bin/env python3
"""mox_next lab: graphs, token batches, bounds and tree planners behind one small API.

Everything is measured with the analytical proxy: copies on the busiest directed link,
divided by its capacity ("max load"). Hot loops are C (pg.c here, the exact Dreyfus-Wagner
oracle of round_allreduce, the exact V5.5 port of ra_training/v55c).

Threads: MOX_THREADS (default 2). Keep the machine usable: never more than 8 in total.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MB = HERE.parent
sys.path.insert(0, str(MB / "round_allreduce"))
sys.path.insert(0, str(MB / "ra_training" / "v55c"))
THREADS = int(os.environ.get("MOX_THREADS", "2"))
DATA = MB / "ra_training" / "data"
CACHE = HERE / "cache"
LO, HI = math.log(0.1), math.log(10.0)
ROUTE_FILES = {
    "expander16": "oric/expander_switch_graph/expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
                  "routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json",
    "expander32": "oric/expander_switch_graph/expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/"
                  "routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json",
    "expander64": "oric/microbench/generalized_expander/generated/optimized_64n_8d_swaps50000_seed20260626/"
                  "optimized_64n_8d_swaps50000_seed20260626_routes.json",
}


# ---------------------------------------------------------------------------
# Graphs

class Graph:
    """Directed graph; arcs sorted by (tail, head); cap = capacity per arc."""

    def __init__(self, n, pairs, cap=None, name=""):
        pairs = sorted(set((int(u), int(v)) for u, v in pairs))
        self.n, self.m, self.name = int(n), len(pairs), name
        self.tails = np.array([u for u, _ in pairs], dtype=np.int32)
        self.heads = np.array([v for _, v in pairs], dtype=np.int32)
        self.cap = np.ones(self.m) if cap is None else np.array([cap[p] for p in pairs], dtype=np.float64)
        self.adj = {v: set() for v in range(n)}
        for u, v in pairs:
            self.adj[u].add(v)
        self.cap_in = np.zeros(n)
        np.add.at(self.cap_in, self.heads, self.cap)
        self.arc = np.full((n, n), -1, dtype=np.int32)
        self.arc[self.tails, self.heads] = np.arange(self.m)

    @classmethod
    def named(cls, name):
        """expander16/32/64/128 and boardfly256, the graphs of the earlier studies (read from the
        repo's files directly, so the BATON generator and its protobuf dependency are not needed)."""
        repo = MB.parents[1]
        if name in ROUTE_FILES:
            n = int(name[len("expander"):])
            routes = json.loads((repo / ROUTE_FILES[name]).read_text())["routes"]
            pairs = []
            for s, dm in routes.items():
                for d, rl in dm.items():
                    if int(s) < n and int(d) < n and rl and rl[0].get("hops") == 1:
                        pairs += [(int(s), int(d)), (int(d), int(s))]
            return cls(n, pairs, None, name)
        if name == "expander128":
            e = json.loads((MB / "round_allreduce/results/analytic/topologies/expander_128n_8d_seed20261130.json").read_text())["edges"]
            return cls(128, [(u, v) for u, v in e] + [(v, u) for u, v in e], None, name)
        if name == "boardfly256":
            p = json.loads((MB / "boardfly/generated/boardfly_256b_32g_seedb04df17.json").read_text())
            cap = {}
            for e in p["edges"]:
                cap[(int(e["u"]), int(e["v"]))] = cap[(int(e["v"]), int(e["u"]))] = float(e["multiplicity"])
            return cls(int(p["metadata"]["board_count"]), list(cap), cap, name)
        raise ValueError(name)

    @classmethod
    def regular(cls, n, d, seed=20261130):
        """Random d-regular graph (networkx), both directions."""
        import networkx as nx
        g = nx.random_regular_graph(d, n, seed=seed)
        return cls(n, [(u, v) for u, v in g.edges()] + [(v, u) for u, v in g.edges()], None, f"rr{n}d{d}")

    def hops(self):
        """All-pairs hop distances (n x n)."""
        d = np.full((self.n, self.n), 1 << 20, dtype=np.int32)
        np.fill_diagonal(d, 0)
        d[self.tails, self.heads] = 1
        for k in range(self.n):
            np.minimum(d, d[:, k:k + 1] + d[k:k + 1, :], out=d)
        return d


# ---------------------------------------------------------------------------
# Batches

class Batch:
    """One call: every token's source and distinct destination GPUs (own GPU removed)."""

    def __init__(self, gp):
        gp = np.ascontiguousarray(gp, dtype=np.int32)       # (G, T, k) destination GPU of every pick
        self.gp = gp
        G, T, k = gp.shape
        self.n = G
        s = np.sort(gp, axis=2)
        src = np.arange(G, dtype=np.int32)[:, None, None]
        valid = (s != src)
        valid[:, :, 1:] &= s[:, :, 1:] != s[:, :, :-1]
        order = np.argsort(~valid, axis=2, kind="stable")
        d = np.take_along_axis(s, order, axis=2).reshape(G * T, k)
        kc = valid.sum(axis=2).reshape(G * T).astype(np.int32)
        keep = kc > 0
        self.roots = np.repeat(np.arange(G, dtype=np.int32), T)[keep]
        self.tok = np.tile(np.arange(T, dtype=np.int64), G)[keep]
        self.kcount = kc[keep]
        self.dests = np.ascontiguousarray(d[keep])
        self.R = int(keep.sum())
        self.incoming = np.bincount(self.dests[np.arange(k)[None, :] < self.kcount[:, None]], minlength=G)

    def subset(self, keep) -> "Batch":
        """The tokens selected by index array `keep` (for sampling; gp and incoming are not carried)."""
        s = Batch.__new__(Batch)
        s.n, s.roots, s.tok, s.kcount, s.R = self.n, self.roots[keep], self.tok[keep], self.kcount[keep], len(keep)
        s.dests = np.ascontiguousarray(self.dests[keep])
        return s

    def floor(self, g: Graph) -> float:
        """In-degree floor: copies addressed to a GPU over its incoming capacity."""
        return float((self.incoming / g.cap_in).max())

    def choice(self, t: int, n: int, salt: int = 17) -> np.ndarray:
        """Deterministic striping of tokens over n tables (same rule as bc_rounds.draw)."""
        return ((self.roots.astype(np.int64) * 7919 + self.tok * 104729 + t * 131 + salt) % n).astype(np.int32)


def uniform_gp(G, E, K, T, seed, slot=None):
    """K distinct uniform experts per token; expert e on GPU slot[e] // (E/G) (contiguous by default)."""
    rng = np.random.default_rng(seed)
    if G * T * E <= 1 << 28:
        picks = np.argsort(rng.random((G, T, E)), axis=2)[:, :, :K]
    else:                                   # many experts: draw K ids and redraw the rare rows with repeats
        picks = rng.integers(0, E, size=(G * T, K))
        while True:
            s = np.sort(picks, axis=1)
            bad = np.flatnonzero((s[:, 1:] == s[:, :-1]).any(axis=1))
            if bad.size == 0:
                break
            picks[bad] = rng.integers(0, E, size=(bad.size, K))
        picks = picks.reshape(G, T, K)
    if slot is not None:
        picks = slot[picks]
    return (picks // (E // G)).astype(np.int32)


def resample_gp(gp_experts, E, rng):
    """Paper-style control: every token's experts drawn independently from its source's
    empirical expert counts (keeps popularity skew, destroys co-selection)."""
    G, T, K = gp_experts.shape
    out = np.empty_like(gp_experts)
    for s in range(G):
        p = np.bincount(gp_experts[s].ravel(), minlength=E).astype(np.float64)
        p /= p.sum()
        scores = np.log(p + 1e-30)[None, :] - np.log(-np.log(rng.uniform(1e-30, 1.0, size=(T, E))))
        out[s] = np.argpartition(-scores, K - 1, axis=1)[:, :K]
    return out


# ---------------------------------------------------------------------------
# Planners

def _lib():
    src, so = HERE / "pg.c", HERE / "build" / "libpg.so"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        so.parent.mkdir(exist_ok=True)
        subprocess.run(["cc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", str(so), str(src), "-lm"],
                       check=True)
    lib = ctypes.CDLL(str(so))
    P = np.ctypeslib.ndpointer
    i32, i64, f32, f64 = (P(dtype=t, flags="C_CONTIGUOUS") for t in (np.int32, np.int64, np.float32, np.float64))
    lib.pg_apsp.argtypes = [ctypes.c_int, ctypes.c_int, i32, i32, f64, ctypes.c_int, f32, i32, ctypes.c_int]
    lib.pg_plan.argtypes = [ctypes.c_int, ctypes.c_int, i32, ctypes.c_int, f32, i32, ctypes.c_int64, i32, i32, i32,
                            ctypes.c_int, i32, ctypes.c_int, f64, i32, i32, ctypes.c_int, i64, ctypes.c_void_p,
                            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.pg_plan_lg.argtypes = [ctypes.c_int, ctypes.c_int, i32, i32, ctypes.c_int, f64, f32, i32, ctypes.c_int64, i32,
                               i32, i32, ctypes.c_int, i32, ctypes.c_double, i32, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                               ctypes.c_uint64, ctypes.c_void_p, i64,
                               ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    u8 = P(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.pg_plan_hl.argtypes = [ctypes.c_int, ctypes.c_int, i32, i32, ctypes.c_int, f64, u8, ctypes.c_int64, i32, i32,
                               i32, ctypes.c_int, i32, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
                               ctypes.c_void_p, i64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                               ctypes.c_int]
    return lib


class Hop:
    """Hop-lookahead planner (pg_plan_hl): arc costs of the token's table + static hop distances only.
    No all-pairs price tables; this is the form meant for the GPU kernel."""
    name = "hl"

    def __init__(self, g: Graph, threads=THREADS, gamma=1.0, theta=0.3):
        self.g, self.threads, self.gamma, self.theta, self.lib = g, threads, gamma, theta, _lib()
        if not hasattr(g, "_hops8"):
            g._hops8 = np.ascontiguousarray(np.minimum(g.hops(), 255).astype(np.uint8))
        self.H = g._hops8

    def route(self, b: Batch, W, choice=None, by_table=True, trees=False, seed=0):
        g = self.g
        Wc = np.ascontiguousarray(np.atleast_2d(W), dtype=np.float64)
        V = Wc.shape[0]
        choice = np.zeros(b.R, dtype=np.int32) if choice is None else np.ascontiguousarray(choice, dtype=np.int32)
        loads = np.zeros(g.m, dtype=np.int64)
        tab = np.zeros((V, g.m), dtype=np.int64) if by_table else None
        stride = g.n - 1
        arcs = np.full((b.R, stride), -1, dtype=np.int32) if trees else None
        na = np.zeros(b.R, dtype=np.int32) if trees else None
        rc = self.lib.pg_plan_hl(g.n, g.m, g.tails, g.heads, V, Wc, self.H, b.R, b.roots, b.kcount, b.dests,
                                 b.dests.shape[1], choice, self.gamma, self.theta, seed, None, loads,
                                 tab.ctypes.data if by_table else None, arcs.ctypes.data if trees else None, stride,
                                 na.ctypes.data if trees else None, self.threads)
        if rc:
            raise RuntimeError(f"pg_plan_hl failed ({rc})")
        return (loads.astype(np.float64), None if tab is None else tab.astype(np.float64)) + ((arcs, na) if trees else ())


class Greedy:
    """Priced greedy trees (pg.c): nearest destination first along cheapest paths."""
    name = "greedy"

    def __init__(self, g: Graph, threads=THREADS, mode=0, gamma=1.0, polish=0, safe_first=0.0, beta=0.0, quant=0.0):
        """mode 0: nearest destination first (TM); 1: shortest-path tree; 2: lookahead greedy (LG).
        polish=1 adds the local re-parenting pass. safe_first = 1 + theta (mode 2): a destination whose
        cheapest attachment is one arc from the tree, within (1 + theta) of its cheapest in-arc, is
        attached at once (0 = off; 1e9 = always when the direct arc is its cheapest path)."""
        self.g, self.threads, self.mode, self.gamma, self.polish, self.lib = g, threads, mode, gamma, polish, _lib()
        self.safe_first, self.beta = safe_first, beta   # beta > 0: soft-min step choice (mode 2)
        self.quant = quant      # > 0: costs are rounded to a multiplicative grid e^quant; equal costs tie (hash)
        self.arcidx = np.ascontiguousarray(g.arc, dtype=np.int32)

    def tables(self, W):
        W = np.ascontiguousarray(np.atleast_2d(W), dtype=np.float64)
        V, n = W.shape[0], self.g.n
        dist = np.empty((V, n, n), dtype=np.float32)
        par = np.empty((V, n, n), dtype=np.int32)
        self.lib.pg_apsp(n, self.g.m, self.g.tails, self.g.heads, W, V, dist, par, self.threads)
        return V, dist, par

    def route(self, b: Batch, W, choice=None, by_table=True, trees=False, seed=0):
        """W: (V, m) arc costs; choice: (R,) table per token. Returns loads (m,), loads per table (V, m)."""
        if self.beta > 0:
            W = np.atleast_2d(W) / np.atleast_2d(W).mean(axis=1, keepdims=True)
        if self.quant > 0:      # price resolution: differences below e^quant are treated as ties
            W = np.atleast_2d(W)
            W = np.exp(self.quant * np.round(np.log(W / np.exp(np.log(W).mean(axis=1, keepdims=True))) / self.quant))
        V, dist, par = self.tables(W)
        g = self.g
        choice = np.zeros(b.R, dtype=np.int32) if choice is None else np.ascontiguousarray(choice, dtype=np.int32)
        loads = np.zeros(g.m, dtype=np.int64)
        tab = np.zeros((V, g.m), dtype=np.int64) if by_table else None
        stride = g.n - 1
        arcs = np.full((b.R, stride), -1, dtype=np.int32) if trees else None
        na = np.zeros(b.R, dtype=np.int32) if trees else None
        tail = (loads, tab.ctypes.data if by_table else None, arcs.ctypes.data if trees else None, stride,
                na.ctypes.data if trees else None, self.threads)
        Wc = np.ascontiguousarray(np.atleast_2d(W), dtype=np.float64)
        if self.mode == 2:
            rc = self.lib.pg_plan_lg(g.n, g.m, g.tails, g.heads, V, Wc, dist, par, b.R, b.roots, b.kcount, b.dests,
                                     b.dests.shape[1], choice, self.gamma, self.arcidx, self.polish, self.safe_first,
                                     self.beta, seed, None, *tail)
        else:
            rc = self.lib.pg_plan(g.n, g.m, g.tails, V, dist, par, b.R, b.roots, b.kcount, b.dests,
                                  b.dests.shape[1], choice, self.mode, Wc, self.arcidx, g.heads, self.polish, *tail)
        if rc:
            raise RuntimeError(f"pg_plan failed ({rc})")
        return (loads.astype(np.float64), None if tab is None else tab.astype(np.float64)) + ((arcs, na) if trees else ())


class Exact:
    """Exact cheapest out-arborescence per token (Dreyfus-Wagner). Reference oracle and LP dual bounds."""
    name = "exact"

    def __init__(self, g: Graph, threads=THREADS):
        from steiner_exact import ExactSteiner
        self.g, self.ex = g, ExactSteiner(g.n, g.tails, g.heads, threads=threads)

    def route(self, b: Batch, W, choice=None, by_table=True):
        W = np.atleast_2d(W)
        V, m = W.shape
        choice = np.zeros(b.R, dtype=np.int32) if choice is None else choice
        tab = np.zeros((V, m))
        for v in range(V):
            idx = np.flatnonzero(choice == v)
            if idx.size:
                arcs, _, _ = self.ex.solve(W[v], b.roots[idx], packed=(b.kcount[idx], b.dests[idx]))
                tab[v] = np.bincount(arcs[arcs >= 0], minlength=m)
        return tab.sum(axis=0), tab

    def dual(self, b: Batch, p) -> float:
        """Certified LP lower bound D(p) for prices p >= 0 (normalised here to sum 1)."""
        p = np.asarray(p, dtype=np.float64)
        p = p / p.sum()
        _, _, cost = self.ex.solve(np.maximum(p / self.g.cap, 1e-300), b.roots, packed=(b.kcount, b.dests))
        return float(cost.sum())


class MoX:
    """V5.5 trees (exact C port). Costs are exp(logc) per arc."""
    name = "mox"

    def __init__(self, g: Graph, threads=THREADS, max_hops=3):
        from v55c import V55C
        self.g, self.p, self.max_hops = g, V55C(g.adj, g.n, threads), max_hops

    def loads(self, b: Batch, logc=None) -> np.ndarray:
        g = self.g
        M = np.ones((g.n, g.n))
        if logc is not None:
            M[g.tails, g.heads] = np.exp(logc)
        edges, counts = self.p.route(b.gp, 1, M, self.max_hops)
        return self.p.loads(edges, counts)[g.tails, g.heads].astype(np.float64)

    def prior(self, E, K, slot=None, T=1000, iters=30, lr=0.05, seed=0x0BADF00D):
        """MoX's offline weights: 30 updates on one uniform sample, best iteration kept (cached)."""
        g = self.g
        tag = f"prior_{g.name}_E{E}_K{K}{'' if slot is None else '_placed'}.json"
        if (CACHE / tag).exists():
            return np.array(json.loads((CACHE / tag).read_text())["logc"])
        b = Batch(uniform_gp(g.n, E, K, T, seed, slot))
        logc, best = np.zeros(g.m), None
        for it in range(iters + 1):
            L = self.loads(b, logc) / g.cap
            key = (float(L.max()), float(L.max() / L.mean()))
            if best is None or key < best[0]:
                best = (key, logc.copy(), it)
            if it < iters:
                logc = mox_update(logc, L, lr)
        CACHE.mkdir(exist_ok=True)
        (CACHE / tag).write_text(json.dumps({"logc": best[1].tolist(), "best_iteration": best[2]}))
        return best[1]


def mox_update(logc, load, lr):
    """MoX trainer update: log c += lr (L/mean - 1), geometric mean one, clamp [0.1, 10]."""
    logc = logc + lr * (load / load.mean() - 1.0)
    return np.clip(logc - logc.mean(), LO, HI)


# ---------------------------------------------------------------------------
# Instances: iterators of (label, destination-GPU picks (G, T, k))

FLAME_CKPTS = [1100, 2200, 3300, 4400, 5500, 6600, 7700, 8800, 9900, 11000, 11029]


class Flame:
    """FLAME-MoE-1.7B training checkpoints, 64 experts, top-6, contiguous placement."""
    E, K = 64, 6

    def __init__(self, layer, G, T=4096, batches=4, model="flame-moe-1.7b", ckpts=None, resample=False):
        self.layer, self.G, self.T, self.batches, self.model = layer, G, T, batches, model
        self.ckpts, self.resample, self.slot = ckpts or FLAME_CKPTS, resample, None
        self.tag = f"flame_{layer}_G{G}_T{T}" + ("_resampled" if resample else "")

    def __iter__(self):
        G, T = self.G, self.T
        rng = np.random.default_rng(0x5A11)
        for c in self.ckpts:
            ids = np.load(DATA / self.model / f"iter_{c:04d}" / f"{self.layer}_rg0.npy", mmap_mode="r")
            for b in range(self.batches):
                ex = np.asarray(ids[b * G * T:(b + 1) * G * T]).astype(np.int32).reshape(G, T, self.K)
                if self.resample:
                    ex = resample_gp(ex, self.E, rng)
                yield f"{c}/{b}", ex // (self.E // G)

    def offline(self, T0, seed):
        return uniform_gp(self.G, self.E, self.K, T0, seed)


class Isca:
    """Inference traces stored as (tokens, layers, top-8): ISCA'26 (DeepSeek-R1 256 experts, Kimi-K2 384,
    Qwen3-235B 128) and the Qwen3-30B-A3B coding-agent trajectories (128 experts; 2,048-token windows of
    real long sequences, so with T=2048 every GPU holds one consecutive window).
    kind 'prefill': real prompt tokens only, queries shuffled and concatenated; 'context' adds each
    query's decode tokens after its prompt. Experts placed randomly and evenly (fixed seed)."""
    K = 8

    def __init__(self, model, layer_idx, G, T=2048, kind="prefill", seed=0xD5EE4, place_seed=0x51ACE,
                 resample=False, max_calls=0):
        d = DATA / "isca2" / model
        self.meta = json.loads((d / "meta.json").read_text())
        self.E = {"deepseek-r1": 256, "kimi-k2": 384, "qwen3-235b": 128, "qwen3-30b-swe": 128}[model]
        self.model, self.layer_idx, self.G, self.T, self.kind, self.resample = model, layer_idx, G, T, kind, resample
        self.max_calls = max_calls
        pre = np.load(d / "prefill.npy", mmap_mode="r")
        dec = np.load(d / "decode.npy", mmap_mode="r") if kind == "context" else None
        order = np.random.default_rng(seed).permutation(len(self.meta["queries"]))
        parts = []
        for i in order:
            q = self.meta["queries"][i]
            parts.append(pre[q["start"]:q["start"] + q["tokens"], layer_idx])
            if dec is not None:
                parts.append(dec[q["decode_start"]:q["decode_start"] + q["decode_tokens"], layer_idx])
        self.tokens = np.concatenate(parts, axis=0).astype(np.int32)
        self.slot = np.random.default_rng(place_seed).permutation(self.E).astype(np.int32)
        self.tag = f"{model}_{kind}_L{self.meta['moe_layers'][layer_idx]}_G{G}_T{T}" + ("_resampled" if resample else "")

    def __len__(self):
        n = len(self.tokens) // (self.G * self.T)
        return min(n, self.max_calls) if self.max_calls else n

    def __iter__(self):
        G, T = self.G, self.T
        rng = np.random.default_rng(0x5A11)
        for b in range(len(self)):
            ex = self.tokens[b * G * T:(b + 1) * G * T].reshape(G, T, self.K)
            if self.resample:
                ex = resample_gp(ex, self.E, rng)
            yield str(b), self.slot[ex] // (self.E // G)

    def offline(self, T0, seed):
        return uniform_gp(self.G, self.E, self.K, T0, seed, self.slot)


class Uniform:
    """K distinct uniform experts per token, fresh every call (the MoX paper's uniform model)."""

    def __init__(self, G, E, K, T, calls, seed=0xDEADBEEF):
        self.G, self.E, self.K, self.T, self.calls, self.seed, self.slot = G, E, K, T, calls, seed, None
        self.tag = f"uniform_G{G}_E{E}_K{K}_T{T}"

    def __iter__(self):
        for c in range(self.calls):
            yield str(c), uniform_gp(self.G, self.E, self.K, self.T, self.seed + c)

    def offline(self, T0, seed):
        return uniform_gp(self.G, self.E, self.K, T0, seed)
