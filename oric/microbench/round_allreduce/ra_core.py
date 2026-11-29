#!/usr/bin/env python3
"""Round-allreduce (RA) routing for MoE expert-parallel dispatch trees.

Two RA variants are compared against the canonical V5.5 (BATON/MoX) policy:

RA-V5.5 (``ra_v55``)
    Round r builds every token tree with the unchanged V5.5 tree builder
    (``source_local_weighted_edge_balance_lookahead``) using cost table c^r.
    Round 1 uses V5.5's offline-trained table, so round 1 *is* V5.5. After
    each round an all-reduce gives every rank the global per-link tree-edge
    counts L^r. Every rank then applies the V5.5 trainer update
    log c += eta (L/mean(L) - 1) (re-centred, clamped to [0.1, 10]) to the
    real traffic of this call. After R rounds every rank selects the round
    with the smallest maximum link load (known from the all-reduces), so the
    final bottleneck load never exceeds V5.5's.

RA-Steiner (``ra_steiner``)
    The multiplicative-weights algorithm of the feasibility study. Round r
    prices every directed link y_l ~ exp(eta * C_l / W), where C is the
    cumulative global load of the previous rounds (from the all-reduces) and
    W the largest per-round link load seen so far. Every token is routed by
    a Steiner oracle: the Kou-Markowsky-Berman 2-approximation on the
    symmetrised prices z_uv = y_uv + y_vu, oriented away from the source,
    compared with the directed shortest-path tree, keeping the cheaper in
    directed prices (a rho-good oracle with rho <= 4). With R all-reduces the
    algorithm builds R+1 rounds of trees; the final integral routing samples
    one historical tree per token uniformly (randomised rounding of the
    time-averaged fractional solution). Round 1 uses uniform prices.

All rounds are computed offline here; the simulator only times the
all-reduces (see ``ra_traces.py``) and the final dispatch/combine.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GENERALIZED = REPO / "oric/microbench/generalized_expander"
sys.path.insert(0, str(GENERALIZED))

import gen_microbench_generalized as gen  # noqa: E402

Edge = Tuple[int, int]

# ---------------------------------------------------------------------------
# Case configuration
# ---------------------------------------------------------------------------

ROUTES = {
    16: REPO / (
        "oric/expander_switch_graph/"
        "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
        "routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
    ),
    32: REPO / (
        "oric/expander_switch_graph/"
        "expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/"
        "routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json"
    ),
}
# Closest recorded traffic matrices available in this repository (the
# paper's per-rank files live in the private MLSynth repository). The
# generator uses popularity row (source mod rows) and permutes expert
# columns once per call, exactly as in file mode of the paper harness.
DISTRIBUTION = {
    16: REPO / "tlos+baton/mlsynth/distribution_files/traffic_matrix_64experts_per_iteration.json",
    32: REPO / "tlos+baton/mlsynth/distribution_files/traffic_matrix_128experts.json",
}
WEIGHTS_DIR = GENERALIZED / "weights/v5_5_mc1_t1000/selected"


def weights_file(ep_size: int, top_k: int) -> Path:
    return WEIGHTS_DIR / f"baton_v5_5_{ep_size}d8_K{top_k}_uniform_mc1_T1000_seed0badf00d.json"


@dataclass(frozen=True)
class Case:
    ep_size: int
    top_k: int
    tokens_per_rank: int
    seed: int
    traffic: str = "file"          # "file" (recorded matrix) or "uniform"
    hidden_size: int = 7168
    bytes_per_val: int = 2
    intermediate_size: int = 2048

    @property
    def num_experts(self) -> int:
        return 4 * self.ep_size

    @property
    def bytes_per_token(self) -> int:
        return self.hidden_size * self.bytes_per_val

    @property
    def name(self) -> str:
        return (f"ep{self.ep_size}_{self.traffic}_K{self.top_k}_"
                f"T{self.tokens_per_rank}_seed{self.seed:08x}")


# ---------------------------------------------------------------------------
# Workload sampling (shared by every policy, so all see identical tokens)
# ---------------------------------------------------------------------------


def load_topology(ep_size: int) -> Dict[int, Set[int]]:
    return gen.load_adjacency(str(ROUTES[ep_size]), ep_size)


def sample_expert_picks(case: Case) -> np.ndarray:
    """Sample [R, T, K] distinct expert picks like the generator's sampler.

    Mirrors ``compute_per_token_routing``: one shared RNG seeded with the
    case seed, a per-call permutation of the expert columns in file mode, a
    per-source popularity row, and Gumbel top-K without replacement.
    """
    rng = np.random.default_rng(case.seed)
    external = None
    if case.traffic == "file":
        external = gen.load_external_matrix(str(DISTRIBUTION[case.ep_size]),
                                            case.num_experts)
        if external is None:
            raise SystemExit(f"traffic file did not load: {DISTRIBUTION[case.ep_size]}")
    permutation = rng.permutation(case.num_experts) if external is not None else None
    picks = np.empty((case.ep_size, case.tokens_per_rank, case.top_k), dtype=np.int64)
    for source in range(case.ep_size):
        probs = gen._per_source_distribution(
            source, case.ep_size, case.num_experts, case.traffic, rng,
            external, permutation, 1e6,
        )
        gumbel = -np.log(-np.log(rng.uniform(
            low=1e-30, high=1.0, size=(case.tokens_per_rank, case.num_experts))))
        scores = np.log(probs + 1e-30)[None, :] + gumbel
        picks[source] = np.argpartition(-scores, case.top_k - 1, axis=1)[:, :case.top_k]
    return picks


def destination_sets(case: Case, picks: np.ndarray) -> List[List[Tuple[int, ...]]]:
    """Per source, per token: sorted destination ranks excluding the source."""
    experts_per_gpu = case.num_experts // case.ep_size
    out: List[List[Tuple[int, ...]]] = []
    for source in range(case.ep_size):
        gpus = picks[source] // experts_per_gpu
        rows = []
        for row in gpus:
            rows.append(tuple(sorted(set(int(g) for g in row) - {source})))
        out.append(rows)
    return out


def expert_apps_per_rank(case: Case, picks: np.ndarray) -> Dict[int, int]:
    experts_per_gpu = case.num_experts // case.ep_size
    counts = np.bincount((picks // experts_per_gpu).ravel(), minlength=case.ep_size)
    return {r: int(counts[r]) for r in range(case.ep_size)}


# ---------------------------------------------------------------------------
# Link bookkeeping
# ---------------------------------------------------------------------------


@dataclass
class LinkIndex:
    links: List[Edge]
    index: Dict[Edge, int]
    reverse: np.ndarray

    @classmethod
    def build(cls, adjacency: Dict[int, Set[int]]) -> "LinkIndex":
        links = sorted((u, v) for u in adjacency for v in adjacency[u])
        index = {edge: i for i, edge in enumerate(links)}
        reverse = np.array([index[(v, u)] for (u, v) in links], dtype=np.int64)
        return cls(links, index, reverse)

    def __len__(self) -> int:
        return len(self.links)


def tree_link_loads(trees: Dict[int, Dict[int, Tuple[Edge, ...]]],
                    links: LinkIndex) -> np.ndarray:
    """Number of tree edges (token copies) on every directed link."""
    loads = np.zeros(len(links), dtype=np.int64)
    index = links.index
    for per_token in trees.values():
        for edges in per_token.values():
            for edge in edges:
                loads[index[edge]] += 1
    return loads


class TreeSolution:
    """Minimal RoutingResult stand-in accepted by the exact tree emitters."""

    def __init__(self, case: Case, trees: Dict[int, Dict[int, Tuple[Edge, ...]]],
                 apps: Dict[int, int]):
        self.ep_size = case.ep_size
        self.bytes_per_token = case.bytes_per_token
        self.token_tree_edges = trees
        self.expert_apps_per_rank = apps


# ---------------------------------------------------------------------------
# V5.5 routing and the RA-V5.5 variant
# ---------------------------------------------------------------------------


def load_costs(ep_size: int, top_k: int) -> Dict[Edge, float]:
    return gen.load_link_costs(str(weights_file(ep_size, top_k)))


def route_v55(case: Case, adjacency: Dict[int, Set[int]], picks: np.ndarray,
              costs: Dict[Edge, float]):
    """One pass of the unchanged canonical V5.5 policy on fixed tokens."""
    return gen.compute_per_token_routing(
        case.ep_size, case.num_experts, case.top_k, case.tokens_per_rank,
        case.bytes_per_token, adjacency,
        "uniform", None, 1e6, "round_robin", case.seed,
        "piggyback_generalized",
        staged_path_policy="source_local_weighted_edge_balance_lookahead",
        max_hops=3,
        link_costs=costs,
        expert_picks_by_source=picks,
    )


def v55_cost_update(costs: Dict[Edge, float], loads: np.ndarray, links: LinkIndex,
                    eta: float, cmin: float = 0.1, cmax: float = 10.0) -> Dict[Edge, float]:
    """The V5.5 trainer update (train_weighted_lookahead_costs.py) on real loads."""
    average = float(loads.mean())
    log_costs = {edge: math.log(costs.get(edge, 1.0)) for edge in links.links}
    for i, edge in enumerate(links.links):
        log_costs[edge] += eta * (loads[i] / average - 1.0)
    center = sum(log_costs.values()) / len(log_costs)
    lo, hi = math.log(cmin), math.log(cmax)
    return {edge: math.exp(min(hi, max(lo, value - center)))
            for edge, value in log_costs.items()}


@dataclass
class RoundRecord:
    round: int
    max_load: int
    mean_load: float
    total_edges: int
    seconds: float
    extra: Dict[str, float] = field(default_factory=dict)


def run_ra_v55(case: Case, adjacency, picks, rounds: int, eta: float,
               log=print):
    """Return (records, trees_by_round) for rounds 1..rounds.

    ``trees_by_round`` only retains rounds that set a new best maximum link
    load (the only rounds best-round selection can ever return).
    """
    import time
    links = LinkIndex.build(adjacency)
    costs = load_costs(case.ep_size, case.top_k)
    records: List[RoundRecord] = []
    kept: Dict[int, Dict[int, Dict[int, Tuple[Edge, ...]]]] = {}
    best = None
    for r in range(1, rounds + 1):
        started = time.monotonic()
        result = route_v55(case, adjacency, picks, costs)
        trees = result.token_tree_edges
        loads = tree_link_loads(trees, links)
        rec = RoundRecord(r, int(loads.max()), float(loads.mean()), int(loads.sum()),
                          time.monotonic() - started)
        records.append(rec)
        if best is None or rec.max_load < best:
            best = rec.max_load
            kept[r] = trees
        log(f"  [RA-V5.5 {case.name}] round {r}: max={rec.max_load} "
            f"mean={rec.mean_load:.1f} edges={rec.total_edges} ({rec.seconds:.1f}s)")
        costs = v55_cost_update(costs, loads, links, eta)
        del result
    return records, kept


def best_round_upto(records: Sequence[RoundRecord], R: int) -> int:
    """Round chosen after R all-reduces: first round with the minimum max load."""
    window = records[:R]
    best = min(rec.max_load for rec in window)
    return next(rec.round for rec in window if rec.max_load == best)


# ---------------------------------------------------------------------------
# Steiner oracle and the RA-Steiner (MWU) variant
# ---------------------------------------------------------------------------


def _apsp(weights: np.ndarray, n: int, links: LinkIndex) -> Tuple[np.ndarray, np.ndarray]:
    """Floyd-Warshall with next-hop table; weights indexed by directed link."""
    dist = np.full((n, n), np.inf)
    nxt = -np.ones((n, n), dtype=np.int64)
    for i, (u, v) in enumerate(links.links):
        dist[u, v] = weights[i]
        nxt[u, v] = v
    for v in range(n):
        dist[v, v] = 0.0
        nxt[v, v] = v
    for k in range(n):
        via = dist[:, k:k + 1] + dist[k:k + 1, :]
        better = via < dist
        if better.any():
            dist = np.where(better, via, dist)
            nxt = np.where(better, nxt[:, k:k + 1], nxt)
    return dist, nxt


def _path(nxt: np.ndarray, u: int, v: int) -> List[int]:
    path = [u]
    while u != v:
        u = int(nxt[u, v])
        path.append(u)
    return path


class SteinerOracle:
    """KMB (symmetrised) vs directed SPT, best of the two in directed prices.

    ``variants`` perturbed copies of the prices: copy j multiplies every
    directed link price by exp(sigma * N(0,1)) (plus a 1e-6 jitter that only
    breaks exact ties). Token t of source s uses copy (7919 s + t) mod
    variants. With sigma = 0 this is an exact best response to the round's
    prices with randomised tie-breaking; with sigma > 0 it is a perturbed
    (follow-the-perturbed-leader style) best response, a
    exp(2 sigma)-approximate one, which spreads tokens over near-tied trees.
    """

    def __init__(self, n: int, links: LinkIndex, prices: np.ndarray,
                 rng: np.random.Generator, variants: int = 16, sigma: float = 0.0):
        self.n = n
        self.links = links
        self.prices = prices
        self.tables = []
        for _ in range(variants):
            noise = np.exp(sigma * rng.standard_normal(len(links))) if sigma > 0 else 1.0
            jitter = 1.0 + 1e-6 * rng.random(len(links))
            y_choice = prices * noise * jitter
            z = y_choice + y_choice[links.reverse]
            zd, znext = _apsp(z, n, links)
            yd, ynext = _apsp(y_choice, n, links)
            # Trees are compared in the *perturbed* directed prices of the
            # variant (the perturbed leader), not in the true prices.
            self.tables.append((y_choice, z, zd, znext, yd, ynext))
        self.cache: Dict[Tuple[int, int, Tuple[int, ...]], Tuple[Edge, ...]] = {}
        self.hits = 0

    def tree(self, source: int, dests: Tuple[int, ...], token: int) -> Tuple[Edge, ...]:
        if not dests:
            return ()
        variant = (7919 * source + token) % len(self.tables)
        key = (variant, source, dests)
        cached = self.cache.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        y, z, zd, znext, yd, ynext = self.tables[variant]
        index = self.links.index
        kmb = self._kmb(source, dests, zd, znext)
        spt = self._spt(source, dests, ynext)
        cost_kmb = sum(y[index[e]] for e in kmb)
        cost_spt = sum(y[index[e]] for e in spt)
        chosen = kmb if cost_kmb <= cost_spt else spt
        self.cache[key] = chosen
        return chosen

    @staticmethod
    def _orient_prune(source: int, terminals: Set[int],
                      undirected: Set[Tuple[int, int]]) -> Tuple[Edge, ...]:
        adj: Dict[int, List[int]] = {}
        for a, b in undirected:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        parent = {source: None}
        order = [source]
        for u in order:
            for w in sorted(adj.get(u, ())):
                if w not in parent:
                    parent[w] = u
                    order.append(w)
        keep: Set[int] = set()
        for t in terminals:
            v = t
            while v != source and v not in keep:
                keep.add(v)
                v = parent[v]
        # Emit edges parent-before-child (BFS order) for readable traces.
        return tuple((parent[v], v) for v in order if v in keep)

    def _kmb(self, source: int, dests: Tuple[int, ...], zd: np.ndarray,
             znext: np.ndarray) -> Tuple[Edge, ...]:
        terms = (source,) + dests
        k = len(terms)
        # Prim's MST on the metric closure of the terminals.
        in_tree = [False] * k
        best = [math.inf] * k
        link_to = [-1] * k
        best[0] = 0.0
        mst_pairs = []
        for _ in range(k):
            i = min((j for j in range(k) if not in_tree[j]), key=lambda j: (best[j], terms[j]))
            in_tree[i] = True
            if link_to[i] >= 0:
                mst_pairs.append((terms[link_to[i]], terms[i]))
            ti = terms[i]
            for j in range(k):
                if not in_tree[j]:
                    d = zd[ti, terms[j]]
                    if d < best[j]:
                        best[j] = d
                        link_to[j] = i
        undirected: Set[Tuple[int, int]] = set()
        for a, b in mst_pairs:
            path = _path(znext, a, b)
            for u, v in zip(path, path[1:]):
                undirected.add((min(u, v), max(u, v)))
        return self._orient_prune(source, set(dests), undirected)

    def _spt(self, source: int, dests: Tuple[int, ...], ynext: np.ndarray) -> Tuple[Edge, ...]:
        undirected: Set[Tuple[int, int]] = set()
        parent_of: Dict[int, int] = {}
        for d in dests:
            path = _path(ynext, source, d)
            for u, v in zip(path, path[1:]):
                if v in parent_of and parent_of[v] != u:
                    # Inconsistent next-hop trees cannot happen with one
                    # source-rooted table, but guard against it anyway.
                    continue
                parent_of[v] = u
        order = [source]
        children: Dict[int, List[int]] = {}
        for v, u in parent_of.items():
            children.setdefault(u, []).append(v)
        edges = []
        for u in order:
            for v in sorted(children.get(u, ())):
                edges.append((u, v))
                order.append(v)
        del undirected
        return tuple(edges)


def run_ra_steiner(case: Case, adjacency, dests: List[List[Tuple[int, ...]]],
                   max_allreduces: int, eps: float, log=print,
                   variants: int = 16, sigma: float = 0.0):
    """Return (records, trees_per_round) for rounds 1..max_allreduces+1.

    ``trees_per_round[r][source][token]`` is the tree of round r.
    """
    import time
    links = LinkIndex.build(adjacency)
    n = case.ep_size
    rng = np.random.default_rng(case.seed ^ 0x57E1E5)
    cumulative = np.zeros(len(links))
    width = 1.0
    records: List[RoundRecord] = []
    trees_per_round: List[Dict[int, Dict[int, Tuple[Edge, ...]]]] = []
    for r in range(1, max_allreduces + 2):
        started = time.monotonic()
        eta = eps / width
        logits = eta * cumulative
        prices = np.exp(logits - logits.max())
        prices /= prices.sum()
        oracle = SteinerOracle(n, links, prices, rng, variants, sigma)
        trees: Dict[int, Dict[int, Tuple[Edge, ...]]] = {}
        price_sum = 0.0
        for source in range(n):
            per_token: Dict[int, Tuple[Edge, ...]] = {}
            for token, dset in enumerate(dests[source]):
                if not dset:
                    continue
                tree = oracle.tree(source, dset, token)
                per_token[token] = tree
            trees[source] = per_token
        loads = tree_link_loads(trees, links)
        price_sum = float(np.dot(prices, loads))
        rec = RoundRecord(r, int(loads.max()), float(loads.mean()), int(loads.sum()),
                          time.monotonic() - started,
                          {"price_weighted_load": price_sum,
                           "cache_hit_rate": oracle.hits / max(1, sum(len(t) for t in trees.values()))})
        records.append(rec)
        trees_per_round.append(trees)
        log(f"  [RA-Steiner {case.name}] round {r}: max={rec.max_load} "
            f"mean={rec.mean_load:.1f} edges={rec.total_edges} "
            f"cache={rec.extra['cache_hit_rate']:.2f} ({rec.seconds:.1f}s)")
        if r <= max_allreduces:  # the all-reduce of round r feeds round r+1
            cumulative += loads
            width = max(width, float(loads.max()))
    return records, trees_per_round


def steiner_final_trees(case: Case, trees_per_round, allreduces: int,
                        token_uniform: Dict[int, np.ndarray]) -> Dict[int, Dict[int, Tuple[Edge, ...]]]:
    """Per-token uniform sample over rounds 1..allreduces+1 (coupled draws)."""
    rounds = allreduces + 1
    final: Dict[int, Dict[int, Tuple[Edge, ...]]] = {}
    for source, per_token in trees_per_round[0].items():
        choice = np.minimum((token_uniform[source] * rounds).astype(np.int64), rounds - 1)
        out = {}
        for token in per_token:
            out[token] = trees_per_round[int(choice[token])][source][token]
        final[source] = out
    return final


def fractional_max_load(trees_per_round, allreduces: int, links: LinkIndex) -> float:
    total = np.zeros(len(links))
    for r in range(allreduces + 1):
        total += tree_link_loads(trees_per_round[r], links)
    return float(total.max() / (allreduces + 1))


def validate_trees(case: Case, trees, dests) -> None:
    """Every token tree is an out-arborescence from its source covering D_t."""
    for source in range(case.ep_size):
        for token, dset in enumerate(dests[source]):
            if not dset:
                continue
            edges = trees[source][token]
            parent = {}
            for u, v in edges:
                if v in parent or v == source:
                    raise ValueError(f"not a tree: source {source} token {token}")
                parent[v] = u
            for d in dset:
                v, hops = d, 0
                while v != source:
                    v = parent[v]
                    hops += 1
                    if hops > case.ep_size:
                        raise ValueError("cycle in tree")


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=True))
