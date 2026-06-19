"""Per-edge byte breakdown analyser for the EP-collectives microbench.

Reuses the routing logic from gen_microbench.py (no simulator runs) to
dissect each expander edge X->Y into:

    direct   : direct_count[X][Y]  * bpt   (X pushes for Y's consumption)
    residual : residual_count[X][Y] * bpt  (X relays via Y to a multi-hop C)
    forward  : sum_A forward_count[A][X][Y] * bpt  (X is mid forwarding to Y)

Three views are printed for every (mode, mid_policy, K):
    1. Busiest-edge composition: which component dominates the bottleneck.
    2. Aggregate share: direct / residual / forward fractions across all edges.
    3. Per-component imbalance (max-link / mean-link), separating direct,
       residual, and forward — points at the imbalance source.

Driving target is the link-level straggler discussion in the README's
"Per-edge imbalance" section.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gen_microbench import (  # noqa: E402
    compute_per_token_routing,
    load_adjacency,
    load_external_matrix,
    load_lp_weights,
)

EP = 16
T = 5120
H = 7168
BPV = 2  # bf16
BPT = H * BPV
NUM_EXPERTS = 256
DIST = "file"
REPO_ROOT = ROOT.parent.parent
ROUTES_FILE = str(
    REPO_ROOT
    / "oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
)
DIST_FILE = str(
    REPO_ROOT
    / "extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
)
LP_WEIGHTS_DIR = REPO_ROOT / "oric/microbench/routing_analysis"
SEED = 0xDEADBEEF

CASES = [
    # (exp_dispatch_mode, mid_policy)
    ("piggyback", "uniform"),
    ("piggyback", "least_loaded"),
    ("piggyback", "subset_lp"),
    ("regular",   "uniform"),
    ("regular",   "least_loaded"),
    ("regular",   "subset_lp"),
]
KS = (1, 2, 4, 8)


def per_edge_breakdown(R, ep_size: int):
    """Return (direct, residual, forward) bytes matrices indexed [src][dst]."""
    direct = np.zeros((ep_size, ep_size), dtype=np.int64)
    residual = np.zeros((ep_size, ep_size), dtype=np.int64)
    forward = np.zeros((ep_size, ep_size), dtype=np.int64)
    bpt = R.bytes_per_token
    for X in range(ep_size):
        for Y, n in R.direct_count[X].items():
            direct[X, Y] = n * bpt
        for Y, n in R.residual_count[X].items():
            residual[X, Y] = n * bpt
    for _A, per_mid in R.forward_count.items():
        for X, per_leaf in per_mid.items():
            for Y, count in per_leaf.items():
                forward[X, Y] += count * bpt
    return direct, residual, forward


def imbalance(M: np.ndarray) -> float:
    nz = M[M > 0]
    return float(M.max()) / float(nz.mean()) if nz.size else float("nan")


def label(mode: str, policy: str) -> str:
    return f"{mode:<10}/{policy:<12}"


def collect(adjacency, ext_matrix):
    """Run routing for every (mode, policy, K) combo and cache breakdowns."""
    out = {}
    lp_cache = {}
    for mode, policy in CASES:
        for K in KS:
            lp_weights = None
            if policy == "subset_lp":
                if K not in lp_cache:
                    lp_path = LP_WEIGHTS_DIR / f"subset_aware_lp_weights_topk{K}.json"
                    lp_cache[K] = load_lp_weights(str(lp_path))
                lp_weights = lp_cache[K]
            R = compute_per_token_routing(
                ep_size=EP,
                num_experts=NUM_EXPERTS,
                top_k=K,
                tokens_per_rank=T,
                bytes_per_token=BPT,
                adjacency=adjacency,
                distribution=DIST,
                external_matrix=ext_matrix,
                dirichlet_alpha=1.0,
                mid_policy=policy,
                seed=SEED,
                exp_dispatch_mode=mode,
                lp_weights=lp_weights,
            )
            direct, residual, forward = per_edge_breakdown(R, EP)
            edge_total = direct + residual + forward
            np.fill_diagonal(edge_total, 0)
            out[(mode, policy, K)] = (direct, residual, forward, edge_total)
    return out


def print_busiest_edge(cache):
    print("=== Busiest edge: max-link size, max/avg ratio, byte composition ===")
    print(f"{'mode/policy':<24} {'K':>2}  total_GB  max_link_MB  max/avg  edge   direct%  residual%  forward%")
    print("-" * 110)
    for mode, policy in CASES:
        for K in KS:
            direct, residual, forward, edge_total = cache[(mode, policy, K)]
            mx = int(edge_total.max())
            if mx == 0:
                continue
            X, Y = (int(i) for i in np.unravel_index(edge_total.argmax(), edge_total.shape))
            nz = edge_total[edge_total > 0]
            avg = float(nz.mean())
            print(f"{label(mode, policy):<24} {K:>2}  "
                  f"{edge_total.sum()/1e9:>6.2f}    {mx/1e6:>6.1f}      "
                  f"{mx/avg:>4.2f}    {X:>2}->{Y:<2}  "
                  f"{direct[X, Y]/mx*100:>5.1f}    {residual[X, Y]/mx*100:>5.1f}     {forward[X, Y]/mx*100:>5.1f}")


def print_aggregate_share(cache):
    print()
    print("=== Aggregate byte share across ALL edges ===")
    print(f"{'mode/policy':<24} {'K':>2}  direct  residual  forward")
    print("-" * 60)
    for mode, policy in CASES:
        for K in KS:
            direct, residual, forward, _ = cache[(mode, policy, K)]
            tot = direct.sum() + residual.sum() + forward.sum()
            if tot == 0:
                continue
            print(f"{label(mode, policy):<24} {K:>2}  "
                  f"{direct.sum()/tot*100:>5.1f}%   {residual.sum()/tot*100:>5.1f}%    {forward.sum()/tot*100:>5.1f}%")


def print_component_imbalance(cache):
    print()
    print("=== Per-component imbalance (max-link / mean-link) ===")
    print(f"{'mode/policy':<24} {'K':>2}  edge   direct  residual  forward")
    print("-" * 65)
    for mode, policy in CASES:
        for K in KS:
            direct, residual, forward, edge_total = cache[(mode, policy, K)]
            print(f"{label(mode, policy):<24} {K:>2}  "
                  f"{imbalance(edge_total):>4.2f}    {imbalance(direct):>4.2f}    "
                  f"{imbalance(residual):>4.2f}     {imbalance(forward):>4.2f}")


def main():
    ext_matrix = load_external_matrix(DIST_FILE, NUM_EXPERTS)
    adjacency = load_adjacency(ROUTES_FILE, EP)
    cache = collect(adjacency, ext_matrix)
    print_busiest_edge(cache)
    print_aggregate_share(cache)
    print_component_imbalance(cache)


if __name__ == "__main__":
    main()
