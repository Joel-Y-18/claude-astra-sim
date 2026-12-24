#!/usr/bin/env python3
"""Check that the C port builds exactly the same trees as the Python V5.5 policy."""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "round_allreduce"))
import analytic_eval as ae  # noqa: E402
import ra_core as rc  # noqa: E402
from v55c import V55C  # noqa: E402

FLAME = HERE.parent / "data" / "flame-moe-1.7b"


def python_trees(n, num_experts, k, T, adjacency, picks, costs):
    res = rc.gen.compute_per_token_routing(
        n, num_experts, k, T, 7168 * 2, adjacency, "uniform", None, 1e6, "round_robin", 0x1234,
        "piggyback_generalized", staged_path_policy="source_local_weighted_edge_balance_lookahead",
        max_hops=3, link_costs=costs, expert_picks_by_source=picks)
    return res.token_tree_edges


def case(name, n, k, num_experts, T, cost_kind, picks_kind, seed):
    topo = ae.load_topology(f"expander{n}", 8)
    rng = np.random.default_rng(seed)
    if picks_kind == "flame":
        ids = np.load(FLAME / "iter_11029" / "layer_10_rg0.npy")[: n * T].astype(np.int64)
        picks = ids.reshape(n, T, 6)[:, :, :k] * (num_experts // 64)
    else:
        picks = np.stack([np.stack([rng.choice(num_experts, k, replace=False) for _ in range(T)])
                          for _ in range(n)])
    links = topo.links.links
    if cost_kind == "uniform":
        costs = {e: 1.0 for e in links}
    elif cost_kind == "lognormal":
        costs = {e: float(np.exp(0.5 * rng.standard_normal())) for e in links}
    else:  # coarse costs: many exact ties, exercising the round-robin counter
        costs = {e: float(rng.choice([0.5, 1.0, 2.0])) for e in links}
    t0 = time.time()
    py = python_trees(n, num_experts, k, T, topo.adjacency, picks, costs)
    tp = time.time() - t0
    planner = V55C(topo.adjacency, n, threads=4)
    t0 = time.time()
    edges, counts = planner.route(picks, num_experts // n, planner.cost_matrix(costs))
    tc = time.time() - t0
    bad = 0
    for A in range(n):
        for t in range(T):
            ref = py[A].get(t, ())
            got = tuple((int(u), int(v)) for u, v in edges[A, t, :counts[A, t]])
            if ref != got:
                bad += 1
                if bad <= 3:
                    print(f"  MISMATCH src {A} token {t}:\n    py {ref}\n    c  {got}")
    total = n * T
    print(f"{name:34s} tokens {total:6d} mismatches {bad:4d} | python {tp:6.1f}s  C {tc*1e3:7.1f}ms "
          f"(x{tp / max(tc, 1e-9):.0f})", flush=True)
    return bad


def main():
    bad = 0
    bad += case("n16 k6 uniform-cost random", 16, 6, 64, 256, "uniform", "random", 1)
    bad += case("n16 k6 coarse-cost flame", 16, 6, 64, 512, "coarse", "flame", 2)
    bad += case("n32 k6 lognormal flame", 32, 6, 64, 512, "lognormal", "flame", 3)
    bad += case("n32 k8 coarse random", 32, 8, 128, 256, "coarse", "random", 4)
    bad += case("n64 k6 uniform flame", 64, 6, 64, 256, "uniform", "flame", 5)
    bad += case("n64 k6 lognormal flame", 64, 6, 64, 256, "lognormal", "flame", 6)
    bad += case("n128 k8 coarse random (256 experts)", 128, 8, 256, 64, "coarse", "random", 7)
    print("ALL_MATCH" if bad == 0 else f"MISMATCHES {bad}")


if __name__ == "__main__":
    main()
