#!/usr/bin/env python3
"""Quick end-to-end checks of the round-allreduce pipeline on a small case."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ra_core as rc  # noqa: E402
import ra_traces as rt  # noqa: E402


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/ra_smoke")
    ep = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    T = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    case = rc.Case(ep_size=ep, top_k=8, tokens_per_rank=T, seed=0xDEADBEEF)
    adj = rc.load_topology(ep)
    links = rc.LinkIndex.build(adj)
    parent, children, depth = rt.bfs_tree(adj)
    print(f"links={len(links)} bfs_depth={depth} root_children={len(children[0])}")

    picks = rc.sample_expert_picks(case)
    dests = rc.destination_sets(case, picks)
    apps = rc.expert_apps_per_rank(case, picks)

    # All-reduce-only timing for 1 and 2 rounds.
    for rounds in (1, 2):
        sol = rc.TreeSolution(case, {s: {} for s in range(ep)}, apps)
        prefix = rt.write_traces(out / f"ar{rounds}" / "expander", f"ar{rounds}", case, sol,
                                 "expander", "both", allreduce_rounds=rounds,
                                 adjacency=adj, num_links=len(links), moe=False)
        res = rt.run_astra(prefix, ep, "expander", 14, out / f"ar{rounds}.log")
        print(f"all-reduce only, rounds={rounds}: {res['wall_ms']*1e3:.3f} us "
              f"(sim {res['sim_seconds']:.2f}s)")

    # RA-V5.5: 3 rounds.
    t0 = time.monotonic()
    records, kept = rc.run_ra_v55(case, adj, picks, rounds=3, eta=0.05)
    print(f"RA-V5.5 planning {time.monotonic()-t0:.1f}s; maxima {[r.max_load for r in records]}")
    best = rc.best_round_upto(records, 3)
    sol = rc.TreeSolution(case, kept[best], apps)
    rc.validate_trees(case, kept[best], dests)
    for rounds in (0, 3):
        prefix = rt.write_traces(out / f"v55_ar{rounds}" / "expander", f"v55_ar{rounds}", case,
                                 sol, "expander", "both", allreduce_rounds=rounds,
                                 adjacency=adj, num_links=len(links))
        res = rt.run_astra(prefix, ep, "expander", 14, out / f"v55_ar{rounds}.log")
        print(f"RA-V5.5 best round {best}, all-reduces={rounds}: {res['wall_ms']:.4f} ms "
              f"(sim {res['sim_seconds']:.2f}s)")

    # RA-Steiner: 2 all-reduces -> 3 rounds.
    t0 = time.monotonic()
    srec, per_round = rc.run_ra_steiner(case, adj, dests, max_allreduces=2, eps=1.0)
    print(f"RA-Steiner planning {time.monotonic()-t0:.1f}s; maxima {[r.max_load for r in srec]}")
    rng = np.random.default_rng(case.seed ^ 0x5A3)
    u = {s: rng.random(T) for s in range(ep)}
    for allreduces in (0, 2):
        trees = rc.steiner_final_trees(case, per_round, allreduces, u)
        rc.validate_trees(case, trees, dests)
        loads = rc.tree_link_loads(trees, links)
        sol = rc.TreeSolution(case, trees, apps)
        prefix = rt.write_traces(out / f"st_ar{allreduces}" / "expander", f"st_ar{allreduces}",
                                 case, sol, "expander", "both", allreduce_rounds=allreduces,
                                 adjacency=adj, num_links=len(links))
        res = rt.run_astra(prefix, ep, "expander", 14, out / f"st_ar{allreduces}.log")
        print(f"RA-Steiner all-reduces={allreduces}: max link load {loads.max()} "
              f"frac {rc.fractional_max_load(per_round, allreduces, links):.1f} "
              f"-> {res['wall_ms']:.4f} ms")

    # Switch reference on the same tokens.
    v55 = rc.route_v55(case, adj, picks, rc.load_costs(ep, 8))
    prefix = rt.write_traces(out / "switch" / "switch", "switch", case, v55, "switch", "both")
    res = rt.run_astra(prefix, ep, "switch", 14, out / "switch.log")
    print(f"switch: {res['wall_ms']:.4f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
