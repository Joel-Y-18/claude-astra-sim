#!/usr/bin/env python3
"""Measure planner, trace-writing and ASTRA-sim times for one large case."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ra_core as rc  # noqa: E402
import ra_traces as rt  # noqa: E402


def main() -> int:
    out = Path(sys.argv[1])
    ep, T = int(sys.argv[2]), int(sys.argv[3])
    case = rc.Case(ep, 8, T, 0x0BADF00D)
    adj = rc.load_topology(ep)
    links = rc.LinkIndex.build(adj)
    t = time.monotonic()
    picks = rc.sample_expert_picks(case)
    dests = rc.destination_sets(case, picks)
    apps = rc.expert_apps_per_rank(case, picks)
    print(f"sampling {time.monotonic()-t:.1f}s", flush=True)
    t = time.monotonic()
    v55 = rc.route_v55(case, adj, picks, rc.load_costs(ep, 8))
    print(f"V5.5 planning (one round) {time.monotonic()-t:.1f}s", flush=True)
    t = time.monotonic()
    _, per_round = rc.run_ra_steiner(case, adj, dests, 0, 1.0, sigma=0.25)
    print(f"Steiner planning (one round) {time.monotonic()-t:.1f}s", flush=True)
    sol = rc.TreeSolution(case, v55.token_tree_edges, apps)
    t = time.monotonic()
    prefix = rt.write_traces(out / "v55" / "expander", "v55", case, sol, "expander", "both")
    print(f"trace writing {time.monotonic()-t:.1f}s", flush=True)
    res = rt.run_astra(prefix, ep, "expander", 1000, out / "v55.log")
    print(f"ASTRA-sim V5.5 MoE block: wall {res['wall_ms']:.3f} ms, sim {res['sim_seconds']:.1f}s",
          flush=True)
    t = time.monotonic()
    prefix = rt.write_traces(out / "switch" / "switch", "switch", case, v55, "switch", "both")
    res = rt.run_astra(prefix, ep, "switch", 1000, out / "switch.log")
    print(f"ASTRA-sim switch: wall {res['wall_ms']:.3f} ms, sim {res['sim_seconds']:.1f}s "
          f"(incl. writing {time.monotonic()-t:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
