#!/usr/bin/env python3
"""Evaluate Switch, V5.5, RA-V5.5 and RA-Steiner on 16/32-rank expanders.

For every case (size, traffic, top-k, tokens/rank, seed) all policies route
identical tokens. The driver writes one JSON file per case under
``--output/cases`` (resumable) containing the per-round planner statistics,
the analytical maximum link loads and every ASTRA-sim wall time:

  ar_only[R]        R four-phase all-reduces alone (topology-only, cached)
  switch            MoE block on the ideal shared switch
  *_moe             MoE block (dispatch, experts, combine) of a final routing
  *_dispatch        dispatch alone of the same routing
  *_total[R]        R all-reduces followed by the MoE block (one trace)

Traces are deleted right after their simulation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ra_core as rc  # noqa: E402
import ra_traces as rt  # noqa: E402

HERE = Path(__file__).resolve().parent
SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)
PEAK_FLOPS = 800e12


def packet_kib(tokens: int) -> int:
    # Paper harness: 14 KiB packets for inference batches, 1,000 KiB for training.
    return 14 if tokens <= 256 else 1000


class Simulator:
    """Writes traces in the calling thread and runs ASTRA-sim in a pool."""

    def __init__(self, workdir: Path, jobs: int):
        self.workdir = workdir
        self.pool = ThreadPoolExecutor(max_workers=jobs)
        self.futures = {}
        self.lock = threading.Lock()

    def submit(self, key: str, write_fn, ep: int, network: str, pkt: int):
        trace_dir = self.workdir / key
        if trace_dir.exists():
            shutil.rmtree(trace_dir)
        prefix = write_fn(trace_dir / "w")

        def job():
            try:
                return rt.run_astra(prefix, ep, network, pkt, trace_dir.parent / f"{key}.log")
            finally:
                shutil.rmtree(trace_dir, ignore_errors=True)

        self.futures[key] = self.pool.submit(job)

    def results(self) -> Dict[str, dict]:
        out = {key: fut.result() for key, fut in self.futures.items()}
        self.futures = {}
        return out


def ar_only_times(sim: Simulator, size: int, rounds: List[int], cache_file: Path) -> Dict[int, float]:
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    key = str(size)
    have = {int(k): v for k, v in cache.get(key, {}).items()}
    todo = [r for r in rounds if r > 0 and r not in have]
    if todo:
        adj = rc.load_topology(size)
        links = rc.LinkIndex.build(adj)
        case = rc.Case(size, 8, 1, 0)
        empty = rc.TreeSolution(case, {s: {} for s in range(size)}, {})
        for r in todo:
            sim.submit(f"ar_{size}_{r}", lambda d, r=r: rt.write_traces(
                d, f"ar{r}", case, empty, "expander", "both", allreduce_rounds=r,
                adjacency=adj, num_links=len(links), moe=False), size, "expander", 14)
        for k, v in sim.results().items():
            have[int(k.split("_")[-1])] = v["wall_ms"]
        cache[key] = {str(k): v for k, v in sorted(have.items())}
        cache_file.write_text(json.dumps(cache, indent=1))
    have[0] = 0.0
    return have


def run_case(args, sim: Simulator, case: rc.Case, ar_ms: Dict[int, float]) -> dict:
    t_case = time.monotonic()
    adj = rc.load_topology(case.ep_size)
    links = rc.LinkIndex.build(adj)
    picks = rc.sample_expert_picks(case)
    dests = rc.destination_sets(case, picks)
    apps = rc.expert_apps_per_rank(case, picks)
    flops, _ = rt.experts_sizing(case, apps)
    compute_ms = max(flops.values()) / PEAK_FLOPS * 1e3
    pkt = packet_kib(case.tokens_per_rank)
    out: dict = {"case": case.__dict__ | {"name": case.name}, "compute_ms": compute_ms,
                 "num_links": len(links), "params": {"eta": args.eta, "eps": args.eps,
                                                      "sigma": args.sigma}}

    # ---- planning -----------------------------------------------------
    v55_rounds = max(args.v55_rounds)
    v55_records, v55_kept = rc.run_ra_v55(case, adj, picks, v55_rounds, args.eta)
    st_max = max(args.steiner_rounds)
    st_records, st_per_round = rc.run_ra_steiner(case, adj, dests, st_max, args.eps,
                                                 sigma=args.sigma)
    out["v55_records"] = [r.__dict__ for r in v55_records]
    out["steiner_records"] = [r.__dict__ for r in st_records]
    rng = np.random.default_rng(case.seed ^ 0x5A3)
    uniform = {s: rng.random(case.tokens_per_rank) for s in range(case.ep_size)}

    v55_trees = v55_kept[1]
    out["analytic"] = {"v55_max": int(rc.tree_link_loads(v55_trees, links).max())}
    ra_choice = {R: rc.best_round_upto(v55_records, R) for R in args.v55_rounds}
    out["ra_v55_choice"] = ra_choice
    out["analytic"]["ra_v55_max"] = {R: v55_records[ra_choice[R] - 1].max_load
                                     for R in args.v55_rounds}
    st_final = {}
    out["analytic"]["ra_steiner_max"] = {}
    out["analytic"]["ra_steiner_fractional"] = {}
    for R in args.steiner_rounds:
        trees = rc.steiner_final_trees(case, st_per_round, R, uniform)
        rc.validate_trees(case, trees, dests)
        st_final[R] = trees
        out["analytic"]["ra_steiner_max"][R] = int(rc.tree_link_loads(trees, links).max())
        out["analytic"]["ra_steiner_fractional"][R] = rc.fractional_max_load(st_per_round, R, links)
    del st_per_round
    out["planning_seconds"] = time.monotonic() - t_case

    # ---- simulations ----------------------------------------------------
    def tree_writer(trees, phase, rounds=0):
        sol = rc.TreeSolution(case, trees, apps)
        return lambda d: rt.write_traces(d, "w", case, sol, "expander", phase,
                                         allreduce_rounds=rounds, adjacency=adj,
                                         num_links=len(links))

    base = case.name
    v55_obj = rc.route_v55(case, adj, picks, rc.load_costs(case.ep_size, case.top_k)) \
        if args.switch else None
    if args.switch:
        sim.submit(f"{base}_switch_moe", lambda d: rt.write_traces(
            d, "w", case, v55_obj, "switch", "both"), case.ep_size, "switch", pkt)
        sim.submit(f"{base}_switch_dispatch", lambda d: rt.write_traces(
            d, "w", case, v55_obj, "switch", "dispatch"), case.ep_size, "switch", pkt)
    dispatch_v55_rounds = {1} | {ra_choice[R] for R in args.dispatch_rounds if R in ra_choice}
    for rnd in sorted(set(ra_choice.values()) | {1}):
        trees = v55_kept[rnd]
        sim.submit(f"{base}_v55round{rnd}_moe", tree_writer(trees, "both"), case.ep_size,
                   "expander", pkt)
        if not args.skip_dispatch and rnd in dispatch_v55_rounds:
            sim.submit(f"{base}_v55round{rnd}_dispatch", tree_writer(trees, "dispatch"),
                       case.ep_size, "expander", pkt)
    for R in args.total_rounds:
        if R in ra_choice:
            sim.submit(f"{base}_rav55_total{R}", tree_writer(v55_kept[ra_choice[R]], "both", R),
                       case.ep_size, "expander", pkt)
    for R in args.steiner_rounds:
        sim.submit(f"{base}_steiner{R}_moe", tree_writer(st_final[R], "both"), case.ep_size,
                   "expander", pkt)
        if not args.skip_dispatch and R in args.dispatch_rounds:
            sim.submit(f"{base}_steiner{R}_dispatch", tree_writer(st_final[R], "dispatch"),
                       case.ep_size, "expander", pkt)
        if R in args.total_rounds and R > 0:
            sim.submit(f"{base}_steiner_total{R}", tree_writer(st_final[R], "both", R),
                       case.ep_size, "expander", pkt)
    results = sim.results()
    out["sims"] = {k[len(base) + 1:]: v for k, v in results.items()}
    out["ar_only_ms"] = {R: ar_ms[R] for R in sorted(ar_ms)}
    out["case_seconds"] = time.monotonic() - t_case
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--tokens", type=int, nargs="+", default=[64, 256, 1024, 5120])
    ap.add_argument("--top-k", type=int, nargs="+", default=[8])
    ap.add_argument("--seeds", type=lambda s: int(s, 0), nargs="+", default=list(SEEDS))
    ap.add_argument("--traffic", default="file", choices=["file", "uniform"])
    ap.add_argument("--v55-rounds", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8])
    ap.add_argument("--steiner-rounds", type=int, nargs="+", default=[0, 1, 2, 4, 8, 16])
    ap.add_argument("--total-rounds", type=int, nargs="+", default=[1, 2, 4, 8, 16],
                    help="R values that also get a single full (all-reduce + MoE) trace")
    ap.add_argument("--eta", type=float, required=True)
    ap.add_argument("--eps", type=float, required=True)
    ap.add_argument("--sigma", type=float, required=True)
    ap.add_argument("--dispatch-rounds", type=int, nargs="+", default=[0, 4, 16],
                    help="R values whose final routing also gets a dispatch-only run")
    ap.add_argument("--no-switch", dest="switch", action="store_false")
    ap.add_argument("--skip-dispatch", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--output", type=Path, default=HERE / "results")
    ap.add_argument("--workdir", type=Path, required=True)
    args = ap.parse_args()

    cases_dir = args.output / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    sim = Simulator(args.workdir, args.jobs)
    all_rounds = sorted(set(args.v55_rounds) | set(args.steiner_rounds) | set(args.total_rounds))
    for size in args.sizes:
        ar_ms = ar_only_times(sim, size, all_rounds, args.output / "ar_only.json")
        print(f"[ar] size={size}: " + ", ".join(f"R={r}: {v*1e3:.2f}us"
                                                for r, v in sorted(ar_ms.items()) if r),
              flush=True)
        for tokens in args.tokens:
            for top_k in args.top_k:
                for seed in args.seeds:
                    case = rc.Case(size, top_k, tokens, seed, traffic=args.traffic)
                    path = cases_dir / f"{case.name}.json"
                    if path.exists():
                        print(f"[skip] {case.name}", flush=True)
                        continue
                    print(f"[case] {case.name}", flush=True)
                    result = run_case(args, sim, case, ar_ms)
                    path.write_text(json.dumps(result, indent=1, default=float))
                    s = result["sims"]
                    print(f"[done] {case.name} in {result['case_seconds']:.0f}s: "
                          f"switch={s.get('switch_moe', {}).get('wall_ms', float('nan')):.4f} "
                          f"v55={s['v55round1_moe']['wall_ms']:.4f} ms", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
