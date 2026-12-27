#!/usr/bin/env python3
"""ASTRA-sim confirmation of the max-link-load proxy for MoX-T trees against MoX (V5.5) trees.

One case = (GPUs G in {16, 32}, tokens per GPU T, FLAME layer, call index t >= 1) on the G-node
expander. Both planners route the same tokens of call t:

  mox    V5.5 (exact C port) with MoX's offline prior weights, as lab.MoX.loads / methods.MoXFixed;
  moxt   MoX-T exactly as xp.py's `MT` (methods.Trained, train = plan = safe-first lookahead greedy,
         R = 32 sample-split rounds): calls 0..t-1 are stepped, so the pool that plans call t was
         trained on call t-1;
  switch the same tokens on the ideal shared switch (flat dispatch/combine), for reference.

The trees go through the unchanged round_allreduce trace machinery (ra_traces.write_traces: one MoE
block = dispatch along the trees, expert compute, combine along the reversed trees) and the ASTRA-sim
analytical congestion-aware binary, one run at a time. Recorded per planner: simulated MoE-block and
dispatch-only wall time, and from the same trees max / mean link load and total copies.

  ../../../.venv-mox/bin/python astra_confirm.py --G 16 --T 1024 --layer layer_10 --call 5

Output: a table on stdout and results/astra/<case>.json. Traces are deleted after each simulation.
`--report` re-prints the table of a saved case; `--plan-only` gives the analytical columns alone.

Columns: max / mean / copies = copies per directed link of the trees and their total; "vs max*tau" =
dispatch-only time against max load x 14,336 B / 12.5 GB/s (the proxy; the simulator truncates the
1,146.88 ns per copy to 1,146 ns); est = max over GPUs of (2 x its busiest in-link x tau + its expert
compute); fixed = expert compute of the GPU at the head of the busiest link; us/copy = (MoE - fixed) / max.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

import lab
import methods as M

import ra_core as rc            # noqa: E402  (lab puts round_allreduce on sys.path)
import ra_traces as rt          # noqa: E402
from run_ra_eval import PEAK_FLOPS, packet_kib  # noqa: E402

HERE = Path(__file__).resolve().parent
LINK_GBPS = 12.5                # per directed link, configs/network/1D_*_fc.yml (decimal GB: 12.5 B/ns)
LATENCY_NS = 500.0
SCRATCH = Path("/tmp/claude-1000/s/012222478717/scratchpad/astra_confirm")


# ---------------------------------------------------------------------------
# Trees

def ordered_tree(root: int, pairs) -> tuple:
    """Check that `pairs` (u, v) form an out-arborescence from `root` and return them
    parent-before-child. An order that already is parent-before-child is kept (V5.5 emission
    order); otherwise breadth-first from the root, siblings in their given order."""
    pairs = [(int(u), int(v)) for u, v in pairs]
    have, ok, kids = {root}, True, {}
    for u, v in pairs:
        if v in have:
            raise ValueError(f"two parents or an arc into the source: root {root} {pairs}")
        kids.setdefault(u, []).append(v)
        ok &= u in have
        have.add(v)
    if ok:
        return tuple(pairs)
    out, frontier = [], [root]
    for u in frontier:
        for v in kids.get(u, ()):
            out.append((u, v))
            frontier.append(v)
    if len(out) != len(pairs):
        raise ValueError(f"arcs not connected to the source: root {root} {pairs}")
    return tuple(out)


def trees_moxt(g: lab.Graph, b: lab.Batch, arcs: np.ndarray, na: np.ndarray):
    trees = {s: {} for s in range(g.n)}
    for r in range(b.R):
        a = arcs[r, :na[r]]
        trees[int(b.roots[r])][int(b.tok[r])] = ordered_tree(int(b.roots[r]), zip(g.tails[a], g.heads[a]))
    return trees


def trees_mox(g: lab.Graph, edges: np.ndarray, counts: np.ndarray):
    trees = {s: {} for s in range(g.n)}
    for s, tok in zip(*np.nonzero(counts)):
        trees[int(s)][int(tok)] = ordered_tree(int(s), edges[s, tok, :counts[s, tok]])
    return trees


def check_cover(g: lab.Graph, b: lab.Batch, trees) -> None:
    """Exactly the batch's tokens have a tree, on graph arcs, reaching every destination."""
    if sum(len(v) for v in trees.values()) != b.R:
        raise ValueError("token set differs from the batch")
    for r in range(b.R):
        tree = trees[int(b.roots[r])][int(b.tok[r])]
        nodes = {v for _, v in tree}
        if any(g.arc[u, v] < 0 for u, v in tree) or not set(b.dests[r, :b.kcount[r]].tolist()) <= nodes:
            raise ValueError(f"bad tree for source {b.roots[r]} token {b.tok[r]}: {tree}")


def analyse(g: lab.Graph, b: lab.Batch, trees, comp_ms: np.ndarray, tau_ms: float) -> dict:
    """Analytical numbers of one tree set. est_moe_ms = max over GPUs v of (2 x busiest link into v
    x time per copy + expert compute of v): v cannot start computing before its busiest in-link has
    delivered, and returns as many results over the reverse link afterwards."""
    L = np.zeros(g.m, dtype=np.int64)
    depth_hist = np.zeros(g.n, dtype=np.int64)
    for s, per_token in trees.items():
        for tree in per_token.values():
            d = {s: 0}
            for u, v in tree:
                L[g.arc[u, v]] += 1
                d[v] = d[u] + 1
                depth_hist[d[v]] += 1
    a = int(L.argmax())
    into = np.zeros(g.n, dtype=np.int64)
    np.maximum.at(into, g.heads, L)
    est = 2 * into * tau_ms + comp_ms
    dests = int(b.kcount.sum())
    return {
        "max_load": int(L.max()), "mean_load": float(L.mean()), "total_copies": int(L.sum()),
        "relay_copies": int(L.sum()) - dests, "tax": float(L.sum() / dests - 1.0),
        "max_over_floor": float(L.max() / b.floor(g)),
        "busiest_arc": [int(g.tails[a]), int(g.heads[a])],
        "links_within_1pct_of_max": int((L >= 0.99 * L.max()).sum()),
        "copies_by_depth": {int(k): int(c) for k, c in enumerate(depth_hist) if c},
        "mean_copy_depth": float((depth_hist * np.arange(g.n)).sum() / depth_hist.sum()),
        "dispatch_proxy_ms": float(L.max() * tau_ms),
        "compute_at_busiest_head_ms": float(comp_ms[g.heads[a]]),
        "est_moe_ms": float(est.max()), "est_moe_rank": int(est.argmax()),
        "est_moe_inlink_max": int(into[est.argmax()]), "est_moe_compute_ms": float(comp_ms[est.argmax()]),
        "loads": L.tolist(),
    }


class SwitchSolution:
    """Stand-in for the generator's RoutingResult with what the flat (ideal switch) emitters use:
    one aggregated message per (source, destination GPU), a token counted once per destination."""

    def __init__(self, case: rc.Case, b: lab.Batch, apps):
        self.ep_size, self.bytes_per_token, self.expert_apps_per_rank = case.ep_size, case.bytes_per_token, apps
        mask = np.arange(b.dests.shape[1])[None, :] < b.kcount[:, None]
        self.count = np.zeros((b.n, b.n), dtype=np.int64)
        np.add.at(self.count, (np.broadcast_to(b.roots[:, None], mask.shape)[mask], b.dests[mask]), 1)

    def total_size(self, A: int, C: int) -> int:
        return int(self.count[A, C]) * self.bytes_per_token


# ---------------------------------------------------------------------------
# Simulator (ra_traces.run_astra with a memory guard, per-run peak RSS and per-rank times)

def run_sim(prefix: Path, G: int, network: str, pkt: int, log_path: Path, rss_limit_mb: float) -> dict:
    cmd = [str(rt.BIN),
           f"--workload-configuration={prefix}",
           f"--system-configuration={rt.SYSTEM_CONFIG[G]}",
           f"--network-configuration={rt.NETWORK_CONFIG[(network, G)]}",
           f"--remote-memory-configuration={rt.REMOTE_MEMORY}",
           f"--comm-group-configuration={prefix.parent / 'comm_groups.json'}",
           "--no-bw-recording=true", "--enable-reconfiguration=false", f"--ep-packet-size={pkt}", *rt.SUPPRESS]
    if network == "switch":
        cmd[1:1] = ["--ep-main-topo-split=true", "--link-random-queue=true"]
    t0 = time.monotonic()
    with open(log_path, "w") as handle:      # cwd: the binary writes log/log.log under it
        p = subprocess.Popen(cmd, cwd=log_path.parent, stdout=handle, stderr=subprocess.STDOUT)
    page = os.sysconf("SC_PAGE_SIZE")
    while True:
        pid, status, ru = os.wait4(p.pid, os.WNOHANG)
        if pid:
            break
        try:
            rss_mb = int(Path(f"/proc/{p.pid}/statm").read_text().split()[1]) * page / 2**20
        except (OSError, IndexError):
            rss_mb = 0.0
        if rss_mb > rss_limit_mb:
            os.kill(p.pid, 9)
            os.wait4(p.pid, 0)
            raise MemoryError(f"simulator stopped at {rss_mb:.0f} MB (limit {rss_limit_mb:.0f} MB): {log_path}")
        time.sleep(0.2)
    rc_ = os.waitstatus_to_exitcode(status)
    text = log_path.read_text(errors="replace")
    walls = [int(x) for x in re.findall(r"Wall time: ([0-9]+)", text)]
    ranks = [int(x) for x in re.findall(r"sys\[([0-9]+)\][^\n]*Wall time: [0-9]+", text)]
    if rc_ != 0 or len(walls) != G:
        raise RuntimeError(f"ASTRA-sim failed (rc={rc_}, walls={len(walls)}): {log_path}")
    out = {"wall_ms": max(walls) / 1e6, "min_rank_wall_ms": min(walls) / 1e6,
           "sim_seconds": time.monotonic() - t0, "peak_rss_mb": ru.ru_maxrss / 1024}
    if len(ranks) == G:
        by_rank = dict(zip(ranks, walls))
        out["last_rank"] = max(by_rank, key=by_rank.get)
        out["rank_wall_ms"] = [by_rank[r] / 1e6 for r in range(G)]
    return out


def simulate(work: Path, key: str, write_fn, G: int, network: str, pkt: int, rss_limit_mb: float, log) -> dict:
    d = work / key
    shutil.rmtree(d, ignore_errors=True)
    t0 = time.monotonic()
    try:
        prefix = write_fn(d)
        size = sum(f.stat().st_size for f in d.iterdir()) / 2**20
        wrote = time.monotonic() - t0
        res = run_sim(prefix, G, network, pkt, work / f"{key}.log", rss_limit_mb)
    finally:
        shutil.rmtree(d, ignore_errors=True)
        shutil.rmtree(work / "log", ignore_errors=True)
    res.update(trace_mb=size, trace_write_seconds=wrote)
    log(f"  [sim] {key:16s} {res['wall_ms']:.6f} ms   ({res['sim_seconds']:.0f} s, peak {res['peak_rss_mb']:.0f} MB, "
        f"trace {size:.0f} MB written in {wrote:.0f} s)")
    return res


# ---------------------------------------------------------------------------

def plan_case(G: int, T: int, layer: str, t: int, threads: int, log):
    """Call t's batch and both tree sets."""
    g = lab.Graph.named(f"expander{G}")
    inst = lab.Flame(layer, G, T=T)
    mk = lambda: lab.Greedy(g, threads, mode=2, safe_first=1.3)   # noqa: E731  (xp.py oracle "sfn")
    mt = M.Trained(g=g, train=mk(), plan=mk(), inst=inst, R=32, split=1, name="MT")   # xp.py spec "MT"
    mox = lab.MoX(g, threads)
    logc = mox.prior(inst.E, inst.K, inst.slot)
    for call, (label, gp) in enumerate(inst):
        b = lab.Batch(gp)
        if call < t:
            row = mt.step(b, call)          # plans call `call`, then trains the pool for the next one
            log(f"  call {call} ({label}): MoX-T max {row['MT_max']:.0f}, floor {b.floor(g):.1f}")
            continue
        pool = np.array(mt.pool) / g.cap
        loads, _, arcs, na = mt.plan_o.route(b, pool, b.choice(call, len(mt.pool)), trees=True)
        if mt.step(b, call)["MT_max"] != float((loads / g.cap).max()):
            raise RuntimeError("tree extraction and Trained.step disagree")
        cost = np.ones((g.n, g.n))
        cost[g.tails, g.heads] = np.exp(logc)
        edges, counts = mox.p.route(b.gp, 1, cost, mox.max_hops)
        trees = {"mox": trees_mox(g, edges, counts), "moxt": trees_moxt(g, b, arcs, na)}
        want = {"mox": mox.loads(b, logc), "moxt": loads}
        for tr in trees.values():
            check_cover(g, b, tr)
        return g, inst, b, label, trees, want, len(mt.pool)
    raise SystemExit(f"the instance has fewer than {t + 1} calls")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--G", type=int, required=True, choices=[16, 32])
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--layer", default="layer_10")
    ap.add_argument("--call", type=int, default=5)
    ap.add_argument("--threads", type=int, default=min(2, lab.THREADS))
    ap.add_argument("--no-switch", dest="switch", action="store_false")
    ap.add_argument("--no-dispatch", dest="dispatch", action="store_false",
                    help="skip the dispatch-only simulations")
    ap.add_argument("--only", nargs="+", default=["mox", "moxt"], choices=["mox", "moxt"])
    ap.add_argument("--rss-limit-mb", type=float, default=3000.0)
    ap.add_argument("--workdir", type=Path, default=SCRATCH)
    ap.add_argument("--output", type=Path, default=HERE / "results" / "astra")
    ap.add_argument("--plan-only", action="store_true", help="analytical numbers only, no simulation")
    ap.add_argument("--report", action="store_true", help="print the table of the saved result, run nothing")
    a = ap.parse_args()
    if a.call < 1:
        raise SystemExit("--call must be >= 1 (call 0 uses the pool trained on uniform tokens)")
    log = lambda s: print(s, flush=True)   # noqa: E731
    G, T = a.G, a.T
    name = f"flame_{a.layer}_G{G}_T{T}_call{a.call}"
    if a.report:                            # re-derive from the saved raw numbers
        out = json.loads((a.output / f"{name}.json").read_text())
        report(out, log)
        (a.output / f"{name}.json").write_text(json.dumps(out, indent=1, default=float))
        return 0
    log(f"[case] {name}")
    t0 = time.monotonic()
    g, inst, b, label, trees, want, pool_size = plan_case(G, T, a.layer, a.call, a.threads, log)

    case = rc.Case(ep_size=G, top_k=inst.K, tokens_per_rank=T, seed=0, traffic=f"flame-{a.layer}")
    apps = {r: int(c) for r, c in enumerate(np.bincount(b.gp.ravel(), minlength=G))}
    flops, _ = rt.experts_sizing(case, apps)
    comp_ms = np.array([flops[r] / PEAK_FLOPS * 1e3 for r in range(G)])
    tau_ms = case.bytes_per_token / (LINK_GBPS * 1e9) * 1e3          # one copy on one link
    pkt = packet_kib(T)
    out = {"case": {"name": name, "G": G, "T": T, "layer": a.layer, "call": a.call, "label": label,
                    "graph": g.name, "arcs": g.m, "tokens_routed": b.R, "destinations": int(b.kcount.sum()),
                    "floor": b.floor(g), "experts": inst.E, "top_k": inst.K, "pool_size": pool_size},
           "model": {"bytes_per_copy": case.bytes_per_token, "link_GBps": LINK_GBPS, "latency_ns": LATENCY_NS,
                     "us_per_copy": tau_ms * 1e3, "packet_kib": pkt, "peak_flops": PEAK_FLOPS,
                     "compute_ms": comp_ms.tolist(), "compute_max_ms": float(comp_ms.max()),
                     "network": {k: str(rt.NETWORK_CONFIG[(k, G)].name) for k in ("expander", "switch")}},
           "code_sha1": {f: hashlib.sha1((HERE / f).read_bytes()).hexdigest()[:12]
                         for f in ("pg.c", "lab.py", "methods.py", "astra_confirm.py")},
           "planners": {}}
    for p in ("mox", "moxt"):
        an = analyse(g, b, trees[p], comp_ms, tau_ms)
        if not np.array_equal(np.array(an["loads"], dtype=np.float64), want[p]):
            raise RuntimeError(f"{p}: link loads of the extracted trees differ from the planner's")
        out["planners"][p] = {"analytic": an, "sims": {}}
        log(f"  [plan] {p:5s} max {an['max_load']}  mean {an['mean_load']:.1f}  copies {an['total_copies']}  "
            f"tax {100 * an['tax']:.1f}%  busiest {an['busiest_arc']}  depth {an['copies_by_depth']}")
    out["planning_seconds"] = time.monotonic() - t0

    if not a.plan_only:
        work = a.workdir / name
        work.mkdir(parents=True, exist_ok=True)
        if a.switch:
            sw = SwitchSolution(case, b, apps)
            out["switch"] = {key: simulate(work, f"switch_{key}", lambda d, ph=ph: rt.write_traces(
                d, "w", case, sw, "switch", ph), G, "switch", pkt, a.rss_limit_mb, log)
                for key, ph in (("moe", "both"), ("dispatch", "dispatch")) if key == "moe" or a.dispatch}
        for p in a.only:
            sol = rc.TreeSolution(case, trees[p], apps)
            for key, ph in (("dispatch", "dispatch"), ("moe", "both")):
                if key == "moe" or a.dispatch:
                    out["planners"][p]["sims"][key] = simulate(
                        work, f"{p}_{key}", lambda d, ph=ph, sol=sol: rt.write_traces(d, "w", case, sol, "expander", ph),
                        G, "expander", pkt, a.rss_limit_mb, log)
        shutil.rmtree(work, ignore_errors=True)
    out["case_seconds"] = time.monotonic() - t0

    def save():
        if not a.plan_only:
            a.output.mkdir(parents=True, exist_ok=True)
            (a.output / f"{name}.json").write_text(json.dumps(out, indent=1, default=float))

    save()                                  # raw numbers first, then again with the derived ones
    report(out, log)
    save()
    if not a.plan_only:
        log(f"[saved] {a.output / (name + '.json')}")
    return 0


def report(out: dict, log) -> None:
    c, m, P = out["case"], out["model"], out["planners"]
    tau = m["us_per_copy"]
    log(f"\n== {c['name']} ({c['label']}): {c['tokens_routed']} tokens, {c['destinations']} destination copies, "
        f"floor {c['floor']:.1f}, {tau:.5f} us per copy and direction, compute max {m['compute_max_ms']:.4f} ms")
    log(f"{'planner':8s} {'max':>6s} {'mean':>8s} {'copies':>8s} {'tax%':>6s} {'dispatch ms':>12s} {'vs max*tau':>10s} "
        f"{'MoE ms':>10s} {'est ms':>9s} {'vs est':>8s} {'fixed ms':>9s} {'us/copy':>8s}")
    for p, d in P.items():
        an, s = d["analytic"], d["sims"]
        d["derived"] = dv = {}
        cells = f"{p:8s} {an['max_load']:6d} {an['mean_load']:8.1f} {an['total_copies']:8d} {100 * an['tax']:6.1f}"
        if "dispatch" in s:
            dv["dispatch_vs_proxy"] = s["dispatch"]["wall_ms"] / an["dispatch_proxy_ms"] - 1
            cells += f" {s['dispatch']['wall_ms']:12.6f} {100 * dv['dispatch_vs_proxy']:+9.3f}%"
        else:
            cells += f" {'-':>12s} {'-':>10s}"
        if "moe" in s:
            fixed = an["compute_at_busiest_head_ms"]
            dv.update(moe_vs_est=s["moe"]["wall_ms"] / an["est_moe_ms"] - 1, fixed_ms=fixed,
                      us_per_copy_of_max=(s["moe"]["wall_ms"] - fixed) / an["max_load"] * 1e3)
            cells += (f" {s['moe']['wall_ms']:10.6f} {an['est_moe_ms']:9.4f} {100 * dv['moe_vs_est']:+7.3f}% "
                      f"{fixed:9.4f} {dv['us_per_copy_of_max']:8.4f}")
        log(cells)
    for p, d in P.items():
        an = d["analytic"]
        log(f"  {p}: busiest link {an['busiest_arc'][0]}->{an['busiest_arc'][1]}; the estimate's critical GPU is "
            f"{an['est_moe_rank']} (busiest in-link {an['est_moe_inlink_max']} copies, compute {an['est_moe_compute_ms']:.4f} ms)"
            + (f"; last GPU to finish in the simulation: {d['sims']['moe']['last_rank']}" if "moe" in d["sims"] else ""))
        if "moe" in d["sims"]:      # the same per-copy time, taken at the critical GPU instead of the busiest link
            d["derived"]["us_per_copy_at_critical"] = ((d["sims"]["moe"]["wall_ms"] - an["est_moe_compute_ms"])
                                                       / an["est_moe_inlink_max"] * 1e3)
            log(f"     (MoE time - its compute) / its busiest in-link = {d['derived']['us_per_copy_at_critical']:.4f} us per copy")
    if "switch" in out:
        s = out["switch"]
        log(f"{'switch':8s} {'':6s} {'':8s} {c['destinations']:8d} {0.0:6.1f} "
            + (f"{s['dispatch']['wall_ms']:12.6f} {'':10s}" if "dispatch" in s else f"{'-':>12s} {'':10s}")
            + f" {s['moe']['wall_ms']:10.6f}")
    a, b = P["mox"], P["moxt"]
    r = out["ratios_moxt_over_mox"] = {"max_load": b["analytic"]["max_load"] / a["analytic"]["max_load"],
                                       "est_moe": b["analytic"]["est_moe_ms"] / a["analytic"]["est_moe_ms"]}
    line = f"MoX-T / MoX: max load {r['max_load']:.4f}"
    if "dispatch" in a["sims"] and "dispatch" in b["sims"]:
        r["dispatch_time"] = b["sims"]["dispatch"]["wall_ms"] / a["sims"]["dispatch"]["wall_ms"]
        line += f" | dispatch time {r['dispatch_time']:.4f} ({100 * (r['dispatch_time'] / r['max_load'] - 1):+.2f}% vs max load)"
    if "moe" in a["sims"] and "moe" in b["sims"]:
        r["moe_time"] = b["sims"]["moe"]["wall_ms"] / a["sims"]["moe"]["wall_ms"]
        r["moe_time_minus_fixed"] = ((b["sims"]["moe"]["wall_ms"] - b["derived"]["fixed_ms"])
                                     / (a["sims"]["moe"]["wall_ms"] - a["derived"]["fixed_ms"]))
        line += (f" | MoE time {r['moe_time']:.4f} (estimate {r['est_moe']:.4f}) | MoE time minus compute "
                 f"{r['moe_time_minus_fixed']:.4f} ({100 * (r['moe_time_minus_fixed'] / r['max_load'] - 1):+.2f}% vs max load)")
    log(line)


if __name__ == "__main__":
    raise SystemExit(main())
