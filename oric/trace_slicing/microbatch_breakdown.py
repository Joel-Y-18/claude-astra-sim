#!/usr/bin/env python3
"""Per-microbatch + DP All-Reduce breakdown from astra-sim logs.

Parses two line types:
  [NODE] sys[X] Issue node #N 'NAME' type=T dim=D at tick TICK
  [PP_COMPLETE] sys[X] node #N event=... num_using_dim=... at tick TICK

For each run, aggregates across all ranks:
  min_issue_tick, max_complete_tick, span  per microbatch (FWD+BCKWD for bK)
  same for DP All-Reduce nodes.

Only prints raw data (ticks/ns).
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path


RE_ISSUE = re.compile(
    r"^\[NODE\] sys\[(\d+)\] Issue node #(\d+) '([^']+)' .* at tick (\d+)"
)
RE_COMPLETE = re.compile(
    r"^\[(?:PP_COMPLETE|COLL_DONE)\] sys\[(\d+)\] node #(\d+) .* at tick (\d+)"
)
RE_MB = re.compile(r"_b(\d+)_")
RE_DP = re.compile(r"DP_All-Reduce", re.IGNORECASE)


def parse(log_path: Path):
    # bucket[(rank, node_id)] = [name, issue_tick, complete_tick]
    issues: dict[tuple[int, int], tuple[str, int]] = {}
    completes: dict[tuple[int, int], int] = {}
    with log_path.open() as f:
        for line in f:
            if line.startswith("[NODE] "):
                m = RE_ISSUE.match(line)
                if m:
                    rank, nid, name, tick = int(m[1]), int(m[2]), m[3], int(m[4])
                    issues[(rank, nid)] = (name, tick)
            elif line.startswith("[PP_COMPLETE] ") or line.startswith("[COLL_DONE] "):
                m = RE_COMPLETE.match(line)
                if m:
                    rank, nid, tick = int(m[1]), int(m[2]), int(m[3])
                    # Keep the latest (a node may signal multiple times with different dims)
                    prev = completes.get((rank, nid), -1)
                    if tick > prev:
                        completes[(rank, nid)] = tick
    return issues, completes


def bucketize(issues, completes):
    # Return dict: key -> (min_issue, max_complete, n_nodes)
    # keys: ("mb", 0..15), ("dp",), ("other",)
    buckets: dict[str, list[int]] = defaultdict(lambda: [10**30, -1, 0])
    for key, (name, t_issue) in issues.items():
        t_complete = completes.get(key, t_issue)
        mb = RE_MB.search(name)
        if mb:
            k = f"mb{int(mb.group(1)):02d}"
        elif RE_DP.search(name):
            k = "dp_allreduce"
        else:
            k = "other"
        b = buckets[k]
        if t_issue < b[0]:
            b[0] = t_issue
        if t_complete > b[1]:
            b[1] = t_complete
        b[2] += 1
    return buckets


def per_rank_dp(issues, completes):
    """Per-rank DP All-Reduce start/end (for the same node)."""
    out = {}
    for (rank, nid), (name, t_issue) in issues.items():
        if RE_DP.search(name):
            t_complete = completes.get((rank, nid), t_issue)
            out.setdefault(rank, []).append((t_issue, t_complete, name))
    return out


def fmt_ns(ns):
    return f"{ns / 1e6:.3f}ms"


def main():
    import os
    logs_env = os.environ.get("MB_LOGS")
    if logs_env:
        logs = {}
        for kv in logs_env.split(";"):
            if not kv:
                continue
            k, v = kv.split("=", 1)
            logs[k] = v
    else:
        logs = {
            "switch": "extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale/log/run_full_switch_1x.log",
            "nonpb":  "extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale/log/run_full_nonpb_1x.log",
            "bp":     "extern/MLSynth/output/qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale/log/run_full_bp_1x.log",
        }
    results = {}
    for tag, path in logs.items():
        p = Path(path)
        if not p.exists():
            print(f"MISSING: {path}", file=sys.stderr)
            continue
        print(f"# parsing {tag}: {p.name}", file=sys.stderr)
        issues, completes = parse(p)
        results[tag] = (issues, completes, bucketize(issues, completes))

    tags = list(results.keys())

    # --- Table 1: per-microbatch span (min_issue -> max_complete across all 64 ranks) ---
    mb_keys = [f"mb{i:02d}" for i in range(16)]
    print("\n=== Per-microbatch span (aggregate across all 64 ranks) ===")
    header = f"{'bucket':<14} " + " ".join(f"{t:>12}" for t in tags) + "  " + " ".join(f"{t+'_span':>14}" for t in tags)
    print(header)
    for k in mb_keys + ["dp_allreduce", "other"]:
        row_starts = []
        row_ends = []
        row_spans = []
        for t in tags:
            b = results[t][2].get(k)
            if b is None:
                row_starts.append("-"); row_ends.append("-"); row_spans.append("-")
            else:
                row_starts.append(fmt_ns(b[0]))
                row_ends.append(fmt_ns(b[1]))
                row_spans.append(fmt_ns(b[1] - b[0]))
        print(f"{k:<14} "
              + " ".join(f"{s:>12}" for s in row_starts)
              + "  " + " ".join(f"{s:>14}" for s in row_spans))

    # --- Table 2: windowed (min issue, max complete) both sides ---
    print("\n=== Per-microbatch start / end / span per run ===")
    for t in tags:
        print(f"\n--- {t} ---")
        print(f"{'bucket':<14} {'start(ms)':>12} {'end(ms)':>12} {'span(ms)':>12} {'nodes':>8}")
        for k in mb_keys + ["dp_allreduce", "other"]:
            b = results[t][2].get(k)
            if b is None:
                continue
            print(f"{k:<14} {b[0]/1e6:12.3f} {b[1]/1e6:12.3f} {(b[1]-b[0])/1e6:12.3f} {b[2]:>8}")

    # --- Table 3: DP All-Reduce per rank (a few ranks for sanity) ---
    print("\n=== DP All-Reduce per-rank (first 4 ranks) ===")
    for t in tags:
        if t not in results:
            continue
        dp = per_rank_dp(results[t][0], results[t][1])
        print(f"\n--- {t} ---")
        print(f"{'rank':<6} {'start(ms)':>12} {'end(ms)':>12} {'span(ms)':>12} {'name':<40}")
        for r in sorted(dp.keys())[:4]:
            for (s, e, n) in dp[r]:
                print(f"{r:<6} {s/1e6:12.3f} {e/1e6:12.3f} {(e-s)/1e6:12.3f} {n:<40}")
        # Also min/max/avg span across ranks
        spans = [(r, e - s) for r, lst in dp.items() for (s, e, _n) in lst]
        if spans:
            vals = [x[1] for x in spans]
            print(f"  span: min={min(vals)/1e6:.3f}ms  max={max(vals)/1e6:.3f}ms  avg={sum(vals)/len(vals)/1e6:.3f}ms  n={len(vals)}")
            # Histogram by PP stage (sys_id mod 4 when layout is dp_major) — try both
            by_ppA = defaultdict(list)  # sys % 4 == pp
            by_ppB = defaultdict(list)  # sys // 16 == pp
            for r, v in spans:
                by_ppA[r % 4].append(v)
                by_ppB[r // 16].append(v)
            print("    per (rank%4): " + "  ".join(
                f"{k}:avg={sum(v)/len(v)/1e6:.1f}ms,n={len(v)}"
                for k, v in sorted(by_ppA.items())))
            print("    per (rank//16): " + "  ".join(
                f"{k}:avg={sum(v)/len(v)/1e6:.1f}ms,n={len(v)}"
                for k, v in sorted(by_ppB.items())))
        # global window
        starts = [s for r, lst in dp.items() for (s, _e, _n) in lst]
        ends = [e for r, lst in dp.items() for (_s, e, _n) in lst]
        if starts:
            print(f"  global: start={min(starts)/1e6:.3f}ms  end={max(ends)/1e6:.3f}ms  span={(max(ends)-min(starts))/1e6:.3f}ms")


if __name__ == "__main__":
    main()
