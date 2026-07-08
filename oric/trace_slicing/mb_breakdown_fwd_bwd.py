#!/usr/bin/env python3
"""Microbatch breakdown split by FWD vs BCKWD.

Bucket keys:
  fwd_b{k}   -> nodes whose name starts with or contains 'FWD_b{k}_'
                (and does NOT contain 'BCKWD')
  bwd_b{k}   -> nodes containing 'BCKWD_b{k}_'
  dp         -> DP_All-Reduce
  other      -> everything else (weight-init, embeddings, PP boundaries, ...)

For each bucket, reports (min issue tick, max completion tick, span).
"""
from __future__ import annotations

import os
import re
import sys
from collections import defaultdict
from pathlib import Path


RE_ISSUE = re.compile(r"^\[NODE\] sys\[(\d+)\] Issue node #(\d+) '([^']+)' .* at tick (\d+)")
RE_COMPLETE = re.compile(r"^\[(?:PP_COMPLETE|COLL_DONE)\] sys\[(\d+)\] node #(\d+) .* at tick (\d+)")
RE_FWD = re.compile(r"(?<!C)FWD_b(\d+)_")  # FWD but not BCKWD
RE_BWD = re.compile(r"BCKWD_b(\d+)_")
RE_DP = re.compile(r"DP_All-Reduce", re.IGNORECASE)


def parse(log_path: Path):
    issues: dict[tuple[int, int], tuple[str, int]] = {}
    completes: dict[tuple[int, int], int] = {}
    with log_path.open() as f:
        for line in f:
            if line.startswith("[NODE] "):
                m = RE_ISSUE.match(line)
                if m:
                    issues[(int(m[1]), int(m[2]))] = (m[3], int(m[4]))
            elif line.startswith("[PP_COMPLETE] ") or line.startswith("[COLL_DONE] "):
                m = RE_COMPLETE.match(line)
                if m:
                    r, n, t = int(m[1]), int(m[2]), int(m[3])
                    prev = completes.get((r, n), -1)
                    if t > prev:
                        completes[(r, n)] = t
    return issues, completes


def bucketize(issues, completes):
    buckets: dict[str, list[int]] = defaultdict(lambda: [10**30, -1, 0])
    for key, (name, t_issue) in issues.items():
        t_complete = completes.get(key, t_issue)
        m_bwd = RE_BWD.search(name)
        if m_bwd:
            k = f"bwd_b{int(m_bwd.group(1)):02d}"
        else:
            m_fwd = RE_FWD.search(name)
            if m_fwd:
                k = f"fwd_b{int(m_fwd.group(1)):02d}"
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


def fmt(ns: int) -> str:
    return f"{ns / 1e6:.3f}"


def main():
    logs_env = os.environ.get("MB_LOGS", "")
    logs = {}
    for kv in logs_env.split(";"):
        if kv:
            k, v = kv.split("=", 1)
            logs[k] = v

    results = {}
    for tag, path in logs.items():
        p = Path(path)
        if not p.exists():
            print(f"MISSING: {path}", file=sys.stderr)
            continue
        print(f"# parsing {tag}: {p.name}", file=sys.stderr)
        issues, completes = parse(p)
        results[tag] = bucketize(issues, completes)

    tags = list(results.keys())
    mb_ids = list(range(16))

    # --- Per microbatch FWD and BWD side-by-side per run ---
    for t in tags:
        print(f"\n--- {t} ---")
        print(f"{'mb':>4}  {'fwd_start':>10} {'fwd_end':>10} {'fwd_span':>10} {'fwd_n':>7}   "
              f"{'bwd_start':>10} {'bwd_end':>10} {'bwd_span':>10} {'bwd_n':>7}")
        for mb in mb_ids:
            fk, bk = f"fwd_b{mb:02d}", f"bwd_b{mb:02d}"
            f_ = results[t].get(fk)
            b_ = results[t].get(bk)
            def cells(x):
                if x is None:
                    return f"{'-':>10} {'-':>10} {'-':>10} {'-':>7}"
                return f"{fmt(x[0]):>10} {fmt(x[1]):>10} {fmt(x[1]-x[0]):>10} {x[2]:>7}"
            print(f"{mb:>4}  {cells(f_)}   {cells(b_)}")
        for tail in ("dp_allreduce", "other"):
            x = results[t].get(tail)
            if x is not None:
                print(f"  {tail:<12} {fmt(x[0]):>8}..{fmt(x[1]):>8} span={fmt(x[1]-x[0]):>8} n={x[2]}")

    # --- Side-by-side span comparison (just span) ---
    print("\n\n=== FWD span per microbatch (ms) ===")
    print(f"{'mb':>4}  " + " ".join(f"{t:>12}" for t in tags) + "    " +
          " ".join(f"{'Δ('+t+'-'+tags[0]+')':>18}" for t in tags[1:]) if len(tags) > 1 else "")
    for mb in mb_ids:
        row = []
        base = None
        for i, t in enumerate(tags):
            x = results[t].get(f"fwd_b{mb:02d}")
            v = (x[1] - x[0]) if x else None
            if i == 0:
                base = v
            row.append(v)
        cells = [f"{v/1e6:12.3f}" if v is not None else f"{'-':>12}" for v in row]
        deltas = []
        for i, v in enumerate(row[1:], 1):
            if v is None or base is None:
                deltas.append(f"{'-':>18}")
            else:
                deltas.append(f"{(v-base)/1e6:+12.3f}ms     "[:18])
        print(f"{mb:>4}  " + " ".join(cells) + ("    " + " ".join(deltas) if deltas else ""))

    print("\n=== BWD span per microbatch (ms) ===")
    for mb in mb_ids:
        row = []
        base = None
        for i, t in enumerate(tags):
            x = results[t].get(f"bwd_b{mb:02d}")
            v = (x[1] - x[0]) if x else None
            if i == 0:
                base = v
            row.append(v)
        cells = [f"{v/1e6:12.3f}" if v is not None else f"{'-':>12}" for v in row]
        deltas = []
        for i, v in enumerate(row[1:], 1):
            if v is None or base is None:
                deltas.append(f"{'-':>18}")
            else:
                deltas.append(f"{(v-base)/1e6:+12.3f}ms     "[:18])
        print(f"{mb:>4}  " + " ".join(cells) + ("    " + " ".join(deltas) if deltas else ""))


if __name__ == "__main__":
    main()
