#!/usr/bin/env python3
"""For each (microbatch, direction) measure:
  - per-stage execution window = max_complete - min_issue, restricted to nodes
    belonging to that mb+direction on ranks with pp_stage = rank % 4
  - total execution time = sum over 4 stages (the "serial cost" of that mb)
  - hidden: fraction of each per-stage window covered by at least one other
    stage simultaneously doing OTHER (mb', dir'). Tells you whether this mb
    was running alone (on the critical path) or overlapped with others.

Hidden rule:
  mb_k[dir]@stage s interval [a, b] is `hidden` if the union of other-mb work
  on all 3 other stages covers [a, b] completely. If a sub-interval of [a, b]
  has only mb_k running (no other stage busy with something else), that
  subinterval contributes to wall time.
"""
from __future__ import annotations

import os
import re
import sys
from collections import defaultdict
from pathlib import Path


RE_ISSUE = re.compile(r"^\[NODE\] sys\[(\d+)\] Issue node #(\d+) '([^']+)' .* at tick (\d+)")
RE_COMPLETE = re.compile(r"^\[(?:PP_COMPLETE|COLL_DONE)\] sys\[(\d+)\] node #(\d+) .* at tick (\d+)")
RE_FWD = re.compile(r"(?<!C)FWD_b(\d+)_")
RE_BWD = re.compile(r"BCKWD_b(\d+)_")
RE_DP  = re.compile(r"DP_All-Reduce", re.IGNORECASE)


def classify(name: str):
    m = RE_BWD.search(name)
    if m:
        return ("bwd", int(m.group(1)))
    m = RE_FWD.search(name)
    if m:
        return ("fwd", int(m.group(1)))
    if RE_DP.search(name):
        return ("dp", -1)
    return ("other", -1)


def parse(log_path: Path):
    issues = {}
    completes = {}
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
                    if t > completes.get((r, n), -1):
                        completes[(r, n)] = t
    return issues, completes


def union_length(intervals):
    """Length (ns) of the union of [(start, end), ...]."""
    if not intervals:
        return 0
    intervals = sorted(intervals)
    total = 0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def build_intervals(issues, completes):
    """Collect per-(rank, mb, dir) node intervals.

    Returns:
        per_rank[(rank, mb, dir)] = list of (t_issue, t_complete) intervals
        mbdir_to_stage[(mb, dir)][stage] = {w0, w1, union_per_rank_ms_avg,
                                            min, max, n_ranks, n_nodes}
        per_stage_all[stage] = list of (w0, w1, mb, dir) window intervals
    """
    per_rank = defaultdict(list)  # (rank, mb, dir) -> [(s,e), ...]
    per_stage_window = defaultdict(lambda: [10**30, -1, set()])  # (mb,dir,stage) -> [w0, w1, ranks]

    for (rank, nid), (name, t_issue) in issues.items():
        t_complete = completes.get((rank, nid), t_issue)
        d, mb = classify(name)
        if d not in ("fwd", "bwd"):
            continue
        if t_complete < t_issue:
            t_complete = t_issue
        per_rank[(rank, mb, d)].append((t_issue, t_complete))
        stage = rank % 4
        k = (mb, d, stage)
        rec = per_stage_window[k]
        if t_issue < rec[0]:
            rec[0] = t_issue
        if t_complete > rec[1]:
            rec[1] = t_complete
        rec[2].add(rank)

    # Per-rank union busy time on each mb+dir
    per_rank_busy = {}  # (rank, mb, dir) -> ns
    for k, ivs in per_rank.items():
        per_rank_busy[k] = union_length(ivs)

    mbdir_to_stage = defaultdict(dict)
    per_stage_all = defaultdict(list)
    for (mb, d, stage), (w0, w1, ranks) in per_stage_window.items():
        rank_busy = [per_rank_busy[(r, mb, d)] for r in ranks]
        info = dict(
            w0=w0, w1=w1,
            busy_avg=sum(rank_busy) / len(rank_busy),
            busy_min=min(rank_busy),
            busy_max=max(rank_busy),
            n_ranks=len(ranks),
        )
        mbdir_to_stage[(mb, d)][stage] = info
        per_stage_all[stage].append((w0, w1, mb, d))
    for s in per_stage_all:
        per_stage_all[s].sort()
    return per_rank_busy, mbdir_to_stage, per_stage_all


def coverage(target: tuple[int, int], cover_intervals: list[tuple[int, int]]) -> int:
    """Return length (ns) of `target` = [a,b] that is overlapped by the union
    of `cover_intervals`.
    """
    a, b = target
    if b <= a:
        return 0
    # clip and sort
    clipped = []
    for (s, e) in cover_intervals:
        s2, e2 = max(a, s), min(b, e)
        if e2 > s2:
            clipped.append((s2, e2))
    if not clipped:
        return 0
    clipped.sort()
    covered = 0
    cur_s, cur_e = clipped[0]
    for s, e in clipped[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            covered += cur_e - cur_s
            cur_s, cur_e = s, e
    covered += cur_e - cur_s
    return covered


def analyze(log_path: Path, tag: str):
    issues, completes = parse(log_path)
    _, mbdir_to_stage, per_stage_all = build_intervals(issues, completes)

    rows = []
    for (mb, d), stages in sorted(mbdir_to_stage.items(), key=lambda x: (x[0][1], x[0][0])):
        # per-stage busy = union of per-rank intervals for mb+dir, averaged
        # across ranks in that stage (all DP replicas in a stage do the same
        # work, so min/avg/max are within a few ms of each other).
        stage_busy = {s: rec["busy_avg"] for s, rec in stages.items()}
        total_busy = sum(stage_busy.values())
        stage_window = {s: (rec["w0"], rec["w1"]) for s, rec in stages.items()}

        # Hidden check: the per-stage WINDOW (min_issue to max_complete on
        # that stage) is "hidden" if some other stage is busy with OTHER
        # (mb', dir') during it. We use windows here (not per-node intervals)
        # because if during the mb_k window on stage s, stage s' is doing
        # mb_j ≠ mb_k, then mb_k is not blocking the pipeline at that moment.
        hidden_ns = 0
        exposed_ns = 0
        for s, (a, b) in stage_window.items():
            covers = []
            for s2 in (0, 1, 2, 3):
                if s2 == s:
                    continue
                for (a2, b2, mb2, d2) in per_stage_all[s2]:
                    if (mb2, d2) == (mb, d):
                        continue
                    if b2 <= a or a2 >= b:
                        continue
                    covers.append((a2, b2))
            cov = coverage((a, b), covers)
            hidden_ns += cov
            exposed_ns += (b - a) - cov
        rows.append(
            dict(
                mb=mb,
                dir=d,
                total_busy_ms=total_busy / 1e6,
                per_stage_busy_ms={s: v / 1e6 for s, v in sorted(stage_busy.items())},
                exposed_ms=exposed_ns / 1e6,
                hidden_ms=hidden_ns / 1e6,
                hidden_frac=(hidden_ns / (hidden_ns + exposed_ns)) if (hidden_ns + exposed_ns) > 0 else 0.0,
            )
        )
    return rows


def print_rows(tag: str, rows):
    print(f"\n=== {tag} ===")
    print(f"{'mb':>3} {'dir':>4}  {'busy':>8} {'exposed':>8} {'hid%':>6}   {'s0':>6} {'s1':>6} {'s2':>6} {'s3':>6}   verdict")
    for r in rows:
        ps = r["per_stage_busy_ms"]
        verdict = ("fully hidden" if r["hidden_frac"] > 0.995 else
                   "fully exposed" if r["hidden_frac"] < 0.005 else
                   f"partial ({r['hidden_frac']*100:.0f}%)")
        print(f"{r['mb']:>3} {r['dir']:>4}  "
              f"{r['total_busy_ms']:>8.2f} {r['exposed_ms']:>8.2f} {r['hidden_frac']*100:>5.1f}%   "
              f"{ps.get(0,0):>6.1f} {ps.get(1,0):>6.1f} {ps.get(2,0):>6.1f} {ps.get(3,0):>6.1f}   "
              f"{verdict}")


def main():
    logs_env = os.environ.get("MB_LOGS", "")
    logs = {}
    for kv in logs_env.split(";"):
        if kv:
            k, v = kv.split("=", 1)
            logs[k] = v
    for tag, path in logs.items():
        p = Path(path)
        if not p.exists():
            print(f"MISSING: {path}", file=sys.stderr)
            continue
        print(f"# parsing {tag}: {p.name}", file=sys.stderr)
        rows = analyze(p, tag)
        print_rows(tag, rows)


if __name__ == "__main__":
    main()
