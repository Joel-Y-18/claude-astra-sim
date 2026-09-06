#!/usr/bin/env python3
"""Aggregate per-rank step logs from a gpu2 reconfiguration POC run."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def percentile(xs: List[float], p: float) -> float:
    if not xs:
        return float("nan")
    ys = sorted(xs)
    if len(ys) == 1:
        return ys[0]
    k = (len(ys) - 1) * p
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return ys[lo]
    return ys[lo] * (hi - k) + ys[hi] * (k - lo)


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_run(run_dir: Path) -> dict:
    step_files = sorted(run_dir.glob("steps.r*.jsonl"))
    if not step_files:
        return {"run_dir": str(run_dir), "error": "no step logs"}
    by_step: Dict[int, List[dict]] = defaultdict(list)
    for path in step_files:
        for row in load_jsonl(path):
            if row.get("measured"):
                by_step[int(row["step"])].append(row)
    max_times: List[float] = []
    transitions = []
    validations = []
    achieved = []
    requested = []
    for step, rows in sorted(by_step.items()):
        max_times.append(max(float(r["step_seconds"]) for r in rows))
        transitions.append(sum(int(r.get("transitions") or 0) for r in rows) / max(len(rows), 1))
        validations.append(sum(int(r.get("validations") or 0) for r in rows) / max(len(rows), 1))
        for r in rows:
            requested.append(int(r.get("delay_requested_ns") or 0))
            achieved.extend(int(x) for x in (r.get("delay_achieved_ns") or []))
    prov = {}
    prov_path = run_dir / "provenance.r0.json"
    if prov_path.exists():
        prov = json.loads(prov_path.read_text())
    buckets = {}
    bpath = run_dir / "buckets.r0.json"
    if bpath.exists():
        buckets = json.loads(bpath.read_text())
    summary = {
        "run_dir": str(run_dir),
        "variant": prov.get("variant"),
        "n_steps": len(max_times),
        "step_seconds_maxrank": {
            "median": statistics.median(max_times) if max_times else None,
            "mean": statistics.mean(max_times) if max_times else None,
            "stdev": statistics.pstdev(max_times) if len(max_times) > 1 else 0.0,
            "p05": percentile(max_times, 0.05),
            "p95": percentile(max_times, 0.95),
            "min": min(max_times) if max_times else None,
            "max": max(max_times) if max_times else None,
        },
        "transitions_per_rank_mean": statistics.mean(transitions) if transitions else 0,
        "validations_per_rank_mean": statistics.mean(validations) if validations else 0,
        "delay_requested_ns": max(requested) if requested else 0,
        "delay_achieved_ns": {
            "median": statistics.median(achieved) if achieved else None,
            "mean": statistics.mean(achieved) if achieved else None,
            "p05": percentile([float(x) for x in achieved], 0.05) if achieved else None,
            "p95": percentile([float(x) for x in achieved], 0.95) if achieved else None,
            "n": len(achieved),
        },
        "buckets": buckets,
        "git_commit": prov.get("git_commit"),
        "image_digest": prov.get("image_digest"),
        "seed": prov.get("seed"),
        "n_params": prov.get("n_params"),
        "max_allocated_bytes": None,
        "max_allocated_GiB": None,
    }
    mems = []
    for mp in sorted(run_dir.glob("memory.r*.json")):
        mems.append(json.loads(mp.read_text()))
    if mems:
        peak = max(int(m.get("max_allocated_bytes") or 0) for m in mems)
        summary["max_allocated_bytes"] = peak
        summary["max_allocated_GiB"] = peak / (1024 ** 3)
        summary["hbm_frac_32GiB"] = (peak / (1024 ** 3)) / 32.0
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def compare_states(a_dir: Path, b_dir: Path) -> dict:
    files_a = {p.name: p for p in a_dir.glob("state_pp*_dp*.pt")}
    files_b = {p.name: p for p in b_dir.glob("state_pp*_dp*.pt")}
    names = sorted(set(files_a) & set(files_b))
    import torch

    per_file = []
    worst = 0.0
    for name in names:
        sa = torch.load(files_a[name], map_location="cpu")
        sb = torch.load(files_b[name], map_location="cpu")
        max_abs = 0.0
        for k, va in sa["state"].items():
            vb = sb["state"][k]
            max_abs = max(max_abs, float((va.float() - vb.float()).abs().max().item()))
        per_file.append({"file": name, "max_abs": max_abs, "checksum_a": sa["checksum"], "checksum_b": sb["checksum"]})
        worst = max(worst, max_abs)
    report = {
        "a": str(a_dir),
        "b": str(b_dir),
        "n_files": len(names),
        "missing_in_a": sorted(set(files_b) - set(files_a)),
        "missing_in_b": sorted(set(files_a) - set(files_b)),
        "worst_max_abs": worst,
        "per_file": per_file,
        "equivalent": worst < 1e-5 and not (set(files_a) ^ set(files_b)),
    }
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", help="run directories, or two state dirs with --compare-states")
    p.add_argument("--compare-states", action="store_true")
    args = p.parse_args()
    if args.compare_states:
        if len(args.paths) != 2:
            raise SystemExit("--compare-states needs exactly two directories")
        report = compare_states(Path(args.paths[0]), Path(args.paths[1]))
        print(json.dumps(report, indent=2, sort_keys=True))
        raise SystemExit(0 if report["equivalent"] else 2)
    summaries = [summarize_run(Path(p)) for p in args.paths]
    print(json.dumps(summaries if len(summaries) != 1 else summaries[0], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
