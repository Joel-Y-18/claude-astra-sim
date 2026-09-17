#!/usr/bin/env python3
"""Create a five-sample empirical EP wait profile from dispatch/combine logs."""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]


def wall_ns(path: Path) -> int:
    values = [int(value) for value in re.findall(r"Wall time: (\d+)", path.read_text(errors="replace"))]
    if not values:
        raise ValueError(f"no ASTRA wall time in {path}")
    return max(values)


def samples(pattern: str, expected_count: int) -> tuple[list[int], list[str]]:
    paths = [Path(path) for path in sorted(glob.glob(pattern))]
    if len(paths) != expected_count:
        raise ValueError(
            f"expected {expected_count} logs for {pattern}, found {len(paths)}"
        )
    relative = [str(path.resolve().relative_to(REPO)) for path in paths]
    return [wall_ns(path) for path in paths], relative


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--dispatch-glob", required=True)
    parser.add_argument("--combine-glob", required=True)
    parser.add_argument("--packet-size-kib", type=int, default=1000)
    parser.add_argument("--expected-samples", type=int, default=5)
    args = parser.parse_args()

    collectives: dict[str, dict[str, object]] = {}
    for phase, pattern in (("dispatch", args.dispatch_glob), ("combine", args.combine_glob)):
        values, logs = samples(pattern, args.expected_samples)
        collectives[phase] = {
            "samples_ns": values,
            "min_ns": min(values),
            "median_ns": sorted(values)[len(values) // 2],
            "max_ns": max(values),
            "logs": logs,
        }
    profile = {
        "format": "tlos_baton_wait_profile_v1",
        "model": args.model,
        "wait_source": args.variant,
        "microbenchmark_packet_size_kib": args.packet_size_kib,
        "sample_count": args.expected_samples,
        "collectives": collectives,
        "backward_mapping": {"grad_combine": "dispatch", "grad_dispatch": "combine"},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
