#!/usr/bin/env python3
"""Repeat and truncate a recorded expert-demand profile to a target size."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-experts", type=int, required=True)
    args = parser.parse_args()

    if args.num_experts <= 0:
        parser.error("--num-experts must be positive")

    source_bytes = args.input.read_bytes()
    payload = json.loads(source_bytes)
    source_experts = int(payload["num_experts"])
    if source_experts <= 0:
        raise SystemExit("input num_experts must be positive")

    matrices = payload.get("traffic_matrices", {})
    if not matrices:
        raise SystemExit("input has no traffic_matrices")

    for bucket, matrix in matrices.items():
        if len(matrix) != int(payload["num_ranks"]):
            raise SystemExit(f"{bucket}: unexpected source-rank count")
        for row_index, row in enumerate(matrix):
            if len(row) != source_experts:
                raise SystemExit(
                    f"{bucket} row {row_index}: expected {source_experts} experts"
                )
            matrix[row_index] = [
                row[index % source_experts]
                for index in range(args.num_experts)
            ]

    payload["num_experts"] = args.num_experts
    payload.pop("num_experts_per_rank", None)
    payload["distribution_transform"] = {
        "operation": "repeat_then_truncate",
        "source_experts": source_experts,
        "target_experts": args.num_experts,
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
    }
    payload["description"] = (
        f"Recorded {source_experts}-expert demand profile repeated and truncated "
        f"to {args.num_experts} experts"
    )

    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists() or args.output.read_text() != rendered:
        args.output.write_text(rendered)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
