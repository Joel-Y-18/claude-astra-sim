#!/usr/bin/env python3
"""Group source-rank rows while preserving destination-expert columns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-ranks", type=int, required=True)
    args = parser.parse_args()

    source = json.loads(Path(args.input).read_text(encoding="utf-8"))
    source_ranks = int(source["num_ranks"])
    experts = int(source["num_experts"])
    if source_ranks % args.target_ranks:
        raise SystemExit("source rank count must be divisible by target rank count")
    group_size = source_ranks // args.target_ranks

    matrices = {}
    for bucket, matrix in source["traffic_matrices"].items():
        if len(matrix) != source_ranks or any(len(row) != experts for row in matrix):
            raise SystemExit(f"unexpected matrix shape in {bucket}")
        matrices[bucket] = [
            [
                sum(matrix[first + offset][expert] for offset in range(group_size))
                for expert in range(experts)
            ]
            for first in range(0, source_ranks, group_size)
        ]

    result = dict(source)
    result.update(
        {
            "num_ranks": args.target_ranks,
            "num_experts_per_rank": experts // args.target_ranks,
            "description": (
                f"{args.target_ranks} source ranks formed by summing consecutive "
                f"groups of {group_size} rows from {Path(args.input).name}; "
                f"all {experts} destination-expert columns are retained"
            ),
            "provenance": {
                "source": str(Path(args.input)),
                "source_rank_aggregation": (
                    f"sum consecutive groups of {group_size} rows"
                ),
                "source_description": source.get("description"),
            },
            "traffic_matrices": matrices,
        }
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
