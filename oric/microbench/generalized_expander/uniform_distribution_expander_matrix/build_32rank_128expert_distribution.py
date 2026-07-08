#!/usr/bin/env python3
"""Aggregate the extrapolated 128-rank distribution into 32 GPU sources."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if source.get("num_ranks") != 128 or source.get("num_experts") != 128:
        raise SystemExit("expected a 128-rank, 128-expert source file")

    matrices = {}
    for bucket, matrix in source["traffic_matrices"].items():
        if len(matrix) != 128 or any(len(row) != 128 for row in matrix):
            raise SystemExit(f"unexpected matrix shape in {bucket}")
        matrices[bucket] = [
            [sum(matrix[first + offset][expert] for offset in range(4)) for expert in range(128)]
            for first in range(0, 128, 4)
        ]

    result = dict(source)
    result.update(
        {
            "num_ranks": 32,
            "num_experts": 128,
            "num_experts_per_rank": 4,
            "description": (
                "traffic_matrices[bucket][src_rank][dst_expert] = token count | "
                "32 source ranks formed by summing consecutive groups of four "
                "rows from traffic_matrix_128experts.json; the source file is "
                "extrapolated from 64x64 to 128x128"
            ),
            "provenance": {
                "source": str(Path(args.input)),
                "source_rank_aggregation": "sum consecutive groups of four rows",
                "source_is_extrapolated": True,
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
