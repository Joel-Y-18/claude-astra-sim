#!/usr/bin/env python3
"""Rebuild or verify the five-realization Figure 9 result summary."""

from __future__ import annotations

import argparse
import csv
import io
import re
import statistics
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = Path(__file__).with_name("e2e_five_seed_summary.csv")
BANDWIDTHS = (100, 200, 400)
QWEN_SEEDS = ("deadbeef", "cafebabe", "feedface", "12345678", "a5a5a5a5")
DEEPSEEK_SEEDS = ("BA70", "deadbeef", "cafebabe", "feedface", "12345678")
SYSTEMS = ("TLOS", "Switch", "3D Torus")
FIELDS = (
    "model", "global_batch", "sequence_length", "parallelism",
    "bandwidth_gbps", "system", "sample_count", "mean_seconds",
    "sample_std_seconds", "min_seconds", "max_seconds", "seed_set",
)


@dataclass(frozen=True)
class Model:
    name: str
    tag: str
    sequence_length: int
    seeds: tuple[str, ...]


MODELS = (
    Model("Qwen2-57B-A14B", "qwen2", 8192, QWEN_SEEDS),
    Model("Qwen3-Coder-480B-A35B", "qwen3-coder", 8192, QWEN_SEEDS),
    Model("DeepSeek-V3", "deepseek", 4096, DEEPSEEK_SEEDS),
)


def log_path(model: Model, system: str, bandwidth: int, seed: str) -> Path:
    if model.tag == "qwen2":
        if system == "3D Torus":
            return ROOT / (
                f"tlos+baton/torus/results/qwen2_s8k_torus_{bandwidth}gbps-"
                f"rseed0x{seed}_e2e.log"
            )
        variant = "baton" if system == "TLOS" else "switch"
        return ROOT / (
            "tlos+baton/qwen2_s8k_fast/results/logs/"
            f"qwen2_b1024_s8k_{variant}_wait_{bandwidth}gbps_seed0x{seed}_e2e.log"
        )
    if model.tag == "qwen3-coder":
        if system == "3D Torus":
            return ROOT / (
                "tlos+baton/torus/results/"
                f"qwen3_coder_480b_filex160_s8k_torus_{bandwidth}gbps-rseed0x{seed}_e2e.log"
            )
        variant = "baton" if system == "TLOS" else "switch"
        return ROOT / (
            "tlos+baton/qwen3_coder_480b/results/logs/"
            f"qwen3_coder_480b_filex160_b1024_s8k_{variant}_wait_{bandwidth}gbps_"
            f"seed0x{seed}_e2e.log"
        )

    if system == "3D Torus":
        suffix = "" if seed == "BA70" else f"-rseed0x{seed}"
        return ROOT / (
            "tlos+baton/torus/results/"
            f"deepseek_b1024_s4k_torus_{bandwidth}gbps{suffix}_e2e.log"
        )
    variant = "baton" if system == "TLOS" else "switch"
    suffix = "" if seed == "BA70" else f"_seed0x{seed}"
    return ROOT / (
        "tlos+baton/deepseek/results/logs/"
        f"deepseek_b1024_s4k_{variant}_wait_{bandwidth}gbps{suffix}_e2e.log"
    )


def wall_ns(path: Path) -> int:
    if not path.is_file():
        raise SystemExit(f"missing E2E log: {path.relative_to(ROOT)}")
    values = [
        int(value)
        for value in re.findall(r"sys\[\d+\], Wall time: (\d+)", path.read_text(errors="replace"))
    ]
    if len(values) != 64:
        raise SystemExit(
            f"{path.relative_to(ROOT)}: expected 64 rank wall times, found {len(values)}"
        )
    return max(values)


def render() -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    for model in MODELS:
        for bandwidth in BANDWIDTHS:
            for system in SYSTEMS:
                samples_ns = [
                    wall_ns(log_path(model, system, bandwidth, seed))
                    for seed in model.seeds
                ]
                seed_labels = model.seeds
                if model.tag == "deepseek" and system == "3D Torus":
                    seed_labels = ("default", *model.seeds[1:])
                writer.writerow({
                    "model": model.name,
                    "global_batch": 1024,
                    "sequence_length": model.sequence_length,
                    "parallelism": "DP16-PP4-TP1-EP16",
                    "bandwidth_gbps": bandwidth * 8,
                    "system": system,
                    "sample_count": len(samples_ns),
                    "mean_seconds": f"{statistics.mean(samples_ns) / 1e9:.9f}",
                    "sample_std_seconds": f"{statistics.stdev(samples_ns) / 1e9:.9f}",
                    "min_seconds": f"{min(samples_ns) / 1e9:.9f}",
                    "max_seconds": f"{max(samples_ns) / 1e9:.9f}",
                    "seed_set": "|".join(seed_labels),
                })
    return output.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("write", "check"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    generated = render()
    if args.action == "write":
        args.output.write_text(generated)
        print(args.output)
        return 0
    if not args.output.is_file() or args.output.read_text() != generated:
        raise SystemExit(f"{args.output}: differs from the 135 raw E2E logs")
    print(f"{args.output}: 27 rows verified against 135 complete 64-rank logs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
