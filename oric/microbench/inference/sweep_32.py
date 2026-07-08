#!/usr/bin/env python3
"""Inference-batch sweep faithful to the original 32-rank experiments."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
GENERATOR = HERE.parent / "gen_microbench.py"
RUNNER = HERE.parent / "run_microbench_32.sh"
PYTHON = REPO_ROOT / "extern/MLSynth/mlsynth_venv/bin/python"
ROUTES = (
    REPO_ROOT
    / "oric/expander_switch_graph"
    / "expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621"
    / "routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json"
)
ENDPOINT_WEIGHTS = (
    REPO_ROOT
    / "oric/microbench/output_dep_eval_tmp/weights_endpoint"
    / "staged_link_weight_policy_32n_topk8_256w_s500.json"
)
MID_WEIGHTS = (
    REPO_ROOT
    / "oric/microbench/output_dep_eval_tmp/weights_mid"
    / "staged_mid_link_weight_policy_32n_topk8_256w_s500.json"
)


@dataclass(frozen=True)
class Profile:
    name: str
    dispatch_mode: str
    mid_policy: str
    weights: Optional[Path] = None


PROFILES = {
    "oneshot_rr": Profile("oneshot_rr", "piggyback", "round_robin"),
    "staged_rr": Profile("staged_rr", "piggyback_staged", "round_robin"),
    "staged_weighted": Profile(
        "staged_weighted", "piggyback_staged", "subset_lp_rr", ENDPOINT_WEIGHTS
    ),
    "staged_mid_rr": Profile(
        "staged_mid_rr", "piggyback_staged_mid", "round_robin"
    ),
    "staged_mid_weighted": Profile(
        "staged_mid_weighted", "piggyback_staged_mid", "subset_lp_rr", MID_WEIGHTS
    ),
}


def comma_ints(value: str) -> list[int]:
    values = [int(item.strip(), 0) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected positive comma-separated integers")
    return values


def comma_strings(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list")
    return values


def run(command: Sequence[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def parse_wall_ms(path: Path) -> Optional[float]:
    if not path.is_file():
        return None
    walls = [
        int(match.group(1))
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        for match in [re.search(r"Wall time: ([0-9]+)", line)]
        if match
    ]
    return max(walls) / 1e6 if walls else None


def trace_name(profile: Profile, batch: int, seed: int) -> str:
    return f"infer32_dispatch_{profile.name}_b{batch}_T{batch}_K8_uniform_seed{seed:x}"


def generate(args: argparse.Namespace, profile: Profile, batch: int, seed: int) -> Path:
    name = trace_name(profile, batch, seed)
    root = args.out_dir / name
    if (root / "meta.json").is_file() and not args.force_generate:
        print(f"[reuse trace] {root.relative_to(REPO_ROOT)}", flush=True)
        return root
    command = [
        str(args.python), str(GENERATOR.relative_to(REPO_ROOT)),
        "--out-dir", str(args.out_dir.relative_to(REPO_ROOT)),
        "--name", name,
        "--ep-size", "32",
        "--num-experts", "128",
        "--top-k", "8",
        "--tokens-per-rank", str(batch),
        "--hidden-size", "7168",
        "--bytes-per-val", "2",
        "--token-distribution", "uniform",
        "--routes-file", str(ROUTES.relative_to(REPO_ROOT)),
        "--phase", "dispatch",
        "--exp-dispatch-mode", profile.dispatch_mode,
        "--exp-combine-mode", "pbfr",
        "--mid-policy", profile.mid_policy,
        "--seed", hex(seed),
    ]
    if profile.weights:
        command.extend(["--lp-weights-file", str(profile.weights.relative_to(REPO_ROOT))])
    run(command)
    return root


def simulate(args: argparse.Namespace, root: Path, variant: str) -> Optional[str]:
    log = root / "log" / f"run_{variant}_100gbps.log"
    if parse_wall_ms(log) is not None and not args.force_simulate:
        print(f"[reuse result] {root.name}/{variant}", flush=True)
        return None
    run([
        str(RUNNER.relative_to(REPO_ROOT)), str(root.relative_to(REPO_ROOT)),
        "100", variant,
    ])
    return None if parse_wall_ms(log) is not None else "no wall time in ASTRA-sim log"


def rows_for(profile: Profile, batch: int, seed: int, root: Path,
             errors: dict[str, Optional[str]]) -> list[dict[str, object]]:
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    rows = []
    for variant in ("switch", "expander"):
        wall = parse_wall_ms(root / "log" / f"run_{variant}_100gbps.log")
        rows.append({
            "phase": "dispatch",
            "profile": profile.name,
            "local_batch_size": batch,
            "group_tokens": 32 * batch,
            "ep_size": 32,
            "num_experts": 128,
            "experts_per_rank": 4,
            "top_k": 8,
            "hidden_size": 7168,
            "bytes_per_val": 2,
            "distribution": "uniform",
            "seed": hex(seed),
            "variant": variant,
            "wall_ms": "" if wall is None else f"{wall:.9f}",
            "wire_bytes": int(meta["bytes"][variant]["dispatch"]["total"]),
            "status": errors.get(variant) or ("ok" if wall is not None else "generated"),
            "weights": "" if not profile.weights else str(profile.weights.relative_to(REPO_ROOT)),
            "trace_root": str(root.relative_to(REPO_ROOT)),
        })
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int], dict[str, dict[str, dict[str, object]]]] = {}
    for row in rows:
        key = (str(row["profile"]), int(row["local_batch_size"]))
        grouped.setdefault(key, {}).setdefault(str(row["seed"]), {})[
            str(row["variant"])
        ] = row
    output = []
    for (profile, batch), seeds in sorted(grouped.items(), key=lambda item: item[0]):
        switch_ms, expander_ms, ratios, byte_ratios = [], [], [], []
        for variants in seeds.values():
            if "switch" not in variants or "expander" not in variants:
                continue
            switch, expander = variants["switch"], variants["expander"]
            if switch["wall_ms"] != "" and expander["wall_ms"] != "":
                sm = float(switch["wall_ms"])
                em = float(expander["wall_ms"])
                switch_ms.append(sm)
                expander_ms.append(em)
                ratios.append(em / sm)
            byte_ratios.append(int(expander["wire_bytes"]) / int(switch["wire_bytes"]))
        ratio = statistics.fmean(ratios) if ratios else None
        output.append({
            "phase": "dispatch",
            "profile": profile,
            "local_batch_size": batch,
            "group_tokens": 32 * batch,
            "completed_seed_pairs": len(ratios),
            "switch_wall_ms_mean": "" if not switch_ms else f"{statistics.fmean(switch_ms):.9f}",
            "expander_wall_ms_mean": "" if not expander_ms else f"{statistics.fmean(expander_ms):.9f}",
            "expander_over_switch_mean": "" if ratio is None else f"{ratio:.6f}",
            "expander_slowdown_percent": "" if ratio is None else f"{100 * (ratio - 1):.3f}",
            "competitive_within_5pct": "" if ratio is None else str(ratio <= 1.05).lower(),
            "wire_bytes_over_switch_mean": "" if not byte_ratios else f"{statistics.fmean(byte_ratios):.6f}",
        })
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=comma_strings, default=list(PROFILES))
    parser.add_argument("--batch-sizes", type=comma_ints,
                        default=[1, 2, 4, 8, 16, 32, 64, 128])
    parser.add_argument("--seeds", type=comma_ints, default=[0xDEADBEEF])
    parser.add_argument("--python", type=Path, default=PYTHON)
    parser.add_argument("--out-dir", type=Path, default=HERE / "output_32")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results_32")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--force-generate", action="store_true")
    parser.add_argument("--force-simulate", action="store_true")
    args = parser.parse_args()
    unknown = set(args.profiles) - set(PROFILES)
    if unknown:
        parser.error(f"unknown profiles: {', '.join(sorted(unknown))}")
    for profile in (PROFILES[name] for name in args.profiles):
        if profile.weights and not profile.weights.is_file():
            parser.error(
                f"original trained artifact is missing for {profile.name}: {profile.weights}"
            )
    for name in ("out_dir", "results_dir"):
        path = getattr(args, name)
        if not path.is_absolute():
            setattr(args, name, (REPO_ROOT / path).resolve())
    return args


def main() -> int:
    args = parse_args()
    profiles = [PROFILES[name] for name in args.profiles]
    all_rows: list[dict[str, object]] = []
    for batch in args.batch_sizes:
        for profile in profiles:
            for seed in args.seeds:
                root = generate(args, profile, batch, seed)
                errors: dict[str, Optional[str]] = {"switch": None, "expander": None}
                if not args.generate_only:
                    for variant in ("switch", "expander"):
                        errors[variant] = simulate(args, root, variant)
                all_rows.extend(rows_for(profile, batch, seed, root, errors))
                write_csv(args.results_dir / "raw_results.csv", all_rows)
                write_csv(args.results_dir / "summary.csv", summarize(all_rows))
    print(args.results_dir / "raw_results.csv")
    print(args.results_dir / "summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
