#!/usr/bin/env python3
"""Run inference-shaped comparisons on the strong 16-rank expanders."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
GENERATOR = HERE.parent / "gen_microbench.py"
RUNNER = HERE.parent / "run_microbench.sh"
PYTHON = REPO_ROOT / "extern/MLSynth/mlsynth_venv/bin/python"

OPTIMIZED_DIR = (
    REPO_ROOT
    / "oric/expander_switch_graph"
    / "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621"
)
OPTIMIZED_ROUTES = (
    OPTIMIZED_DIR
    / "routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
)
OPTIMIZED_GRAPH = (
    OPTIMIZED_DIR
    / "connected_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
)
SEED315_ROUTES = (
    REPO_ROOT
    / "oric/expander_switch_graph/expander_32n_8d_seed315"
    / "routes_16n_8d_min_hops_seed315_b.json"
)
SUBSET_WEIGHTS = (
    REPO_ROOT
    / "oric/microbench/routing_analysis"
    / "subset_aware_lp_weights_expert_deduplicated_topk8_residual_bg.json"
)
WEIGHTS_DIR = HERE / "weights_16"
PER_LINK_WEIGHTS = WEIGHTS_DIR / "link_weight_policy_graph_16n_128w.json"
STAGED_WEIGHTS = WEIGHTS_DIR / "staged_mid_link_weight_policy_16n_topk8_128w_s5000.json"
PER_LINK_TRAINER = (
    HERE.parent
    / "routing_analysis/versions/v2_0_per_link_weights"
    / "solve_link_weight_policy_for_graph_v2_0.py"
)
STAGED_TRAINER = (
    HERE.parent
    / "routing_analysis/versions/v4_2_staged_mid_reached_weights"
    / "solve_link_weight_policy_staged_mc_v4_2.py"
)


@dataclass(frozen=True)
class Profile:
    name: str
    routes: Path
    dispatch_mode: str
    mid_policy: str
    weights: Optional[Path] = None


PROFILES = {
    "optimized_rr": Profile(
        "optimized_rr", OPTIMIZED_ROUTES, "piggyback", "round_robin"
    ),
    "optimized_per_link": Profile(
        "optimized_per_link", OPTIMIZED_ROUTES, "piggyback", "subset_lp_rr",
        PER_LINK_WEIGHTS,
    ),
    "seed315_subset_lp": Profile(
        "seed315_subset_lp", SEED315_ROUTES, "piggyback", "subset_lp",
        SUBSET_WEIGHTS,
    ),
    "optimized_staged_mid_rr": Profile(
        "optimized_staged_mid_rr", OPTIMIZED_ROUTES, "piggyback_staged_mid",
        "round_robin",
    ),
    "optimized_staged_mid_weighted": Profile(
        "optimized_staged_mid_weighted", OPTIMIZED_ROUTES,
        "piggyback_staged_mid", "subset_lp_rr", STAGED_WEIGHTS,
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


def ensure_weights(args: argparse.Namespace, profiles: list[Profile]) -> None:
    needed = {profile.weights for profile in profiles if profile.weights}
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    if PER_LINK_WEIGHTS in needed and (args.force_train or not PER_LINK_WEIGHTS.exists()):
        run([
            str(args.python), str(PER_LINK_TRAINER.relative_to(REPO_ROOT)),
            "--expander-json", str(OPTIMIZED_GRAPH.relative_to(REPO_ROOT)),
            "--topk", str(args.top_k),
            "--experts-per-gpu", str(args.num_experts // 16),
            "--tokens-per-source", "5120",
            "--out-dir", str(WEIGHTS_DIR.relative_to(REPO_ROOT)),
        ])
    if STAGED_WEIGHTS in needed and (args.force_train or not STAGED_WEIGHTS.exists()):
        run([
            str(args.python), str(STAGED_TRAINER.relative_to(REPO_ROOT)),
            "--routes-file", str(OPTIMIZED_ROUTES.relative_to(REPO_ROOT)),
            "--num-nodes", "16",
            "--topk", str(args.top_k),
            "--experts-per-gpu", str(args.num_experts // 16),
            "--samples-per-source", "5000",
            "--seed", "12345",
            "--add-residual-relay-to-reached",
            "--out-dir", str(WEIGHTS_DIR.relative_to(REPO_ROOT)),
        ])


def name_for(profile: Profile, batch: int, seed: int, args: argparse.Namespace) -> str:
    return (
        f"infer16_{args.phase}_{profile.name}_b{batch}_T{batch}_K{args.top_k}_"
        f"{args.distribution}_{args.experts_compute}_seed{seed:x}"
    )


def generate(args: argparse.Namespace, profile: Profile, batch: int, seed: int) -> Path:
    name = name_for(profile, batch, seed, args)
    root = args.out_dir / name
    if (root / "meta.json").is_file() and not args.force_generate:
        print(f"[reuse trace] {root.relative_to(REPO_ROOT)}", flush=True)
        return root
    command = [
        str(args.python), str(GENERATOR.relative_to(REPO_ROOT)),
        "--out-dir", str(args.out_dir.relative_to(REPO_ROOT)),
        "--name", name,
        "--ep-size", "16",
        "--num-experts", str(args.num_experts),
        "--top-k", str(args.top_k),
        "--tokens-per-rank", str(batch),
        "--hidden-size", str(args.hidden_size),
        "--bytes-per-val", "2",
        "--token-distribution", args.distribution,
        "--routes-file", str(profile.routes.relative_to(REPO_ROOT)),
        "--phase", args.phase,
        "--experts-compute", args.experts_compute,
        "--intermediate-size", str(args.intermediate_size),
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
    if parse_wall_ms(log) is None:
        return "no wall time in ASTRA-sim log"
    return None


def rows_for(args: argparse.Namespace, profile: Profile, batch: int, seed: int,
             root: Path, errors: dict[str, Optional[str]]) -> list[dict[str, object]]:
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    rows = []
    for variant in ("switch", "expander"):
        bytes_total = sum(
            int(entry["total"])
            for entry in meta["bytes"][variant].values()
        )
        wall = parse_wall_ms(root / "log" / f"run_{variant}_100gbps.log")
        rows.append({
            "phase": args.phase,
            "profile": profile.name,
            "topology": "seed315" if "seed315" in profile.name else "optimized16",
            "local_batch_size": batch,
            "group_tokens": 16 * batch,
            "num_experts": args.num_experts,
            "top_k": args.top_k,
            "distribution": args.distribution,
            "experts_compute": args.experts_compute,
            "seed": hex(seed),
            "variant": variant,
            "wall_ms": "" if wall is None else f"{wall:.9f}",
            "wire_bytes": bytes_total,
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
    grouped: dict[tuple[str, str, int], dict[str, dict[str, dict[str, object]]]] = {}
    for row in rows:
        key = (str(row["phase"]), str(row["profile"]), int(row["local_batch_size"]))
        grouped.setdefault(key, {}).setdefault(str(row["seed"]), {})[
            str(row["variant"])
        ] = row
    output = []
    for (phase, profile, batch), seeds in sorted(grouped.items(), key=lambda item: item[0]):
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
        output.append({
            "phase": phase,
            "profile": profile,
            "local_batch_size": batch,
            "group_tokens": 16 * batch,
            "completed_seed_pairs": len(ratios),
            "switch_wall_ms_mean": "" if not switch_ms else f"{statistics.fmean(switch_ms):.9f}",
            "expander_wall_ms_mean": "" if not expander_ms else f"{statistics.fmean(expander_ms):.9f}",
            "expander_over_switch_mean": "" if not ratios else f"{statistics.fmean(ratios):.6f}",
            "expander_slowdown_percent": "" if not ratios else f"{100 * (statistics.fmean(ratios) - 1):.3f}",
            "competitive_within_5pct": "" if not ratios else str(statistics.fmean(ratios) <= 1.05).lower(),
            "wire_bytes_over_switch_mean": "" if not byte_ratios else f"{statistics.fmean(byte_ratios):.6f}",
        })
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=comma_strings,
                        default=["optimized_rr", "optimized_per_link", "seed315_subset_lp"])
    parser.add_argument("--phase", choices=("dispatch", "both"), default="both")
    parser.add_argument("--batch-sizes", type=comma_ints,
                        default=[1, 2, 4, 8, 16, 32, 64, 128])
    parser.add_argument("--seeds", type=comma_ints, default=[0xDEADBEEF])
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--intermediate-size", type=int, default=2048)
    parser.add_argument("--distribution", choices=("uniform", "file"), default="uniform")
    parser.add_argument("--experts-compute", choices=("none", "sized"), default="none")
    parser.add_argument("--python", type=Path, default=PYTHON)
    parser.add_argument("--out-dir", type=Path, default=HERE / "output_16")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results_16")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-generate", action="store_true")
    parser.add_argument("--force-simulate", action="store_true")
    args = parser.parse_args()
    unknown = set(args.profiles) - set(PROFILES)
    if unknown:
        parser.error(f"unknown profiles: {', '.join(sorted(unknown))}")
    selected = [PROFILES[name] for name in args.profiles]
    if args.top_k != 8:
        parser.error("the bundled optimized weight artifacts are trained for --top-k 8")
    if args.num_experts != 256:
        parser.error(
            "the bundled subset table and generated weight filenames are fixed to "
            "256 experts (16 experts/rank); retrain and version separate artifacts "
            "before changing --num-experts"
        )
    for name in ("out_dir", "results_dir"):
        path = getattr(args, name)
        if not path.is_absolute():
            setattr(args, name, (REPO_ROOT / path).resolve())
    return args


def main() -> int:
    args = parse_args()
    profiles = [PROFILES[name] for name in args.profiles]
    ensure_weights(args, profiles)
    all_rows: list[dict[str, object]] = []
    for batch in args.batch_sizes:
        for profile in profiles:
            for seed in args.seeds:
                root = generate(args, profile, batch, seed)
                errors: dict[str, Optional[str]] = {"switch": None, "expander": None}
                if not args.generate_only:
                    for variant in ("switch", "expander"):
                        errors[variant] = simulate(args, root, variant)
                all_rows.extend(rows_for(args, profile, batch, seed, root, errors))
                write_csv(args.results_dir / "raw_results.csv", all_rows)
                write_csv(args.results_dir / "summary.csv", summarize(all_rows))
    print(args.results_dir / "raw_results.csv")
    print(args.results_dir / "summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
