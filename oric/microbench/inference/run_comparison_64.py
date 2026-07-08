#!/usr/bin/env python3
"""Run the corrected origin-faithful 64-rank inference comparison matrix."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
GENERATOR = HERE.parent / "generalized_expander/gen_microbench_generalized.py"
RUNNER = HERE.parent / "generalized_expander/run_astra_sim_64.sh"
PYTHON = REPO_ROOT / "extern/MLSynth/mlsynth_venv/bin/python"
ROUTES = HERE.parent / (
    "generalized_expander/generated/optimized_64n_8d_swaps50000_seed20260626/"
    "optimized_64n_8d_swaps50000_seed20260626_routes.json"
)
WEIGHTS = HERE.parent / (
    "generalized_expander/weights/"
    "generalized_onehop_relay_link_weights_optimized_64n_8d_swaps50000_"
    "seed20260626_64n_topk8_T5120_seeddeadbeef.json"
)


@dataclass(frozen=True)
class Profile:
    name: str
    dispatch_mode: str
    combine_mode: str
    path_policy: str
    use_weights: bool = False


PROFILES = {
    "regular_full_tax": Profile(
        "regular_full_tax", "regular_generalized", "regular", "interleaved_rr"
    ),
    "staged_mid_uniform": Profile(
        "staged_mid_uniform", "piggyback_generalized", "pbfr", "interleaved_rr"
    ),
    "staged_mid_weighted": Profile(
        "staged_mid_weighted", "piggyback_generalized", "pbfr",
        "interleaved_rr_onehop_weighted", True,
    ),
}


def comma_ints(value: str) -> list[int]:
    return [int(item.strip(), 0) for item in value.split(",") if item.strip()]


def comma_strings(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def run(command: Sequence[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def parse_wall_ms(path: Path) -> float | None:
    if not path.is_file():
        return None
    walls = [
        int(match.group(1))
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        for match in [re.search(r"Wall time: ([0-9]+)", line)]
        if match
    ]
    return max(walls) / 1e6 if walls else None


def trace_name(profile: Profile, phase: str, tokens: int, seed: int) -> str:
    compute = "sized" if phase == "both" else "none"
    return f"infer64_{profile.name}_{phase}_{compute}_T{tokens}_K8_seed{seed:x}"


def generate(args: argparse.Namespace, profile: Profile, phase: str,
             tokens: int, seed: int) -> Path:
    name = trace_name(profile, phase, tokens, seed)
    root = args.out_dir / name
    expected = (
        "exact_independent_paths"
        if profile.dispatch_mode == "regular_generalized"
        else "exact_token_tree"
    )
    meta_path = root / "meta.json"
    if meta_path.is_file() and not args.force_generate:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("trace_dependency_model") == expected:
            print(f"[reuse trace] {root.relative_to(REPO_ROOT)}", flush=True)
            return root
    command = [
        str(args.python), str(GENERATOR.relative_to(REPO_ROOT)),
        "--out-dir", str(args.out_dir.relative_to(REPO_ROOT)),
        "--name", name,
        "--ep-size", "64", "--num-experts", "256", "--top-k", "8",
        "--tokens-per-rank", str(tokens), "--hidden-size", "7168",
        "--bytes-per-val", "2", "--token-distribution", "uniform",
        "--routes-file", str(ROUTES.relative_to(REPO_ROOT)),
        "--phase", phase,
        "--experts-compute", "sized" if phase == "both" else "none",
        "--intermediate-size", "2048",
        "--exp-dispatch-mode", profile.dispatch_mode,
        "--exp-combine-mode", profile.combine_mode,
        "--staged-path-policy", profile.path_policy,
        "--max-hop-depth", "3", "--mid-policy", "round_robin",
        "--seed", hex(seed),
    ]
    if profile.use_weights:
        command.extend(["--lp-weights-file", str(WEIGHTS.relative_to(REPO_ROOT))])
    run(command)
    return root


def simulate(args: argparse.Namespace, root: Path, variant: str) -> None:
    log = root / "log" / f"run_{variant}_100_GBps.log"
    meta = root / "meta.json"
    current = (
        parse_wall_ms(log) is not None
        and log.stat().st_mtime_ns >= meta.stat().st_mtime_ns
    )
    if current and not args.force_simulate:
        print(f"[reuse result] {root.name}/{variant}", flush=True)
        return
    run([str(RUNNER.relative_to(REPO_ROOT)), str(root.relative_to(REPO_ROOT)), variant])


def directed_edges() -> list[tuple[int, int]]:
    data = json.loads(ROUTES.read_text(encoding="utf-8"))
    edges = set()
    for src_text, destinations in data["routes"].items():
        src = int(src_text)
        for dst_text, paths in destinations.items():
            dst = int(dst_text)
            if paths and paths[0].get("hops") == 1:
                edges.add((src, dst))
    if len(edges) != 64 * 8:
        raise ValueError(f"expected 512 directed edges, found {len(edges)}")
    return sorted(edges)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_astra(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str, str], dict[str, dict[str, float]]] = {}
    for row in rows:
        if row["wall_ms"] == "":
            continue
        key = (int(row["tokens_per_rank"]), str(row["profile"]), str(row["phase"]))
        grouped.setdefault(key, {}).setdefault(str(row["seed"]), {})[
            str(row["variant"])
        ] = float(row["wall_ms"])
    output = []
    for key, seeds in sorted(grouped.items()):
        switch = [values["switch"] for values in seeds.values()]
        expander = [values["expander"] for values in seeds.values()]
        ratios = [values["expander"] / values["switch"] for values in seeds.values()]
        output.append({
            "ep_size": 64, "tokens_per_rank": key[0], "profile": key[1],
            "phase": key[2], "seed_pairs": len(ratios),
            "switch_wall_ms_mean": f"{statistics.fmean(switch):.9f}",
            "expander_wall_ms_mean": f"{statistics.fmean(expander):.9f}",
            "expander_over_switch_mean": f"{statistics.fmean(ratios):.6f}",
        })
    return output


def summarize_verifier(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(
            (int(row["tokens_per_rank"]), str(row["profile"])), []
        ).append(row)
    output = []
    for key, group in sorted(grouped.items()):
        output.append({
            "ep_size": 64, "tokens_per_rank": key[0], "profile": key[1],
            "seeds": len(group),
            "wire_bytes_over_switch_mean": f"{statistics.fmean(float(r['wire_bytes_over_switch']) for r in group):.6f}",
            "edge_max_over_mean_mean": f"{statistics.fmean(float(r['edge_max_over_mean']) for r in group):.6f}",
            "max_edge_mb_mean": f"{statistics.fmean(float(r['max_edge_mb']) for r in group):.6f}",
        })
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens-per-rank", type=comma_ints, default=[64, 128, 256])
    parser.add_argument("--profiles", type=comma_strings, default=list(PROFILES))
    parser.add_argument("--phases", type=comma_strings, default=["dispatch", "both"])
    parser.add_argument("--seeds", type=comma_ints,
                        default=[0xDEADBEEF, 0xCAFEBABE, 0x12345678])
    parser.add_argument("--python", type=Path, default=PYTHON)
    parser.add_argument("--out-dir", type=Path, default=HERE / "output_64_matrix")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results_64_matrix")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--force-generate", action="store_true")
    parser.add_argument("--force-simulate", action="store_true")
    args = parser.parse_args()
    if set(args.profiles) - set(PROFILES):
        parser.error("unknown profile")
    if set(args.phases) - {"dispatch", "both"}:
        parser.error("--phases supports dispatch,both")
    for name in ("out_dir", "results_dir"):
        value = getattr(args, name)
        if not value.is_absolute():
            setattr(args, name, (REPO_ROOT / value).resolve())
    return args


def main() -> int:
    args = parse_args()
    edges = directed_edges()
    astra_rows: list[dict[str, object]] = []
    verifier_rows: list[dict[str, object]] = []
    for tokens in args.tokens_per_rank:
        for profile_name in args.profiles:
            profile = PROFILES[profile_name]
            for seed in args.seeds:
                for phase in args.phases:
                    root = generate(args, profile, phase, tokens, seed)
                    if not args.generate_only:
                        for variant in ("switch", "expander"):
                            simulate(args, root, variant)
                    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
                    for variant in ("switch", "expander"):
                        wall = parse_wall_ms(root / "log" / f"run_{variant}_100_GBps.log")
                        astra_rows.append({
                            "ep_size": 64, "num_experts": 256,
                            "experts_per_rank": 4, "tokens_per_rank": tokens,
                            "group_unique_tokens": tokens * 64,
                            "profile": profile.name, "phase": phase,
                            "seed": hex(seed), "variant": variant,
                            "wall_ms": "" if wall is None else f"{wall:.9f}",
                            "status": "ok" if wall is not None else "generated",
                            "trace_root": str(root.relative_to(REPO_ROOT)),
                        })
                    if phase == "dispatch":
                        switch = np.asarray(meta["bytes"]["switch"]["dispatch"]["matrix"])
                        expander = np.asarray(meta["bytes"]["expander"]["dispatch"]["matrix"])
                        loads = np.asarray([expander[src, dst] for src, dst in edges])
                        verifier_rows.append({
                            "ep_size": 64, "tokens_per_rank": tokens,
                            "profile": profile.name, "seed": hex(seed),
                            "wire_bytes_over_switch": float(expander.sum() / switch.sum()),
                            "edge_max_over_mean": float(loads.max() / loads.mean()),
                            "max_edge_mb": float(loads.max() / 1e6),
                        })
                    write_csv(args.results_dir / "astra_raw.csv", astra_rows)
                    write_csv(args.results_dir / "astra_summary.csv", summarize_astra(astra_rows))
                    write_csv(args.results_dir / "verifier_raw.csv", verifier_rows)
                    write_csv(args.results_dir / "verifier_summary.csv", summarize_verifier(verifier_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
