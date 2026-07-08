#!/usr/bin/env python3
"""Run the origin-faithful 16/32 inference comparison matrix."""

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

import numpy as np


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
GENERATOR = HERE.parent / "gen_microbench.py"
PYTHON = REPO_ROOT / "extern/MLSynth/mlsynth_venv/bin/python"


@dataclass(frozen=True)
class Scale:
    ep_size: int
    num_experts: int
    routes: Path
    weights: Path
    runner: Path


@dataclass(frozen=True)
class Profile:
    name: str
    dispatch_mode: str
    combine_mode: str
    mid_policy: str
    use_weights: bool = False


SCALES = {
    16: Scale(
        ep_size=16,
        num_experts=64,
        routes=REPO_ROOT / (
            "oric/expander_switch_graph/"
            "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
            "routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
        ),
        weights=HERE / (
            "weights_16_original/"
            "staged_mid_link_weight_policy_16n_topk8_128w_s1000.json"
        ),
        runner=HERE.parent / "run_microbench.sh",
    ),
    32: Scale(
        ep_size=32,
        num_experts=128,
        routes=REPO_ROOT / (
            "oric/expander_switch_graph/"
            "expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/"
            "routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json"
        ),
        weights=REPO_ROOT / (
            "oric/microbench/output_dep_eval_tmp/weights_mid/"
            "staged_mid_link_weight_policy_32n_topk8_256w_s500.json"
        ),
        runner=HERE.parent / "run_microbench_32.sh",
    ),
}

PROFILES = {
    # Full bandwidth tax: each non-neighbor destination independently pays
    # source->relay plus relay->destination. Relay is uniform, with no reuse.
    "regular_full_tax": Profile(
        "regular_full_tax", "regular", "regular", "uniform"
    ),
    # Aggressive staged-middle reachability, but random uniform relay choice.
    "staged_mid_uniform": Profile(
        "staged_mid_uniform", "piggyback_staged_mid", "pbfr", "uniform"
    ),
    # Same aggressive reachability with the scale-specific trained weights.
    "staged_mid_weighted": Profile(
        "staged_mid_weighted", "piggyback_staged_mid", "pbfr",
        "subset_lp_rr", use_weights=True,
    ),
    # User-facing names for the reached-set policy. These aliases keep the
    # underlying CLI stable while making the experiment semantics explicit.
    "aggressive_relaying_rr": Profile(
        "aggressive_relaying_rr", "piggyback_staged_mid", "pbfr",
        "round_robin",
    ),
    "aggressive_relaying_weighted": Profile(
        "aggressive_relaying_weighted", "piggyback_staged_mid", "pbfr",
        "subset_lp_rr", use_weights=True,
    ),
}


def comma_ints(value: str) -> list[int]:
    values = [int(item.strip(), 0) for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected comma-separated integers")
    return values


def comma_strings(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected comma-separated values")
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


def load_directed_edges(routes_path: Path, ep_size: int) -> list[tuple[int, int]]:
    data = json.loads(routes_path.read_text(encoding="utf-8"))
    edges: set[tuple[int, int]] = set()
    for src_text, destinations in data["routes"].items():
        src = int(src_text)
        if src >= ep_size:
            continue
        for dst_text, routes in destinations.items():
            dst = int(dst_text)
            if dst >= ep_size or not routes:
                continue
            if routes[0].get("hops") == 1:
                edges.add((src, dst))
    expected = ep_size * 8
    if len(edges) != expected:
        raise ValueError(f"expected {expected} directed degree-8 edges, found {len(edges)}")
    return sorted(edges)


def trace_name(scale: Scale, profile: Profile, phase: str, tokens: int, seed: int) -> str:
    compute = "sized" if phase == "both" else "none"
    return (
        f"infer_matrix_ep{scale.ep_size}_{profile.name}_{phase}_{compute}_"
        f"T{tokens}_K8_seed{seed:x}"
    )


def generate(args: argparse.Namespace, scale: Scale, profile: Profile,
             phase: str, tokens: int, seed: int) -> Path:
    name = trace_name(scale, profile, phase, tokens, seed)
    root = args.out_dir / name
    meta_path = root / "meta.json"
    if meta_path.is_file() and not args.force_generate:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_dependency_model = (
            "exact_token_tree"
            if profile.dispatch_mode in ("piggyback_staged", "piggyback_staged_mid")
            else "aggregate_flow"
        )
        if meta.get("trace_dependency_model") == expected_dependency_model:
            print(f"[reuse trace] {root.relative_to(REPO_ROOT)}", flush=True)
            return root
        print(f"[replace stale trace] {root.relative_to(REPO_ROOT)}", flush=True)
    command = [
        str(args.python), str(GENERATOR.relative_to(REPO_ROOT)),
        "--out-dir", str(args.out_dir.relative_to(REPO_ROOT)),
        "--name", name,
        "--ep-size", str(scale.ep_size),
        "--num-experts", str(scale.num_experts),
        "--top-k", "8",
        "--tokens-per-rank", str(tokens),
        "--hidden-size", "7168",
        "--bytes-per-val", "2",
        "--token-distribution", "uniform",
        "--routes-file", str(scale.routes.relative_to(REPO_ROOT)),
        "--phase", phase,
        "--experts-compute", "sized" if phase == "both" else "none",
        "--intermediate-size", "2048",
        "--exp-dispatch-mode", profile.dispatch_mode,
        "--exp-combine-mode", profile.combine_mode,
        "--mid-policy", profile.mid_policy,
        "--seed", hex(seed),
    ]
    if profile.use_weights:
        command.extend(["--lp-weights-file", str(scale.weights.relative_to(REPO_ROOT))])
    run(command)
    return root


def simulate(args: argparse.Namespace, scale: Scale, root: Path,
             variant: str) -> Optional[str]:
    log = root / "log" / f"run_{variant}_100gbps.log"
    meta = root / "meta.json"
    result_is_current = (
        parse_wall_ms(log) is not None
        and log.stat().st_mtime_ns >= meta.stat().st_mtime_ns
    )
    if result_is_current and not args.force_simulate:
        print(f"[reuse result] {root.name}/{variant}", flush=True)
        return None
    run([
        str(scale.runner.relative_to(REPO_ROOT)),
        str(root.relative_to(REPO_ROOT)), "100", variant,
    ])
    return None if parse_wall_ms(log) is not None else "no wall time in log"


def verifier_row(scale: Scale, profile: Profile, tokens: int, seed: int,
                 root: Path, edges: list[tuple[int, int]]) -> dict[str, object]:
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    switch = np.asarray(meta["bytes"]["switch"]["dispatch"]["matrix"], dtype=np.float64)
    expander = np.asarray(meta["bytes"]["expander"]["dispatch"]["matrix"], dtype=np.float64)
    edge_loads = np.asarray([expander[src, dst] for src, dst in edges])
    source_loads = expander.sum(axis=1)
    switch_sources = switch.sum(axis=1)
    aggressive = meta.get("aggressive_relaying", {})
    return {
        "ep_size": scale.ep_size,
        "num_experts": scale.num_experts,
        "experts_per_rank": scale.num_experts // scale.ep_size,
        "tokens_per_rank": tokens,
        "group_unique_tokens": tokens * scale.ep_size,
        "profile": profile.name,
        "seed": hex(seed),
        "switch_dispatch_bytes": int(switch.sum()),
        "expander_dispatch_bytes": int(expander.sum()),
        "wire_bytes_over_switch": float(expander.sum() / switch.sum()),
        "edge_max_over_mean": float(edge_loads.max() / edge_loads.mean()),
        "max_edge_mb": float(edge_loads.max() / 1e6),
        "source_max_over_mean": float(source_loads.max() / source_loads.mean()),
        "switch_source_max_over_mean": float(
            switch_sources.max() / switch_sources.mean()
        ),
        "routes_file": str(scale.routes.relative_to(REPO_ROOT)),
        "weights": "" if not profile.use_weights else str(scale.weights.relative_to(REPO_ROOT)),
        "relay_candidate_histogram": json.dumps(
            aggressive.get("relay_candidate_histogram", {}), sort_keys=True
        ),
        "weight_lookup_stats": json.dumps(
            aggressive.get("weight_lookup_stats", {}), sort_keys=True
        ),
    }


def astra_rows(scale: Scale, profile: Profile, phase: str, tokens: int,
               seed: int, root: Path, errors: dict[str, Optional[str]]) -> list[dict[str, object]]:
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    output = []
    for variant in ("switch", "expander"):
        wall = parse_wall_ms(root / "log" / f"run_{variant}_100gbps.log")
        output.append({
            "ep_size": scale.ep_size,
            "num_experts": scale.num_experts,
            "experts_per_rank": scale.num_experts // scale.ep_size,
            "tokens_per_rank": tokens,
            "group_unique_tokens": tokens * scale.ep_size,
            "profile": profile.name,
            "phase": phase,
            "experts_compute": "sized" if phase == "both" else "none",
            "seed": hex(seed),
            "variant": variant,
            "wall_ms": "" if wall is None else f"{wall:.9f}",
            "dispatch_bytes": int(meta["bytes"][variant]["dispatch"]["total"]),
            "combine_bytes": int(
                meta["bytes"][variant].get("combine", {}).get("total", 0)
            ),
            "status": errors.get(variant) or ("ok" if wall is not None else "generated"),
            "trace_root": str(root.relative_to(REPO_ROOT)),
        })
    return output


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_verifier(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    metrics = (
        "wire_bytes_over_switch", "edge_max_over_mean", "max_edge_mb",
        "source_max_over_mean", "switch_source_max_over_mean",
    )
    grouped: dict[tuple[int, int, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (int(row["ep_size"]), int(row["tokens_per_rank"]), str(row["profile"]))
        grouped.setdefault(key, []).append(row)
    output = []
    for key, group in sorted(grouped.items()):
        item: dict[str, object] = {
            "ep_size": key[0], "tokens_per_rank": key[1], "profile": key[2],
            "seeds": len(group),
        }
        for metric in metrics:
            item[f"{metric}_mean"] = f"{statistics.fmean(float(r[metric]) for r in group):.6f}"
        output.append(item)
    return output


def summarize_astra(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[int, int, str, str], dict[str, dict[str, dict[str, object]]]] = {}
    for row in rows:
        key = (
            int(row["ep_size"]), int(row["tokens_per_rank"]),
            str(row["profile"]), str(row["phase"]),
        )
        grouped.setdefault(key, {}).setdefault(str(row["seed"]), {})[
            str(row["variant"])
        ] = row
    output = []
    for key, seeds in sorted(grouped.items()):
        switch_ms, expander_ms, ratios = [], [], []
        for variants in seeds.values():
            if "switch" not in variants or "expander" not in variants:
                continue
            if variants["switch"]["wall_ms"] == "" or variants["expander"]["wall_ms"] == "":
                continue
            sw = float(variants["switch"]["wall_ms"])
            ex = float(variants["expander"]["wall_ms"])
            switch_ms.append(sw)
            expander_ms.append(ex)
            ratios.append(ex / sw)
        output.append({
            "ep_size": key[0], "tokens_per_rank": key[1],
            "profile": key[2], "phase": key[3], "seed_pairs": len(ratios),
            "switch_wall_ms_mean": "" if not switch_ms else f"{statistics.fmean(switch_ms):.9f}",
            "expander_wall_ms_mean": "" if not expander_ms else f"{statistics.fmean(expander_ms):.9f}",
            "expander_over_switch_mean": "" if not ratios else f"{statistics.fmean(ratios):.6f}",
        })
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep-sizes", type=comma_ints, default=[16, 32])
    parser.add_argument("--tokens-per-rank", type=comma_ints, default=[64, 128, 256])
    parser.add_argument("--profiles", type=comma_strings, default=list(PROFILES))
    parser.add_argument("--phases", type=comma_strings, default=["dispatch", "both"])
    parser.add_argument("--seeds", type=comma_ints,
                        default=[0xDEADBEEF, 0xCAFEBABE, 0x12345678])
    parser.add_argument("--python", type=Path, default=PYTHON)
    parser.add_argument("--out-dir", type=Path, default=HERE / "output_matrix")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results_matrix")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--force-generate", action="store_true")
    parser.add_argument("--force-simulate", action="store_true")
    args = parser.parse_args()
    if set(args.ep_sizes) - set(SCALES):
        parser.error("--ep-sizes supports only 16,32")
    if set(args.profiles) - set(PROFILES):
        parser.error(f"unknown profile in {args.profiles}")
    if set(args.phases) - {"dispatch", "both"}:
        parser.error("--phases supports dispatch,both")
    for scale in (SCALES[size] for size in args.ep_sizes):
        for path in (scale.routes, scale.weights, scale.runner):
            if not path.exists():
                parser.error(f"required scale-specific artifact missing: {path}")
    for name in ("out_dir", "results_dir"):
        path = getattr(args, name)
        if not path.is_absolute():
            setattr(args, name, (REPO_ROOT / path).resolve())
    return args


def main() -> int:
    args = parse_args()
    verifier_rows: list[dict[str, object]] = []
    astra_raw: list[dict[str, object]] = []
    for ep_size in args.ep_sizes:
        scale = SCALES[ep_size]
        edges = load_directed_edges(scale.routes, scale.ep_size)
        for tokens in args.tokens_per_rank:
            for profile_name in args.profiles:
                profile = PROFILES[profile_name]
                for seed in args.seeds:
                    for phase in args.phases:
                        root = generate(args, scale, profile, phase, tokens, seed)
                        errors: dict[str, Optional[str]] = {"switch": None, "expander": None}
                        if not args.generate_only:
                            for variant in ("switch", "expander"):
                                errors[variant] = simulate(args, scale, root, variant)
                        astra_raw.extend(
                            astra_rows(scale, profile, phase, tokens, seed, root, errors)
                        )
                        if phase == "dispatch":
                            verifier_rows.append(
                                verifier_row(scale, profile, tokens, seed, root, edges)
                            )
                        write_csv(args.results_dir / "astra_raw.csv", astra_raw)
                        write_csv(
                            args.results_dir / "astra_summary.csv",
                            summarize_astra(astra_raw),
                        )
                        write_csv(args.results_dir / "verifier_raw.csv", verifier_rows)
                        write_csv(
                            args.results_dir / "verifier_summary.csv",
                            summarize_verifier(verifier_rows),
                        )
    print(args.results_dir / "astra_summary.csv")
    print(args.results_dir / "verifier_summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
