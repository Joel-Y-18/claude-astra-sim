#!/usr/bin/env python3
"""Generate and optionally simulate inference-shaped MoE EP sweeps.

This is a thin, resumable driver around the generalized 64-rank microbench.
It intentionally defines batch size as *local sequences per EP source rank*,
matching the existing training convention where tokens-per-rank is the local
token population entering one MoE layer.
"""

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
from typing import Iterable, Optional, Sequence


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
GENERATOR = HERE.parent / "generalized_expander" / "gen_microbench_generalized.py"
RUNNER = HERE.parent / "generalized_expander" / "run_astra_sim_64.sh"
DEFAULT_ROUTES = (
    HERE.parent
    / "generalized_expander"
    / "generated"
    / "optimized_64n_8d_swaps50000_seed20260626"
    / "optimized_64n_8d_swaps50000_seed20260626_routes.json"
)
DEFAULT_DISTRIBUTION = (
    REPO_ROOT
    / "extern"
    / "MLSynth"
    / "distribution_files"
    / "traffic_matrix_256experts_per_iteration.json"
)
DEFAULT_PYTHON = REPO_ROOT / "extern" / "MLSynth" / "mlsynth_venv" / "bin" / "python"


@dataclass(frozen=True)
class Workload:
    regime: str
    local_batch_size: int
    prompt_length: int

    @property
    def tokens_per_rank(self) -> int:
        if self.regime == "decode":
            return self.local_batch_size
        return self.local_batch_size * self.prompt_length

    @property
    def label(self) -> str:
        if self.regime == "decode":
            return f"decode_b{self.local_batch_size}"
        return f"prefill_b{self.local_batch_size}_s{self.prompt_length}"


def comma_ints(value: str) -> list[int]:
    values = [int(item.strip(), 0) for item in value.split(",") if item.strip()]
    if not values or any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("expected a comma-separated list of positive integers")
    return values


def comma_strings(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values:
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list")
    return values


def workloads(args: argparse.Namespace) -> Iterable[Workload]:
    if "decode" in args.regimes:
        for batch in args.decode_batch_sizes:
            yield Workload("decode", batch, 1)
    if "prefill" in args.regimes:
        for batch in args.prefill_batch_sizes:
            for prompt_length in args.prompt_lengths:
                yield Workload("prefill", batch, prompt_length)


def run(command: Sequence[str], *, quiet: bool = False) -> None:
    if not quiet:
        print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def parse_wall_ms(log_path: Path) -> Optional[float]:
    if not log_path.is_file():
        return None
    walls = [
        int(match.group(1))
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        for match in [re.search(r"Wall time: ([0-9]+)", line)]
        if match
    ]
    return max(walls) / 1e6 if walls else None


def trace_name(
    workload: Workload,
    *,
    compute: str,
    distribution: str,
    policy: str,
    top_k: int,
    seed: int,
) -> str:
    policy_short = {
        "interleaved_rr": "rr",
        "interleaved_rr_onehop_weighted": "weighted",
        "lookahead_new_onehop": "lookahead",
        "lookahead_distance_reduction": "distance",
    }.get(policy, policy)
    return (
        f"infer_{workload.label}_T{workload.tokens_per_rank}_K{top_k}_"
        f"{distribution}_{policy_short}_{compute}_seed{seed:x}"
    )


def generate_trace(args: argparse.Namespace, workload: Workload, compute: str,
                   distribution: str, policy: str, seed: int) -> Path:
    name = trace_name(
        workload,
        compute=compute,
        distribution=distribution,
        policy=policy,
        top_k=args.top_k,
        seed=seed,
    )
    trace_root = args.out_dir / name
    if (trace_root / "meta.json").is_file() and not args.force_generate:
        print(f"[reuse trace] {trace_root.relative_to(REPO_ROOT)}", flush=True)
        return trace_root

    command = [
        str(args.python),
        str(GENERATOR.relative_to(REPO_ROOT)),
        "--out-dir", str(args.out_dir.relative_to(REPO_ROOT)),
        "--name", name,
        "--ep-size", str(args.ep_size),
        "--num-experts", str(args.num_experts),
        "--top-k", str(args.top_k),
        "--tokens-per-rank", str(workload.tokens_per_rank),
        "--hidden-size", str(args.hidden_size),
        "--bytes-per-val", str(args.bytes_per_val),
        "--token-distribution", distribution,
        "--distribution-file", str(args.distribution_file),
        "--routes-file", str(args.routes_file),
        "--phase", "both",
        "--experts-compute", compute,
        "--intermediate-size", str(args.intermediate_size),
        "--exp-dispatch-mode", "piggyback_generalized",
        "--exp-combine-mode", "pbfr",
        "--staged-path-policy", policy,
        "--max-hop-depth", "3",
        "--mid-policy", "round_robin",
        "--seed", hex(seed),
    ]
    if args.lp_weights_file:
        command.extend(["--lp-weights-file", str(args.lp_weights_file)])
    run(command)
    return trace_root


def simulate_variant(args: argparse.Namespace, trace_root: Path, variant: str) -> Optional[str]:
    log_path = trace_root / "log" / f"run_{variant}_100_GBps.log"
    if parse_wall_ms(log_path) is not None and not args.force_simulate:
        print(f"[reuse result] {trace_root.name}/{variant}", flush=True)
        return None
    try:
        run([str(RUNNER.relative_to(REPO_ROOT)), str(trace_root.relative_to(REPO_ROOT)), variant])
        return None
    except subprocess.CalledProcessError as exc:
        message = f"runner exited {exc.returncode}"
        print(f"[warn] {trace_root.name}/{variant}: {message}", file=sys.stderr, flush=True)
        if args.fail_fast:
            raise
        return message


def result_rows(args: argparse.Namespace, workload: Workload, compute: str,
                distribution: str, policy: str, seed: int, trace_root: Path,
                errors: dict[str, Optional[str]]) -> list[dict[str, object]]:
    meta = json.loads((trace_root / "meta.json").read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for variant in ("switch", "expander"):
        dispatch = meta["bytes"][variant]["dispatch"]["total"]
        combine = meta["bytes"][variant]["combine"]["total"]
        wall_ms = parse_wall_ms(trace_root / "log" / f"run_{variant}_100_GBps.log")
        rows.append({
            "regime": workload.regime,
            "local_batch_size": workload.local_batch_size,
            "prompt_length": workload.prompt_length,
            "tokens_per_rank": workload.tokens_per_rank,
            "group_tokens": workload.tokens_per_rank * args.ep_size,
            "ep_size": args.ep_size,
            "top_k": args.top_k,
            "distribution": distribution,
            "policy": policy,
            "experts_compute": compute,
            "seed": hex(seed),
            "variant": variant,
            "wall_ms": "" if wall_ms is None else f"{wall_ms:.9f}",
            "dispatch_bytes": dispatch,
            "combine_bytes": combine,
            "total_wire_bytes": dispatch + combine,
            "status": errors.get(variant) or ("ok" if wall_ms is not None else "generated"),
            "trace_root": str(trace_root.relative_to(REPO_ROOT)),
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
    keys = (
        "regime", "local_batch_size", "prompt_length", "tokens_per_rank",
        "group_tokens", "top_k", "distribution", "policy", "experts_compute",
    )
    grouped: dict[tuple[object, ...], dict[str, list[dict[str, object]]]] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        grouped.setdefault(key, {}).setdefault(str(row["variant"]), []).append(row)

    output: list[dict[str, object]] = []
    # Every position in `keys` has a stable type, so tuple ordering preserves
    # numeric batch/token order (stringifying here would put 128 before 16).
    for key, variants in sorted(grouped.items(), key=lambda item: item[0]):
        switch_by_seed = {row["seed"]: row for row in variants.get("switch", [])}
        expander_by_seed = {row["seed"]: row for row in variants.get("expander", [])}
        paired = []
        byte_ratios = []
        for seed in sorted(set(switch_by_seed) & set(expander_by_seed)):
            switch = switch_by_seed[seed]
            expander = expander_by_seed[seed]
            if switch["wall_ms"] != "" and expander["wall_ms"] != "":
                paired.append(float(expander["wall_ms"]) / float(switch["wall_ms"]))
            if int(switch["total_wire_bytes"]):
                byte_ratios.append(
                    int(expander["total_wire_bytes"]) / int(switch["total_wire_bytes"])
                )

        expander_ms = [
            float(row["wall_ms"])
            for row in variants.get("expander", [])
            if row["wall_ms"] != ""
        ]
        switch_ms = [
            float(row["wall_ms"])
            for row in variants.get("switch", [])
            if row["wall_ms"] != ""
        ]
        base = dict(zip(keys, key))
        ratio_mean = statistics.fmean(paired) if paired else None
        base.update({
            "completed_seed_pairs": len(paired),
            "switch_wall_ms_mean": "" if not switch_ms else f"{statistics.fmean(switch_ms):.9f}",
            "expander_wall_ms_mean": "" if not expander_ms else f"{statistics.fmean(expander_ms):.9f}",
            "expander_over_switch_mean": "" if ratio_mean is None else f"{ratio_mean:.6f}",
            "expander_slowdown_percent": "" if ratio_mean is None else f"{100.0 * (ratio_mean - 1.0):.3f}",
            "competitive_within_5pct": "" if ratio_mean is None else str(ratio_mean <= 1.05).lower(),
            "wire_bytes_over_switch_mean": (
                "" if not byte_ratios else f"{statistics.fmean(byte_ratios):.6f}"
            ),
        })
        output.append(base)
    return output


def write_markdown(path: Path, summary: list[dict[str, object]], simulated: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Inference sweep results",
        "",
        "Batch is local sequences per EP source rank. Decode uses one token per sequence; "
        "prefill uses batch x prompt length tokens per rank.",
        "",
        "| regime | local batch | prompt | tokens/rank | compute | distribution | policy | "
        "switch ms | expander ms | expander/switch | wire bytes/switch | within 5% |",
        "|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in summary:
        lines.append(
            f"| {row['regime']} | {row['local_batch_size']} | {row['prompt_length']} | "
            f"{row['tokens_per_rank']} | {row['experts_compute']} | {row['distribution']} | "
            f"{row['policy']} | {row['switch_wall_ms_mean'] or '-'} | "
            f"{row['expander_wall_ms_mean'] or '-'} | {row['expander_over_switch_mean'] or '-'} | "
            f"{row['wire_bytes_over_switch_mean'] or '-'} | "
            f"{row['competitive_within_5pct'] or '-'} |"
        )
    lines.extend([
        "",
        "The result is an optimistic EP-layer comparison: ASTRA-sim does not include the "
        "device-side routing planner, relay kernel launches/signaling, attention/KV-cache "
        "cost, or low-occupancy expert GEMM efficiency. `experts_compute=none` isolates "
        "dispatch + combine; `sized` adds ideal roofline expert compute.",
    ])
    if not simulated:
        lines.extend(["", "Traces were generated only; latency columns are intentionally empty."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regimes", type=comma_strings, default=["decode"],
                        help="decode,prefill (default: decode)")
    parser.add_argument("--decode-batch-sizes", type=comma_ints,
                        default=[1, 2, 4, 8, 16, 32, 64, 128])
    parser.add_argument("--prefill-batch-sizes", type=comma_ints, default=[1, 2, 4, 8])
    parser.add_argument("--prompt-lengths", type=comma_ints, default=[128, 512, 2048])
    parser.add_argument("--seeds", type=comma_ints, default=[0xDEADBEEF])
    parser.add_argument("--experts-compute", type=comma_strings, default=["none"],
                        help="none,sized (default: none)")
    parser.add_argument("--distributions", type=comma_strings, default=["uniform"],
                        help="uniform,file (file is the training-derived sensitivity case)")
    parser.add_argument("--policies", type=comma_strings, default=["interleaved_rr"])
    parser.add_argument("--ep-size", type=int, default=64)
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--intermediate-size", type=int, default=2048)
    parser.add_argument("--bytes-per-val", type=int, default=2)
    parser.add_argument("--routes-file", type=Path, default=DEFAULT_ROUTES)
    parser.add_argument("--distribution-file", type=Path, default=DEFAULT_DISTRIBUTION)
    parser.add_argument("--lp-weights-file", type=Path)
    parser.add_argument("--python", type=Path,
                        default=DEFAULT_PYTHON if DEFAULT_PYTHON.exists() else Path(sys.executable))
    parser.add_argument("--out-dir", type=Path, default=HERE / "output")
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--force-generate", action="store_true")
    parser.add_argument("--force-simulate", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()

    allowed_regimes = {"decode", "prefill"}
    allowed_compute = {"none", "sized"}
    allowed_distributions = {"uniform", "file"}
    allowed_policies = {
        "interleaved_rr", "interleaved_rr_onehop_weighted",
        "lookahead_new_onehop", "lookahead_distance_reduction",
    }
    for values, allowed, label in (
        (args.regimes, allowed_regimes, "regimes"),
        (args.experts_compute, allowed_compute, "experts-compute"),
        (args.distributions, allowed_distributions, "distributions"),
        (args.policies, allowed_policies, "policies"),
    ):
        unknown = set(values) - allowed
        if unknown:
            parser.error(f"unknown {label}: {', '.join(sorted(unknown))}")
    if args.ep_size != 64 and not args.generate_only:
        parser.error("the bundled ASTRA-sim runner is 64-rank-only; use --generate-only otherwise")
    if args.num_experts % args.ep_size:
        parser.error("--num-experts must be divisible by --ep-size")
    for path_name in ("out_dir", "results_dir"):
        path = getattr(args, path_name)
        if not path.is_absolute():
            setattr(args, path_name, (REPO_ROOT / path).resolve())
    return args


def main() -> int:
    args = parse_args()
    all_rows: list[dict[str, object]] = []
    for workload in workloads(args):
        for compute in args.experts_compute:
            for distribution in args.distributions:
                for policy in args.policies:
                    for seed in args.seeds:
                        trace_root = generate_trace(
                            args, workload, compute, distribution, policy, seed
                        )
                        errors: dict[str, Optional[str]] = {"switch": None, "expander": None}
                        if not args.generate_only:
                            for variant in ("switch", "expander"):
                                errors[variant] = simulate_variant(args, trace_root, variant)
                        all_rows.extend(result_rows(
                            args, workload, compute, distribution, policy, seed,
                            trace_root, errors,
                        ))

                        # Checkpoint after every trace so a long Docker sweep is resumable.
                        write_csv(args.results_dir / "raw_results.csv", all_rows)
                        summary = summarize(all_rows)
                        write_csv(args.results_dir / "summary.csv", summary)
                        write_markdown(
                            args.results_dir / "latest.md", summary, not args.generate_only
                        )

    print(f"raw:     {(args.results_dir / 'raw_results.csv').relative_to(REPO_ROOT)}")
    print(f"summary: {(args.results_dir / 'summary.csv').relative_to(REPO_ROOT)}")
    print(f"report:  {(args.results_dir / 'latest.md').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
