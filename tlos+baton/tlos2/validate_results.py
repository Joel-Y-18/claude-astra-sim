#!/usr/bin/env python3
"""Validate the canonical TLOS2 result manifest and any available raw logs."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("results.csv")
VALIDATION = Path(__file__).with_name("full_packet_validation.csv")
LLAMA4 = Path(__file__).with_name("llama4_results.csv")
MICROBENCH = Path(__file__).parent / "experiment2/results.csv"
RESILIENCE = Path(__file__).parent / "experiment3/results.csv"
RESILIENCE_HEALTHY = Path(__file__).parent / "experiment3/healthy_results.csv"
RESILIENCE_FAULT_SANITY = (
    Path(__file__).parent / "experiment3/fault_sanity_results.csv"
)
RESILIENCE_SUMMARY = Path(__file__).parent / "experiment3/summary.csv"
RESILIENCE_TRACE_VALIDATION = (
    Path(__file__).parent / "experiment3/dependency_aggregation_validation.csv"
)
EXPECTED_MODELS = {"Qwen2-57B-A14B", "Qwen3.6-35B-A3B", "DeepSeek-V3"}
EXPECTED_BWS = {800, 1600, 3200}
EXPECTED_SYSTEMS = {"Switch", "3D Torus", "Min-Hop", "BATON"}
MICROBENCH_SEEDS = {"0xdeadbeef", "0xcafebabe", "0x12345678"}


def expected_active_ranks(nodes: int, failed: tuple[int, ...]) -> list[int]:
    """Keep healthy logical ranks in place and replace only failed computes."""
    if nodes == 16:
        return list(range(16))
    failed_set = set(failed)
    spares = [rank for rank in range(16, nodes) if rank not in failed_set]
    mapping = list(range(16))
    for logical_rank in sorted(failed_set & set(range(16))):
        mapping[logical_rank] = spares.pop(0)
    return mapping


def wait_profile_path(model: str, bandwidth_gbps: int, system: str) -> Path:
    bw = bandwidth_gbps // 8
    stem = {
        "Switch": "switch_wait",
        "Min-Hop": "legacy_minhop_wait",
        "BATON": "baton_wait",
    }[system]
    prefix, directory = {
        "Qwen2-57B-A14B": ("qwen", ROOT / "tlos+baton/results"),
        "Qwen3.6-35B-A3B": ("qwen36", ROOT / "tlos+baton/qwen36/results"),
        "DeepSeek-V3": ("deepseek_v3", ROOT / "tlos+baton/deepseek/results"),
    }[model]
    return directory / f"{prefix}_b1024_s4k_{stem}_{bw}gbps.json"


def wait_config_path(model: str, bandwidth_gbps: int, system: str) -> Path:
    profile = wait_profile_path(model, bandwidth_gbps, system)
    directory = {
        "Qwen2-57B-A14B": ROOT / "tlos+baton/configs",
        "Qwen3.6-35B-A3B": ROOT / "tlos+baton/qwen36/configs",
        "DeepSeek-V3": ROOT / "tlos+baton/deepseek/configs",
    }[model]
    return directory / profile.with_suffix(".yaml").name


def validate_wait_config(config_path: Path, profile_path: Path) -> None:
    if not config_path.is_file():
        raise SystemExit(f"missing TLOS2 wait configuration: {config_path}")
    config = yaml.safe_load(config_path.read_text())
    recorded = Path(config["model"]["moe"]["baton_wait_profile"])
    if recorded.is_absolute():
        raise SystemExit(f"wait configuration contains an absolute profile path: {config_path}")
    resolved = (ROOT / "tlos+baton/mlsynth" / recorded).resolve()
    if resolved != profile_path.resolve():
        raise SystemExit(f"wait configuration references the wrong profile: {config_path}")


def validate_wait_profile(path: Path) -> int:
    if not path.is_file():
        raise SystemExit(f"missing TLOS2 wait profile: {path}")
    profile = json.loads(path.read_text())
    sample_count = profile.get("sample_count", len(profile.get("seeds", [])))
    if (
        profile.get("format") != "tlos_baton_wait_profile_v1"
        or sample_count != 5
        or profile.get("microbenchmark_packet_size_kib") != 1000
    ):
        raise SystemExit(f"invalid TLOS2 wait-profile metadata: {path}")
    checked = 0
    for phase in ("dispatch", "combine"):
        collective = profile["collectives"][phase]
        logs = collective["logs"]
        if len(logs) != 5 or any(Path(item).is_absolute() for item in logs):
            raise SystemExit(f"wait-profile paths must be five repo-relative logs: {path}")
        samples = []
        for item in logs:
            log = ROOT / item
            if not log.is_file():
                raise SystemExit(f"missing TLOS2 microbenchmark log: {log}")
            walls = [
                int(value) for value in re.findall(
                    r"Wall time: (\d+)", log.read_text(errors="replace")
                )
            ]
            if len(walls) != 16:
                raise SystemExit(f"{log}: expected 16 microbenchmark wall times")
            samples.append(max(walls))
            checked += 1
        if samples != collective["samples_ns"]:
            raise SystemExit(f"wait-profile samples differ from raw logs: {path}")
        if sorted(samples)[2] != collective["median_ns"]:
            raise SystemExit(f"wait-profile median differs from raw logs: {path}")
    return checked


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_fault_route(path: Path, failed: tuple[int, ...]) -> None:
    """Require a direct, symmetric degree-eight graph on every survivor."""
    payload = json.loads(path.read_text())
    routes = payload["routes"]
    metadata = payload["metadata"]
    failed_set = set(failed)
    survivors = [rank for rank in range(18) if rank not in failed_set]
    canonical = ROOT / metadata["canonical_reconfigured_graph"]
    expected_mapping = {
        str(index): rank for index, rank in enumerate(survivors)
    }
    if (
        metadata.get("routing_strategy") != "degree8_post_fault_reconfiguration"
        or metadata.get("degree") != 8
        or metadata.get("failed_ranks") != list(failed)
        or metadata.get("healthy_node_count") != len(survivors)
        or metadata.get("canonical_to_physical") != expected_mapping
        or not canonical.is_file()
        or metadata.get("canonical_reconfigured_graph_sha256")
        != file_sha256(canonical)
    ):
        raise SystemExit(f"invalid degree-preserving fault metadata: {path}")
    for source in range(18):
        destinations = routes[str(source)]
        if source in failed_set:
            if destinations:
                raise SystemExit(f"failed rank has routes in {path}: {source}")
            continue
        if len(destinations) != 8:
            raise SystemExit(f"survivor is not degree eight in {path}: {source}")
        for destination, choices in destinations.items():
            target = int(destination)
            if target in failed_set or len(choices) != 1:
                raise SystemExit(f"invalid post-fault edge in {path}: {source}->{target}")
            route = choices[0]
            if route.get("path") != [source, target] or route.get("hops") != 1:
                raise SystemExit(f"non-direct post-fault edge in {path}: {source}->{target}")
            if str(source) not in routes[str(target)]:
                raise SystemExit(f"asymmetric post-fault edge in {path}: {source}->{target}")


def validate_experiment2() -> tuple[int, int]:
    with MICROBENCH.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 15:
        raise SystemExit(f"expected 15 Experiment 2 rows, found {len(rows)}")

    expected_counts = {
        ("Switch", 800): 3,
        ("3D Torus", 800): 3,
        ("Min-Hop", 800): 3,
        ("BATON", 800): 3,
        ("Splittable BATON", 800): 3,
    }
    counts = Counter()
    keys = Counter()
    imported_source: Path | None = None
    checked_logs = 0
    expected_traffic_sha = (
        "150d463e58b2b1766502d1468b4c7653057846dc2a788403690f978e83c7c331"
    )
    for row in rows:
        system = row["system"]
        bandwidth = int(row["bandwidth_gbps"])
        seed = row["seed"]
        counts[(system, bandwidth)] += 1
        keys[(system, bandwidth, seed)] += 1
        if seed not in MICROBENCH_SEEDS:
            raise SystemExit(f"unexpected Experiment 2 seed: {seed}")
        expected_fields = {
            "ep_size": "32",
            "num_experts": "128",
            "top_k": "8",
            "tokens_per_rank": "5120",
            "phase": "both",
            "experts_compute": "sized",
            "packet_kib": "1000",
            "reconfiguration_ns": "0",
            "traffic_sha256": expected_traffic_sha,
            "status": "complete",
        }
        for field, expected in expected_fields.items():
            if row[field] != expected:
                raise SystemExit(
                    f"wrong Experiment 2 {field}: {row[field]} != {expected}"
                )
        source = ROOT / row["source_file"]
        if row["source_kind"] == "imported_baton_canonical":
            if not source.is_file():
                raise SystemExit(f"missing imported Experiment 2 source: {source}")
            if imported_source is None:
                imported_source = source
            elif imported_source != source:
                raise SystemExit("Experiment 2 imports use multiple source artifacts")
        elif row["source_kind"] == "tlos2_new":
            if not source.is_file():
                raise SystemExit(f"missing TLOS2 Experiment 2 log: {source}")
            walls = [
                int(value)
                for value in re.findall(
                    r"Wall time: (\d+)", source.read_text(errors="replace")
                )
            ]
            if len(walls) != 32:
                raise SystemExit(
                    f"{source}: expected 32 wall times, found {len(walls)}"
                )
            if abs(max(walls) / 1e6 - float(row["wall_time_ms"])) > 0.000001:
                raise SystemExit(f"{source}: wall-time maximum differs from CSV")
            checked_logs += 1
        else:
            raise SystemExit(f"unknown Experiment 2 source kind: {row['source_kind']}")

        hash_paths = {
            "routes_sha256": {
                "eb4ee6aa1e06fb3545a7bbbaa788c3ac96196b8344c8f3aaf23f30219a569f2c": ROOT / (
                    "oric/expander_switch_graph/"
                    "expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/"
                    "routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json"
                ),
                "7d18127d198911e06571ffe6ba790c5859ed0e98176b7f44b4308079fba09645": ROOT / (
                    "oric/expander_switch_graph/expander_32n_8d_seed315/"
                    "routes_32n_8d_min_hops_seed315.json"
                ),
            },
            "weights_sha256": {
                "4a9b344e49e7181ae62c75014b42eabd17263fef360662469eafe97af4e8183e": ROOT / (
                    "oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected/"
                    "baton_v5_5_32d8_K8_uniform_mc1_T1000_seed0badf00d.json"
                ),
                "74cbd514c20b0de47e3bd73921d322ea02a5daf1dd24bd88ec154f53cf9310dd": ROOT / (
                    "tlos+baton/tlos2/experiment2/weights/v5_5_mc1_t1000/selected/"
                    "baton_v5_5_32splitd8_K8_uniform_mc1_T1000_seed0badf00d.json"
                ),
            },
        }
        for field, known in hash_paths.items():
            recorded = row[field]
            if not recorded:
                continue
            path = known.get(recorded)
            if path is None or file_sha256(path) != recorded:
                raise SystemExit(f"unknown or mismatched {field}: {recorded}")

    if counts != Counter(expected_counts):
        raise SystemExit(f"wrong Experiment 2 coverage: {dict(counts)}")
    duplicates = [key for key, count in keys.items() if count != 1]
    if duplicates:
        raise SystemExit(f"duplicate Experiment 2 rows: {duplicates}")

    if imported_source is None:
        raise SystemExit("missing canonical BATON import source")
    with imported_source.open(newline="") as handle:
        imported_rows = {
            row["key"]: row
            for row in csv.DictReader(handle)
            if row["size"] == "32"
        }
    for row in rows:
        if row["source_kind"] != "imported_baton_canonical":
            continue
        source_row = imported_rows.get(row["source_key"])
        if source_row is None:
            raise SystemExit(f"missing imported source key: {row['source_key']}")
        if abs(float(source_row["wall_time_ms"]) - float(row["wall_time_ms"])) > 0.000001:
            raise SystemExit(f"imported wall time differs: {row['source_key']}")
    return len(rows), checked_logs


def validate_experiment3() -> tuple[int, int, bool]:
    if not RESILIENCE.is_file():
        return 0, 0, False
    with RESILIENCE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    expected_faults = {
        ("16-node baseline", "", seed)
        for seed in MICROBENCH_SEEDS
    }
    expected_faults |= {
        ("18-node healthy", "", seed)
        for seed in MICROBENCH_SEEDS
    }
    expected_faults |= {
        ("18-node one fault", str(failed), seed)
        for failed in range(18) for seed in MICROBENCH_SEEDS
    }
    expected_faults |= {
        ("18-node two faults", f"{left} {right}", seed)
        for left, right in itertools.combinations(range(18), 2)
        for seed in MICROBENCH_SEEDS
    }
    seen = set()
    checked_logs = 0
    graph18 = ROOT / "tlos+baton/tlos2/experiment3/topology/connected_18n_8d_augmented_base.json"
    routes16 = ROOT / (
        "oric/expander_switch_graph/"
        "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
        "routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
    )
    weight16 = ROOT / (
        "tlos+baton/tlos2/experiment3/weights/"
        "baton_16n_d8_active16_uniform_mc1_t1000.json"
    )
    hashes = {
        "topology16": file_sha256(routes16),
        "topology18": file_sha256(graph18),
        "weight16": file_sha256(weight16),
    }
    for row in rows:
        key = (row["scenario"], row["failed_ranks"], row["seed"])
        if key not in expected_faults:
            raise SystemExit(f"unexpected Experiment 3 row: {key}")
        if key in seen:
            raise SystemExit(f"duplicate Experiment 3 row: {key}")
        seen.add(key)
        nodes = int(row["physical_nodes"])
        failed = tuple(int(value) for value in row["failed_ranks"].split())
        expected_active = expected_active_ranks(nodes, failed)
        if failed:
            fault_key = "f" + "-".join(map(str, failed))
            fault_routes = (
                ROOT / "tlos+baton/tlos2/experiment3/topology/fault_routes"
                / f"routes_18n_{fault_key}.json"
            )
            fault_weights = (
                ROOT / "tlos+baton/tlos2/experiment3/weights/fault_sanity"
                / f"baton_18n_{fault_key}_active16_uniform_mc16_t1000.json"
            )
            expected_topology_hash = file_sha256(fault_routes)
            expected_weight_hash = file_sha256(fault_weights)
            expected_policy = "source_local_weighted_edge_balance_optional_forwarding"
            validate_fault_route(fault_routes, failed)
        else:
            expected_topology_hash = hashes["topology16" if nodes == 16 else "topology18"]
            expected_weight_hash = hashes["weight16"]
            expected_policy = "source_local_weighted_edge_balance_lookahead"
        fixed = {
            "bandwidth_GBps": "100",
            "bandwidth_Gbps": "800",
            "packet_size_KiB": "1000",
            "tokens_per_active_rank": "5120",
            "num_experts": "256",
            "top_k": "8",
            "phase": "dispatch+expert_compute+combine",
            "trace_granularity": "packet_dependency_aggregate",
            "reconfiguration_delay_ns": "0",
            "active_compute_ranks": " ".join(map(str, expected_active)),
            "usable_network_nodes": str(nodes - len(failed)),
            "forwarding_only_nodes": str(nodes - len(failed) - 16),
            "topology_sha256": expected_topology_hash,
            "weights_sha256": expected_weight_hash,
            "logical_routes_sha256": file_sha256(routes16),
            "staged_path_policy": expected_policy,
        }
        for field, expected in fixed.items():
            if row[field] != expected:
                raise SystemExit(
                    f"wrong Experiment 3 {field} for {key}: "
                    f"{row[field]} != {expected}"
                )
        if row["dispatch_wire_bytes"] != row["combine_wire_bytes"]:
            raise SystemExit(f"Experiment 3 combine does not reverse dispatch: {key}")
        log = ROOT / row["log"]
        if not log.is_file():
            raise SystemExit(f"missing Experiment 3 raw log: {log}")
        walls = [
            int(value) for value in re.findall(
                r"Wall time: (\d+)", log.read_text(errors="replace")
            )
        ]
        if len(walls) != nodes:
            raise SystemExit(f"{log}: expected {nodes} wall times, found {len(walls)}")
        if abs(max(walls) / 1e6 - float(row["wall_time_ms"])) > 0.000001:
            raise SystemExit(f"{log}: Experiment 3 wall time differs from CSV")
        checked_logs += 1

    complete = seen == expected_faults
    if len(rows) > len(expected_faults):
        raise SystemExit(f"too many Experiment 3 rows: {len(rows)}")
    if complete:
        if not RESILIENCE_SUMMARY.is_file():
            raise SystemExit("complete Experiment 3 rows exist but summary.csv is missing")
        with RESILIENCE_SUMMARY.open(newline="") as handle:
            summary = list(csv.DictReader(handle))
        expected_samples = {
            "16-node baseline": "3",
            "18-node healthy": "3",
            "18-node one fault": "54",
            "18-node two faults": "459",
        }
        if len(summary) != 4:
            raise SystemExit("Experiment 3 summary must contain four rows")
        for item in summary:
            if (
                item["sample_count"] != expected_samples.get(item["scenario"])
                or item["sample_count"] != item["expected_sample_count"]
                or item["status"] != "complete"
            ):
                raise SystemExit(f"invalid Experiment 3 summary row: {item}")
    return len(rows), checked_logs, complete


def validate_experiment3_trace_representation() -> int:
    with RESILIENCE_TRACE_VALIDATION.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 2:
        raise SystemExit("Experiment 3 trace validation must contain two rows")
    by_representation = {row["representation"]: row for row in rows}
    if set(by_representation) != {"exact_token", "dependency_aggregate"}:
        raise SystemExit("Experiment 3 trace validation has wrong representations")
    exact = float(by_representation["exact_token"]["wall_time_ms"])
    compact = float(by_representation["dependency_aggregate"]["wall_time_ms"])
    recorded_delta = float(
        by_representation["dependency_aggregate"]["delta_vs_exact_percent"]
    )
    if abs((compact / exact - 1) * 100 - recorded_delta) > 0.000001:
        raise SystemExit("Experiment 3 trace-validation delta is inconsistent")
    if recorded_delta > 0.1:
        raise SystemExit("Experiment 3 dependency aggregation differs by over 0.1%")
    for item in rows:
        log = ROOT / item["raw_log"]
        if not log.is_file():
            raise SystemExit(f"missing Experiment 3 trace-validation log: {log}")
        if file_sha256(log) != item["raw_log_sha256"]:
            raise SystemExit(f"Experiment 3 validation log hash differs: {log}")
    return len(rows)


def validate_experiment3_healthy() -> int:
    with RESILIENCE_HEALTHY.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 6:
        raise SystemExit(f"expected 6 healthy resilience rows, found {len(rows)}")
    lookup = {(row["scenario"], row["seed"]): row for row in rows}
    expected = {
        (scenario, seed)
        for scenario in ("16-node baseline", "18-node healthy")
        for seed in MICROBENCH_SEEDS
    }
    if set(lookup) != expected:
        raise SystemExit("healthy resilience seed matrix is incomplete")
    checked = 0
    for key, row in lookup.items():
        log = ROOT / row["log"]
        walls = [
            int(value) for value in re.findall(
                r"Wall time: (\d+)", log.read_text(errors="replace")
            )
        ]
        nodes = int(row["physical_nodes"])
        if len(walls) != nodes:
            raise SystemExit(f"{log}: expected {nodes} healthy wall times")
        if abs(max(walls) / 1e6 - float(row["wall_time_ms"])) > 0.000001:
            raise SystemExit(f"{log}: healthy resilience wall time differs")
        checked += 1
    for seed in MICROBENCH_SEEDS:
        baseline = float(lookup[("16-node baseline", seed)]["wall_time_ms"])
        augmented = lookup[("18-node healthy", seed)]
        wall = float(augmented["wall_time_ms"])
        delta = wall - baseline
        slowdown = (wall / baseline - 1) * 100
        if abs(delta - float(augmented["comparison_16_node_ms"])) > 0.000001:
            raise SystemExit(f"healthy resilience delta differs for {seed}")
        if abs(slowdown - float(augmented["slowdown_percent"])) > 0.000001:
            raise SystemExit(f"healthy resilience slowdown differs for {seed}")
    return checked


def validate_experiment3_fault_sanity() -> int:
    """Validate the bounded probes without promoting them to the fault grid."""
    with RESILIENCE_FAULT_SANITY.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {
        ("16-node baseline", ""),
        ("18-node healthy", ""),
        ("18-node 1 fault sanity", "0"),
        ("18-node 2 fault sanity", "0 1"),
    }
    lookup = {(row["scenario"], row["failed_ranks"]): row for row in rows}
    if len(rows) != 4 or set(lookup) != expected:
        raise SystemExit("Experiment 3 fault-sanity matrix is incomplete")
    generator = ROOT / "oric/microbench/generalized_expander/gen_microbench_generalized.py"
    checked = 0
    for key, row in lookup.items():
        if row["seed"] != "0xdeadbeef":
            raise SystemExit(f"wrong fault-sanity seed for {key}")
        log = ROOT / row["log"]
        if not log.is_file():
            raise SystemExit(f"missing fault-sanity log: {log}")
        nodes = int(row["physical_nodes"])
        walls = [
            int(value) for value in re.findall(
                r"Wall time: (\d+)", log.read_text(errors="replace")
            )
        ]
        if len(walls) != nodes:
            raise SystemExit(f"{log}: expected {nodes} fault-sanity wall times")
        if abs(max(walls) / 1e6 - float(row["wall_time_ms"])) > 0.000001:
            raise SystemExit(f"{log}: fault-sanity wall time differs")
        sidecar = log.with_suffix(".json")
        if not sidecar.is_file():
            raise SystemExit(f"missing fault-sanity sidecar: {sidecar}")
        metadata = json.loads(sidecar.read_text())
        for field in (
            "scenario", "physical_nodes", "active_compute_ranks",
            "forwarding_only_nodes", "failed_ranks", "fault_count", "seed",
            "wall_time_ms", "dispatch_wire_bytes", "maximum_directed_link_bytes",
            "mean_directed_link_bytes", "maximum_over_mean_link_load",
            "forwarding_only_incident_dispatch_bytes", "generation_seconds",
            "simulation_seconds", "log",
        ):
            if str(metadata.get(field, "")) != row[field]:
                raise SystemExit(f"{sidecar}: {field} differs from fault-sanity CSV")
        if metadata["generator_sha256"] != file_sha256(generator):
            raise SystemExit(f"{sidecar}: generator hash differs")
        if metadata["dispatch_wire_bytes"] != metadata["combine_wire_bytes"]:
            raise SystemExit(f"{sidecar}: combine does not reverse dispatch")
        failed = tuple(int(value) for value in row["failed_ranks"].split())
        expected_active = " ".join(map(str, expected_active_ranks(nodes, failed)))
        if row["active_compute_ranks"] != expected_active:
            raise SystemExit(f"wrong minimal-remap placement for {key}")
        if failed:
            fault_key = "f" + "-".join(map(str, failed))
            routes = (
                ROOT / "tlos+baton/tlos2/experiment3/topology/fault_routes"
                / f"routes_18n_{fault_key}.json"
            )
            weights = (
                ROOT / "tlos+baton/tlos2/experiment3/weights/fault_sanity"
                / f"baton_18n_{fault_key}_active16_uniform_mc16_t1000.json"
            )
            if metadata["topology_sha256"] != file_sha256(routes):
                raise SystemExit(f"{sidecar}: fault-route hash differs")
            validate_fault_route(routes, failed)
            if metadata["weights_sha256"] != file_sha256(weights):
                raise SystemExit(f"{sidecar}: fault-weight hash differs")
            if metadata["generator_sha256"] != file_sha256(generator):
                raise SystemExit(f"{sidecar}: generator hash differs")
            payload = json.loads(weights.read_text())
            config = payload["configuration"]
            if (
                config["distribution"] != "uniform"
                or config["monte_carlo_samples"] != 16
                or config["tokens_per_rank"] != 1000
                or config["iterations"] != 12
                or config["routes_file"] != str(routes.relative_to(ROOT))
                or config["active_ranks"]
                != [int(value) for value in row["active_compute_ranks"].split()]
            ):
                raise SystemExit(f"{weights}: invalid fault-weight training metadata")
            if metadata["dispatch_wire_bytes"] != metadata["combine_wire_bytes"]:
                raise SystemExit(f"{sidecar}: fault combine does not reverse dispatch")
        checked += 1
    return checked


def main() -> int:
    with MANIFEST.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    if len(rows) != 36:
        raise SystemExit(f"expected 36 canonical rows, found {len(rows)}")

    keys = Counter()
    checked_logs = 0
    checked_microbench_logs = 0
    for row in rows:
        model = row["model"]
        bw = int(row["bandwidth_gbps"])
        system = row["system"]
        keys[(model, bw, system)] += 1
        if model not in EXPECTED_MODELS or bw not in EXPECTED_BWS or system not in EXPECTED_SYSTEMS:
            raise SystemExit(f"unexpected manifest row: {(model, bw, system)}")
        if row["global_batch"] != "1024" or row["sequence_length"] != "4096":
            raise SystemExit(f"wrong workload size: {(model, bw, system)}")
        if row["parallelism"] != "DP16-PP4-TP1-EP16" or row["ep_packet_kib"] != "1000":
            raise SystemExit(f"wrong parallelism or packet size: {(model, bw, system)}")
        expected_reconfig = "0" if system in {"Switch", "3D Torus"} else "8000000"
        if row["reconfiguration_ns"] != expected_reconfig:
            raise SystemExit(f"wrong reconfiguration: {(model, bw, system)}")

        log = ROOT / row["source_log"]
        if not log.exists():
            raise SystemExit(f"missing canonical TLOS2 raw log: {log}")
        walls = [int(value) for value in re.findall(r"Wall time: (\d+)", log.read_text(errors="replace"))]
        if len(walls) != 64:
            raise SystemExit(f"{log}: expected 64 wall times, found {len(walls)}")
        actual_ms = max(walls) / 1e6
        expected_ms = float(row["iteration_max_ms"])
        if abs(actual_ms - expected_ms) > 0.001:
            raise SystemExit(f"{log}: manifest {expected_ms:.6f} ms != log {actual_ms:.6f} ms")
        checked_logs += 1
        if system in {"Switch", "Min-Hop", "BATON"}:
            profile = wait_profile_path(model, bw, system)
            checked_microbench_logs += validate_wait_profile(profile)
            validate_wait_config(wait_config_path(model, bw, system), profile)

    duplicates = [key for key, count in keys.items() if count != 1]
    if duplicates or len(keys) != 36:
        raise SystemExit(f"missing or duplicate model/BW/system rows: {duplicates}")

    with VALIDATION.open(newline="") as handle:
        validation = list(csv.DictReader(handle))
    if len(validation) != 3:
        raise SystemExit("expected three 800-Gb/s validation rows")
    wait_rows = [row for row in validation if row["abstraction"] == "wait_e2e"]
    if len(wait_rows) != 2 or any(row["status"] != "complete" for row in wait_rows):
        raise SystemExit("expected two completed corrected-B1024 wait validation rows")
    main_lookup = {
        (row["model"], row["bandwidth_gbps"], row["system"]): row for row in rows
    }
    for item in wait_rows:
        canonical = main_lookup[(item["model"], item["bandwidth_gbps"], item["system"])]
        if item["iteration_max_ms"] != canonical["iteration_max_ms"]:
            raise SystemExit(f"validation wait row differs from canonical row: {item['system']}")
    exact = next((row for row in validation if row["system"] == "BATON exact"), None)
    if exact is None:
        raise SystemExit("missing BATON exact validation row")
    expected_exact = {
        "bandwidth_gbps": "800",
        "global_batch": "1024",
        "sequence_length": "4080",
        "reconfiguration_ns": "8000000",
        "ep_packet_kib": "1000",
        "coalescing": "48",
        "iteration_max_ms": "",
        "status": "pending_corrected_run",
    }
    for field, expected in expected_exact.items():
        if exact[field] != expected:
            raise SystemExit(f"wrong exact-validation {field}: {exact[field]} != {expected}")

    with LLAMA4.open(newline="") as handle:
        llama4 = list(csv.DictReader(handle))
    expected_llama4 = {"800": "19678.0", "1600": "15917.0", "3200": "14037.0"}
    if len(llama4) != 3:
        raise SystemExit(f"expected three Llama4 rows, found {len(llama4)}")
    for item in llama4:
        bw = item["bandwidth_gbps"]
        if (
            item["global_batch"] != "1024"
            or item["sequence_length"] != "4096"
            or item["gpu_count"] != "1024"
            or item["iteration_max_ms"] != expected_llama4.get(bw)
            or item["status"] != "complete"
        ):
            raise SystemExit(f"invalid Llama4 result row: {item}")

    microbench_rows, microbench_logs = validate_experiment2()
    healthy_resilience_logs = validate_experiment3_healthy()
    fault_sanity_logs = validate_experiment3_fault_sanity()
    trace_validation_logs = validate_experiment3_trace_representation()
    resilience_rows, resilience_logs, resilience_complete = validate_experiment3()

    print(
        f"main manifest ok: 36 rows; raw logs verified: {checked_logs}/36; "
        f"wait-profile logs verified: {checked_microbench_logs}/270; "
        f"Experiment 2: {microbench_rows} rows, {microbench_logs}/6 new logs verified; "
        f"Experiment 3 healthy: 6 rows, {healthy_resilience_logs}/6 logs verified; "
        f"fault sanity: 4 rows, {fault_sanity_logs}/4 logs verified; "
        f"trace representation: {trace_validation_logs}/2 logs verified; "
        f"fault grid: {resilience_rows}/519 rows, {resilience_logs} logs verified, "
        f"complete={resilience_complete}; "
        "Llama4: 3/3 supplied maxima; corrected DeepSeek full-packet value pending"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
