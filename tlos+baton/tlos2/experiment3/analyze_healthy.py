#!/usr/bin/env python3
"""Analytical sanity check for the healthy 16- and 18-node configurations."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
GENERATOR = REPO / "oric/microbench/generalized_expander/gen_microbench_generalized.py"
DISTRIBUTION = REPO / "extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
ROUTES16 = REPO / (
    "oric/expander_switch_graph/"
    "expander_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621/"
    "routes_16n_8d_diam2_circulant_1_2_3_4_swap1000000_seed20260621.json"
)
ROUTES18 = HERE / "topology/routes_18n_8d_augmented_base_direct.json"
WEIGHTS16 = HERE / "weights/baton_16n_d8_active16_uniform_mc1_t1000.json"
SEEDS = (0xDEADBEEF, 0xCAFEBABE, 0x12345678)


def load_generator():
    spec = importlib.util.spec_from_file_location("tlos2_microbench_generator", GENERATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {GENERATOR}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    generator = load_generator()
    external = generator.load_external_matrix(str(DISTRIBUTION), 256)
    rows = []
    for nodes, physical_routes in ((16, ROUTES16), (18, ROUTES18)):
        physical_adjacency = generator.load_adjacency(
            str(physical_routes), nodes
        )
        logical_adjacency = generator.load_adjacency(str(ROUTES16), nodes)
        costs = generator.load_link_costs(str(WEIGHTS16))
        for seed in SEEDS:
            routing = generator.compute_per_token_routing(
                ep_size=nodes,
                num_experts=256,
                top_k=8,
                tokens_per_rank=5120,
                bytes_per_token=14336,
                adjacency=logical_adjacency,
                distribution="file",
                external_matrix=external,
                dirichlet_alpha=1e6,
                mid_policy="round_robin",
                seed=seed,
                exp_dispatch_mode="piggyback_generalized",
                staged_path_policy="source_local_weighted_edge_balance_lookahead",
                max_hops=3,
                link_costs=costs,
                active_ranks=tuple(range(16)),
                retain_token_routes=True,
            )
            if nodes == 18:
                generator.physicalize_forwarding_overlay(
                    routing, physical_adjacency, tuple(range(16))
                )
            matrix = generator.bytes_matrix_dispatch_generalized_tree(routing).astype(float)
            loads = np.asarray([
                matrix[source, destination]
                for source in physical_adjacency
                for destination in physical_adjacency[source]
            ])
            outgoing = matrix.sum(axis=1)
            incoming = matrix.sum(axis=0)
            rows.append({
                "nodes": nodes,
                "seed": f"0x{seed:08x}",
                "wire_GB": matrix.sum() / 1e9,
                "max_link_MB": loads.max() / 1e6,
                "max_over_mean": loads.max() / loads.mean(),
                "idle_incident_GB": (
                    (outgoing[16:].sum() + incoming[16:].sum()) / 1e9
                    if nodes == 18 else 0.0
                ),
                "idle_seeded_tokens": routing.route_case_counts.get(
                    "forwarding_overlay_hops", 0
                ),
            })
    for row in rows:
        print(
            f"n={row['nodes']} seed={row['seed']} wire={row['wire_GB']:.6f} GB "
            f"max_link={row['max_link_MB']:.6f} MB "
            f"spread={row['max_over_mean']:.6f} "
            f"idle_incident={row['idle_incident_GB']:.6f} GB "
            f"idle_seeds={row['idle_seeded_tokens']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
