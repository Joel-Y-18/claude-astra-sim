#!/usr/bin/env python3
"""Optimize a compact second-hop link-weight relay policy.

The policy has one positive weight per physical second-hop link (relay, dest).
For a free-relay candidate subset S, runtime probabilities are

    p(relay | dest, S) = w[relay, dest] / sum_{r in S} w[r, dest]

Residual/no-free cases are modeled as fixed round-robin background, matching
the current subset_lp runtime policy. The generated artifact is expanded into
the existing subset JSON format so verify_subset_aware_lp.py can evaluate it.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from routing_common_v2_0 import (
    NEIGHBORS,
    candidate_case_distribution,
    destination_selected_probability,
    directed_edges,
    neighbor_sets,
    non_direct_destinations,
)


def collect_terms(num_nodes: int, topk: int, sampling_mode: str, experts_per_gpu: int):
    neighbors = neighbor_sets()
    edges = directed_edges()
    edge_index = {edge: idx for idx, edge in enumerate(edges)}
    fixed = np.zeros(len(edges), dtype=np.float64)
    terms = []

    for source in range(num_nodes):
        for dest in non_direct_destinations(source, neighbors):
            case_dist, common = candidate_case_distribution(
                neighbors, source, dest, topk, sampling_mode, experts_per_gpu
            )
            for (subset, pays_residual), probability in sorted(case_dist.items()):
                if pays_residual:
                    share = probability / len(common)
                    for relay in common:
                        fixed[edge_index[(relay, dest)]] += share
                else:
                    terms.append(
                        (
                            source,
                            dest,
                            subset,
                            probability,
                            [edge_index[(relay, dest)] for relay in subset],
                        )
                    )
    return edges, edge_index, fixed, terms


def loads_from_log_weights(log_weights: np.ndarray, fixed: np.ndarray, terms):
    loads = fixed.copy()
    for _source, _dest, _subset, probability, indices in terms:
        local = log_weights[indices]
        probs = np.exp(local - logsumexp(local))
        loads[indices] += probability * probs
    return loads


def optimize_link_weights(fixed: np.ndarray, terms, tau: float, maxiter: int):
    def objective_and_grad(log_weights: np.ndarray):
        loads = loads_from_log_weights(log_weights, fixed, terms)
        load_softmax = np.exp(loads / tau - logsumexp(loads / tau))
        grad = np.zeros_like(log_weights)
        for _source, _dest, _subset, probability, indices in terms:
            local = log_weights[indices]
            probs = np.exp(local - logsumexp(local))
            weighted_load_grad = load_softmax[indices]
            mean = float(np.dot(weighted_load_grad, probs))
            grad[indices] += probability * probs * (weighted_load_grad - mean)
        return float(tau * logsumexp(loads / tau)), grad

    best = None
    initials = [
        np.zeros_like(fixed),
        -np.log(np.maximum(fixed, 1e-3)),
        np.random.default_rng(1234).normal(scale=0.1, size=len(fixed)),
    ]
    for initial in initials:
        result = minimize(
            objective_and_grad,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=[(-8.0, 8.0)] * len(fixed),
            options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8},
        )
        if best is None or result.fun < best.fun:
            best = result
    if best is None:
        raise RuntimeError("link-weight optimization failed: no result")
    return best


def build_artifact(
    num_nodes: int,
    topk: int,
    tokens_per_source: int,
    sampling_mode: str,
    experts_per_gpu: int,
    tau: float,
    maxiter: int,
):
    edges, edge_index, fixed, terms = collect_terms(
        num_nodes, topk, sampling_mode, experts_per_gpu
    )
    result = optimize_link_weights(fixed, terms, tau, maxiter)
    log_weights = result.x
    weights = np.exp(log_weights)
    loads = loads_from_log_weights(log_weights, fixed, terms)

    neighbors = neighbor_sets()
    term_by_key = {(source, dest, subset): probability for source, dest, subset, probability, _ in terms}
    sources = []
    serialized_weights = 0
    serialized_rows = 0
    for source in range(num_nodes):
        destinations = []
        for dest in non_direct_destinations(source, neighbors):
            case_dist, common = candidate_case_distribution(
                neighbors, source, dest, topk, sampling_mode, experts_per_gpu
            )
            subsets = []
            for (subset, pays_residual), probability in sorted(case_dist.items()):
                if pays_residual:
                    continue
                local_indices = [edge_index[(relay, dest)] for relay in subset]
                denom = float(weights[local_indices].sum())
                relay_probs = {
                    str(relay): round(float(weights[edge_index[(relay, dest)]] / denom), 10)
                    for relay in subset
                }
                subsets.append(
                    {
                        "candidate_subset": list(subset),
                        "candidate_probability": round(float(term_by_key[(source, dest, subset)]), 10),
                        "relay_probabilities": relay_probs,
                    }
                )
                serialized_rows += 1
                serialized_weights += len(subset)
            destinations.append(
                {"destination": dest, "common_relays": list(common), "subsets": subsets}
            )
        sources.append(
            {
                "source": source,
                "subset_rows": sum(len(dest["subsets"]) for dest in destinations),
                "weights": sum(
                    len(subset["candidate_subset"])
                    for dest in destinations
                    for subset in dest["subsets"]
                ),
                "destinations": destinations,
            }
        )

    dest_probability = destination_selected_probability(
        num_nodes, topk, sampling_mode, experts_per_gpu
    )
    expected_link_loads = {
        f"{relay}->{dest}": round(float(loads[idx]), 12)
        for idx, (relay, dest) in enumerate(edges)
    }
    link_weights = {
        f"{relay}->{dest}": round(float(weights[idx]), 12)
        for idx, (relay, dest) in enumerate(edges)
    }
    return {
        "topology": {
            "num_nodes": num_nodes,
            "degree": 8,
            "topk": topk,
            "sampling_mode": sampling_mode,
            "experts_per_gpu": experts_per_gpu,
            "dest_selected_probability": dest_probability,
            "residual_background": True,
        },
        "lp": {
            "formulation": "second-hop link weights normalized over runtime subset",
            "trainable_weights": len(edges),
            "serialized_weights": serialized_weights,
            "subset_groups": serialized_rows,
            "directed_edges": len(edges),
            "smooth_tau": tau,
            "smooth_objective": round(float(result.fun), 12),
            "expected_load_min": round(float(loads.min()), 12),
            "expected_load_max": round(float(loads.max()), 12),
            "fixed_load_min": round(float(fixed.min()), 12),
            "fixed_load_max": round(float(fixed.max()), 12),
        },
        "simulation_reference": {
            "tokens_per_source": tokens_per_source,
            "target_tokens_per_link": tokens_per_source * 7 * dest_probability / 8,
        },
        "table_size": {
            "total_subset_rows": serialized_rows,
            "total_weights": serialized_weights,
            "trainable_weights": len(edges),
        },
        "link_weights": link_weights,
        "expected_link_loads": expected_link_loads,
        "sources": sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument(
        "--sampling-mode",
        choices=("distinct", "expert_deduplicated"),
        default="expert_deduplicated",
    )
    parser.add_argument("--experts-per-gpu", type=int, default=4)
    parser.add_argument("--tokens-per-source", type=int, default=5120)
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--maxiter", type=int, default=2000)
    parser.add_argument("--out-dir", type=Path, default=Path("/private/tmp/astra_link_policy"))
    args = parser.parse_args()

    artifact = build_artifact(
        num_nodes=len(NEIGHBORS),
        topk=args.topk,
        tokens_per_source=args.tokens_per_source,
        sampling_mode=args.sampling_mode,
        experts_per_gpu=args.experts_per_gpu,
        tau=args.tau,
        maxiter=args.maxiter,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / (
        f"link_weight_policy_{args.sampling_mode}_topk{args.topk}_"
        f"{artifact['lp']['trainable_weights']}w.json"
    )
    path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    print(path)
    print(f"trainable_weights={artifact['lp']['trainable_weights']}")
    print(f"expected_load_max={artifact['lp']['expected_load_max']}")


if __name__ == "__main__":
    main()
