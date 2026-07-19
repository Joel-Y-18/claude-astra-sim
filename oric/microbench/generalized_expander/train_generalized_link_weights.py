#!/usr/bin/env python3
"""Train relay weights for generalized one-hop-only weighted routing.

This is a sampled objective for the policy implemented by
`--staged-path-policy interleaved_rr_onehop_weighted`:

* all paths of two or more hops use interleaved full-path round-robin
* one-hop deliveries with one reached relay are fixed
* weights are used only when at least two reached relays can deliver in one hop
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent.parent
sys.path.insert(0, str(ROOT))

from gen_microbench_generalized import (  # noqa: E402
    _per_source_distribution,
    interleave_by_first_hop,
    interleave_by_start,
    load_adjacency,
    load_external_matrix,
    shortest_paths_up_to,
)

Choice = Tuple[int, Tuple[int, ...]]
Term = Tuple[float, Tuple[Choice, ...]]


def directed_edges(adjacency: Dict[int, set[int]]) -> List[Tuple[int, int]]:
    return sorted((src, dst) for src, dests in adjacency.items() for dst in dests)


def choose_rr(path_rr_next: Dict[Tuple[object, ...], int],
              key: Tuple[object, ...],
              ordered: List[List[int]]) -> List[int]:
    idx = path_rr_next[key] % len(ordered)
    path_rr_next[key] += 1
    return ordered[idx]


def add_path_fixed(fixed: np.ndarray, edge_index: Dict[Tuple[int, int], int],
                   path: List[int], amount: float) -> None:
    for src, dst in zip(path, path[1:]):
        fixed[edge_index[(src, dst)]] += amount


def sample_destinations(
    ep_size: int,
    num_experts: int,
    top_k: int,
    tokens_per_rank: int,
    distribution: str,
    external_matrix: Optional[np.ndarray],
    dirichlet_alpha: float,
    seed: int,
    extrapolate_external_experts: bool = False,
) -> Dict[int, np.ndarray]:
    assert num_experts % ep_size == 0
    experts_per_gpu = num_experts // ep_size
    expert_to_gpu = np.repeat(np.arange(ep_size), experts_per_gpu)
    rng = np.random.default_rng(seed)
    dist_permutation = None
    if distribution == "file" and external_matrix is not None:
        dist_permutation = rng.permutation(num_experts)

    out: Dict[int, np.ndarray] = {}
    for source in range(ep_size):
        probs = _per_source_distribution(
            source, ep_size, num_experts, distribution, rng,
            external_matrix, dist_permutation, dirichlet_alpha,
            extrapolate_external_experts,
        )
        if (distribution == "file" and extrapolate_external_experts
                and external_matrix is not None
                and external_matrix.shape[1] < num_experts):
            # Match the exact generator's O(T*K) tiled-file sampler.
            expert_picks = rng.choice(
                num_experts,
                size=(tokens_per_rank, top_k),
                replace=True,
                p=probs,
            )
            duplicate_rows = np.flatnonzero(
                np.array([
                    len(set(int(value) for value in row)) != top_k
                    for row in expert_picks
                ])
            )
            for token in duplicate_rows:
                seen: set[int] = set()
                for position in range(top_k):
                    expert = int(expert_picks[token, position])
                    while expert in seen:
                        expert = int(rng.choice(num_experts, p=probs))
                    expert_picks[token, position] = expert
                    seen.add(expert)
        else:
            gumbel = -np.log(-np.log(rng.uniform(
                low=1e-30,
                high=1.0,
                size=(tokens_per_rank, num_experts),
            )))
            scores = np.log(probs + 1e-30)[None, :] + gumbel
            expert_picks = np.argpartition(-scores, top_k - 1, axis=1)[:, :top_k]
        out[source] = expert_to_gpu[expert_picks]
    return out


def collect_terms(
    adjacency: Dict[int, set[int]],
    ep_size: int,
    gpu_picks_by_source: Dict[int, np.ndarray],
    max_hops: int,
    source_2hop_before_relay_2hop: bool = False,
) -> tuple[List[Tuple[int, int]], np.ndarray, List[Term], dict[str, int]]:
    edges = directed_edges(adjacency)
    edge_index = {edge: idx for idx, edge in enumerate(edges)}
    fixed = np.zeros(len(edges), dtype=np.float64)
    term_counts: Dict[Tuple[Choice, ...], float] = defaultdict(float)
    stats: Dict[str, int] = defaultdict(int)
    path_rr_next: Dict[Tuple[object, ...], int] = defaultdict(int)
    for source in range(ep_size):
        source_neighbors = adjacency[source]
        for picks in gpu_picks_by_source[source]:
            dest_set = {int(gpu) for gpu in picks}
            dest_set.discard(source)
            if not dest_set:
                continue
            reached: set[int] = set()
            remaining: set[int] = set()
            for dest in sorted(dest_set):
                if dest in source_neighbors:
                    fixed[edge_index[(source, dest)]] += 1.0
                    reached.add(dest)
                    stats["direct"] += 1
                else:
                    remaining.add(dest)

            while remaining:
                best_dest = None
                best_candidates: List[int] = []
                for dest in sorted(remaining):
                    candidates = sorted(reached & adjacency[dest])
                    if candidates and (
                        best_dest is None or len(candidates) > len(best_candidates)
                    ):
                        best_dest = dest
                        best_candidates = candidates
                if best_dest is not None:
                    stats[f"free_1hop_relay_choices_{len(best_candidates)}"] += 1
                    if len(best_candidates) == 1:
                        fixed[edge_index[(best_candidates[0], best_dest)]] += 1.0
                        stats["free_1hop_single_relay_fixed"] += 1
                    else:
                        choices = tuple(
                            (edge_index[(relay, best_dest)],
                             (edge_index[(relay, best_dest)],))
                            for relay in best_candidates
                        )
                        term_counts[choices] += 1.0
                        stats["free_1hop_multiple_relays_weighted"] += 1
                    reached.add(best_dest)
                    remaining.remove(best_dest)
                    continue

                if source_2hop_before_relay_2hop:
                    best_paths = []
                    best_dest = None
                    for dest in sorted(remaining):
                        paths = [
                            path for path in shortest_paths_up_to(adjacency, source, dest, 2)
                            if len(path) == 3
                        ]
                        if paths and (best_dest is None or len(paths) > len(best_paths)):
                            best_dest = dest
                            best_paths = paths
                    if best_dest is not None:
                        ordered = interleave_by_first_hop(best_paths)
                        path = choose_rr(path_rr_next, ("residual", source, best_dest, 2), ordered)
                        add_path_fixed(fixed, edge_index, path, 1.0)
                        reached.update(path[1:])
                        remaining.remove(best_dest)
                        stats["residual_2hop_fixed"] += 1
                        continue

                best_paths: List[List[int]] = []
                best_dest = None
                for dest in sorted(remaining):
                    paths: List[List[int]] = []
                    for relay in sorted(reached):
                        for path in shortest_paths_up_to(adjacency, relay, dest, 2):
                            if len(path) == 3:
                                paths.append(path)
                    if paths and (best_dest is None or len(paths) > len(best_paths)):
                        best_dest = dest
                        best_paths = paths
                if best_dest is not None:
                    ordered = interleave_by_start(best_paths)
                    path = choose_rr(path_rr_next, ("free2", source, best_dest), ordered)
                    add_path_fixed(fixed, edge_index, path, 1.0)
                    reached.update(path[1:])
                    remaining.remove(best_dest)
                    stats["free_2hop_fixed"] += 1
                    continue

                residual_options: List[Tuple[int, int, int, List[List[int]]]] = []
                for dest in sorted(remaining):
                    paths = shortest_paths_up_to(adjacency, source, dest, max_hops)
                    if not paths:
                        continue
                    residual_options.append((len(paths[0]) - 1, -len(paths), dest, paths))
                if not residual_options:
                    stats["unresolved"] += len(remaining)
                    break

                hops, _neg_count, best_dest, paths = min(residual_options)
                ordered = interleave_by_first_hop(paths)
                path = choose_rr(path_rr_next, ("residual", source, best_dest, hops), ordered)
                add_path_fixed(fixed, edge_index, path, 1.0)
                reached.update(path[1:])
                stats[f"residual_{hops}hop_fixed"] += 1
                remaining.remove(best_dest)

    terms = [(count, choices) for choices, count in term_counts.items()]
    return edges, fixed, terms, dict(stats)


def loads_and_grad(log_weights: np.ndarray, fixed: np.ndarray, terms: List[Term],
                   tau: float) -> tuple[float, np.ndarray, np.ndarray]:
    loads = fixed.copy()
    term_probs: List[np.ndarray] = []
    for count, choices in terms:
        weight_indices = np.array([choice[0] for choice in choices], dtype=np.int64)
        probs = np.exp(log_weights[weight_indices] - logsumexp(log_weights[weight_indices]))
        term_probs.append(probs)
        for prob, (_weight_idx, load_indices) in zip(probs, choices):
            for load_idx in load_indices:
                loads[load_idx] += count * prob

    load_softmax = np.exp(loads / tau - logsumexp(loads / tau))
    grad = np.zeros_like(log_weights)
    for (count, choices), probs in zip(terms, term_probs):
        choice_scores = np.array([
            sum(load_softmax[load_idx] for load_idx in load_indices)
            for _weight_idx, load_indices in choices
        ])
        mean_score = float(np.dot(probs, choice_scores))
        for prob, score, (weight_idx, _load_indices) in zip(probs, choice_scores, choices):
            grad[weight_idx] += count * prob * (score - mean_score)

    objective = float(tau * logsumexp(loads / tau))
    return objective, grad, loads


def optimize(
    fixed: np.ndarray,
    terms: List[Term],
    tau: float,
    maxiter: int,
    initialization: str = "all",
):
    initials = [
        np.zeros_like(fixed),
        -np.log(np.maximum(fixed, 1e-3)),
        np.random.default_rng(1234).normal(scale=0.1, size=len(fixed)),
    ]
    if initialization == "zero":
        initials = initials[:1]
    best = None

    def objective_and_grad(x: np.ndarray):
        objective, grad, _loads = loads_and_grad(x, fixed, terms, tau)
        return objective, grad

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
        raise RuntimeError("optimizer failed")
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes-file", required=True)
    parser.add_argument("--ep-size", type=int, required=True)
    parser.add_argument("--num-experts", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens-per-rank", type=int, default=5120)
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--bytes-per-val", type=int, default=2)
    parser.add_argument("--token-distribution", choices=("file", "uniform"), default="uniform")
    parser.add_argument(
        "--distribution-file",
        default=str(
            REPO_ROOT
            / "extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
        ),
    )
    parser.add_argument("--dirichlet-alpha", type=float, default=1e6)
    parser.add_argument("--seed", type=lambda s: int(s, 0), default=0xDEADBEEF)
    parser.add_argument("--max-hop-depth", type=int, default=3)
    parser.add_argument("--source-2hop-before-relay-2hop", action="store_true")
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--out-dir", default="oric/microbench/generalized_expander/weights")
    args = parser.parse_args()

    adjacency = load_adjacency(args.routes_file, args.ep_size)
    distribution = args.token_distribution
    external_matrix = None
    if distribution == "file":
        external_matrix = load_external_matrix(args.distribution_file, args.num_experts)
        if external_matrix is None:
            print("[warn] distribution unavailable/mismatched; using uniform", file=sys.stderr)
            distribution = "uniform"

    gpu_picks = sample_destinations(
        ep_size=args.ep_size,
        num_experts=args.num_experts,
        top_k=args.top_k,
        tokens_per_rank=args.tokens_per_rank,
        distribution=distribution,
        external_matrix=external_matrix,
        dirichlet_alpha=args.dirichlet_alpha,
        seed=args.seed,
    )
    edges, fixed, terms, stats = collect_terms(
        adjacency=adjacency,
        ep_size=args.ep_size,
        gpu_picks_by_source=gpu_picks,
        max_hops=args.max_hop_depth,
        source_2hop_before_relay_2hop=args.source_2hop_before_relay_2hop,
    )
    result = optimize(fixed, terms, args.tau, args.maxiter)
    _objective, _grad, loads = loads_and_grad(result.x, fixed, terms, args.tau)
    weights = np.exp(result.x)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    route_id = Path(args.routes_file).parent.name
    order_tag = "source2hop_before_relay2hop_" if args.source_2hop_before_relay_2hop else ""
    out_path = out_dir / (
        f"generalized_onehop_relay_link_weights_{order_tag}{route_id}_{args.ep_size}n_"
        f"topk{args.top_k}_T{args.tokens_per_rank}_seed{args.seed:x}.json"
    )
    artifact = {
        "topology": {
            "num_nodes": args.ep_size,
            "topk": args.top_k,
            "tokens_per_rank": args.tokens_per_rank,
            "routing_policy": (
                "generalized interleaved full-path round-robin with trained weights "
                "only among multiple one-hop relays"
            ),
            "max_hop_depth": args.max_hop_depth,
            "source_2hop_before_relay_2hop": args.source_2hop_before_relay_2hop,
            "routes_file": str(Path(args.routes_file)),
        },
        "optimizer": {
            "formulation": "sampled generalized staged routing one-hop relay weights",
            "trainable_weights": len(edges),
            "terms": len(terms),
            "fixed_load_min": float(fixed.min()),
            "fixed_load_max": float(fixed.max()),
            "expected_load_min": float(loads.min()),
            "expected_load_max": float(loads.max()),
            "smooth_tau": args.tau,
            "smooth_objective": float(result.fun),
            "maxiter": args.maxiter,
            "stats": stats,
        },
        "link_weights": {
            f"{src}->{dst}": round(float(weights[idx]), 12)
            for idx, (src, dst) in enumerate(edges)
        },
        "expected_link_loads": {
            f"{src}->{dst}": round(float(loads[idx]), 12)
            for idx, (src, dst) in enumerate(edges)
        },
    }
    out_path.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    nz = loads[loads > 0]
    print(out_path)
    print(f"terms={len(terms)} trainable_weights={len(edges)}")
    print(f"expected_max_avg={float(loads.max()) / float(nz.mean()):.6f}")
    print(f"stats={stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
