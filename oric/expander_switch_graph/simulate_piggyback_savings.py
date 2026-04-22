#!/usr/bin/env python3
"""
Per-token Monte Carlo simulation of MoE EP dispatch with/without the piggyback
optimization on a 16-node expander graph.

Models 1 EP dispatch operation for qwen2-style settings:
  - 64 experts, K=8 experts per token (top-8 without replacement, uniform probs)
  - EP=16 GPUs, 4 experts per GPU
  - hidden_size=3584, bytes_per_val=2 -> hidden_size_bytes per token-destination

Compares aggregate link-byte usage:
  - Baseline ("direct" mode today): each multi-hop A->C send uses 2 links (A->B->C
    via the backend's chosen route).
  - Piggyback: for each token that has an expert on C, if it also has an expert
    on some GPU D such that (a) A-D is a direct edge and (b) D-C is a direct
    edge, then reuse D as the forwarder. Split the token's C-bound bytes evenly
    across all such eligible forwarders. Each piggybacked path adds 1 link
    (D->C); A->D is reused and contributes no new bytes.

Usage:
    python3 oric/expander_switch_graph/simulate_piggyback_savings.py \
        [--tokens-per-rank 256] [--seed 0] \
        [--routes oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json]
"""

import argparse
import json
import random
from collections import Counter, defaultdict


DEFAULT_ROUTES = (
    "oric/expander_switch_graph/expander_32n_8d_seed315/"
    "routes_16n_8d_min_hops_seed315_b.json"
)


def load_adjacency(routes_path: str):
    """Build undirected adjacency dict from a routes JSON file.

    A pair (X, Y) is a direct edge iff its shortest route has length 2
    (path list of [X, Y], i.e. hops == 1).
    """
    with open(routes_path) as f:
        data = json.load(f)
    routes = data["routes"]
    meta = data.get("metadata", {})
    node_count = meta.get("node_count", len(routes))
    adj = {n: set() for n in range(node_count)}
    for src_str, dst_dict in routes.items():
        src = int(src_str)
        for dst_str, paths in dst_dict.items():
            dst = int(dst_str)
            if paths and paths[0]["hops"] == 1:
                adj[src].add(dst)
                adj[dst].add(src)
    return adj, node_count, meta


def simulate(
    routes_path: str,
    tokens_per_rank: int,
    seed: int,
    num_experts: int,
    top_k: int,
    ep_size: int,
    hidden_size: int,
    bytes_per_val: int,
):
    assert num_experts % ep_size == 0, "num_experts must be divisible by ep_size"
    experts_per_gpu = num_experts // ep_size

    adj, node_count, meta = load_adjacency(routes_path)
    assert node_count == ep_size, f"expander has {node_count} nodes, need {ep_size}"

    rng = random.Random(seed)
    hidden_bytes = hidden_size * bytes_per_val

    # Precompute eligible forwarders F(A, C) for each multi-hop (A, C).
    # F(A, C) = {D : A-D edge AND D-C edge} (A and C not directly connected).
    forwarders = {}
    forwarder_counts = Counter()
    for A in range(ep_size):
        for C in range(ep_size):
            if A == C:
                continue
            if C in adj[A]:
                continue  # direct, no piggyback needed
            F = adj[A] & adj[C]
            forwarders[(A, C)] = tuple(sorted(F))
            forwarder_counts[len(F)] += 1

    # Counters
    # link_bytes_baseline[(u, v)] = bytes on link u->v without piggyback
    # link_bytes_piggyback[(u, v)] = bytes on link u->v with piggyback
    link_bytes_baseline = defaultdict(float)
    link_bytes_piggyback = defaultdict(float)

    # Categorised bytes (diagnostic)
    bytes_direct = 0                       # bytes on direct A->D sends
    bytes_multihop_baseline = 0            # hops of multi-hop A->C under baseline
    bytes_multihop_unpiggybackable = 0     # baseline-style A->B->C for fallbacks
    bytes_piggyback_forward = 0            # D->C forwards under piggyback

    # Per-token simulation. For each source rank A, sample tokens and their
    # top-K expert picks uniformly without replacement.
    expert_ids = list(range(num_experts))

    # Build expert -> gpu mapping: expert e belongs to gpu (e // experts_per_gpu)
    def expert_to_gpu(e):
        return e // experts_per_gpu

    total_tokens_simulated = 0

    for A in range(ep_size):
        for _ in range(tokens_per_rank):
            total_tokens_simulated += 1
            picked = rng.sample(expert_ids, top_k)
            dst_gpus = {expert_to_gpu(e) for e in picked}
            dst_gpus.discard(A)  # don't need to "send" to self
            if not dst_gpus:
                continue

            direct_dsts = {D for D in dst_gpus if D in adj[A]}
            multihop_dsts = dst_gpus - direct_dsts

            # ---- Direct portion is identical under both models ----
            for D in direct_dsts:
                # A -> D, 1 link
                link_bytes_baseline[(A, D)] += hidden_bytes
                link_bytes_piggyback[(A, D)] += hidden_bytes
                bytes_direct += hidden_bytes

            # ---- Multi-hop portion ----
            for C in multihop_dsts:
                # BASELINE: backend routes via some chosen intermediate B.
                # We pick one of the eligible forwarders as B (min-hops
                # backend picks one; exact choice doesn't matter for aggregate
                # link-byte accounting since any B is a neighbor of both A and
                # C, so A->B and B->C each take hidden_bytes).
                F_all = forwarders[(A, C)]
                # Baseline: pick any B in F_all (it's non-empty for a 16n/8d
                # expander where all multi-hop pairs have at least 2 common
                # neighbors). Use first for determinism.
                B = F_all[0]
                link_bytes_baseline[(A, B)] += hidden_bytes
                link_bytes_baseline[(B, C)] += hidden_bytes
                bytes_multihop_baseline += 2 * hidden_bytes

                # PIGGYBACK: find forwarders that the token actually hits.
                F_token = [D for D in F_all if D in direct_dsts]
                if F_token:
                    # Reuse bytes already at D; add D->C hop split evenly.
                    share = hidden_bytes / len(F_token)
                    for D in F_token:
                        link_bytes_piggyback[(D, C)] += share
                        bytes_piggyback_forward += share
                else:
                    # No piggyback opportunity for this token's C-bound bytes.
                    # Fall back to same A->B->C as baseline.
                    link_bytes_piggyback[(A, B)] += hidden_bytes
                    link_bytes_piggyback[(B, C)] += hidden_bytes
                    bytes_multihop_unpiggybackable += 2 * hidden_bytes

    return {
        "node_count": node_count,
        "meta": meta,
        "forwarder_counts": forwarder_counts,
        "tokens_simulated": total_tokens_simulated,
        "link_bytes_baseline": link_bytes_baseline,
        "link_bytes_piggyback": link_bytes_piggyback,
        "bytes_direct": bytes_direct,
        "bytes_multihop_baseline": bytes_multihop_baseline,
        "bytes_multihop_unpiggybackable": bytes_multihop_unpiggybackable,
        "bytes_piggyback_forward": bytes_piggyback_forward,
    }


def compute_formula(
    routes_path: str,
    tokens_per_rank: int,
    num_experts: int,
    top_k: int,
    ep_size: int,
    hidden_size: int,
    bytes_per_val: int,
):
    """Aggregate, formula-based computation of the same quantities.

    Uses only closed-form expressions, no per-token sampling. This is what
    the production code in `_compute_ep_routing` would use.

    Key identities (with-replacement top-K approximation):
        P_X        = 1 - (1 - p_X)^K                                    # token hits X
        P_{C and F}= 1 - (1-p_C)^K - (1-p_F)^K + (1 - p_C - p_F)^K      # hits C and any of F
        f_pig(A,C) = P_{C and F} / P_C                                  # piggybackable fraction of A->C
        P_nohit    = (1-p_X)^K                                          # baseline for sanity

    Where p_X = 1/ep_size under uniform experts (what this helper assumes).
    The real implementation would take `probs` as input so that per-layer
    Dirichlet / file-distribution variance is respected.
    """
    adj, node_count, meta = load_adjacency(routes_path)
    assert node_count == ep_size

    hidden_bytes = hidden_size * bytes_per_val
    p_X = 1.0 / ep_size
    q1 = (1.0 - p_X) ** top_k          # prob token does NOT hit a given GPU
    P_C = 1.0 - q1                     # prob token DOES hit a given GPU

    # Aggregated per-source bytes are all equal under uniform probs, so we can
    # reason about one source A and scale by ep_size.

    # Per source A, per dest X: expected tokens with expert on X = tokens * P_X
    # so bytes_A_to_X = tokens * P_X * hidden_bytes. This matches a per-token
    # model (not the multinomial-over-values model currently in MLSynth, which
    # over-estimates by a factor K / (ep_size * P_X); we'll address that below).
    bytes_direct_pair = tokens_per_rank * P_C * hidden_bytes     # per (A, D) direct
    bytes_multihop_pair_baseline = 2 * bytes_direct_pair          # 2 links (A->B, B->C)

    # Count pair types
    direct_pair_count = sum(1 for A in range(ep_size) for D in adj[A])
    multihop_pair_count = ep_size * (ep_size - 1) - direct_pair_count

    # Per multi-hop pair: f_pig depends on m = |F(A, C)|. Sum over pairs.
    total_baseline = 0.0
    total_piggyback = 0.0
    piggyback_saved = 0.0
    fallback_bytes = 0.0
    pair_details = Counter()

    # Direct contributions (identical under both models)
    total_baseline += direct_pair_count * bytes_direct_pair
    total_piggyback += direct_pair_count * bytes_direct_pair

    # Multi-hop contributions
    for A in range(ep_size):
        for C in range(ep_size):
            if A == C or C in adj[A]:
                continue
            m = len(adj[A] & adj[C])
            p_F = m * p_X
            qF = (1.0 - p_F) ** top_k
            qCF = (1.0 - p_X - p_F) ** top_k
            P_CandF = 1.0 - q1 - qF + qCF
            f_pig = P_CandF / P_C if P_C > 0 else 0.0
            pair_details[m] += 1

            # Baseline A->C = 2 links (A->B, B->C), both carrying bytes_direct_pair
            total_baseline += bytes_multihop_pair_baseline

            # Piggyback: f_pig share uses 1 link (D->C), (1 - f_pig) still uses 2
            piggybacked = f_pig * bytes_direct_pair
            not_piggybacked = (1.0 - f_pig) * bytes_direct_pair
            total_piggyback += piggybacked * 1 + not_piggybacked * 2
            piggyback_saved += piggybacked * 1         # the A->D hop saved
            fallback_bytes += not_piggybacked * 2

    return {
        "node_count": node_count,
        "meta": meta,
        "forwarder_counts": pair_details,
        "p_X_uniform": p_X,
        "P_C_uniform": P_C,
        "tokens_per_rank": tokens_per_rank,
        "tokens_simulated": tokens_per_rank * ep_size,
        "bytes_direct_total": direct_pair_count * bytes_direct_pair,
        "bytes_multihop_baseline_total":
            multihop_pair_count * bytes_multihop_pair_baseline,
        "bytes_piggyback_forward_total":
            multihop_pair_count * bytes_direct_pair - fallback_bytes,
        "bytes_multihop_unpiggybackable_total": fallback_bytes,
        "total_baseline": total_baseline,
        "total_piggyback": total_piggyback,
    }


def human_bytes(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or unit == "GiB":
            return f"{n:,.1f} {unit}"
        n /= 1024.0


def summarise(res):
    print("=" * 72)
    print(f"Expander: {res['node_count']} nodes, "
          f"degree {res['meta'].get('degree', '?')}")
    stats = res['meta'].get('statistics', {})
    if stats:
        print(f"  direct pairs:    {stats.get('direct_pairs')}")
        print(f"  multi-hop pairs: {stats.get('two_hop_pairs')}")
    print(f"  eligible forwarder count distribution (|F(A,C)|): "
          f"{dict(sorted(res['forwarder_counts'].items()))}")
    print()
    print(f"Tokens simulated: {res['tokens_simulated']:,}")
    print()

    total_baseline = sum(res['link_bytes_baseline'].values())
    total_piggyback = sum(res['link_bytes_piggyback'].values())
    saved = total_baseline - total_piggyback
    pct = saved / total_baseline * 100.0 if total_baseline else 0.0

    print("Total aggregate link-bytes (sum over all links):")
    print(f"  baseline  (today's direct mode): {human_bytes(total_baseline)}")
    print(f"  piggyback (new):                 {human_bytes(total_piggyback)}")
    print(f"  saved:                           {human_bytes(saved)}  "
          f"({pct:.2f}% reduction)")
    print()

    print("Breakdown of bytes touched on the network:")
    print(f"  direct                             "
          f"  {human_bytes(res['bytes_direct'])}")
    print(f"  multi-hop baseline (A->B + B->C)   "
          f"  {human_bytes(res['bytes_multihop_baseline'])}")
    print(f"  piggyback (D->C only)              "
          f"  {human_bytes(res['bytes_piggyback_forward'])}")
    print(f"  fallback multi-hop (no forwarder)  "
          f"  {human_bytes(res['bytes_multihop_unpiggybackable'])}")
    print()

    baseline_multihop_bytes = res['bytes_multihop_baseline']
    fallback_bytes = res['bytes_multihop_unpiggybackable']
    piggybackable_bytes = baseline_multihop_bytes - fallback_bytes
    frac_pig = piggybackable_bytes / baseline_multihop_bytes \
        if baseline_multihop_bytes else 0.0
    print(f"Fraction of multi-hop baseline bytes that were piggybackable: "
          f"{frac_pig * 100:.2f}%")

    # Optional per-link view (commented out; uncomment if desired)
    # print("\nPer-link bytes (baseline vs piggyback, all in MiB):")
    # all_links = set(res['link_bytes_baseline']) | set(res['link_bytes_piggyback'])
    # for link in sorted(all_links):
    #     b = res['link_bytes_baseline'].get(link, 0) / 1024 / 1024
    #     p = res['link_bytes_piggyback'].get(link, 0) / 1024 / 1024
    #     print(f"  {link[0]:>2d} -> {link[1]:<2d}  baseline={b:8.2f}  "
    #           f"piggyback={p:8.2f}  delta={p - b:+8.2f}")
    print("=" * 72)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--routes", default=DEFAULT_ROUTES,
                   help="Routes JSON file (16-node expander).")
    p.add_argument("--tokens-per-rank", type=int, default=256,
                   help="Tokens to simulate per source rank.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-experts", type=int, default=64)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--ep-size", type=int, default=16)
    p.add_argument("--hidden-size", type=int, default=3584)
    p.add_argument("--bytes-per-val", type=int, default=2)
    p.add_argument("--compare", action="store_true",
                   help="Also run the formula-based aggregate model and "
                        "compare it to the per-token Monte Carlo.")
    p.add_argument("--formula-only", action="store_true",
                   help="Only run the formula-based aggregate model.")
    args = p.parse_args()

    print(f"Using routes: {args.routes}")
    print(f"Qwen-like settings: N={args.num_experts}, K={args.top_k}, "
          f"EP={args.ep_size}, hidden={args.hidden_size}, "
          f"tokens_per_rank={args.tokens_per_rank}, seed={args.seed}")
    print()

    if not args.formula_only:
        res = simulate(
            routes_path=args.routes,
            tokens_per_rank=args.tokens_per_rank,
            seed=args.seed,
            num_experts=args.num_experts,
            top_k=args.top_k,
            ep_size=args.ep_size,
            hidden_size=args.hidden_size,
            bytes_per_val=args.bytes_per_val,
        )
        print("PER-TOKEN MONTE CARLO")
        summarise(res)

    if args.compare or args.formula_only:
        f = compute_formula(
            routes_path=args.routes,
            tokens_per_rank=args.tokens_per_rank,
            num_experts=args.num_experts,
            top_k=args.top_k,
            ep_size=args.ep_size,
            hidden_size=args.hidden_size,
            bytes_per_val=args.bytes_per_val,
        )
        print()
        print("FORMULA-BASED AGGREGATE MODEL")
        print("=" * 72)
        print(f"Expander: {f['node_count']} nodes, "
              f"degree {f['meta'].get('degree', '?')}")
        print(f"  uniform p_X = {f['p_X_uniform']:.6f}, "
              f"P_C = 1 - (1 - p_X)^K = {f['P_C_uniform']:.4f}")
        print(f"  common-neighbor distribution |F(A,C)|: "
              f"{dict(sorted(f['forwarder_counts'].items()))}")
        print()
        print(f"Tokens assumed per rank: {f['tokens_per_rank']:,} "
              f"(total {f['tokens_simulated']:,})")
        print()
        saved = f['total_baseline'] - f['total_piggyback']
        pct = saved / f['total_baseline'] * 100.0 \
            if f['total_baseline'] else 0.0
        print("Total aggregate link-bytes (closed-form expectations):")
        print(f"  baseline:  {human_bytes(f['total_baseline'])}")
        print(f"  piggyback: {human_bytes(f['total_piggyback'])}")
        print(f"  saved:     {human_bytes(saved)}  ({pct:.2f}% reduction)")
        print()
        print("Breakdown of expected bytes on the network:")
        print(f"  direct                             "
              f"  {human_bytes(f['bytes_direct_total'])}")
        print(f"  multi-hop baseline (A->B + B->C)   "
              f"  {human_bytes(f['bytes_multihop_baseline_total'])}")
        print(f"  piggyback (D->C only)              "
              f"  {human_bytes(f['bytes_piggyback_forward_total'])}")
        print(f"  fallback multi-hop (no forwarder)  "
              f"  {human_bytes(f['bytes_multihop_unpiggybackable_total'])}")
        print()
        multihop_baseline = f['bytes_multihop_baseline_total']
        fallback = f['bytes_multihop_unpiggybackable_total']
        piggybackable = multihop_baseline - fallback
        frac_pig = piggybackable / multihop_baseline \
            if multihop_baseline else 0.0
        print(f"Fraction of multi-hop baseline bytes piggybackable: "
              f"{frac_pig * 100:.2f}%")
        print("=" * 72)


if __name__ == "__main__":
    main()
