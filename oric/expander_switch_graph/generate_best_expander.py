#!/usr/bin/env python3
"""
Generate the best expander graph by testing many random seeds.

Ranks expanders by spectral gap (λ₂) and creates routes for the best one.
"""
import argparse
import json
import numpy as np
import os
import random
from collections import deque

from generate_expander_switch_graph import generate_expander_switch_graph


def compute_spectral_gap(adjacency):
    """Compute spectral gap (λ₂) of a graph."""
    n = len(adjacency)
    A = np.zeros((n, n))
    for i, neighbors in enumerate(adjacency):
        for j in neighbors:
            A[i, j] = 1
    D = np.diag(A.sum(axis=1))
    L = D - A
    eigenvalues = np.linalg.eigvalsh(L)
    return np.sort(eigenvalues)[1]


def compute_diameter(adjacency):
    """Compute graph diameter using BFS."""
    n = len(adjacency)
    max_dist = 0
    for start in range(n):
        dist = [-1] * n
        dist[start] = 0
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for neighbor in adjacency[node]:
                if dist[neighbor] == -1:
                    dist[neighbor] = dist[node] + 1
                    max_dist = max(max_dist, dist[neighbor])
                    queue.append(neighbor)
    return max_dist


def main():
    parser = argparse.ArgumentParser(
        description="Generate best expander by testing many seeds."
    )
    parser.add_argument(
        "--node-count", "-n",
        type=int,
        default=32,
        help="Total number of nodes (must be even, default: 32)",
    )
    parser.add_argument(
        "--degree", "-d",
        type=int,
        default=8,
        help="Degree per node (must be even, < node_count/2, default: 8)",
    )
    parser.add_argument(
        "--num-candidates", "-c",
        type=int,
        default=100,
        help="Number of random seeds to try (default: 100)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default=None,
        help="Output directory (default: auto-generated with seed)",
    )
    parser.add_argument(
        "--top-k-routes",
        type=int,
        default=8,
        help="Max min-hop paths per pair for routes (default: 8)",
    )
    parser.add_argument(
        "--seed-range-start",
        type=int,
        default=1,
        help="Start of seed range to sample from (default: 1)",
    )
    parser.add_argument(
        "--seed-range-end",
        type=int,
        default=100000,
        help="End of seed range to sample from (default: 100000)",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output",
    )
    args = parser.parse_args()

    NODE_COUNT = args.node_count
    DEGREE = args.degree
    NUM_CANDIDATES = args.num_candidates

    # Generate random seeds to try
    seeds = random.sample(range(args.seed_range_start, args.seed_range_end), 
                          min(NUM_CANDIDATES, args.seed_range_end - args.seed_range_start))
    results = []

    if not args.quiet:
        print(f"Searching for best {NODE_COUNT}-node, degree-{DEGREE} expander...")
        print(f"Testing {len(seeds)} random seeds...")
        print("=" * 60)

    for i, seed in enumerate(seeds):
        if not args.quiet and (i + 1) % 20 == 0:
            print(f"  Progress: {i + 1}/{len(seeds)} seeds tested, {len(results)} valid")
        try:
            result = generate_expander_switch_graph(
                node_count=NODE_COUNT,
                degree=DEGREE,
                seed=seed
            )
            
            gap_connected = compute_spectral_gap(result['connected_graph_adjacency'])
            
            # Also compute split group gaps
            split_a_adj = result['split_graph_adjacency'][:NODE_COUNT//2]
            split_b_adj_raw = result['split_graph_adjacency'][NODE_COUNT//2:]
            split_b_adj = [[n - NODE_COUNT//2 for n in neighbors] for neighbors in split_b_adj_raw]
            gap_split_a = compute_spectral_gap(split_a_adj)
            gap_split_b = compute_spectral_gap(split_b_adj)
            
            diam = compute_diameter(result['connected_graph_adjacency'])
            
            results.append({
                'seed': seed,
                'gap_connected': gap_connected,
                'gap_split_a': gap_split_a,
                'gap_split_b': gap_split_b,
                'min_split_gap': min(gap_split_a, gap_split_b),
                'diameter': diam,
                'result': result
            })
        except RuntimeError:
            pass

    if not results:
        print("ERROR: No valid expanders found!")
        return 1

    # Sort by connected graph spectral gap (primary metric)
    results_sorted = sorted(results, key=lambda x: x['gap_connected'], reverse=True)

    if not args.quiet:
        print(f"\nFound {len(results)} valid expanders out of {len(seeds)} seeds")
        print("\nTOP 5 by Spectral Gap (λ₂):")
        print("=" * 60)
        for i, r in enumerate(results_sorted[:5]):
            print(f"  #{i+1}: Seed {r['seed']:5d} | Connected λ₂={r['gap_connected']:.4f} | "
                  f"Split A={r['gap_split_a']:.3f}, B={r['gap_split_b']:.3f} | Diam={r['diameter']}")

    # Select the best one
    best = results_sorted[0]
    best_seed = best['seed']
    best_result = best['result']

    if not args.quiet:
        print(f"\n*** SELECTED: Seed {best_seed} with λ₂={best['gap_connected']:.4f} ***")

    # Determine output directory name
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = f"expander_{NODE_COUNT}n_{DEGREE}d_seed{best_seed}"

    os.makedirs(output_dir, exist_ok=True)

    # Save expander files
    n = best_result['node_count']
    d = best_result['degree']
    half_n = best_result['group_size']

    # Connected graph
    connected_file = os.path.join(output_dir, f"connected_{n}n_{d}d.json")
    with open(connected_file, "w") as f:
        json.dump({
            "node_count": n,
            "degree": d,
            "adjacency": best_result["connected_graph_adjacency"],
            "description": f"Connected expander: {n} nodes, degree {d}",
            "seed": best_seed,
            "spectral_gap": best['gap_connected'],
        }, f, indent=2)

    # Split Group A
    group_a_file = os.path.join(output_dir, f"split_group_a_{half_n}n_{d}d.json")
    with open(group_a_file, "w") as f:
        json.dump({
            "node_count": half_n,
            "degree": d,
            "adjacency": best_result["split_graph_adjacency"][:half_n],
            "description": f"Split Group A: {half_n} nodes, degree {d}",
            "seed": best_seed,
            "spectral_gap": best['gap_split_a'],
        }, f, indent=2)

    # Split Group B (renumbered)
    group_b_adj = [[neighbor - half_n for neighbor in neighbors] 
                   for neighbors in best_result["split_graph_adjacency"][half_n:]]
    group_b_file = os.path.join(output_dir, f"split_group_b_{half_n}n_{d}d.json")
    with open(group_b_file, "w") as f:
        json.dump({
            "node_count": half_n,
            "degree": d,
            "adjacency": group_b_adj,
            "description": f"Split Group B: {half_n} nodes, degree {d}",
            "seed": best_seed,
            "spectral_gap": best['gap_split_b'],
        }, f, indent=2)

    if not args.quiet:
        print(f"\nSaved expander to {output_dir}/")
        print(f"  {os.path.basename(connected_file)}")
        print(f"  {os.path.basename(group_a_file)}")
        print(f"  {os.path.basename(group_b_file)}")

    # Now compute routes using min-hops strategy
    if not args.quiet:
        print(f"\nComputing min-hop routes...")

    from compute_ep_routes_min_hops import load_expander_graph, compute_routes_min_hops

    G = load_expander_graph(group_a_file)
    routes_result = compute_routes_min_hops(G, top_k=args.top_k_routes)

    routes_file = os.path.join(output_dir, f"routes_{half_n}n_{d}d_min_hops_seed{best_seed}.json")
    with open(routes_file, "w") as f:
        json.dump(routes_result, f, indent=2)

    if not args.quiet:
        stats = routes_result["metadata"]["statistics"]
        print(f"\nRouting statistics:")
        print(f"  Total pairs:      {stats['total_pairs']}")
        print(f"  Direct (1-hop):   {stats['direct_pairs']} ({100*stats['direct_pairs']/stats['total_pairs']:.1f}%)")
        print(f"  2-hop pairs:      {stats['two_hop_pairs']} ({100*stats['two_hop_pairs']/stats['total_pairs']:.1f}%)")
        print(f"  Avg routes/pair:  {stats['avg_routes_per_pair']:.2f}")
        print(f"  Avg hops:         {stats['avg_hops']:.2f}")

        print(f"\nSaved routes to {routes_file}")
        print("\n" + "=" * 60)
        print(f"DONE! Best expander saved to: {output_dir}/")
        print(f"  Spectral gap (λ₂): {best['gap_connected']:.4f}")
        print(f"  Ramanujan bound:   {DEGREE - 2*np.sqrt(DEGREE-1):.4f}")
        print("=" * 60)

    return 0


if __name__ == "__main__":
    exit(main())
