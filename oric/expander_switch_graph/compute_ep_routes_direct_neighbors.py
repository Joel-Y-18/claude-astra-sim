#!/usr/bin/env python3
"""
Compute EP routing table from expander topology.
For directly connected nodes, use ONLY the direct 1-hop route.
For non-neighbors, use top-k multi-hop routes with weighted load balancing.

This reduces contention by ensuring direct links are used when available,
rather than spreading traffic across longer alternative paths.

Usage:
    python compute_ep_routes_direct_neighbors.py \
        --expander expander.json \
        --output routes.json \
        --top-k 8
"""
import argparse
import json
import networkx as nx
from typing import Dict, List
from itertools import islice


def load_expander(filepath: str) -> nx.Graph:
    """Load expander topology from JSON file."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    if "adjacency" in data:
        adjacency = data["adjacency"]
    elif "split_graph_adjacency" in data:
        adjacency = data["split_graph_adjacency"]
    else:
        raise ValueError(f"No adjacency list found in {filepath}")
    
    G = nx.Graph()
    for node, neighbors in enumerate(adjacency):
        for neighbor in neighbors:
            G.add_edge(node, neighbor)
    
    return G


def compute_routes_direct_neighbors(G: nx.Graph, top_k: int = 8) -> Dict:
    """Compute routes with direct-only for neighbors.
    
    For directly connected nodes: single direct route (weight=1.0)
    For non-neighbors: top-k paths with inverse-hop weighting
    
    Args:
        G: NetworkX Graph
        top_k: Number of shortest paths for non-neighbor pairs
        
    Returns:
        Dictionary with routes and metadata
    """
    node_count = G.number_of_nodes()
    degree = G.degree(0) if node_count > 0 else 0
    
    routes = {}
    direct_only_count = 0
    multi_path_count = 0
    total_hops_weighted = 0
    total_pairs = 0
    
    for src in range(node_count):
        routes[src] = {}
        neighbors = set(G.neighbors(src))
        
        for dst in range(node_count):
            if src == dst:
                continue
            
            total_pairs += 1
            
            if dst in neighbors:
                # Directly connected - use ONLY the direct link
                routes[src][dst] = [
                    {
                        "path": [src, dst],
                        "hops": 1,
                        "weight": 1.0,
                    }
                ]
                direct_only_count += 1
                total_hops_weighted += 1.0
            else:
                # Not directly connected - use top-k paths with weighting
                paths = list(islice(nx.shortest_simple_paths(G, src, dst), top_k))
                
                # Compute weights: inversely proportional to hop count
                hop_counts = [len(p) - 1 for p in paths]
                raw_weights = [1.0 / h for h in hop_counts]
                total_weight = sum(raw_weights)
                normalized_weights = [w / total_weight for w in raw_weights]
                
                routes[src][dst] = [
                    {
                        "path": path,
                        "hops": hops,
                        "weight": round(weight, 4),
                    }
                    for path, hops, weight in zip(paths, hop_counts, normalized_weights)
                ]
                multi_path_count += 1
                
                # Weighted average hops for this pair
                avg_hops = sum(h * w for h, w in zip(hop_counts, normalized_weights))
                total_hops_weighted += avg_hops
    
    avg_weighted_hops = total_hops_weighted / total_pairs if total_pairs > 0 else 0
    
    return {
        "routes": routes,
        "metadata": {
            "node_count": node_count,
            "degree": degree,
            "direct_only_routes": direct_only_count,
            "multi_path_routes": multi_path_count,
            "top_k": top_k,
            "avg_weighted_hops": round(avg_weighted_hops, 3),
            "strategy": "direct_only_for_neighbors",
            "weight_formula": "1/hops, normalized per pair (multi-hop only)",
        }
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compute EP routes with direct-only for neighbors."
    )
    parser.add_argument(
        "--expander",
        type=str,
        required=True,
        help="Path to expander JSON file",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output routing table JSON file",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of shortest paths for non-neighbors (default: 8)",
    )
    args = parser.parse_args()
    
    print(f"Loading expander from {args.expander}...")
    G = load_expander(args.expander)
    
    print(f"Computing routes (direct-only for neighbors, top-{args.top_k} for non-neighbors)...")
    result = compute_routes_direct_neighbors(G, top_k=args.top_k)
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    
    meta = result["metadata"]
    total_pairs = meta['node_count'] * (meta['node_count'] - 1)
    
    print(f"\nRouting table for {meta['node_count']} nodes, degree {meta['degree']}:")
    print(f"  Direct-only routes:  {meta['direct_only_routes']:4d} ({100*meta['direct_only_routes']/total_pairs:.1f}%)")
    print(f"  Multi-path routes:   {meta['multi_path_routes']:4d} ({100*meta['multi_path_routes']/total_pairs:.1f}%)")
    print(f"  Avg weighted hops:   {meta['avg_weighted_hops']:.3f}")
    print(f"  Top-k for non-nbrs:  {meta['top_k']}")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
