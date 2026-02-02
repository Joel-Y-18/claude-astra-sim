#!/usr/bin/env python3
"""
Compute EP routing table from expander topology.

Takes an expander graph JSON and computes shortest-path routes for all GPU pairs.
Outputs a routing table that MLSynth can consume directly.

Usage:
    # Single best route per pair:
    python compute_ep_routes.py --expander expander.json --output routes.json

    # Top-k routes per pair:
    python compute_ep_routes.py --expander expander.json --output routes.json --top-k 3
"""
import argparse
import json
import networkx as nx
from typing import Dict, List
from itertools import islice


def load_expander(filepath: str) -> nx.Graph:
    """Load expander topology from JSON file.
    
    Supports two formats:
    1. Simple: {"adjacency": [[neighbors], ...]}
    2. Split graph: {"split_graph_adjacency": [[neighbors], ...]}
    
    Args:
        filepath: Path to expander JSON file
        
    Returns:
        NetworkX Graph
    """
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    # Try different adjacency keys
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


def compute_routes(G: nx.Graph, top_k: int = 1) -> Dict:
    """Compute all-pairs routes with bandwidth weights.
    
    Each route gets a weight inversely proportional to its hop count,
    then normalized so weights sum to 1 for each src-dst pair.
    
    Weight formula: w_i = (1/hops_i) / sum(1/hops_j for all j)
    
    This reflects that a k-hop path uses k times the network resources.
    
    Args:
        G: NetworkX Graph
        top_k: Number of shortest paths to compute per pair (default: 1)
        
    Returns:
        Dictionary with routes and metadata
    """
    node_count = G.number_of_nodes()
    degree = G.degree(0) if node_count > 0 else 0
    
    routes = {}
    direct_count = 0
    multi_hop_count = 0
    max_hops = 0
    
    for src in range(node_count):
        routes[src] = {}
        for dst in range(node_count):
            if src == dst:
                continue
            
            if top_k == 1:
                # Single shortest path
                path = nx.shortest_path(G, src, dst)
                hops = len(path) - 1
                routes[src][dst] = {
                    "path": path,
                    "hops": hops,
                    "weight": 1.0,  # Single path gets all traffic
                }
            else:
                # Top-k shortest simple paths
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
                hops = hop_counts[0]  # Use first (shortest) for stats
            
            max_hops = max(max_hops, hops)
            
            if hops == 1:
                direct_count += 1
            else:
                multi_hop_count += 1
    
    return {
        "routes": routes,
        "metadata": {
            "node_count": node_count,
            "degree": degree,
            "direct_routes": direct_count,
            "multi_hop_routes": multi_hop_count,
            "max_hops": max_hops,
            "top_k": top_k,
            "weight_formula": "1/hops, normalized per pair",
        }
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compute EP routing table from expander topology."
    )
    parser.add_argument(
        "--expander",
        type=str,
        required=True,
        help="Path to expander JSON file (from generate_expander_switch_graph.py)",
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
        default=1,
        help="Number of shortest paths per pair (default: 1)",
    )
    args = parser.parse_args()
    
    print(f"Loading expander from {args.expander}...")
    G = load_expander(args.expander)
    
    print(f"Computing top-{args.top_k} routes...")
    result = compute_routes(G, top_k=args.top_k)
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    
    meta = result["metadata"]
    total_pairs = meta['node_count'] * (meta['node_count'] - 1)
    print(f"\nRouting table for {meta['node_count']} nodes, degree {meta['degree']}:")
    print(f"  Direct routes:    {meta['direct_routes']:4d} ({100*meta['direct_routes']/total_pairs:.1f}%)")
    print(f"  Multi-hop routes: {meta['multi_hop_routes']:4d} ({100*meta['multi_hop_routes']/total_pairs:.1f}%)")
    print(f"  Max hops:         {meta['max_hops']}")
    print(f"  Routes per pair:  {meta['top_k']}")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
