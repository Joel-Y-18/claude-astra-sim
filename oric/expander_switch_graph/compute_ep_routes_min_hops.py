#!/usr/bin/env python3
"""
Generate EP routes using only routes with the MINIMUM hop count.

For each src-dst pair:
1. Find all shortest simple paths (up to top_k)
2. Group by hop count
3. Only keep routes with the minimum hop count
4. Assign equal weights to those routes

This avoids mixing 2-hop and 3-hop routes, which can cause uneven load.
"""
import argparse
import json
from collections import defaultdict
from itertools import islice
from typing import Dict

import networkx as nx


def load_expander_graph(json_path: str) -> nx.Graph:
    """Load expander graph from JSON file."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    G = nx.Graph()
    # Support both list format (adjacency[i] = neighbors of i) and dict format
    adj_key = "adjacency" if "adjacency" in data else "adjacency_list"
    adjacency = data[adj_key]
    
    if isinstance(adjacency, list):
        # List format: adjacency[i] is list of neighbors of node i
        for node_id, neighbors in enumerate(adjacency):
            G.add_node(node_id)
            for neighbor in neighbors:
                G.add_edge(node_id, neighbor)
    else:
        # Dict format: adjacency[str(i)] is list of neighbors
        for node_id, neighbors in adjacency.items():
            node = int(node_id)
            G.add_node(node)
            for neighbor in neighbors:
                G.add_edge(node, neighbor)
    
    return G


def compute_routes_min_hops(G: nx.Graph, top_k: int = 8) -> Dict:
    """
    Compute routes using only minimum-hop paths, up to top_k.
    
    For each src-dst pair:
    1. Find many paths (to ensure we get all min-hop paths)
    2. Identify the minimum hop count
    3. Take up to top_k paths with that minimum hop count
    4. Assign equal weights
    
    Args:
        G: NetworkX graph of the expander
        top_k: Maximum number of min-hop paths to use per pair
        
    Returns:
        Routes dictionary with only minimum-hop routes per pair
    """
    node_count = G.number_of_nodes()
    degree = G.degree(0) if node_count > 0 else 0
    
    routes = {}
    
    # Statistics
    total_pairs = 0
    direct_pairs = 0  # 1-hop (neighbors)
    two_hop_pairs = 0
    three_plus_hop_pairs = 0
    total_routes = 0
    hop_distribution = defaultdict(int)
    routes_per_pair_dist = defaultdict(int)
    
    # Search limit: look at more paths to ensure we find all min-hop ones
    search_limit = max(top_k * 4, 32)
    
    for src in range(node_count):
        routes[src] = {}
        neighbors = set(G.neighbors(src))
        
        for dst in range(node_count):
            if src == dst:
                continue
            
            total_pairs += 1
            
            if dst in neighbors:
                # Directly connected - single 1-hop route
                routes[src][dst] = [
                    {"path": [src, dst], "hops": 1, "weight": 1.0}
                ]
                direct_pairs += 1
                hop_distribution[1] += 1
                total_routes += 1
                routes_per_pair_dist[1] += 1
            else:
                # Find shortest simple paths (search more to find all min-hop)
                paths = list(islice(nx.shortest_simple_paths(G, src, dst), search_limit))
                
                if not paths:
                    print(f"Warning: No path from {src} to {dst}")
                    continue
                
                # Group paths by hop count
                paths_by_hops = defaultdict(list)
                for path in paths:
                    hops = len(path) - 1
                    paths_by_hops[hops].append(path)
                
                # Get minimum hop count and take up to top_k paths
                min_hops = min(paths_by_hops.keys())
                min_hop_paths = paths_by_hops[min_hops][:top_k]  # Limit to top_k
                
                # Assign equal weights to selected min-hop paths
                num_paths = len(min_hop_paths)
                weight = 1.0 / num_paths
                
                routes[src][dst] = [
                    {"path": path, "hops": min_hops, "weight": weight}
                    for path in min_hop_paths
                ]
                
                # Update statistics
                total_routes += num_paths
                hop_distribution[min_hops] += 1
                routes_per_pair_dist[num_paths] += 1
                
                if min_hops == 2:
                    two_hop_pairs += 1
                else:
                    three_plus_hop_pairs += 1
    
    # Compute average hops
    total_weighted_hops = sum(hops * count for hops, count in hop_distribution.items())
    avg_hops = total_weighted_hops / total_pairs if total_pairs > 0 else 0
    
    return {
        "routes": routes,
        "metadata": {
            "node_count": node_count,
            "degree": degree,
            "routing_strategy": "min_hops_top_k",
            "top_k": top_k,
            "statistics": {
                "total_pairs": total_pairs,
                "direct_pairs": direct_pairs,
                "two_hop_pairs": two_hop_pairs,
                "three_plus_hop_pairs": three_plus_hop_pairs,
                "total_routes": total_routes,
                "avg_routes_per_pair": total_routes / total_pairs if total_pairs > 0 else 0,
                "avg_hops": avg_hops,
                "hop_distribution": dict(hop_distribution),
                "routes_per_pair_distribution": dict(routes_per_pair_dist),
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate EP routes using only minimum-hop paths."
    )
    parser.add_argument(
        "--expander-json",
        type=str,
        required=True,
        help="Path to expander graph JSON file",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Max min-hop paths to use per pair (default: 8)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output routes JSON file",
    )
    args = parser.parse_args()
    
    print(f"Loading expander graph from {args.expander_json}...")
    G = load_expander_graph(args.expander_json)
    print(f"  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    print(f"  Degree: {G.degree(0)}")
    
    print(f"\nComputing routes (using up to top-{args.top_k} min-hop paths)...")
    result = compute_routes_min_hops(G, args.top_k)
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    
    stats = result["metadata"]["statistics"]
    print(f"\nRouting statistics:")
    print(f"  Total pairs:      {stats['total_pairs']}")
    print(f"  Direct (1-hop):   {stats['direct_pairs']} ({100*stats['direct_pairs']/stats['total_pairs']:.1f}%)")
    print(f"  2-hop pairs:      {stats['two_hop_pairs']} ({100*stats['two_hop_pairs']/stats['total_pairs']:.1f}%)")
    print(f"  3+ hop pairs:     {stats['three_plus_hop_pairs']} ({100*stats['three_plus_hop_pairs']/stats['total_pairs']:.1f}%)")
    print(f"  Total routes:     {stats['total_routes']}")
    print(f"  Avg routes/pair:  {stats['avg_routes_per_pair']:.2f}")
    print(f"  Avg hops:         {stats['avg_hops']:.2f}")
    print(f"  Hop distribution: {stats['hop_distribution']}")
    print(f"  Routes/pair dist: {stats['routes_per_pair_distribution']}")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
