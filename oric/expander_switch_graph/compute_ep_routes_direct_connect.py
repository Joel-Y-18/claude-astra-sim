#!/usr/bin/env python3
"""
Generate EP routes file that models a DIRECT CONNECT (fully connected) topology.

All 16 EP nodes are directly connected to each other.
Every route is: src -> dst (exactly 1 hop, direct link).

This models the ideal case where every GPU can send directly to any other GPU
without going through intermediate nodes.
"""
import argparse
import json


def generate_direct_connect_routes(num_nodes: int = 16) -> dict:
    """Generate routes for a fully-connected/direct-connect topology.
    
    All nodes have direct links to all other nodes.
    Route from src to dst: src -> dst (1 hop)
    
    Args:
        num_nodes: Number of EP nodes (default 16)
        
    Returns:
        Routes dictionary compatible with EpExpanderTopology
    """
    routes = {}
    for src in range(num_nodes):
        routes[src] = {}
        for dst in range(num_nodes):
            if src == dst:
                continue
            # Direct connection - single hop from src to dst
            routes[src][dst] = [
                {
                    "path": [src, dst],
                    "hops": 1,
                    "weight": 1.0,
                }
            ]
    
    return {
        "routes": routes,
        "metadata": {
            "node_count": num_nodes,
            "degree": num_nodes - 1,  # Each node connects to all others
            "topology": "direct_connect",
            "ep_nodes": num_nodes,
            "all_routes_1_hop": True,
            "description": "Fully connected - every node has direct link to every other node",
        }
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate direct connect (fully connected) topology EP routes."
    )
    parser.add_argument(
        "--num-nodes",
        type=int,
        default=16,
        help="Number of EP nodes (default: 16)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output routes JSON file",
    )
    args = parser.parse_args()
    
    print(f"Generating direct connect topology routes for {args.num_nodes} EP nodes...")
    result = generate_direct_connect_routes(args.num_nodes)
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    
    meta = result["metadata"]
    print(f"\nDirect connect topology routes:")
    print(f"  EP nodes:     {meta['ep_nodes']}")
    print(f"  Degree:       {meta['degree']} (fully connected)")
    print(f"  Total nodes:  {meta['node_count']}")
    print(f"  All routes:   1 hop (src -> dst direct)")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
