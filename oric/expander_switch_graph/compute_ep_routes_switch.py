#!/usr/bin/env python3
"""
Generate EP routes file that models a SWITCH topology.

All 16 EP nodes connect to a central switch (node 16).
Every route is: src -> switch(16) -> dst (exactly 2 hops).

This models contention on the src->switch and switch->dst links.
"""
import argparse
import json


def generate_switch_routes(num_nodes: int = 16) -> dict:
    """Generate routes for a star/switch topology.
    
    All nodes connect to a central switch node.
    Route from src to dst: src -> switch -> dst
    
    Args:
        num_nodes: Number of EP nodes (default 16)
        
    Returns:
        Routes dictionary compatible with EpExpanderTopology
    """
    switch_id = num_nodes  # Switch is node 16 for 16 EP nodes
    
    routes = {}
    for src in range(num_nodes):
        routes[src] = {}
        for dst in range(num_nodes):
            if src == dst:
                continue
            # All routes go through the central switch
            routes[src][dst] = [
                {
                    "path": [src, switch_id, dst],
                    "hops": 2,
                    "weight": 1.0,
                }
            ]
    
    return {
        "routes": routes,
        "metadata": {
            "node_count": num_nodes + 1,  # Include switch node for link creation
            "degree": num_nodes,  # Switch connects to all EP nodes
            "topology": "switch",
            "switch_node_id": switch_id,
            "ep_nodes": num_nodes,  # Number of EP nodes (for permutation, excludes switch)
            "all_routes_2_hops": True,
        }
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate switch topology EP routes."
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
    
    print(f"Generating switch topology routes for {args.num_nodes} EP nodes...")
    result = generate_switch_routes(args.num_nodes)
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    
    meta = result["metadata"]
    print(f"\nSwitch topology routes:")
    print(f"  EP nodes:     {meta['ep_nodes']}")
    print(f"  Switch node:  {meta['switch_node_id']}")
    print(f"  Total nodes:  {meta['node_count']}")
    print(f"  All routes:   2 hops (src -> switch -> dst)")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
