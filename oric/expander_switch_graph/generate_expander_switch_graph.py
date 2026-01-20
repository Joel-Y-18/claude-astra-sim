#!/usr/bin/env python3
"""
Expander switch graph generator using networkx.

Creates a graph with n nodes and degree d that can operate in two configurations:
- Connected: single graph spanning all n nodes
- Split: two separate graphs, each spanning n/2 nodes

The reconfiguration is achieved via 2x2 optical switches.
"""
import argparse
import json
import random
import networkx as nx


def generate_expander_switch_graph(
    node_count: int,
    degree: int,
    seed: int,
    max_attempts: int = 1000,
) -> dict:
    """
    Generate a switchable expander graph.

    Args:
        node_count: Total number of nodes (must be even)
        degree: Degree per node (must be even, less than node_count/2)
        seed: Random seed for reproducibility
        max_attempts: Maximum retry attempts for graph generation

    Returns:
        Dictionary containing graph configuration and adjacency lists
    """
    if node_count % 2 != 0:
        raise ValueError("node_count must be even")
    if degree % 2 != 0:
        raise ValueError("degree must be even")
    if degree >= node_count // 2:
        raise ValueError("degree must be less than node_count / 2")

    group_size = node_count // 2
    random_generator = random.Random(seed)

    for attempt in range(max_attempts):
        attempt_seed = seed + attempt

        # Generate connected regular graphs for each group (used in split configuration)
        graph_group_a = nx.random_regular_graph(degree, group_size, seed=attempt_seed)
        graph_group_b = nx.random_regular_graph(degree, group_size, seed=attempt_seed + 1)

        if not nx.is_connected(graph_group_a) or not nx.is_connected(graph_group_b):
            continue

        # Relabel group B nodes to [group_size, node_count)
        graph_group_b = nx.relabel_nodes(
            graph_group_b,
            {node: node + group_size for node in range(group_size)}
        )

        # Get all edges for each group
        edges_group_a = list(graph_group_a.edges())
        edges_group_b = list(graph_group_b.edges())

        # Calculate how many edges become switchable vs fixed
        # In connected mode: fixed edges stay internal, switchable edges become cross-group
        switchable_degree = degree // 2
        switchable_edge_count_per_group = (switchable_degree * group_size) // 2

        if switchable_edge_count_per_group > len(edges_group_a):
            continue
        if switchable_edge_count_per_group > len(edges_group_b):
            continue

        random_generator.shuffle(edges_group_a)
        random_generator.shuffle(edges_group_b)

        switchable_edges_group_a = edges_group_a[:switchable_edge_count_per_group]
        switchable_edges_group_b = edges_group_b[:switchable_edge_count_per_group]
        fixed_edges_group_a = edges_group_a[switchable_edge_count_per_group:]
        fixed_edges_group_b = edges_group_b[switchable_edge_count_per_group:]

        # Pair switchable edges to form 2x2 switches
        # Connected config: node_a1 <-> node_b1, node_a2 <-> node_b2 (cross-group edges)
        # Split config: node_a1 <-> node_a2, node_b1 <-> node_b2 (internal edges)
        switches = []
        cross_group_edges = set()
        pairing_successful = True

        for switch_index, (edge_a, edge_b) in enumerate(
            zip(switchable_edges_group_a, switchable_edges_group_b)
        ):
            node_a1, node_a2 = edge_a
            node_b1, node_b2 = edge_b

            # Randomly swap to avoid bias
            if random_generator.random() < 0.5:
                node_b1, node_b2 = node_b2, node_b1

            cross_edge_1 = (node_a1, node_b1)
            cross_edge_2 = (node_a2, node_b2)

            # Check for conflicts
            if cross_edge_1 in cross_group_edges or cross_edge_2 in cross_group_edges:
                pairing_successful = False
                break
            if cross_edge_1 == cross_edge_2:
                pairing_successful = False
                break

            cross_group_edges.add(cross_edge_1)
            cross_group_edges.add(cross_edge_2)
            switches.append({
                "switch_id": switch_index,
                "group_a_node_1": node_a1,
                "group_a_node_2": node_a2,
                "group_b_node_1": node_b1,
                "group_b_node_2": node_b2,
            })

        if not pairing_successful:
            continue

        # Build connected graph: fixed internal edges + cross-group edges
        connected_graph_edges = (
            fixed_edges_group_a +
            fixed_edges_group_b +
            list(cross_group_edges)
        )
        connected_graph = nx.Graph(connected_graph_edges)
        connected_graph.add_nodes_from(range(node_count))

        if not nx.is_connected(connected_graph):
            continue

        # Build split graph: all internal edges (fixed + switchable)
        split_graph_edges = edges_group_a + edges_group_b
        split_graph = nx.Graph(split_graph_edges)

        # Verify degrees are correct in both configurations
        connected_degrees_valid = all(
            connected_graph.degree(node) == degree
            for node in range(node_count)
        )
        split_degrees_valid = all(
            split_graph.degree(node) == degree
            for node in range(node_count)
        )

        if not connected_degrees_valid or not split_degrees_valid:
            continue

        # Build output
        group_a_nodes = list(range(group_size))
        group_b_nodes = list(range(group_size, node_count))

        return {
            "node_count": node_count,
            "degree": degree,
            "group_size": group_size,
            "groups": {
                "A": group_a_nodes,
                "B": group_b_nodes,
            },
            "switch_count": len(switches),
            "switches": switches,
            "connected_graph_adjacency": [
                sorted(connected_graph.neighbors(node))
                for node in range(node_count)
            ],
            "split_graph_adjacency": [
                sorted(split_graph.neighbors(node))
                for node in range(node_count)
            ],
        }

    raise RuntimeError(
        f"Failed to generate valid graph after {max_attempts} attempts. "
        f"Try a different seed."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate expander graph with 2x2 switch reconfiguration."
    )
    parser.add_argument(
        "--node-count",
        type=int,
        required=True,
        help="Total number of nodes (must be even)",
    )
    parser.add_argument(
        "--degree",
        type=int,
        required=True,
        help="Degree per node (must be even, less than node_count/2)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSON file path",
    )
    args = parser.parse_args()

    result = generate_expander_switch_graph(
        node_count=args.node_count,
        degree=args.degree,
        seed=args.seed,
    )

    with open(args.output, "w", encoding="utf-8") as output_file:
        json.dump(result, output_file, indent=2)

    print(f"Generated graph with {result['node_count']} nodes, "
          f"degree {result['degree']}, {result['switch_count']} switches")


if __name__ == "__main__":
    main()
