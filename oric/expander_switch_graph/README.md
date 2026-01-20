# Expander Switch Graph Generator

This script generates a **switchable expander graph** with `node_count` nodes and degree `degree`.
The nodes are split into two groups (A and B) of size `node_count / 2`.

The graph operates in two configurations:

1.  **Connected Graph**: A single connected graph spanning all nodes. It has exactly `degree * node_count / 4` cross-group edges (connecting A <-> B) and `degree * node_count / 4` fixed internal edges.
2.  **Split Graph**: Two separate connected graphs, one for group A and one for group B. All edges are internal.

The reconfiguration is achieved using **2x2 optical switches**. Each switch takes two edges from the split configuration (one in A, one in B) and "crosses" them to connect A and B in the connected configuration.

## Dependencies

- Python 3
- `networkx` (`pip install networkx`)

## Usage

```bash
python3 oric/expander_switch_graph/generate_expander_switch_graph.py \
  --node-count 64 \
  --degree 8 \
  --seed 1 \
  --output /tmp/expander_switch_64_8.json
```

## Output (JSON)

- `node_count`: Total nodes.
- `degree`: Degree per node.
- `groups`: Node lists for group A and group B.
- `switches`: List of 2x2 switches. Each entry contains:
    - `switch_id`: Unique ID.
    - `group_a_node_1`, `group_a_node_2`: The two nodes in group A connected to this switch.
    - `group_b_node_1`, `group_b_node_2`: The two nodes in group B connected to this switch.
- `connected_graph_adjacency`: Adjacency list (neighbors per node) for the connected configuration.
- `split_graph_adjacency`: Adjacency list (neighbors per node) for the split configuration.

## Connectivity

The generator guarantees:
- **Connected Graph**: The full graph is connected.
- **Split Graph**: Group A is connected, and Group B is connected (no islands within groups).
- **Regularity**: Every node has exactly `degree` neighbors in both configurations.
