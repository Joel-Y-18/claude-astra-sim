# Expander Switch Graph Generator

This directory contains tools to generate **switchable expander graphs** and compute routing tables for EP (Expert Parallel) communication in MoE workloads.

## Current Configuration

**Currently used**: `routes_16n_8d_min_hops.json`

This routing file uses the **minimum hop** strategy, which finds all shortest paths between each source-destination pair and distributes traffic across them with equal weights.

---

## Route Files

Located in `expander_32n_8d/`:

| File | Strategy | Description |
|------|----------|-------------|
| **`routes_16n_8d_min_hops.json`** | Min Hops (Current) | Uses all shortest paths between each pair, equal weights. Best for load balancing. |
| `routes_16n_8d_direct_neighbors.json` | Direct Only | Only routes to direct neighbors (1-hop). Multi-hop destinations have no routes. |
| `routes_16n_8d_single_shortest.json` | Single Shortest | Picks one shortest path per pair. Simple but may cause hotspots. |
| `routes_16n_8d_top3.json` | Top 3 Paths | Uses up to 3 shortest paths per pair. |
| `routes_16n_8d_top8.json` | Top 8 Paths | Uses up to 8 shortest paths per pair. |
| `routes_16n_switch.json` | Switch Topology | All-to-all via central switch (2 hops). For comparison baseline. |

## Route Generation Scripts

| Script | Description |
|--------|-------------|
| `compute_ep_routes_min_hops.py` | Computes min-hop routes with all shortest paths |
| `compute_ep_routes_direct_neighbors.py` | Computes direct neighbor routes only |
| `compute_ep_routes_switch.py` | Generates switch-based routing (all traffic through central switch) |

## Route File Format

```json
{
  "metadata": {
    "node_count": 16,
    "degree": 8,
    "ep_nodes": 16
  },
  "routes": {
    "0": {
      "1": [{"path": [0, 1], "hops": 1, "weight": 1.0}],
      "5": [
        {"path": [0, 3, 5], "hops": 2, "weight": 0.5},
        {"path": [0, 7, 5], "hops": 2, "weight": 0.5}
      ]
    }
  }
}
```

- `path`: List of node IDs from source to destination
- `hops`: Number of hops (path length - 1)
- `weight`: Traffic fraction for this route (weights sum to 1.0 per src-dst pair)

---

## Graph Generator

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

---

## Simulation Usage

To run simulation with expander routing:

```bash
./AstraSim_Analytical_Congestion_Aware \
    --ep-bandwidth=12.5 \
    --ep-routes-file=oric/expander_switch_graph/expander_32n_8d/routes_16n_8d_min_hops.json \
    ...
```

The simulator will:
1. Load routes from the JSON file
2. Create isolated EP topology per PP stage (12.5 GB/s per link)
3. Route EP traffic through multi-hop paths as specified
4. Apply per-layer permutation to randomize virtual-to-physical node mapping
