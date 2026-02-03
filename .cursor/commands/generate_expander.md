# Generate Best Expander Graph

Generate multiple expander graphs, rank by spectral gap (Laplacian λ₂), and create routes for the best one.

## Usage

```
/generate_expander [nodes] [degree] [num_candidates] [output_name]
```

**Parameters:**
- `nodes`: Total number of nodes (default: 32, must be even)
- `degree`: Degree per node (default: 8, must be even, < nodes/2)
- `num_candidates`: Number of random seeds to try (default: 100)
- `output_name`: Output directory name (default: auto-generated with seed)

## Example

```
/generate_expander 32 8 100
```

This will:
1. Try 100 random seeds for 32-node, degree-8 expanders
2. Compute spectral gap (λ₂) for each valid expander
3. Select the one with highest λ₂
4. Generate the expander files and routes

## Implementation

Run this Python script in the expander_switch_graph directory:

```bash
cd /home/ori.cohen/astra-sim-pytorch/oric/expander_switch_graph && python3 << 'EOF'
import json
import numpy as np
import os
import random
from generate_expander_switch_graph import generate_expander_switch_graph

# === PARAMETERS (modify as needed) ===
NODE_COUNT = 32        # Total nodes (must be even)
DEGREE = 8             # Degree per node (must be even, < NODE_COUNT/2)
NUM_CANDIDATES = 100   # Number of seeds to try
OUTPUT_NAME = None     # None = auto-generate with seed, or specify like "my_expander"
# =====================================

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
    from collections import deque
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

# Generate random seeds to try
seeds = random.sample(range(1, 100000), NUM_CANDIDATES)
results = []

print(f"Searching for best {NODE_COUNT}-node, degree-{DEGREE} expander...")
print(f"Testing {NUM_CANDIDATES} random seeds...")
print("=" * 60)

for i, seed in enumerate(seeds):
    if (i + 1) % 20 == 0:
        print(f"  Progress: {i + 1}/{NUM_CANDIDATES} seeds tested, {len(results)} valid")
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
    exit(1)

# Sort by connected graph spectral gap (primary metric)
results_sorted = sorted(results, key=lambda x: x['gap_connected'], reverse=True)

print(f"\nFound {len(results)} valid expanders out of {NUM_CANDIDATES} seeds")
print("\nTOP 5 by Spectral Gap (λ₂):")
print("=" * 60)
for i, r in enumerate(results_sorted[:5]):
    print(f"  #{i+1}: Seed {r['seed']:5d} | Connected λ₂={r['gap_connected']:.4f} | "
          f"Split A={r['gap_split_a']:.3f}, B={r['gap_split_b']:.3f} | Diam={r['diameter']}")

# Select the best one
best = results_sorted[0]
best_seed = best['seed']
best_result = best['result']

print(f"\n*** SELECTED: Seed {best_seed} with λ₂={best['gap_connected']:.4f} ***")

# Determine output directory name
if OUTPUT_NAME:
    output_dir = OUTPUT_NAME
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

print(f"\nSaved expander to {output_dir}/")
print(f"  {os.path.basename(connected_file)}")
print(f"  {os.path.basename(group_a_file)}")
print(f"  {os.path.basename(group_b_file)}")

# Now compute routes using min-hops strategy
print(f"\nComputing min-hop routes...")

from compute_ep_routes_min_hops import load_expander_graph, compute_routes_min_hops

G = load_expander_graph(group_a_file)
routes_result = compute_routes_min_hops(G, top_k=8)

routes_file = os.path.join(output_dir, f"routes_{half_n}n_{d}d_min_hops_seed{best_seed}.json")
with open(routes_file, "w") as f:
    json.dump(routes_result, f, indent=2)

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
EOF
```

## Output Files

The command creates a directory with:
- `connected_Nn_Dd.json` - Full connected graph (N nodes)
- `split_group_a_Mn_Dd.json` - Split group A (M=N/2 nodes)
- `split_group_b_Mn_Dd.json` - Split group B (M=N/2 nodes)
- `routes_Mn_Dd_min_hops_seedX.json` - Pre-computed min-hop routes

## Notes

- Higher spectral gap (λ₂) = better expansion properties
- Ramanujan bound for degree d: λ₂ ≥ d - 2√(d-1)
- For d=8: Ramanujan bound ≈ 2.71
- Good expanders typically have λ₂ > 3.5 for 32 nodes, d=8

## Quick Test (fewer candidates)

For quick testing, reduce NUM_CANDIDATES to 20:

```bash
cd /home/ori.cohen/astra-sim-pytorch/oric/expander_switch_graph && python3 << 'EOF'
# ... same script but with NUM_CANDIDATES = 20 ...
EOF
```
