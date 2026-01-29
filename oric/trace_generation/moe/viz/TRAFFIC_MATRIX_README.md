# Traffic Matrix Data

## Quick Start

```python
import json
import numpy as np

with open("traffic_matrix_per_iteration.json") as f:
    data = json.load(f)

# Get iteration 1 matrix (64 ranks x 64 experts)
matrix = np.array(data["traffic_matrices"]["iteration_1"])

# matrix[src_rank][dst_expert] = token count
print(f"Tokens from rank 0 to expert 5: {matrix[0, 5]}")
print(f"Total tokens to expert 5: {matrix[:, 5].sum()}")
```

## Structure

```
{
  "num_ranks": 64,
  "num_experts": 64,
  "traffic_matrices": {
    "iteration_1": [[...], ...],  # 64x64 matrix
    "iteration_2": [[...], ...],
    "iteration_3": [[...], ...]
  }
}
```

## Common Operations

```python
# Per-expert load (column sums)
expert_load = matrix.sum(axis=0)  # [64] tokens received by each expert

# Per-rank traffic (row sums)
rank_traffic = matrix.sum(axis=1)  # [64] tokens sent by each rank

# Load imbalance
print(f"Max/Min expert load: {expert_load.max() / expert_load.min():.2f}x")

# Normalize to distribution (rows sum to 1)
dist = matrix / matrix.sum(axis=1, keepdims=True)
```
