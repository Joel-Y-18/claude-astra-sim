# Extract Expert Distribution from MoE Traces

Extract token-to-expert traffic matrices from MoE profiling traces (.pt files).

## Example: 16 GPU / 16 Experts

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
docker run --rm \
  -v $(pwd):/workspace \
  -v /data:/data \
  -w /workspace \
  registry.gitlab.com/ori9000/my-astra-sim/megatron-trace:v3 \
  python3 oric/trace_generation/moe/viz/visualize_traffic_matrix.py \
  /data/oric/moe/traces/real_inputs/qwen57b_16gpu_20260127_232752 --extract
```

## Example: 64 GPU / 64 Experts

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
docker run --rm \
  -v $(pwd):/workspace \
  -v /data:/data \
  -w /workspace \
  registry.gitlab.com/ori9000/my-astra-sim/megatron-trace:v3 \
  python3 oric/trace_generation/moe/viz/visualize_traffic_matrix.py \
  /data/oric/moe/traces/real_inputs/qwen57b_64gpu_20260127_172323 --extract
```

## Key Parameters

| Parameter | Description |
|-----------|-------------|
| `TRACE_DIR` | Directory containing `traffic/traffic_rank*.pt` files |
| `--extract` | Extract mode (requires torch) |

## Output

Creates `<TRACE_DIR>/viz/traffic_matrix.json`:

```python
import json
import numpy as np

with open("traffic_matrix.json") as f:
    data = json.load(f)

# matrix[src_rank][dst_expert] = token_count
matrix = np.array(data["traffic_matrices"]["all_steps"])
```

## Notes

- Use `megatron-trace:v3` docker image (has torch)
- Input: `traffic/traffic_rank*.pt` files from MoE profiling
- Output: JSON with traffic matrices for different step aggregations

## After Running

Provide clickable links to the generated files:
- `<TRACE_DIR>/viz/traffic_matrix.json`
