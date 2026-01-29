# Visualize Expert Distribution

Generate heatmap visualizations from extracted MoE traffic matrices.

## Example: Visualize All Buckets (16 GPU)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
docker run --rm \
  -v $(pwd):/workspace \
  -v /data:/data \
  -w /workspace \
  astra-sim:viz \
  python3 oric/trace_generation/moe/viz/visualize_traffic_matrix.py \
  /data/oric/moe/traces/real_inputs/qwen57b_16gpu_20260127_232752 \
  --visualize --all-buckets
```

## Example: Visualize All Buckets (64 GPU)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
docker run --rm \
  -v $(pwd):/workspace \
  -v /data:/data \
  -w /workspace \
  astra-sim:viz \
  python3 oric/trace_generation/moe/viz/visualize_traffic_matrix.py \
  /data/oric/moe/traces/real_inputs/qwen57b_64gpu_20260127_172323 \
  --visualize --all-buckets
```

## Example: Visualize Single Bucket

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
docker run --rm \
  -v $(pwd):/workspace \
  -v /data:/data \
  -w /workspace \
  astra-sim:viz \
  python3 oric/trace_generation/moe/viz/visualize_traffic_matrix.py \
  /data/oric/moe/traces/real_inputs/qwen57b_16gpu_20260127_232752 \
  --visualize --bucket all_steps
```

## Key Parameters

| Parameter | Description |
|-----------|-------------|
| `TRACE_DIR` or `JSON_PATH` | Trace directory or path to `traffic_matrix.json` |
| `--visualize` | Visualization mode (requires matplotlib) |
| `--bucket NAME` | Which bucket: `step_1`, `steps_1_5`, `steps_1_100`, `all_steps` |
| `--all-buckets` | Generate SVGs for all buckets |
| `--grid N` | Grid size (default: num_experts for expert-to-expert) |

## Output

Creates SVG heatmaps in `<TRACE_DIR>/viz/`:
- `traffic_matrix_step_1.svg` - First step only
- `traffic_matrix_steps_1_5.svg` - First 5 steps
- `traffic_matrix_steps_1_100.svg` - First 100 steps
- `traffic_matrix_all_steps.svg` - All steps aggregated

## Notes

- Use `astra-sim:viz` docker image (has matplotlib)
- Run `extract_expert_distribution` first to create the JSON
- Matrix shows token counts: `matrix[src_rank][dst_expert]`
- Colormap: white = min value, red = max value (highlights variation)

## After Running

Provide clickable links to the generated SVG files:
- `<TRACE_DIR>/viz/traffic_matrix_step_1.svg`
- `<TRACE_DIR>/viz/traffic_matrix_steps_1_5.svg`
- `<TRACE_DIR>/viz/traffic_matrix_steps_1_100.svg`
- `<TRACE_DIR>/viz/traffic_matrix_all_steps.svg`
