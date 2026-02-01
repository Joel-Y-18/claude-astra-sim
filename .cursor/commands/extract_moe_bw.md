# Extract MoE 4D Bandwidth Plots

Generate 4D bandwidth plots (DP, PP, TP, EP) from ASTRA-sim simulation output.

**Prerequisites:** Simulation must be run WITH bandwidth recording (default). If `--no-bw-recording=true` was used, no BW CSV exists and this command cannot be used.

## Example: 8-GPU MoE (2x2x2)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
TRACE_PATH="extern/MLSynth/output/moe-transformer_2dp_2pp_2tp_2ep_8B_512S_32000V_1024d_2b_100scale" && \
mkdir -p ${TRACE_PATH}/graphs && \
docker run --rm \
  -v "$(pwd):/workspace" \
  -w /workspace \
  astra-sim:viz \
  python3 oric/moe/extract_parallelism_bw_4d.py \
    ${TRACE_PATH}/log/bw_moe_4d.csv \
    --plot-agg ${TRACE_PATH}/graphs/moe_4d_agg.svg \
    --plot-sys0 ${TRACE_PATH}/graphs/moe_4d_sys0.svg
```

## Example: 64-GPU MoE (4x4x4)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
TRACE_PATH="extern/MLSynth/output/moe-transformer_4dp_4pp_4tp_4ep_32B_512S_32000V_1024d_2b_100scale" && \
mkdir -p ${TRACE_PATH}/graphs && \
docker run --rm \
  -v "$(pwd):/workspace" \
  -w /workspace \
  astra-sim:viz \
  python3 oric/moe/extract_parallelism_bw_4d.py \
    ${TRACE_PATH}/log/bw_moe_64gpu.csv \
    --plot-agg ${TRACE_PATH}/graphs/moe_4d_agg.svg \
    --plot-sys0 ${TRACE_PATH}/graphs/moe_4d_sys0.svg
```

## Options

| Option | Description |
|--------|-------------|
| `--plot-agg` | Output path for aggregate bandwidth plot |
| `--plot-sys0` | Output path for per-system plot (default: sys 0) |
| `--sys-id N` | System ID to plot (default: 0) |
| `--combined` | Single combined plot instead of 4 panels |

## Output

- **Aggregate plot**: Sum of bandwidth across all GPUs (4 panels: DP, PP, TP, EP)
- **Sys0 plot**: 4 panels showing DP, PP, TP, EP bandwidth with SEND (solid) and RECV (dashed)

## Output Links (64-GPU example)

After running, output clickable links (relative paths):

- [moe_4d_agg.svg](extern/MLSynth/output/moe-transformer_4dp_4pp_4tp_4ep_32B_512S_32000V_1024d_2b_100scale/graphs/moe_4d_agg.svg)
- [moe_4d_sys0.svg](extern/MLSynth/output/moe-transformer_4dp_4pp_4tp_4ep_32B_512S_32000V_1024d_2b_100scale/graphs/moe_4d_sys0.svg)

## Notes

- **Requires BW recording** - if user ran with `--no-bw-recording=true`, re-run simulation without that flag
