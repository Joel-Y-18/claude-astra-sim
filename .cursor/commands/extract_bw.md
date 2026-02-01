# Extract Bandwidth and Generate Plots

Extract parallelism-specific bandwidth from simulation CSV output and generate SVG plots.

**Prerequisites:** Simulation must be run WITH bandwidth recording (default). If `--no-bw-recording=true` was used, no BW CSV exists and this command cannot be used.

## Example: Generate Plots from Bandwidth CSV

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
docker run --rm \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:viz \
  python3 oric/extract_parallelism_bw.py log/bw_output.csv \
    --plot-agg log/bw_agg.svg \
    --plot-sys0 log/bw_sys0.svg \
    --sys-id 0
```

## Example: MLSynth 8-GPU Traces

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
TRACE_PATH="extern/MLSynth/output/transformer_2dp_2pp_2tp_256B_4096S_128000V_14336d_2b_100scale" && \
docker run --rm \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:viz \
  python3 oric/extract_parallelism_bw.py ${TRACE_PATH}/log/bw_mlsynth_8gpu.csv \
    --plot-agg ${TRACE_PATH}/graphs/mlsynth_8gpu_agg.svg \
    --plot-sys0 ${TRACE_PATH}/graphs/mlsynth_8gpu_sys0.svg \
    --sys-id 0
```

## Example: PyTorch 8-GPU Traces

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
docker run --rm \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:viz \
  python3 oric/extract_parallelism_bw.py log/bw_pytorch_8gpu.csv \
    --plot-agg log/pytorch_8gpu_agg.svg \
    --plot-sys0 log/pytorch_8gpu_sys0.svg \
    --sys-id 0
```

## Key Parameters

| Parameter | Description |
|-----------|-------------|
| `BW_CSV_FILE` | Input bandwidth CSV (from `--bw-output-file` in simulation) |
| `--plot-agg` | Output SVG for aggregated plot (all systems) |
| `--plot-sys0` | Output SVG for specific system plot |
| `--sys-id N` | System ID to extract (default: 0) |
| `--downsample N` | Reduce data points by factor N |
| `--start-time-s T` | Filter data starting from time T seconds |
| `--combined` | Plot all parallelisms on same axes |

## Notes

- Use `astra-sim:viz` docker image (has matplotlib)
- Input is CSV file from `--bw-output-file`, not log file
- Aggregated plot shows only SEND bandwidth
- Per-system plot shows both SEND and RECV
- **Requires BW recording** - if user ran with `--no-bw-recording=true`, re-run simulation without that flag
