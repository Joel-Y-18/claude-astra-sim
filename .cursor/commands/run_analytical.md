# Run ASTRA-sim Analytical Simulation

Run a simulation using the analytical congestion-unaware backend.

## Example: MLSynth 8-GPU (2x2x2, With Reconfiguration)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
TRACE_PATH="extern/MLSynth/output/transformer_2dp_2pp_2tp_256B_4096S_128000V_14336d_2b_100scale" && \
mkdir -p ${TRACE_PATH}/log && \
docker rm -f astra-sim-run 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-run \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=${TRACE_PATH}/stage8a_reconfig_after/transformer_2dp_2pp_2tp_256B_4096S_128000V_14336d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_2_2_2.json \
    --network-configuration=examples/network/analytical/3D_dims_2_2_2.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=${TRACE_PATH}/stage8a_reconfig_after/comm_groups.json \
    --bw-output-file=${TRACE_PATH}/log/bw_mlsynth_8gpu.csv \
    --num-passes=1 \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --enable-reconfiguration=true" 2>&1 | tee ${TRACE_PATH}/log/mlsynth_8gpu.log
```

## Example: MLSynth 64-GPU (4x4x4, With Reconfiguration)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
TRACE_PATH="extern/MLSynth/output/transformer_4dp_4pp_4tp_256B_4096S_128000V_14336d_2b_100scale" && \
mkdir -p ${TRACE_PATH}/log && \
docker rm -f astra-sim-run 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-run \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=${TRACE_PATH}/stage8a_reconfig_after/transformer_4dp_4pp_4tp_256B_4096S_128000V_14336d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
    --network-configuration=examples/network/analytical/3D_dims_4_4_4.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=${TRACE_PATH}/stage8a_reconfig_after/comm_groups.json \
    --bw-output-file=${TRACE_PATH}/log/bw_mlsynth_64gpu.csv \
    --num-passes=1 \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --enable-reconfiguration=true" 2>&1 | tee ${TRACE_PATH}/log/mlsynth_64gpu.log
```

## Example: PyTorch 8-GPU (2x2x2, With Reconfiguration)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
mkdir -p log && \
docker rm -f astra-sim-run 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-run \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=dgx/traces/llama8b_traces_8gpu_20251110_205458/tp2_pp2_dp2/stage8a_reconfig_after_last/tp2_pp2_dp2_fixed \
    --system-configuration=examples/system/native_collectives/pytorch/3D_ring_dims_2_2_2.json \
    --network-configuration=examples/network/analytical/3D_dims_2_2_2.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=dgx/traces/llama8b_traces_8gpu_20251110_205458/tp2_pp2_dp2/stage8a_reconfig_after_last/comm_groups.json \
    --bw-output-file=log/bw_pytorch_8gpu.csv \
    --num-passes=1 \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --enable-reconfiguration=true" 2>&1 | tee log/pytorch_8gpu.log
```

## Key Parameters

| Parameter | Description |
|-----------|-------------|
| `--workload-configuration` | Path prefix to trace files (without `.{rank}.et`) |
| `--system-configuration` | System topology JSON (roofline enabled for MLSynth) |
| `--network-configuration` | Network config YAML (bandwidth, latency) |
| `--comm-group-configuration` | Communication groups JSON |
| `--bw-output-file` | Path for bandwidth CSV output (required unless `--no-bw-recording`) |
| `--no-bw-recording` | Disable BW recording for faster simulation (default: false) |
| `--enable-reconfiguration` | `true` for dimension blocking, `false` for concurrent |
| `--num-passes` | Number of training iterations to simulate |
| `--comm-scale` | Scale factor for communication sizes |

## Fast Mode (No BW Recording)

**If the user asks for faster simulation without bandwidth plots**, use `--no-bw-recording=true`:

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
TRACE_PATH="extern/MLSynth/output/transformer_2dp_2pp_2tp_256B_4096S_128000V_14336d_2b_100scale" && \
mkdir -p ${TRACE_PATH}/log && \
docker rm -f astra-sim-run 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-run \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=${TRACE_PATH}/stage8a_reconfig_after/transformer_2dp_2pp_2tp_256B_4096S_128000V_14336d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_2_2_2.json \
    --network-configuration=examples/network/analytical/3D_dims_2_2_2.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=${TRACE_PATH}/stage8a_reconfig_after/comm_groups.json \
    --no-bw-recording=true \
    --num-passes=1 \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --enable-reconfiguration=true" 2>&1 | tee ${TRACE_PATH}/log/mlsynth_8gpu.log
```

This skips:
- BW CSV file creation (`--bw-output-file` not needed)
- Per-operation bandwidth attribute extraction
- Bandwidth timeseries post-processing

**Note:** Without BW recording, you cannot use `/extract_bw` to generate bandwidth plots.

## Configuration File Patterns

### MLSynth Traces (roofline enabled)
| Dims | System JSON | Network YAML |
|------|-------------|--------------|
| 2x2x2 | `mlsynth_roofline/3D_ring_dims_2_2_2.json` | `3D_dims_2_2_2.yml` |
| 4x4x4 | `mlsynth_roofline/3D_ring_dims_4_4_4.json` | `3D_dims_4_4_4.yml` |

### PyTorch Traces
| Dims | System JSON | Network YAML |
|------|-------------|--------------|
| 2x2x2 | `pytorch/3D_ring_dims_2_2_2.json` | `3D_dims_2_2_2.yml` |
| 4x4x4 | `pytorch/3D_ring_dims_4_4_4.json` | `3D_dims_4_4_4.yml` |
