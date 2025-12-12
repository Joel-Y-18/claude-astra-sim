# Run ASTRA-sim Analytical Simulation

Run a simulation using the analytical congestion-unaware backend.

## Example: MLSynth 4x4x4 Traces (No Reconfiguration)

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
    --workload-configuration=extern/MLSynth/output/transformer_4dp_4pp_4tp_256B_8096S_128000V_14336d_2b_100scale/stage4.1_numeric_pg/transformer_4dp_4pp_4tp_256B_8096S_128000V_14336d_2b_100scale \
    --system-configuration=examples/system/native_collectives/3D_ring_dims_4_4_4.json \
    --network-configuration=examples/network/analytical/3D_dims_4_4_4.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=extern/MLSynth/output/transformer_4dp_4pp_4tp_256B_8096S_128000V_14336d_2b_100scale/stage4.1_numeric_pg/comm_groups.json \
    --num-passes=1 \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --enable-reconfiguration=false" 2>&1 | tee log/mlsynth_4x4x4.log
```

## Example: PyTorch 2x2x2 Traces (With Reconfiguration)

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
    --system-configuration=examples/system/native_collectives/3D_ring_dims_2_2_2.json \
    --network-configuration=examples/network/analytical/3D_dims_2_2_2.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=dgx/traces/llama8b_traces_8gpu_20251110_205458/tp2_pp2_dp2/stage8a_reconfig_after_last/comm_groups.json \
    --num-passes=1 \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --enable-reconfiguration=true" 2>&1 | tee log/pytorch_2x2x2.log
```

## Key Parameters

| Parameter | Description |
|-----------|-------------|
| `--workload-configuration` | Path prefix to trace files (without `.{rank}.et`) |
| `--system-configuration` | System topology JSON (ring dimensions) |
| `--network-configuration` | Network config YAML (bandwidth, latency) |
| `--comm-group-configuration` | Communication groups JSON |
| `--enable-reconfiguration` | `true` for dimension blocking, `false` for concurrent |
| `--num-passes` | Number of training iterations to simulate |
| `--comm-scale` | Scale factor for communication sizes |

## Configuration File Patterns

| Dims | System JSON | Network YAML |
|------|-------------|--------------|
| 2x2x2 | `3D_ring_dims_2_2_2.json` | `3D_dims_2_2_2.yml` |
| 4x4x4 | `3D_ring_dims_4_4_4.json` | `3D_dims_4_4_4.yml` |
