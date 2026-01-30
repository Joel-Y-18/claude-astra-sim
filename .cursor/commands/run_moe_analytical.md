# Run MoE ASTRA-sim Analytical Simulation

Run a 4D MoE simulation using the analytical congestion-unaware backend.

## Example: 8-GPU MoE (2x2x2)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
TRACE_PATH="extern/MLSynth/output/moe-transformer_2dp_2pp_2tp_2ep_8B_512S_32000V_1024d_2b_100scale" && \
mkdir -p ${TRACE_PATH}/log && \
docker rm -f astra-sim-run 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-run \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=${TRACE_PATH}/stage4.1_numeric_pg/moe-transformer_2dp_2pp_2tp_2ep_8B_512S_32000V_1024d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_2_2_2.json \
    --network-configuration=examples/network/analytical/3D_dims_2_2_2.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=${TRACE_PATH}/stage4.1_numeric_pg/comm_groups.json \
    --bw-output-file=${TRACE_PATH}/log/bw_moe_4d.csv \
    --num-passes=1 \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --enable-reconfiguration=false" 2>&1 | tee ${TRACE_PATH}/log/moe_4d.log
```

## Example: 64-GPU MoE (4x4x4, No Reconfiguration)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
TRACE_PATH="extern/MLSynth/output/moe-transformer_4dp_4pp_4tp_4ep_32B_512S_32000V_1024d_2b_100scale" && \
mkdir -p ${TRACE_PATH}/log && \
docker rm -f astra-sim-run 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-run \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=${TRACE_PATH}/stage4.1_numeric_pg/moe-transformer_4dp_4pp_4tp_4ep_32B_512S_32000V_1024d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
    --network-configuration=examples/network/analytical/3D_dims_4_4_4.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=${TRACE_PATH}/stage4.1_numeric_pg/comm_groups.json \
    --bw-output-file=${TRACE_PATH}/log/bw_moe_64gpu.csv \
    --num-passes=1 \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --enable-reconfiguration=false" 2>&1 | tee ${TRACE_PATH}/log/moe_64gpu.log
```

## Example: 64-GPU MoE (4x4x4, With Reconfiguration)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
TRACE_PATH="extern/MLSynth/output/moe-transformer_4dp_4pp_4tp_4ep_32B_512S_32000V_1024d_2b_100scale" && \
mkdir -p ${TRACE_PATH}/log && \
docker rm -f astra-sim-run 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-run \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=${TRACE_PATH}/stage8a_reconfig_after/moe-transformer_4dp_4pp_4tp_4ep_32B_512S_32000V_1024d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
    --network-configuration=examples/network/analytical/3D_dims_4_4_4.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=${TRACE_PATH}/stage8a_reconfig_after/comm_groups.json \
    --bw-output-file=${TRACE_PATH}/log/bw_moe_64gpu_reconfig.csv \
    --num-passes=1 \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --enable-reconfiguration=true" 2>&1 | tee ${TRACE_PATH}/log/moe_64gpu_reconfig.log
```

## Configuration Patterns

| GPUs | Dims | System JSON | Network YAML |
|------|------|-------------|--------------|
| 8 | 2x2x2 | `mlsynth_roofline/3D_ring_dims_2_2_2.json` | `3D_dims_2_2_2.yml` |
| 64 | 4x4x4 | `mlsynth_roofline/3D_ring_dims_4_4_4.json` | `3D_dims_4_4_4.yml` |

## Key Parameters

| Parameter | Description |
|-----------|-------------|
| `--workload-configuration` | Path prefix to trace files (from `stage4.1_numeric_pg/`) |
| `--system-configuration` | Use `mlsynth_roofline/` configs for roofline-enabled |
| `--comm-group-configuration` | From `stage4.1_numeric_pg/comm_groups.json` |
| `--bw-output-file` | Output CSV for bandwidth data |

## Notes

- Uses `mlsynth_roofline` system configs (roofline-enabled=1, peak-perf=900 TFLOPS)
- Traces must be preprocessed with `/preprocess_moe_mlsynth` first
- Use `/extract_moe_bw` to generate plots from output CSV
