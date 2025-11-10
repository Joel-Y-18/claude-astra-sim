# Analytical Backend Traces (4 GPUs, TP=2, PP=2)

## Run Command

```bash
docker run --rm --shm-size=32g -v $(pwd):/workspace/astra-sim astra-sim:latest bash -lc "
  /workspace/astra-sim/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=/workspace/astra-sim/oric/trace_generation/pytorch_trace_generation/dgx_4gpu_tp2_pp2_v3/stage6_final_analytical/dgx_4gpu_tp2_pp2_v3 \
    --comm-group-configuration=/workspace/astra-sim/oric/trace_generation/pytorch_trace_generation/dgx_4gpu_tp2_pp2_v3/stage6_final_analytical/comm_groups.json \
    --system-configuration=/workspace/astra-sim/examples/system/native_collectives/2D_ring_pp_tp.json \
    --network-configuration=/workspace/astra-sim/examples/network/analytical/2D_pp2_tp2.yml \
    --remote-memory-configuration=/workspace/astra-sim/examples/remote_memory/analytical/no_memory_expansion.json
"
```

## Configuration Files
- **Traces**: `dgx_4gpu_tp2_pp2_v3.{0-3}.et`
- **Comm Groups**: `comm_groups.json` (extracted from METADATA_NODEs, ID 0 → 51)
- **System**: `2D_ring_pp_tp.json` (2D ring topology for PP/TP)
- **Network**: `2D_pp2_tp2.yml` (2x2 NPUs, 50 GB/s, 500 ns latency)

