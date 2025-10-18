#!/bin/bash

echo "Analyzing 3D parallelism overlap for 8-GPU simulation (DP=2, PP=2, TP=2)"

EXTENSION="_4speedup"

# First, run the simulation and capture output
echo "Running simulation and capturing output..."
docker run --rm \
  --name astra-sim-8gpu-analyze \
  --shm-size=32g \
  -e EXTENSION="${EXTENSION}" \
  -v $(pwd):/workspace/astra-sim \
  astra-sim:latest \
  bash -lc '
    cd /workspace/astra-sim/extern/network_backend/ns-3/build/scratch
    export LD_LIBRARY_PATH="$PWD:$(dirname "$PWD")/lib:${LD_LIBRARY_PATH:-}"
    
    ./ns3.42-AstraSimNetwork-default \
      --workload-configuration="/workspace/astra-sim/oric/trace_generation/8gpu_traces${EXTENSION}/chakra" \
      --system-configuration="/workspace/astra-sim/examples/system/native_collectives/3D_ring_dp_pp_tp.json" \
      --network-configuration="/workspace/astra-sim/extern/network_backend/ns-3/scratch/config/config.txt" \
      --remote-memory-configuration="/workspace/astra-sim/examples/remote_memory/analytical/no_memory_expansion.json" \
      --logical-topology-configuration="/workspace/astra-sim/examples/network/ns3/sample_8nodes_3D.json" \
      --comm-group-configuration="/workspace/astra-sim/oric/trace_generation/8gpu_traces/comm_groups.json" \
      2>&1 | tee /workspace/astra-sim/log/megatron_8gpu_dp2_pp2_tp2${EXTENSION}.log
    
    echo "Simulation complete. Log saved to log/megatron_8gpu_dp2_pp2_tp2${EXTENSION}.log"
  '

# Then analyze the bandwidth overlap
echo "Extracting parallelism bandwidth data..."
python3 oric/extract_parallelism_bw.py \
  log/megatron_8gpu_dp2_pp2_tp2${EXTENSION}.log \
  --out log/megatron_8gpu_dp2_pp2_tp2_bw${EXTENSION}.csv \
  --png log/megatron_8gpu_dp2_pp2_tp2_overlap${EXTENSION}.png \
  --svg log/megatron_8gpu_dp2_pp2_tp2_overlap${EXTENSION}.svg

echo "Analysis complete!"
echo "Results:"
echo "  - CSV data: log/megatron_8gpu_dp2_pp2_tp2_bw${EXTENSION}.csv"
echo "  - PNG: log/megatron_8gpu_dp2_pp2_tp2_overlap${EXTENSION}.png"
echo "  - SVG: log/megatron_8gpu_dp2_pp2_tp2_overlap${EXTENSION}.svg"
echo ""