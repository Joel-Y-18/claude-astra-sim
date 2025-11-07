#!/bin/bash
# Run ASTRA-sim for all final processed 4-GPU traces and generate plots

set -e

echo "================================================================================"
echo "ASTRA-sim Simulation: ALL 4-GPU configs (with involved_dim metadata)"
echo "================================================================================"

mkdir -p log

CONFIGS=(tp4 dp4 tp2_dp2 tp2_pp2 dp2_pp2)
BASE_TRACES="/workspace/astra-sim/oric/trace_generation/pytorch_trace_generation/4gpu_traces_final"
SYS_CFG="/workspace/astra-sim/examples/system/native_collectives/3D_ring_dp_pp_tp.json"
NET_CFG="/workspace/astra-sim/extern/network_backend/ns-3/scratch/config/config_4nodes.txt"
LOGICAL_TOPO="/workspace/astra-sim/examples/network/ns3/sample_4nodes_3D.json"
RM_CFG="/workspace/astra-sim/examples/remote_memory/analytical/no_memory_expansion.json"

for cfg in "${CONFIGS[@]}"; do
  echo "\n=== Running $cfg ==="
  docker run --rm \
    --shm-size=32g \
    -v $(pwd):/workspace/astra-sim \
    astra-sim:latest \
    bash -lc "
      cd /workspace/astra-sim/extern/network_backend/ns-3/build/scratch
      export LD_LIBRARY_PATH=\"\$PWD:\$(dirname \"\$PWD\")/lib:\${LD_LIBRARY_PATH:-}\"
      ./ns3.42-AstraSimNetwork-default \
        --workload-configuration=${BASE_TRACES}/${cfg}/${cfg} \
        --system-configuration=${SYS_CFG} \
        --network-configuration=${NET_CFG} \
        --remote-memory-configuration=${RM_CFG} \
        --logical-topology-configuration=${LOGICAL_TOPO} \
        --comm-group-configuration=${BASE_TRACES}/${cfg}/comm_groups.json
    " 2>&1 | tee log/${cfg}_final.log

  echo "Extracting bandwidth and rendering plots for ${cfg}..."
  docker run --rm \
    -v $(pwd):/workspace/astra-sim \
    astra-sim:viz \
    bash -lc "\
      python3 oric/extract_parallelism_bw.py log/${cfg}_final.log \
        --out log/${cfg}_final_bw.csv \
        --png log/${cfg}_final_overlap.png \
        --svg log/${cfg}_final_overlap.svg && \
      ls -lh log/${cfg}_final_bw.csv log/${cfg}_final_overlap.* \
    "
done

echo "\n✓ All configs complete. See log/*_final.{log,bw.csv,overlap.png,overlap.svg}"
