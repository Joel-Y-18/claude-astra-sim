#!/bin/bash
set -euo pipefail

# Script to run inside Docker container
# Called by run_with_docker.sh
# Usage: ./run_inside_docker.sh [mode] [options]

MODE=${1:-run}
shift || true

# Parse additional options (DP, PP, TP, EP values)
DP=${DP:-8}
PP=${PP:-4}
TP=${TP:-4}
EP=${EP:-4}

echo "Running mode: $MODE with DP=$DP PP=$PP TP=$TP EP=$EP"
echo "Working directory: $(pwd)"
echo "=========================================="

case "$MODE" in
  native)
    # Run native 3D parallelism example
    echo "Running native 3D parallelism example..."
    cd /workspace/astra-sim/oric
    
    # Check if 3d_parallelism.sh exists, if not use a basic test
    if [ -f "./3d_parallelism.sh" ]; then
      DP=$DP PP=$PP TP=$TP ./3d_parallelism.sh
    else
      echo "3d_parallelism.sh not found, running basic test..."
      # Run a basic native collective test
      cd /workspace/astra-sim/extern/network_backend/ns-3/build/scratch
      export LD_LIBRARY_PATH=$PWD:$(dirname $PWD)/lib:$LD_LIBRARY_PATH
      ./ns3.42-AstraSimNetwork-default \
        --workload-configuration=/workspace/astra-sim/examples/workload/microbenchmarks/all_reduce/16npus_1MB/all_reduce \
        --system-configuration=/workspace/astra-sim/examples/system/native_collectives/Ring_4chunks.json \
        --network-configuration=/workspace/astra-sim/extern/network_backend/ns-3/scratch/config/config_clos16.txt \
        --remote-memory-configuration=/workspace/astra-sim/examples/remote_memory/analytical/no_memory_expansion.json \
        --logical-topology-configuration=/workspace/astra-sim/examples/network/ns3/sample_16nodes_1D.json \
        --comm-group-configuration=empty
    fi
    ;;
    
  moe | moe8x13b)
    # Run MoE8x13B workload
    echo "Running MoE8x13B workload..."
    cd /workspace/astra-sim/oric
    
    if [ -f "./run_eth_moe8x13b.sh" ]; then
      DP=$DP PP=$PP TP=$TP EP=$EP ./run_eth_moe8x13b.sh
    else
      echo "run_eth_moe8x13b.sh not found, checking for converted traces..."
      # Try to run with converted traces directly
      V3_DIR="/workspace/astra-sim/examples/workload/eth/MoE8x13B_TP4_PP4_DP8_v3"
      if [ -d "$V3_DIR" ] && [ "$(ls -1 $V3_DIR/*.et 2>/dev/null | wc -l)" -gt 0 ]; then
        echo "Found converted traces in $V3_DIR"
        BASENAME=$(ls $V3_DIR/*.0.et | head -1 | sed "s/\.0\.et$//")
        cd /workspace/astra-sim/extern/network_backend/ns-3/build/scratch
        export LD_LIBRARY_PATH=$PWD:$(dirname $PWD)/lib:$LD_LIBRARY_PATH
        ./ns3.42-AstraSimNetwork-default \
          --workload-configuration="$BASENAME" \
          --system-configuration=/workspace/astra-sim/examples/system/native_collectives/4D_clos.json \
          --network-configuration=/workspace/astra-sim/extern/network_backend/ns-3/scratch/config/config_clos.txt \
          --remote-memory-configuration=/workspace/astra-sim/examples/remote_memory/analytical/no_memory_expansion.json \
          --logical-topology-configuration=/workspace/astra-sim/examples/network/ns3/sample_128nodes_4D.json \
          --comm-group-configuration=empty
      else
        echo "ERROR: No MoE traces found. Please convert them first with:"
        echo "  ./scripts/convert_traces.sh"
        exit 1
      fi
    fi
    ;;
    
  analyze)
    # Run in analyze mode with no-comm flag for fast communication pattern analysis
    echo "Running in ANALYZE mode (no-comm enabled for fast analysis)..."
    echo "This mode skips actual network simulation for quick communication pattern analysis"
    
    # Check if MoE traces exist first
    V3_DIR="/workspace/astra-sim/examples/workload/eth/MoE8x13B_TP4_PP4_DP8_v3"
    
    echo "Using MoE8x13B workload for analysis..."
    BASENAME=$(ls $V3_DIR/*.0.et | head -1 | sed "s/\.0\.et$//")
    WORKLOAD_CONFIG="$BASENAME"
    # For MoE, use 128 nodes 4D topology
    TOPOLOGY_CONFIG="/workspace/astra-sim/examples/network/ns3/sample_128nodes_4D.json"
    
    # Use the 3D_classify_only.json which has no-comm flag enabled
    SYSTEM_CONFIG="/workspace/astra-sim/examples/system/native_collectives/4D_classify_only.json"
    
    cd /workspace/astra-sim/extern/network_backend/ns-3/build/scratch
    export LD_LIBRARY_PATH=$PWD:$(dirname $PWD)/lib:$LD_LIBRARY_PATH
    
    echo "Running analysis with:"
    echo "  Workload: $WORKLOAD_CONFIG"
    echo "  System: $SYSTEM_CONFIG"
    echo "  Topology: $TOPOLOGY_CONFIG"
    echo ""
    
    ./ns3.42-AstraSimNetwork-default \
      --workload-configuration="$WORKLOAD_CONFIG" \
      --system-configuration="$SYSTEM_CONFIG" \
      --network-configuration=/workspace/astra-sim/extern/network_backend/ns-3/scratch/config/config_clos.txt \
      --remote-memory-configuration=/workspace/astra-sim/examples/remote_memory/analytical/no_memory_expansion.json \
      --logical-topology-configuration="$TOPOLOGY_CONFIG" \
      --comm-group-configuration=empty
    ;;
    
  *)
    echo "Unknown mode: $MODE"
    echo "Available modes:"
    echo "  native    - Run native 3D parallelism example"
    echo "  moe       - Run MoE8x13B workload"
    echo "  analyze   - Fast analysis with no-comm flag (skip network simulation)"
    exit 1
    ;;
esac

echo "=========================================="
echo "Run completed successfully!"