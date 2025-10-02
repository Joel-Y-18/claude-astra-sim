#!/bin/bash
# Analyze node types in MoE chakra trace

OS_NAME=$(uname -s)
if [ "$OS_NAME" = "Darwin" ]; then
    HOST_PATH="/Users/$USER/assignments/astra-sim"
else
    HOST_PATH="/home/ori.cohen/astra-sim"
fi

EXTRA_MOUNT=""
if [ -d "/mnt/bigdisk/ori.cohen" ]; then
  EXTRA_MOUNT="-v /mnt/bigdisk/ori.cohen:/mnt/bigdisk/ori.cohen"
fi

docker run --rm -t --name astra-sim-analyze-nodes \
    -v "$HOST_PATH:/workspace/astra-sim" $EXTRA_MOUNT \
    -w /workspace/astra-sim astra-sim:latest bash -lc '

# Check if et_def_pb2.py exists, if not generate it
PROTO_DIR="extern/graph_frontend/chakra/schema/protobuf"
if [ ! -f "$PROTO_DIR/et_def_pb2.py" ]; then
    echo "Generating et_def_pb2.py..."
    cd $PROTO_DIR
    protoc --python_out=. et_def.proto
    cd /workspace/astra-sim
fi

# Analyze the first MoE trace file
MOE_FILE="examples/workload/eth/MoE8x13B_TP4_PP4_DP8/chakra.0.et"
OUTPUT_FILE="oric/nodes.txt"

if [ -f "$MOE_FILE" ]; then
    echo "Analyzing node types in: $MOE_FILE"
    echo "Output will be saved to: $OUTPUT_FILE"
    python3 oric/analyze_node_types.py "$MOE_FILE" "$OUTPUT_FILE"
    
    # Show first and last few lines of output
    echo ""
    echo "First 20 lines of output:"
    head -20 "$OUTPUT_FILE"
    
    echo ""
    echo "Last 20 lines of output (summary):"
    tail -20 "$OUTPUT_FILE"
    
    echo ""
    echo "Full output saved to: $OUTPUT_FILE"
    echo "File size: $(wc -l $OUTPUT_FILE | awk '"'"'{print $1}'"'"') lines"
else
    echo "MoE trace file not found: $MOE_FILE"
    echo "Looking for available chakra files:"
    find examples/workload/eth/MoE8x13B_TP4_PP4_DP8 -name "*.et" -type f | head -5
fi
'
