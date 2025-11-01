#!/bin/bash
# Process PyTorch traces with official MLCommons Chakra tools
# Usage: ./process_with_official_chakra.sh <trace_dir>

set -e

if [ $# -ne 1 ]; then
    echo "Usage: $0 <trace_dir>"
    echo "Example: $0 ./official_chakra_traces"
    exit 1
fi

TRACE_DIR=$1

if [ ! -d "$TRACE_DIR" ]; then
    echo "Error: Directory $TRACE_DIR does not exist"
    exit 1
fi

echo "Processing traces in $TRACE_DIR with official Chakra tools"
echo "============================================================"

# Get absolute path
TRACE_DIR_ABS=$(cd "$TRACE_DIR" && pwd)

# Extract config name from directory path (e.g., "4gpu_traces/tp4" -> "tp4")
CONFIG_NAME=$(basename "$TRACE_DIR_ABS")
echo "Config name: $CONFIG_NAME"

# Find all ranks
RANKS=()
for ET_TRACE in "$TRACE_DIR"/pytorch_et_rank*.json; do
    if [ ! -f "$ET_TRACE" ]; then
        echo "No ET traces found in $TRACE_DIR"
        exit 1
    fi
    
    # Extract rank number
    RANK=$(basename "$ET_TRACE" | sed 's/pytorch_et_rank\([0-9]*\)\.json/\1/')
    RANKS+=($RANK)
done

echo "Found ranks: ${RANKS[@]}"
echo

# Process each rank
for RANK in "${RANKS[@]}"; do
    echo "========================================"
    echo "Processing rank $RANK"
    echo "========================================"
    
    ET_TRACE="$TRACE_DIR_ABS/pytorch_et_rank${RANK}.json"
    KINETO_TRACE="$TRACE_DIR_ABS/pytorch_trace_rank${RANK}.json"
    LINKED_TRACE="$TRACE_DIR_ABS/linked_rank${RANK}.json"
    CHAKRA_OUTPUT="$TRACE_DIR_ABS/chakra_rank${RANK}.et"
    
    # Check if input traces exist
    if [ ! -f "$ET_TRACE" ]; then
        echo "Error: ET trace not found: $ET_TRACE"
        exit 1
    fi
    
    if [ ! -f "$KINETO_TRACE" ]; then
        echo "Error: Kineto trace not found: $KINETO_TRACE"
        exit 1
    fi
    
    echo "Step 1: Linking ET and Kineto traces with chakra_trace_link..."
    chakra_trace_link \
        --rank $RANK \
        --chakra-host-trace "$ET_TRACE" \
        --chakra-device-trace "$KINETO_TRACE" \
        --output-file "$LINKED_TRACE" 2>&1 | grep -E "(INFO|ERROR)" | tail -5
    
    if [ ! -f "$LINKED_TRACE" ]; then
        echo "Error: Linking failed for rank $RANK"
        exit 1
    fi
    
    echo
    echo "Step 2: Converting to Chakra ET protobuf format with chakra_converter..."
    chakra_converter PyTorch \
        --input "$LINKED_TRACE" \
        --output "$CHAKRA_OUTPUT"
    
    if [ ! -f "$CHAKRA_OUTPUT" ]; then
        echo "Error: Conversion failed for rank $RANK"
        exit 1
    fi
    
    # Rename to ASTRA-sim expected format: <config_name>.<rank>.et
    FINAL_OUTPUT="$TRACE_DIR_ABS/${CONFIG_NAME}.${RANK}.et"
    mv "$CHAKRA_OUTPUT" "$FINAL_OUTPUT"
    echo "Renamed to: $FINAL_OUTPUT"
    
    echo
    echo "Step 3: Analyzing Chakra trace..."
    python3 analyze_trace_simple.py "$FINAL_OUTPUT" | head -50
    
    echo
    echo "✓ Completed rank $RANK"
    echo
done

echo "=========================================="
echo "✓ All ranks processed successfully!"
echo "=========================================="
echo
echo "Output Chakra ET traces:"
for RANK in "${RANKS[@]}"; do
    CHAKRA_FILE="$TRACE_DIR_ABS/${CONFIG_NAME}.${RANK}.et"
    SIZE=$(du -h "$CHAKRA_FILE" | cut -f1)
    echo "  Rank $RANK: $CHAKRA_FILE ($SIZE)"
done

