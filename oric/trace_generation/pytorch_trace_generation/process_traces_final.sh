#!/bin/bash
# Simplified trace processing pipeline: applies all transformations to create final traces
# No intermediate directories - just source (4gpu_traces) and output (4gpu_traces_final)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_DIR="4gpu_traces"
FINAL_DIR="4gpu_traces_final"

CONFIGS="tp4 dp4 tp2_dp2 tp2_pp2 dp2_pp2"

echo "================================================================================"
echo "Trace Processing Pipeline: Source → Final (All Steps Combined)"
echo "================================================================================"

# Clean and create output directory
rm -rf "$FINAL_DIR"
mkdir -p "$FINAL_DIR"

for config in $CONFIGS; do
    echo ""
    echo "Processing $config..."
    echo "------------------------------------------------------------"
    
    SRC="${SOURCE_DIR}/${config}"
    DST="${FINAL_DIR}/${config}"
    mkdir -p "$DST"
    
    # Step 1: Copy source files
    echo "  Copying source files..."
    cp "$SRC"/comm_groups.json "$DST"/ 2>/dev/null || true
    cp "$SRC"/metadata_rank*.json "$DST"/ 2>/dev/null || true
    cp "$SRC"/linked_rank*.json "$DST"/
    
    # Step 2: Split coalesced SendRecv (only for PP configs)
    if [[ "$config" == *"pp"* ]]; then
        echo "  Splitting coalesced SendRecv kernels..."
        python3 "$SCRIPT_DIR/split_and_fix_sendrecv_linked.py" "$DST"/linked_rank*.json
    fi
    
    # Step 3: Convert to ET
    echo "  Converting linked JSON to ET..."
    for rank in 0 1 2 3; do
        if [ -f "$DST/linked_rank${rank}.json" ]; then
            chakra_converter PyTorch \
                --input "$DST/linked_rank${rank}.json" \
                --output "$DST/${config}.${rank}.et" > /dev/null 2>&1
        fi
    done
    
    # Step 4: Add involved_dim metadata
    echo "  Adding involved_dim metadata..."
    python3 "$SCRIPT_DIR/add_parallelism_metadata.py" "$DST"
    
    # Step 5: Add comm_src/dst/tag (only for PP configs)
    if [[ "$config" == *"pp"* ]]; then
        echo "  Adding comm_src/dst/tag..."
        python3 "$SCRIPT_DIR/add_comm_src_dst_for_sendrecv.py" "$DST"
    fi
    
    # Step 6: Fix node IDs (add metadata node)
    echo "  Adding metadata node and shifting IDs..."
    python3 "$SCRIPT_DIR/fix_chakra_traces.py" "$DST"
    
    echo "  ✓ $config complete"
done

echo ""
echo "================================================================================"
echo "✓ All traces processed and ready in $FINAL_DIR/"
echo "================================================================================"

