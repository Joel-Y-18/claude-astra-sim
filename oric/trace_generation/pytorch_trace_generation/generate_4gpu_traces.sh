#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_DIR="$(cd "$SCRIPT_DIR/../megatron_trace_generation_config" && pwd)"
BASE_OUTPUT_DIR="$SCRIPT_DIR/4gpu_traces_test"

echo "================================================================================"
echo "4-GPU TRACE GENERATION"
echo "================================================================================"
echo ""
echo "This will generate traces for all 4-GPU configs (TP/DP/PP)."
echo "Configurations:"
echo "  1. TP=4, PP=1, DP=1  (Pure Tensor Parallelism)"
echo "  2. TP=1, PP=1, DP=4  (Pure Data Parallelism)"
echo "  3. TP=2, PP=1, DP=2  (Hybrid: TP + DP)"
echo "  4. TP=2, PP=2, DP=1  (Hybrid: TP + PP)"
echo "  5. TP=1, PP=2, DP=2  (Hybrid: DP + PP)"
echo ""
echo "Output directory: $BASE_OUTPUT_DIR"
echo "================================================================================"
echo ""

# Activate environment
source "$SCRIPT_DIR/../../../.venv_megatron/bin/activate"
export PYTHONPATH="$(cd "$SCRIPT_DIR/../../.." && pwd):$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Check GPU availability
echo "Checking GPU availability..."
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader
echo ""
echo "Starting trace generation..."
echo ""

# Configuration array: name, config_file, description
configs=(
  "tp4:megatron_tp4.json:Pure Tensor Parallelism (TP=4)"
  "dp4:megatron_dp4.json:Pure Data Parallelism (DP=4)"
  "tp2_dp2:megatron_tp2_dp2.json:Hybrid TP+DP (TP=2, DP=2)"
  "tp2_pp2:megatron_tp2_pp2.json:Hybrid TP+PP (TP=2, PP=2)"
  "dp2_pp2:megatron_dp2_pp2.json:Hybrid DP+PP (DP=2, PP=2)"
)

# Create base output directory
mkdir -p "$BASE_OUTPUT_DIR"

# Process each configuration
for config_entry in "${configs[@]}"; do
  IFS=':' read -r name config_file description <<< "$config_entry"
  
  echo ""
  echo "========================================================================"
  echo "Configuration: $description"
  echo "========================================================================"
  echo "Name:       $name"
  echo "Config:     $config_file"
  echo "Time:       $(date)"
  echo ""
  
  OUTPUT_DIR="$BASE_OUTPUT_DIR/$name"
  CONFIG_PATH="$CONFIG_DIR/$config_file"
  
  if [ ! -f "$CONFIG_PATH" ]; then
    echo "❌ ERROR: Config file not found: $CONFIG_PATH"
    echo "Skipping..."
    continue
  fi
  
  # Step 1: Generate PyTorch traces
  echo "Step 1: Generating PyTorch traces..."
  torchrun --standalone --nproc_per_node=4 \
    "$SCRIPT_DIR/run_megatron_with_profiler.py" \
    --config "$CONFIG_PATH" \
    --output-dir "$OUTPUT_DIR" \
    --iterations 1 \
    --backend nccl
  
  echo ""
  echo "Step 2: Processing with official Chakra tools..."
  "$SCRIPT_DIR/process_with_official_chakra.sh" "$OUTPUT_DIR"
  
  echo ""
  echo "✓ Completed: $name"
  echo "  Output: $OUTPUT_DIR"
  echo "  Chakra traces: $OUTPUT_DIR/${name}.*.et"
  echo ""
  
  # Brief pause between configs
  sleep 2
done

echo ""
echo "================================================================================"
echo "✓ ALL CONFIGURATIONS COMPLETED!"
echo "================================================================================"
echo ""
echo "Summary:"
echo "-------------------"
for config_entry in "${configs[@]}"; do
  IFS=':' read -r name config_file description <<< "$config_entry"
  OUTPUT_DIR="$BASE_OUTPUT_DIR/$name"
  if [ -d "$OUTPUT_DIR" ]; then
    TRACE_COUNT=$(ls "$OUTPUT_DIR"/${name}.*.et 2>/dev/null | wc -l)
    TOTAL_SIZE=$(du -sh "$OUTPUT_DIR" | cut -f1)
    echo "  $name: $TRACE_COUNT traces, $TOTAL_SIZE"
  fi
done

echo ""



