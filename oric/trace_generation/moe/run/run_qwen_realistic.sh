#!/bin/bash
# Run Qwen MoE profiling with realistic HuggingFace router weights
# 
# Usage:
#   ./run_qwen_realistic.sh [iterations] [num_layers] [output_name]
#
# Examples:
#   ./run_qwen_realistic.sh                    # Default: 1 iter, 4 layers
#   ./run_qwen_realistic.sh 5                  # 5 iterations, 4 layers
#   ./run_qwen_realistic.sh 10 8               # 10 iterations, 8 layers
#   ./run_qwen_realistic.sh 5 4 my_experiment  # Custom output name

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

# Parameters
ITERATIONS=${1:-1}
NUM_LAYERS=${2:-4}
OUTPUT_NAME=${3:-qwen_realistic_$(date +%Y%m%d_%H%M%S)}
NUM_GPUS=4
WARMUP=1

OUTPUT_DIR="${SCRIPT_DIR}/${OUTPUT_NAME}"

echo "=============================================="
echo "Qwen MoE Profiling with HF Router Weights"
echo "=============================================="
echo "Iterations: ${ITERATIONS}"
echo "Warmup: ${WARMUP}"
echo "Layers: ${NUM_LAYERS}"
echo "GPUs: ${NUM_GPUS}"
echo "Output: ${OUTPUT_DIR}"
echo ""

docker run --rm --gpus all --shm-size=16g \
  -v "${PROJECT_ROOT}:/workspace" \
  megatron-trace-gen:v3 \
  bash -c "
    set -e
    
    echo '=== Installing dependencies ==='
    pip install transformers safetensors huggingface_hub --root-user-action=ignore -q
    
    echo '=== Applying traffic patch ==='
    python /workspace/oric/trace_generation/moe/patches/apply_router_traffic_patch.py
    
    echo '=== Creating output directory ==='
    mkdir -p /workspace/oric/trace_generation/moe/${OUTPUT_NAME}/traffic
    export MOE_TRAFFIC_SAVE_PATH=/workspace/oric/trace_generation/moe/${OUTPUT_NAME}/traffic
    
    echo '=== Running profiler with HF router weights ==='
    torchrun --nproc_per_node=${NUM_GPUS} \
      /workspace/oric/trace_generation/moe/scripts/run_megatron_qwen_hf_router.py \
      --output-dir /workspace/oric/trace_generation/moe/${OUTPUT_NAME} \
      --num-layers ${NUM_LAYERS} \
      --iterations ${ITERATIONS} \
      --warmup ${WARMUP}
    
    echo '=== Saving traffic distribution summary ==='
    python /workspace/oric/trace_generation/moe/scripts/save_traffic_summary.py \
      /workspace/oric/trace_generation/moe/${OUTPUT_NAME} \
      ${ITERATIONS} ${WARMUP} ${NUM_LAYERS} ${NUM_GPUS}
    
    echo ''
    echo '=== Traffic files (one per rank): ==='
    ls -lh /workspace/oric/trace_generation/moe/${OUTPUT_NAME}/traffic/
    
    echo ''
    echo '=== Done ==='
  "

echo ""
echo "=============================================="
echo "Profiling complete!"
echo "Output directory: ${OUTPUT_DIR}"
echo ""
echo "Files generated:"
ls -la "${OUTPUT_DIR}/" 2>/dev/null || echo "  (check ${OUTPUT_DIR})"
echo ""
echo "Traffic files:"
ls "${OUTPUT_DIR}/traffic/" 2>/dev/null | head -5 || echo "  (check ${OUTPUT_DIR}/traffic)"
echo "  ..."
echo ""
echo "Distribution summary: ${OUTPUT_DIR}/traffic_distribution_summary.json"
