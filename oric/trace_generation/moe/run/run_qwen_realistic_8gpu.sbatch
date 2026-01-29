#!/bin/bash
#SBATCH -p high
#SBATCH --job-name=qwen-moe-8gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --time=02:00:00
#SBATCH --mem=256G
#SBATCH --output=qwen_moe_8gpu_%j.log

# =============================================================================
# Qwen MoE Realistic Routing - 8 GPUs on DGX
# =============================================================================
#
# This script runs MoE profiling with REALISTIC router weights from HuggingFace.
# It uses Qwen1.5-MoE-A2.7B router weights loaded into Megatron's TopKRouter.
#
# Configuration: EP=8, 60 experts, top-4 routing
#
# Usage: sbatch run_qwen_realistic_8gpu.sbatch
#        (run from the moe/ directory containing this script)
#
# =============================================================================

# SLURM_SUBMIT_DIR is the directory where sbatch was called
# MOE_DIR is the moe/ directory containing scripts/, patches/, configs/
MOE_DIR="${SLURM_SUBMIT_DIR}"

# Set enroot paths
export ENROOT_DATA_PATH="${HOME}/.enroot_data"
export ENROOT_CACHE_PATH="${HOME}/.enroot_cache"
export ENROOT_RUNTIME_PATH="${HOME}/.enroot_runtime"
mkdir -p "${ENROOT_DATA_PATH}" "${ENROOT_CACHE_PATH}" "${ENROOT_RUNTIME_PATH}"

# Parameters (can override with environment variables)
ITERATIONS=${ITERATIONS:-5}
NUM_LAYERS=${NUM_LAYERS:-8}
WARMUP=${WARMUP:-1}
NUM_GPUS=8

echo "================================================================================"
echo "Qwen MoE Realistic Routing - 8 GPUs (EP=8)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "Start time: $(date)"
echo ""
echo "Submit directory: ${SLURM_SUBMIT_DIR}"
echo "MOE directory: ${MOE_DIR}"
echo ""
echo "Configuration:"
echo "  Iterations: ${ITERATIONS}"
echo "  Warmup: ${WARMUP}"
echo "  Layers: ${NUM_LAYERS}"
echo "  GPUs: ${NUM_GPUS}"
echo "  Expert Parallelism: EP=${NUM_GPUS}"
echo "  Model: Qwen1.5-MoE-A2.7B router weights"
echo ""

# Paths
SQSH_IMAGE="${HOME}/images/megatron-trace-v3.sqsh"
OUTPUT_NAME="qwen_realistic_8gpu_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${HOME}/${OUTPUT_NAME}"
mkdir -p "${OUTPUT_DIR}"

echo "Squashfs image: ${SQSH_IMAGE}"
echo "MOE directory: ${MOE_DIR}"
echo "Output directory: ${OUTPUT_DIR}"
echo ""

# Verify required files exist
if [ ! -f "${MOE_DIR}/scripts/run_megatron_qwen_hf_router.py" ]; then
    echo "Error: ${MOE_DIR}/scripts/run_megatron_qwen_hf_router.py not found"
    exit 1
fi
if [ ! -f "${MOE_DIR}/patches/apply_router_traffic_patch.py" ]; then
    echo "Error: ${MOE_DIR}/patches/apply_router_traffic_patch.py not found"
    exit 1
fi

# Check if image exists
if [ ! -f "${SQSH_IMAGE}" ]; then
    echo "Warning: ${SQSH_IMAGE} not found"
    echo "Trying alternative image locations..."
    
    ALT_IMAGES=(
        "${HOME}/images/megatron-trace-gen.sqsh"
        "${HOME}/images/megatron-trace.sqsh"
    )
    
    for img in "${ALT_IMAGES[@]}"; do
        if [ -f "${img}" ]; then
            SQSH_IMAGE="${img}"
            echo "Found: ${SQSH_IMAGE}"
            break
        fi
    done
    
    if [ ! -f "${SQSH_IMAGE}" ]; then
        echo "Error: No suitable squashfs image found"
        echo "Available images in ${HOME}/images/:"
        ls -la "${HOME}/images/" 2>/dev/null || echo "  (directory not found)"
        exit 1
    fi
fi

# Create container
CONTAINER_NAME="qwen-moe-${SLURM_JOB_ID}"
echo "Creating enroot container: ${CONTAINER_NAME}"
enroot create --name "${CONTAINER_NAME}" "${SQSH_IMAGE}"

if [ $? -ne 0 ]; then
    echo "✗ Failed to create container"
    exit 1
fi

echo "================================================================================"
echo "Running Qwen MoE with realistic HF router weights"
echo "================================================================================"

# Run profiler
enroot start \
    --root \
    --rw \
    --mount "${MOE_DIR}:/workspace/moe" \
    --mount "${OUTPUT_DIR}:${OUTPUT_DIR}" \
    --mount "${HOME}/.cache:${HOME}/.cache" \
    "${CONTAINER_NAME}" \
    bash -c "
        set -e
        cd /workspace/moe
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        export HF_HOME=${HOME}/.cache/huggingface
        
        echo '=== Installing dependencies ==='
        pip install transformers safetensors huggingface_hub --root-user-action=ignore -q
        
        echo '=== Applying traffic patch ==='
        python patches/apply_router_traffic_patch.py
        
        echo '=== Creating traffic directory ==='
        mkdir -p ${OUTPUT_DIR}/traffic
        export MOE_TRAFFIC_SAVE_PATH=${OUTPUT_DIR}/traffic
        
        echo '=== Running profiler with HF router weights ==='
        torchrun --nproc_per_node=${NUM_GPUS} \
            scripts/run_megatron_qwen_hf_router.py \
            --output-dir ${OUTPUT_DIR} \
            --num-layers ${NUM_LAYERS} \
            --iterations ${ITERATIONS} \
            --warmup ${WARMUP}
        
        echo '=== Saving traffic distribution summary ==='
        python scripts/save_traffic_summary.py \
            ${OUTPUT_DIR} ${ITERATIONS} ${WARMUP} ${NUM_LAYERS} ${NUM_GPUS}
    "

EXIT_CODE=$?

# Cleanup container
echo "Removing container: ${CONTAINER_NAME}"
enroot remove -f "${CONTAINER_NAME}"

if [ ${EXIT_CODE} -eq 0 ]; then
    echo ""
    echo "================================================================================"
    echo "✓ Successfully generated Qwen MoE traces with realistic routing!"
    echo "================================================================================"
    echo "Output: ${OUTPUT_DIR}"
    echo ""
    echo "Generated files:"
    ls -lh "${OUTPUT_DIR}"/*.json 2>/dev/null | head -20
    echo ""
    echo "Traffic files:"
    ls "${OUTPUT_DIR}/traffic/" 2>/dev/null | wc -l
    echo ""
    
    # Show distribution sample
    if [ -f "${OUTPUT_DIR}/traffic_distribution_summary.json" ]; then
        echo "Distribution summary saved to: ${OUTPUT_DIR}/traffic_distribution_summary.json"
    fi
else
    echo ""
    echo "================================================================================"
    echo "✗ Failed to generate traces"
    echo "================================================================================"
    echo "Exit code: ${EXIT_CODE}"
fi

echo ""
echo "End time: $(date)"
echo ""
echo "================================================================================"
echo "Next steps:"
echo "================================================================================"
echo ""
echo "1. Copy traces back to gpu-os02:"
echo "   scp -r ${OUTPUT_DIR} gpu-os02:~/astra-sim-pytorch/oric/trace_generation/moe/"
echo ""
echo "2. View distribution summary:"
echo "   cat ${OUTPUT_DIR}/traffic_distribution_summary.json | python -m json.tool | head -50"
echo ""
