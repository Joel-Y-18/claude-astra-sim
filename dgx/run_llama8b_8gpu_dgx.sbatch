#!/bin/bash
#SBATCH -p high
#SBATCH --job-name=llama8b-8gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --time=02:00:00
#SBATCH --mem=256G
#SBATCH --output=trace_gen_8gpu_%j.log

# Set enroot paths to use home directory
export ENROOT_DATA_PATH="${HOME}/.enroot_data"
export ENROOT_CACHE_PATH="${HOME}/.enroot_cache"
export ENROOT_RUNTIME_PATH="${HOME}/.enroot_runtime"
mkdir -p "${ENROOT_DATA_PATH}" "${ENROOT_CACHE_PATH}" "${ENROOT_RUNTIME_PATH}"

echo "================================================================================"
echo "Llama-8B Trace Generation on DGX - 8 GPUs (TP=2, PP=2, DP=2)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURMD_NODENAME}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES}"
echo "Start time: $(date)"
echo ""
echo "Enroot data path: ${ENROOT_DATA_PATH}"
echo ""

# Paths
SQSH_IMAGE="${HOME}/images/megatron-trace-gen.sqsh"
WORK_DIR="${HOME}/oric"
OUTPUT_DIR="${HOME}/llama8b_traces_8gpu_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUTPUT_DIR}"

echo "Squashfs image: ${SQSH_IMAGE}"
echo "Working directory: ${WORK_DIR}"
echo "Output directory: ${OUTPUT_DIR}"
echo ""

# Configuration
CONFIG="tp2_pp2_dp2"

echo "================================================================================"
echo "Running configuration: ${CONFIG} on 8 GPUs"
echo "================================================================================"

CONFIG_OUTPUT="${OUTPUT_DIR}/${CONFIG}"
mkdir -p "${CONFIG_OUTPUT}"

# Create unique container name
CONTAINER_NAME="megatron-trace-${CONFIG}-${SLURM_JOB_ID}"

# Create container from squashfs
echo "Creating enroot container: ${CONTAINER_NAME}"
enroot create --name "${CONTAINER_NAME}" "${SQSH_IMAGE}"

if [ $? -ne 0 ]; then
    echo "✗ Failed to create container"
    exit 1
fi

# Run with enroot (bypass srun/pyxis)
echo "Running torchrun inside container with 8 GPUs..."
enroot start \
    --root \
    --rw \
    --mount "${WORK_DIR}:${WORK_DIR}" \
    --mount "${CONFIG_OUTPUT}:${CONFIG_OUTPUT}" \
    "${CONTAINER_NAME}" \
    bash -c "
        cd ${WORK_DIR}
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        torchrun --nproc_per_node=8 \
            trace_generation/pytorch_trace_generation/run_megatron_with_profiler.py \
            --config trace_generation/megatron_trace_generation_config/megatron_llama_small_8b_${CONFIG}.json \
            --output-dir ${CONFIG_OUTPUT} \
            --iterations 1
    "

EXIT_CODE=$?

# Cleanup container
echo "Removing container: ${CONTAINER_NAME}"
enroot remove -f "${CONTAINER_NAME}"

if [ ${EXIT_CODE} -eq 0 ]; then
    echo "✓ Successfully generated traces for ${CONFIG}"
    echo "  Output: ${CONFIG_OUTPUT}"
    ls -lh "${CONFIG_OUTPUT}"/*.json 2>/dev/null | head -10
else
    echo "✗ Failed to generate traces for ${CONFIG}"
fi

echo ""
echo "================================================================================"
echo "✓ Trace generation complete!"
echo "================================================================================"
echo "End time: $(date)"
echo "All traces saved to: ${OUTPUT_DIR}"
echo ""
echo "To copy back to gpu-os02:"
echo "  scp -r ${OUTPUT_DIR} gpu-os02:~/astra-sim-pytorch/oric/trace_generation/pytorch_trace_generation/"

