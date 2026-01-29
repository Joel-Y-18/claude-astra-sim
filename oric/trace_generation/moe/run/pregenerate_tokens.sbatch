#!/bin/bash
#SBATCH --job-name=pregenerate-tokens
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -p ISR1-PRE
#SBATCH --output=pregenerate_tokens_%j.log

echo "================================================================================"
echo "Pre-generating tokenized text inputs for MoE profiling"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo ""

# Use fixed paths
MOE_DIR="/labhome/oric/swg/megatron/moe"
SQSH_IMAGE="${HOME}/images/megatron-trace-v3.sqsh"

# Check image exists
if [ ! -f "${SQSH_IMAGE}" ]; then
    echo "ERROR: Container image not found: ${SQSH_IMAGE}"
    exit 1
fi

echo "Container: ${SQSH_IMAGE}"
echo "MOE directory: ${MOE_DIR}"
echo ""

# Disable Mellanox hook
export MELLANOX_VISIBLE_DEVICES=""

srun --export=ALL,MELLANOX_VISIBLE_DEVICES="" \
     --container-image="${SQSH_IMAGE}" \
     --container-mounts="${MOE_DIR}:/workspace/moe,${HOME}/.cache:${HOME}/.cache" \
     --no-container-entrypoint \
     bash -c '
        cd /workspace/moe
        
        echo "Installing dependencies..."
        pip install transformers huggingface_hub --root-user-action=ignore -q
        
        echo ""
        echo "Cleaning up old token files..."
        rm -f weights/tokenized_inputs_rank*.pt weights/tokenized_inputs.pt
        
        echo ""
        echo "Running token pre-generation (64 GPUs × 10 samples each)..."
        echo "Each sample will be FULL 4096 tokens with NO padding!"
        echo ""
        python scripts/pregenerate_tokens.py \
            --output-dir weights \
            --seq-length 4096 \
            --num-samples 10 \
            --num-gpus 64 \
            --model-id Qwen/Qwen2-57B-A14B \
            --force
        
        echo ""
        echo "Output files:"
        ls -la weights/tokenized_inputs_rank*.pt | head -5
        echo "..."
        echo "Total files: $(ls weights/tokenized_inputs_rank*.pt | wc -l)"
    '

EXIT_CODE=$?

echo ""
echo "================================================================================"
if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Successfully generated tokenized inputs!"
else
    echo "✗ Failed to generate tokens (exit code: $EXIT_CODE)"
fi
echo "================================================================================"
echo "End time: $(date)"
