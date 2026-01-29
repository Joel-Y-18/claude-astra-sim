#!/bin/bash
#SBATCH --job-name=predownload-weights
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -p ISR1-ALL
#SBATCH --output=predownload_%j.log

# Pre-download Qwen2-57B-A14B router weights
# Downloads one shard at a time (~4GB), extracts router, deletes shard
# Final cache file is ~26MB in moe/weights/

echo "=============================================="
echo "Pre-downloading Qwen2-57B-A14B Router Weights"
echo "=============================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Time: $(date)"
echo ""

# Use fixed path (sbatch copies script to spool, so BASH_SOURCE doesn't work)
SCRIPT_DIR="/labhome/oric/swg/megatron/moe"
echo "Working directory: $SCRIPT_DIR"

# Disable Mellanox hook (fails on ISR1-ALL nodes)
export MELLANOX_VISIBLE_DEVICES=""

# Run with container
srun --export=ALL,MELLANOX_VISIBLE_DEVICES="" \
     --container-image="${HOME}/images/megatron-trace-v3.sqsh" \
     --container-mounts="${SCRIPT_DIR}:/workspace/moe" \
     --no-container-entrypoint \
     bash -c '
        cd /workspace/moe
        
        echo "Installing dependencies..."
        pip install transformers safetensors huggingface_hub --root-user-action=ignore -q
        
        echo ""
        echo "Starting download..."
        python scripts/predownload_router_weights.py
        
        echo ""
        echo "Checking weights directory..."
        ls -la weights/
     '

echo ""
echo "=============================================="
echo "Completed at: $(date)"
echo "=============================================="
