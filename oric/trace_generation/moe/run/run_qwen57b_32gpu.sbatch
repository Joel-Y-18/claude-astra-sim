#!/bin/bash
#SBATCH -p ISR1-PRE
#SBATCH --job-name=qwen57b-32gpu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --time=04:00:00
#SBATCH --mem=480G
#SBATCH --output=qwen57b_32gpu_%j.log

# =============================================================================
# Qwen2-57B-A14B MoE - 32 GPUs (4 nodes × 8 GPUs)
# =============================================================================
#
# Full Qwen2-57B-A14B configuration:
#   - 28 layers
#   - 64 experts, top-8 routing
#   - 3584 hidden size
#   - EP=32 (Expert Parallelism across all GPUs)
#   - Downloads router weights from HuggingFace Qwen2-57B-A14B
#
# =============================================================================

# Use fixed path (sbatch copies script to spool, so BASH_SOURCE doesn't work)
MOE_DIR="/labhome/oric/swg/megatron/moe"

# Set enroot paths
export ENROOT_DATA_PATH="${HOME}/.enroot_data"
export ENROOT_CACHE_PATH="${HOME}/.enroot_cache"
export ENROOT_RUNTIME_PATH="${HOME}/.enroot_runtime"
mkdir -p "${ENROOT_DATA_PATH}" "${ENROOT_CACHE_PATH}" "${ENROOT_RUNTIME_PATH}"

# Parameters
ITERATIONS=${ITERATIONS:-3}
NUM_LAYERS=${NUM_LAYERS:-28}
WARMUP=${WARMUP:-1}
NODES=4
GPUS_PER_NODE=8
TOTAL_GPUS=$((NODES * GPUS_PER_NODE))

# Get master node info
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=${MASTER_PORT:-29500}

# Paths
SQSH_IMAGE="${HOME}/images/megatron-trace-v3.sqsh"
OUTPUT_NAME="qwen57b_32gpu_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${MOE_DIR}/${OUTPUT_NAME}"

# Only print from node 0
if [ "${SLURM_NODEID:-0}" = "0" ]; then
    echo "================================================================================"
    echo "Qwen2-57B-A14B MoE - 32 GPUs (4 nodes × 8 GPUs)"
    echo "================================================================================"
    echo "Job ID: ${SLURM_JOB_ID}"
    echo "Nodes: ${SLURM_JOB_NODELIST}"
    echo "Master: ${MASTER_ADDR}:${MASTER_PORT}"
    echo "Start time: $(date)"
    echo ""
    echo "Configuration:"
    echo "  Iterations: ${ITERATIONS}"
    echo "  Warmup: ${WARMUP}"
    echo "  Layers: ${NUM_LAYERS}"
    echo "  Total GPUs: ${TOTAL_GPUS}"
    echo "  Expert Parallelism: EP=${TOTAL_GPUS}"
    echo "  Model: Qwen2-57B-A14B (64 experts, top-8)"
    echo ""
    echo "Squashfs image: ${SQSH_IMAGE}"
    echo "MOE directory: ${MOE_DIR}"
    echo "Output directory: ${OUTPUT_DIR}"
    echo ""
    
    mkdir -p "${OUTPUT_DIR}"
    
    # Verify required files
    if [ ! -f "${MOE_DIR}/scripts/run_megatron_qwen_hf_router.py" ]; then
        echo "Error: ${MOE_DIR}/scripts/run_megatron_qwen_hf_router.py not found"
        exit 1
    fi
    
    # Check image
    if [ ! -f "${SQSH_IMAGE}" ]; then
        ALT_IMAGES=("${HOME}/images/megatron-trace-gen.sqsh" "${HOME}/images/megatron-trace.sqsh")
        for img in "${ALT_IMAGES[@]}"; do
            if [ -f "${img}" ]; then
                SQSH_IMAGE="${img}"
                echo "Found: ${SQSH_IMAGE}"
                break
            fi
        done
        if [ ! -f "${SQSH_IMAGE}" ]; then
            echo "Error: No suitable squashfs image found"
            exit 1
        fi
    fi
    
    echo "================================================================================"
    echo "Running Qwen2-57B MoE on ${TOTAL_GPUS} GPUs"
    echo "================================================================================"
fi

# All nodes need these checks (but silently)
if [ ! -f "${SQSH_IMAGE}" ]; then
    ALT_IMAGES=("${HOME}/images/megatron-trace-gen.sqsh" "${HOME}/images/megatron-trace.sqsh")
    for img in "${ALT_IMAGES[@]}"; do
        if [ -f "${img}" ]; then
            SQSH_IMAGE="${img}"
            break
        fi
    done
    if [ ! -f "${SQSH_IMAGE}" ]; then
        exit 1
    fi
fi
mkdir -p "${OUTPUT_DIR}"

# Patch ready file for synchronization
PATCH_READY_FILE="${OUTPUT_DIR}/.patch_ready"
rm -f "${PATCH_READY_FILE}"

# Run on all nodes with srun
srun --container-image="${SQSH_IMAGE}" \
     --container-mounts="${MOE_DIR}:/workspace/moe,${OUTPUT_DIR}:${OUTPUT_DIR},${HOME}/.cache:${HOME}/.cache" \
     --no-container-mount-home \
     --export=ALL,PATCH_READY_FILE=${PATCH_READY_FILE} \
     bash -c '
        set -e
        cd /workspace/moe
        
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        export HF_HOME='"${HOME}"'/.cache/huggingface
        export MASTER_ADDR='"${MASTER_ADDR}"'
        export MASTER_PORT='"${MASTER_PORT}"'
        export WORLD_SIZE='"${TOTAL_GPUS}"'
        export NODE_RANK=${SLURM_NODEID}
        export LOCAL_RANK=${SLURM_LOCALID}
        export RANK=$((NODE_RANK * '"${GPUS_PER_NODE}"' + LOCAL_RANK))
        
        # Debug: capture Python tracebacks
        export TORCH_DISTRIBUTED_DEBUG=DETAIL
        export PYTHONFAULTHANDLER=1
        export TORCH_SHOW_CPP_STACKTRACES=1
        
        # NCCL configuration for multi-node with InfiniBand
        export NCCL_DEBUG=INFO
        export NCCL_IB_DISABLE=0
        export NCCL_NET_GDR_LEVEL=5
        export NCCL_P2P_DISABLE=0
        export NCCL_SHM_DISABLE=0
        # Force IB HCA and use management ethernet for socket fallback
        export NCCL_IB_HCA=mlx5
        export NCCL_SOCKET_IFNAME=eno8303
        
        # Each node needs to install deps and apply patch (container is per-node)
        # Only local_rank 0 on each node does the setup
        if [ ${LOCAL_RANK} -eq 0 ]; then
            echo "[Node ${NODE_RANK}] Installing dependencies..."
            pip install transformers safetensors huggingface_hub --root-user-action=ignore -q
            
            echo "[Node ${NODE_RANK}] Applying traffic patch..."
            python patches/apply_router_traffic_patch.py
            
            # Only global rank 0 creates the output dir and signals
            if [ ${RANK} -eq 0 ]; then
                mkdir -p '"${OUTPUT_DIR}"'/traffic
                touch ${PATCH_READY_FILE}
                echo "=== Patch ready on all nodes ==="
            fi
        fi
        
        # All ranks wait for setup to complete (small delay for local setup)
        sleep 3
        
        export MOE_TRAFFIC_SAVE_PATH='"${OUTPUT_DIR}"'/traffic
        
        echo "[Node ${SLURM_NODEID}] Starting torchrun..."
        
        torchrun \
            --nnodes='"${NODES}"' \
            --nproc_per_node='"${GPUS_PER_NODE}"' \
            --node_rank=${SLURM_NODEID} \
            --master_addr='"${MASTER_ADDR}"' \
            --master_port='"${MASTER_PORT}"' \
            scripts/run_megatron_qwen_hf_router.py \
            --output-dir '"${OUTPUT_DIR}"' \
            --num-layers '"${NUM_LAYERS}"' \
            --iterations '"${ITERATIONS}"' \
            --warmup '"${WARMUP}"' \
            --num-experts 64 \
            --topk 8 \
            --hidden-size 3584 \
            --seq-length 4096 \
            --hf-model Qwen/Qwen2-57B-A14B
    '

EXIT_CODE=$?

# Only print summary from node 0
if [ "${SLURM_NODEID:-0}" = "0" ]; then
    if [ ${EXIT_CODE} -eq 0 ]; then
        echo ""
        echo "================================================================================"
        echo "✓ Successfully generated Qwen2-57B MoE traces!"
        echo "================================================================================"
        echo "Output: ${OUTPUT_DIR}"
        
        # Save summary on master
        if [ -d "${OUTPUT_DIR}/traffic" ]; then
            echo ""
            echo "Traffic files:"
            ls "${OUTPUT_DIR}/traffic/" | wc -l
        fi
    else
        echo ""
        echo "================================================================================"
        echo "✗ Failed to generate traces (exit code: ${EXIT_CODE})"
        echo "================================================================================"
    fi
    
    echo ""
    echo "End time: $(date)"
    echo ""
    echo "================================================================================"
    echo "Next steps:"
    echo "================================================================================"
    echo "scp -r ${OUTPUT_DIR} gpu-os02:~/astra-sim-pytorch/oric/trace_generation/moe/"
fi
