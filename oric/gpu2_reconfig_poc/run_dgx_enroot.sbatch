#!/bin/bash
#SBATCH -p high
#SBATCH --job-name=reconfig-gate-4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --mem=128G
#SBATCH --no-requeue
#SBATCH --output=reconfig_dgx_%j.log
#SBATCH --error=reconfig_dgx_%j.log

# 4-GPU DP=2/PP=2 NCCL reconfig gate on dpl-dgx01 via enroot (same pattern as llama traces).
set -uo pipefail

export ENROOT_DATA_PATH="${HOME}/.enroot_data"
export ENROOT_CACHE_PATH="${HOME}/.enroot_cache"
export ENROOT_RUNTIME_PATH="${HOME}/.enroot_runtime"
mkdir -p "${ENROOT_DATA_PATH}" "${ENROOT_CACHE_PATH}" "${ENROOT_RUNTIME_PATH}"

POC="${SLURM_SUBMIT_DIR:-${HOME}/oric/gpu2_reconfig_poc}"
SQSH_IMAGE="${POC_SQSH:-${HOME}/images/megatron-trace-v3.sqsh}"
CONTAINER_NAME="reconfig-gate-${SLURM_JOB_ID:-manual}"

echo "================================================================================"
echo "NCCL reconfig gate proofs on DGX (4 GPUs)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-none}"
echo "Node: ${SLURMD_NODENAME:-$(hostname)}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES:-}"
echo "POC: ${POC}"
echo "Image: ${SQSH_IMAGE}"
echo "Start: $(date)"
echo ""

nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv
echo "----- topo -----"
nvidia-smi topo -m
echo "----- p2p -----"
nvidia-smi topo -p2p r

CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')"
ARCH="${CAP/./}"
export NVCC_GENCODE="${NVCC_GENCODE:--gencode=arch=compute_${ARCH},code=sm_${ARCH}}"
echo "NVCC_GENCODE=${NVCC_GENCODE}"

mkdir -p "${POC}/.cache-container" "${POC}/results"
enroot remove -f "${CONTAINER_NAME}" 2>/dev/null || true
enroot create --name "${CONTAINER_NAME}" "${SQSH_IMAGE}"

enroot start \
  --root \
  --rw \
  --mount "${POC}:${POC}" \
  "${CONTAINER_NAME}" \
  bash -lc "export NVCC_GENCODE='${NVCC_GENCODE}'
export POC_RUNNER=./run_enroot.sh
export POC_NPROC=4
export NCCL_DEBUG=WARN
export NCCL_DEBUG_SUBSYS=INIT
export NCCL_ALGO=Ring
cd '${POC}'
chmod +x run_enroot.sh run_gate_proofs.sh nccl_p2p_patch/build.sh
exec ./run_gate_proofs.sh"
RC=$?

enroot remove -f "${CONTAINER_NAME}" 2>/dev/null || true
echo "End: $(date) rc=${RC}"
exit "${RC}"
