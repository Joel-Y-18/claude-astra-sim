#!/bin/bash
#SBATCH -p high
#SBATCH --job-name=reconfig-tp2pp2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --mem=128G
#SBATCH --no-requeue
#SBATCH --output=reconfig_tp2pp2_%j.log
#SBATCH --error=reconfig_tp2pp2_%j.log

set -uo pipefail

export ENROOT_DATA_PATH="${HOME}/.enroot_data"
export ENROOT_CACHE_PATH="${HOME}/.enroot_cache"
export ENROOT_RUNTIME_PATH="${HOME}/.enroot_runtime"
mkdir -p "${ENROOT_DATA_PATH}" "${ENROOT_CACHE_PATH}" "${ENROOT_RUNTIME_PATH}"

POC="${SLURM_SUBMIT_DIR:-${HOME}/oric/gpu2_reconfig_poc}"
SQSH_IMAGE="${POC_SQSH:-${HOME}/images/megatron-trace-v3.sqsh}"
CONTAINER_NAME="reconfig-tp2pp2-${SLURM_JOB_ID:-manual}"

echo "================================================================================"
echo "s3 TP=2 PP=2 DP=1, 8 microbatches, vanilla / 0ms / 8ms (4 GPUs)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-none}"
echo "Node: ${SLURMD_NODENAME:-$(hostname)}"
echo "Start: $(date)"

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
export POC_MICROBATCHES=8
export NCCL_DEBUG=WARN
export NCCL_DEBUG_SUBSYS=INIT
export NCCL_ALGO=Ring
cd '${POC}'
chmod +x run_enroot.sh run_s3_tp2pp2.sh nccl_p2p_patch/build.sh
exec ./run_s3_tp2pp2.sh"
RC=$?

enroot remove -f "${CONTAINER_NAME}" 2>/dev/null || true
echo "End: $(date) rc=${RC}"
exit "${RC}"
