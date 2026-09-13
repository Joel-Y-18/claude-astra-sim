#!/bin/bash
#SBATCH -p high
#SBATCH --job-name=reconfig-s3-8gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --time=03:00:00
#SBATCH --mem=256G
#SBATCH --no-requeue
#SBATCH --output=reconfig_s38gpu_%j.log
#SBATCH --error=reconfig_s38gpu_%j.log

set -uo pipefail

export ENROOT_DATA_PATH="${HOME}/.enroot_data"
export ENROOT_CACHE_PATH="${HOME}/.enroot_cache"
export ENROOT_RUNTIME_PATH="${HOME}/.enroot_runtime"
mkdir -p "${ENROOT_DATA_PATH}" "${ENROOT_CACHE_PATH}" "${ENROOT_RUNTIME_PATH}"

POC="${SLURM_SUBMIT_DIR:-${HOME}/oric/gpu2_reconfig_poc}"
SQSH_IMAGE="${POC_SQSH:-${HOME}/images/megatron-trace-v3.sqsh}"
CONTAINER_NAME="reconfig-s38-${SLURM_JOB_ID:-manual}"

echo "================================================================================"
echo "s3 8-GPU timings: 2 meshes x mb 8/16 x vanilla/0ms/0.1ms/8ms (16 runs)"
echo "================================================================================"
echo "Job ID: ${SLURM_JOB_ID:-none}"
echo "Node: ${SLURMD_NODENAME:-$(hostname)}"
echo "GPUs: ${CUDA_VISIBLE_DEVICES:-}"
echo "Start: $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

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
export POC_NPROC=8
export POC_MICROBATCHES_LIST='8 16'
export POC_VARIANTS='vanilla alt_0ms alt_0p1ms alt_8ms'
export NCCL_DEBUG=WARN
export NCCL_DEBUG_SUBSYS=INIT
export NCCL_ALGO=Ring
cd '${POC}'
chmod +x run_enroot.sh run_s3_8gpu_timings.sh nccl_p2p_patch/build.sh
exec ./run_s3_8gpu_timings.sh"
RC=$?

enroot remove -f "${CONTAINER_NAME}" 2>/dev/null || true
echo "End: $(date) rc=${RC}"
exit "${RC}"
