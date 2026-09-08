#!/usr/bin/env bash
# In-container / enroot launch (no Docker). NCCL is built into POC_CACHE.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NPROC="${POC_NPROC:-4}"
RESULTS_ROOT="${POC_RESULTS:-${SCRIPT_DIR}/results}"
CACHE_DIR="${POC_CACHE:-${SCRIPT_DIR}/.cache-container}"
export NCCL_SRC="${NCCL_SRC:-${CACHE_DIR}/nccl-src}"
export BUILDDIR="${BUILDDIR:-${CACHE_DIR}/nccl-2.19.3}"
PATCHED_NCCL="${POC_PATCHED_NCCL:-${BUILDDIR}/lib/libnccl.so.2}"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <out-dir-name> [benchmark.py args...]" >&2
  exit 2
fi
OUT_NAME="$1"
shift
OUT_DIR="${RESULTS_ROOT}/${OUT_NAME}"
mkdir -p "${OUT_DIR}" "${CACHE_DIR}"

{
  echo "hostname=$(hostname)"
  echo "user=$(id -un)"
  echo "pwd=$(pwd)"
  echo "gpus=${CUDA_VISIBLE_DEVICES:-}"
  echo "nvcc_gencode=${NVCC_GENCODE:-}"
  echo "ld_preload=${PATCHED_NCCL}"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv 2>/dev/null || true
  echo "----- topo -----"
  nvidia-smi topo -m 2>/dev/null || true
  echo "----- p2p -----"
  nvidia-smi topo -p2p r 2>/dev/null || true
} > "${OUT_DIR}/host_preflight.txt"

bash "${SCRIPT_DIR}/nccl_p2p_patch/build.sh"

export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_ALGO=Ring
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT}"
export LD_PRELOAD="${PATCHED_NCCL}"

exec torchrun --standalone --nproc_per_node="${NPROC}" --max-restarts=0 \
  "${SCRIPT_DIR}/benchmark.py" --out-dir "${OUT_DIR}" "$@"
