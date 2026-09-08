#!/usr/bin/env bash
# Launch the gpu2 reconfiguration POC in an ephemeral unprivileged NVIDIA container.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE="${POC_IMAGE:-nvcr.io/nvidia/pytorch:23.10-py3@sha256:72d016011185c8e8c82442c87135def044f0f9707f9fd4ec1703a9e403ad4c35}"
GPU_DEVICES="${POC_GPUS:-0,1,2,3}"
NPROC="${POC_NPROC:-4}"
RESULTS_ROOT="${POC_RESULTS:-${SCRIPT_DIR}/results}"
CACHE_DIR="${POC_CACHE:-${SCRIPT_DIR}/.cache-container}"
PATCHED_NCCL="${POC_PATCHED_NCCL:-/cache/nccl-2.19.3/lib/libnccl.so.2}"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <out-dir-name> [benchmark.py args...]" >&2
  exit 2
fi
OUT_NAME="$1"
shift
OUT_DIR="${RESULTS_ROOT}/${OUT_NAME}"
mkdir -p "${OUT_DIR}" "${CACHE_DIR}"

GIT_COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
if git -C "${REPO_ROOT}" diff --quiet && git -C "${REPO_ROOT}" diff --cached --quiet; then
  GIT_DIRTY=0
else
  GIT_DIRTY=1
fi

LAUNCH="docker run --rm --gpus '\"device=${GPU_DEVICES}\"' --shm-size=16g --user $(id -u):$(id -g) LD_PRELOAD=${PATCHED_NCCL} ${IMAGE} torchrun --standalone --nproc_per_node=${NPROC} --max-restarts=0 /workspace/oric/gpu2_reconfig_poc/benchmark.py --out-dir /results ${*}"
{
  echo "hostname=$(hostname)"
  echo "git_commit=${GIT_COMMIT}"
  echo "git_dirty=${GIT_DIRTY}"
  echo "image=${IMAGE}"
  echo "gpus=${GPU_DEVICES}"
  echo "launch=${LAUNCH}"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
  echo "----- topo -----"
  nvidia-smi topo -m
  echo "----- p2p -----"
  nvidia-smi topo -p2p r
} > "${OUT_DIR}/host_preflight.txt"

echo "host_preflight written to ${OUT_DIR}/host_preflight.txt"

docker run --rm \
  --gpus '"device='"${GPU_DEVICES}"'"' \
  --shm-size=16g \
  --user "$(id -u):$(id -g)" \
  --mount type=bind,src="${REPO_ROOT}",dst=/workspace,readonly \
  --mount type=bind,src="${OUT_DIR}",dst=/results \
  --mount type=bind,src="${CACHE_DIR}",dst=/cache \
  -e HOME=/cache \
  -e XDG_CACHE_HOME=/cache \
  -e PYTHONPYCACHEPREFIX=/cache/pycache \
  -e TORCH_HOME=/cache/torch \
  -e PYTHONUNBUFFERED=1 \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -e NCCL_ASYNC_ERROR_HANDLING=1 \
  -e NCCL_ALGO=Ring \
  -e NCCL_DEBUG="${NCCL_DEBUG:-INFO}" \
  -e NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,P2P,GRAPH,NET}" \
  -e LD_PRELOAD="${PATCHED_NCCL}" \
  -e POC_GIT_COMMIT="${GIT_COMMIT}" \
  -e POC_GIT_DIRTY="${GIT_DIRTY}" \
  -e POC_IMAGE_DIGEST="${IMAGE}" \
  -e POC_LAUNCH_CMD="${LAUNCH}" \
  -e RECONFIG_DEBUG_SLEEP_S="${RECONFIG_DEBUG_SLEEP_S:-}" \
  -e RECONFIG_DEBUG_SLEEP_RANK="${RECONFIG_DEBUG_SLEEP_RANK:-}" \
  -e RECONFIG_DEBUG_SLEEP_MIN_STEP="${RECONFIG_DEBUG_SLEEP_MIN_STEP:-}" \
  -e RECONFIG_PEER_TIMEOUT_NS="${RECONFIG_PEER_TIMEOUT_NS:-}" \
  -e RECONFIG_TRACE="${RECONFIG_TRACE:-}" \
  -e NVCC_GENCODE="${NVCC_GENCODE:--gencode=arch=compute_70,code=sm_70}" \
  "${IMAGE}" \
  bash -c 'bash /workspace/oric/gpu2_reconfig_poc/nccl_p2p_patch/build.sh && exec torchrun --standalone --nproc_per_node="$0" --max-restarts=0 /workspace/oric/gpu2_reconfig_poc/benchmark.py --out-dir /results "$@"' \
  "${NPROC}" \
  "$@"
