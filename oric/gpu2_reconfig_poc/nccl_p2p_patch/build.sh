#!/usr/bin/env bash
# Restart-safe in-container build of patched NCCL 2.19.3 (sm_70). No apt.
set -euo pipefail

PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${NCCL_SRC:-/cache/nccl-src}"
BUILDDIR="${BUILDDIR:-/cache/nccl-2.19.3}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
STAMP="${SRC}/.reconfig-applied"
SO="${BUILDDIR}/lib/libnccl.so.2"

if [[ ! -d "${SRC}/src" ]]; then
  echo "NCCL sources missing at ${SRC}; cloning v2.19.3-1."
  git clone --branch v2.19.3-1 --depth 1 https://github.com/NVIDIA/nccl.git "${SRC}"
fi

rm -rf "${SRC}/src/reconfig"
mkdir -p "${SRC}/src/reconfig"
cp -a "${PATCH_DIR}/src/reconfig/." "${SRC}/src/reconfig/"

if [[ ! -f "${STAMP}" ]]; then
  cd "${SRC}"
  if grep -q 'reconfigGateBeforeLaunch' src/enqueue.cc 2>/dev/null; then
    echo "NCCL sources already contain the reconfig hook; stamping."
  else
    git apply --whitespace=nowarn \
      "${PATCH_DIR}/0001-plan-tag.patch" \
      "${PATCH_DIR}/0002-launch-hook.patch" \
      "${PATCH_DIR}/0003-destroy.patch" \
      "${PATCH_DIR}/0004-makefile.patch"
  fi
  touch "${STAMP}"
fi

nproc_make="$(nproc 2>/dev/null || echo 4)"
NVCC_GENCODE="${NVCC_GENCODE:--gencode=arch=compute_70,code=sm_70}"
GENCODE_STAMP="${BUILDDIR}/.nvcc_gencode"
SRC_HASH="$(cat "${PATCH_DIR}/src/reconfig/"* 2>/dev/null | sha256sum | awk '{print $1}')"
SRC_HASH_STAMP="${BUILDDIR}/.reconfig_src_hash"
if [[ -e "${SO}" && -f "${GENCODE_STAMP}" && "$(cat "${GENCODE_STAMP}")" != "${NVCC_GENCODE}" ]]; then
  echo "NVCC_GENCODE changed; rebuilding NCCL into ${BUILDDIR}"
  rm -rf "${BUILDDIR}"
fi
if [[ -e "${SO}" ]] && { [[ ! -f "${SRC_HASH_STAMP}" ]] || [[ "$(cat "${SRC_HASH_STAMP}")" != "${SRC_HASH}" ]]; }; then
  echo "reconfig sources changed; rebuilding reconfig objects"
  rm -f "${BUILDDIR}/obj/reconfig/"*.o "${BUILDDIR}/obj/reconfig/"*.d
  rm -f "${SO}"
fi
make -C "${SRC}" src.build \
  BUILDDIR="${BUILDDIR}" \
  CUDA_HOME="${CUDA_HOME}" \
  NVCC_GENCODE="${NVCC_GENCODE}" \
  -j"${nproc_make}"

if [[ ! -e "${SO}" ]]; then
  echo "build did not produce ${SO}" >&2
  ls -la "${BUILDDIR}/lib" >&2 || true
  exit 1
fi
echo "${NVCC_GENCODE}" > "${GENCODE_STAMP}"
echo "${SRC_HASH}" > "${SRC_HASH_STAMP}"
echo "patched NCCL: ${SO} -> $(readlink -f "${SO}")"
