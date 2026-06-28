#!/usr/bin/env bash
set -euo pipefail

rank="${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-${SLURM_PROCID:-0}}}"
profile_rank="${PROFILE_RANK:-1}"

if [[ "$rank" != "$profile_rank" ]]; then
  exec "$@"
fi

if ! command -v ncu >/dev/null 2>&1; then
  echo "error: ncu is not on PATH" >&2
  exit 1
fi

out_dir="${PROFILE_DIR:-profiles}"
mkdir -p "$out_dir"

exec ncu \
  --force-overwrite \
  --kernel-name-base demangled \
  --kernel-name 'regex:gather_rows.*' \
  --launch-count 1 \
  --section LaunchStats \
  --section Occupancy \
  --section SpeedOfLight \
  --section MemoryWorkloadAnalysis \
  --section InstructionStats \
  --export "${out_dir}/relay_rank${rank}" \
  "$@"
