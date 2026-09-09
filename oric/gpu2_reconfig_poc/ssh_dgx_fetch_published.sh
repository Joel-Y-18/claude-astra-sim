#!/usr/bin/env bash
# Pull compact 79122 summaries from DGX into published_results/ (git-tracked).
set -euo pipefail
HOST="${DGX_HOST:-132.68.48.156}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE_SWEEP="${1:-oric/gpu2_reconfig_poc/results/s38mb_20260909T192946Z}"
DEST="${SRC}/published_results/s38mb_20260909T192946Z_job79122"
mkdir -p "${DEST}"

rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
  --include '*/' \
  --include 'summary.json' \
  --include 'summary_print.json' \
  --include 's3_8gpu_mb_table.txt' \
  --include 'provenance.r0.json' \
  --exclude '*' \
  "${HOST}:${REMOTE_SWEEP}/" "${DEST}/"

echo "fetched into ${DEST}"
find "${DEST}" -type f | sort
du -sh "${DEST}"
