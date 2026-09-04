#!/usr/bin/env bash
# Run the prior Qwen sequence/bandwidth grid.  Completed E2E logs are kept.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for seq in 4096 8192 16384; do
  case "$seq" in
    4096) tag=s4k ;;
    8192) tag=s8k ;;
    16384) tag=s16k ;;
  esac
  for bw in 100 200 400; do
    log="$ROOT/tlos+baton/results/logs/qwen_b1024_${tag}_baton_wait_${bw}gbps_e2e.log"
    if [[ -s "$log" ]]; then
      echo "already complete: seq=${seq}, bw=${bw}"
      continue
    fi
    bash "$ROOT/tlos+baton/run_qwen_baton.sh" all "$seq" "$bw"
  done
done
