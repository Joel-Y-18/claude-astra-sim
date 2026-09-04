#!/usr/bin/env bash
# Prior DeepSeek b=256, S=4k bandwidth grid; completed E2E logs are retained.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for bw in 100 200 400; do
  log="$ROOT/tlos+baton/deepseek/results/logs/deepseek_v3_b256_s4k_baton_wait_${bw}gbps_e2e.log"
  if [[ -s "$log" ]]; then
    echo "already complete: b256 s4k ${bw} GB/s"
    continue
  fi
  bash "$ROOT/tlos+baton/run_deepseek_baton.sh" all 256 "$bw"
done
