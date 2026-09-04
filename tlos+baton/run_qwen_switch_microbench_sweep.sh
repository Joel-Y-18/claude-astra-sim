#!/usr/bin/env bash
# Complete the matched Qwen shared-switch microbenchmark grid.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
for seq in 4096 8192 16384; do
  for bw in 100 200 400; do
    bash "$ROOT/tlos+baton/run_qwen_switch_microbench.sh" "$seq" "$bw"
  done
done
