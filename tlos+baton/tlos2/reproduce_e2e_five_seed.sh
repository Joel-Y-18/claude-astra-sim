#!/usr/bin/env bash
# Reproduce the five-realization Qwen2, Qwen3-Coder, and DeepSeek Figure 9 data.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
ACTION="${1:-check}"
BWS=(100 200 400)
QWEN_SEEDS=(0xdeadbeef 0xcafebabe 0xfeedface 0x12345678 0xa5a5a5a5)
DEEPSEEK_EXTRA_SEEDS=(0xdeadbeef 0xcafebabe 0xfeedface 0x12345678)

check_inputs() {
  local path
  for path in \
    tlos+baton/run_qwen2_s8k_fast.sh \
    tlos+baton/run_qwen3_coder_480b_fast.sh \
    tlos+baton/run_threeway_wait_e2e.sh \
    tlos+baton/run_torus_e2e.sh \
    tlos+baton/tlos2/summarize_e2e_five_seed.py; do
    [[ -f "$ROOT/$path" ]] || { echo "missing input: $path" >&2; exit 1; }
  done
  [[ -x "$PY" ]] || { echo "missing MLSynth Python: ${PY#$ROOT/}" >&2; exit 1; }
  command -v docker >/dev/null || { echo "docker is required" >&2; exit 1; }
  command -v rg >/dev/null || { echo "ripgrep is required" >&2; exit 1; }
  bash -n "$WORK/run_qwen2_s8k_fast.sh"
  bash -n "$WORK/run_qwen3_coder_480b_fast.sh"
  bash -n "$WORK/run_threeway_wait_e2e.sh"
  bash -n "$WORK/run_torus_e2e.sh"
  PYTHONPYCACHEPREFIX="${TMPDIR:-/tmp}/tlos2-e2e-pycache" \
    "$PY" -m py_compile "$WORK/tlos2/summarize_e2e_five_seed.py"
}

run_qwen_models() {
  local bw seed
  for bw in "${BWS[@]}"; do
    for seed in "${QWEN_SEEDS[@]}"; do
      bash "$WORK/run_qwen2_s8k_fast.sh" "$bw" "$seed"
      bash "$WORK/run_torus_e2e.sh" qwen2-s8k "$bw" "$seed"
      bash "$WORK/run_qwen3_coder_480b_fast.sh" "$bw" "$seed"
      bash "$WORK/run_torus_e2e.sh" qwen3-coder "$bw" "$seed"
    done
  done
}

run_qwen_coder() {
  local bw seed
  for bw in "${BWS[@]}"; do
    for seed in "${QWEN_SEEDS[@]}"; do
      bash "$WORK/run_qwen3_coder_480b_fast.sh" "$bw" "$seed"
      bash "$WORK/run_torus_e2e.sh" qwen3-coder "$bw" "$seed"
    done
  done
}

run_deepseek() {
  local bw seed suffix
  for bw in "${BWS[@]}"; do
    bash "$WORK/run_threeway_wait_e2e.sh" deepseek switch "$bw"
    bash "$WORK/run_threeway_wait_e2e.sh" deepseek baton "$bw"
    bash "$WORK/run_torus_e2e.sh" deepseek "$bw"
    for seed in "${DEEPSEEK_EXTRA_SEEDS[@]}"; do
      suffix="_seed${seed}"
      TLOS2_WAIT_SEED="$seed" TLOS2_RESULT_SUFFIX="$suffix" \
        bash "$WORK/run_threeway_wait_e2e.sh" deepseek switch "$bw"
      TLOS2_WAIT_SEED="$seed" TLOS2_RESULT_SUFFIX="$suffix" \
        bash "$WORK/run_threeway_wait_e2e.sh" deepseek baton "$bw"
      bash "$WORK/run_torus_e2e.sh" deepseek "$bw" "$seed"
    done
  done
}

summarize() {
  "$PY" "$WORK/tlos2/summarize_e2e_five_seed.py" write
  "$PY" "$WORK/tlos2/summarize_e2e_five_seed.py" check
}

case "$ACTION" in
  check) check_inputs; "$PY" "$WORK/tlos2/summarize_e2e_five_seed.py" check ;;
  run) check_inputs; run_qwen_models; run_deepseek ;;
  run-coder) check_inputs; run_qwen_coder; summarize ;;
  summarize) check_inputs; summarize ;;
  all) check_inputs; run_qwen_models; run_deepseek; summarize ;;
  *) echo "usage: $0 [check|run|run-coder|summarize|all]" >&2; exit 2 ;;
esac
