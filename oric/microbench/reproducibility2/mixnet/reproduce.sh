#!/usr/bin/env bash
# Rebuild or rerun the current correlated-Zipf full-MoE wall-time figure.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
PAPER="$ROOT/oric/microbench/paper_evaluation"
STUDY="$PAPER/artifacts/correlated_zipf_topology/16n"
SAVED_ROOT="$STUDY/full_moe_mc1_t1000"
SAVED_RESULTS="$SAVED_ROOT/results.csv"
BASELINE_WEIGHT="$ROOT/oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected/baton_v5_5_16d8_K8_uniform_mc1_T1000_seed0badf00d.json"
DRIVER="$PAPER/run_correlated_zipf_full_moe_evaluation.py"
PLOTTER="$PAPER/plot_correlated_zipf_full_moe.py"
VERIFY="$HERE/verify.py"
OUTPUT="$HERE/output"
LOCAL_FULL="$OUTPUT/full"
LOCAL_RESULTS="$LOCAL_FULL/results.csv"
SAVED_FIGURES="$OUTPUT/saved/figures"
LOCAL_FIGURES="$LOCAL_FULL/figures"
QWEN_SHA256="f0f9e0ac1710bf2f78aec3cd6cc6d63336cb3440e074027576c6fb8a7c8406ec"
QWEN3_INPUT="${QWEN3_INPUT:-$HOME/Downloads/traffic_matrix_ep128_8k_layer00.txt}"

find_run_python() {
  if [[ -n "${RUN_PYTHON:-}" ]]; then
    if "$RUN_PYTHON" "$DRIVER" --help >/dev/null 2>&1; then
      return
    fi
    echo "RUN_PYTHON cannot load the full-MoE driver: $RUN_PYTHON" >&2
    exit 1
  fi
  local candidate
  for candidate in \
    "$ROOT/extern/MLSynth/mlsynth_venv/bin/python" \
    "$(command -v python3)"
  do
    if [[ -x "$candidate" ]] && "$candidate" "$DRIVER" --help >/dev/null 2>&1; then
      RUN_PYTHON="$candidate"
      return
    fi
  done
  echo "No Python interpreter can load the full-MoE driver." >&2
  exit 1
}

find_plot_python() {
  if [[ -n "${PLOT_PYTHON:-}" ]]; then
    if "$PLOT_PYTHON" -c "import matplotlib, numpy" >/dev/null 2>&1; then
      return
    fi
    echo "PLOT_PYTHON must provide Matplotlib and NumPy: $PLOT_PYTHON" >&2
    exit 1
  fi
  local candidate
  for candidate in "$(command -v python3)" "$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
  do
    if [[ -x "$candidate" ]] && "$candidate" -c "import matplotlib, numpy" >/dev/null 2>&1; then
      PLOT_PYTHON="$candidate"
      return
    fi
  done
  echo "Plotting requires Python with Matplotlib and NumPy." >&2
  exit 1
}

check_qwen_input() {
  if [[ ! -f "$QWEN3_INPUT" ]]; then
    echo "missing Qwen3 source matrix: $QWEN3_INPUT" >&2
    echo "set QWEN3_INPUT to traffic_matrix_ep128_8k_layer00.txt" >&2
    exit 1
  fi
  local actual
  actual="$(shasum -a 256 "$QWEN3_INPUT" | awk '{print $1}')"
  if [[ "$actual" != "$QWEN_SHA256" ]]; then
    echo "Qwen3 source SHA-256 mismatch: expected $QWEN_SHA256, found $actual" >&2
    exit 1
  fi
}

check_frozen_inputs() {
  local required
  for required in \
    "$STUDY/summary.json" \
    "$STUDY/evaluation/analytical/graphs" \
    "$SAVED_ROOT/dsv3/graphs/optimized8_s0_seeddeadbeef.json" \
    "$SAVED_ROOT/qwen3/inputs/reduction.json" \
    "$SAVED_ROOT/qwen3/inputs/seeddeadbeef/expert_picks.npz" \
    "$SAVED_ROOT/qwen3/seeddeadbeef/topologies/optimized_routes_16n_8d.json" \
    "$BASELINE_WEIGHT" \
    "$SAVED_RESULTS"
  do
    if [[ ! -e "$required" ]]; then
      echo "missing frozen reproduction input: $required" >&2
      exit 1
    fi
  done
}

plot_and_verify() {
  local results="$1"
  local figures="$2"
  "$PLOT_PYTHON" "$PLOTTER" \
    --study-root "$STUDY" \
    --results "$results" \
    --output-dir "$figures"
  "$PLOT_PYTHON" "$VERIFY" \
    --results "$results" \
    --figure-dir "$figures" \
    --reference "$SAVED_RESULTS" \
    --no-et-root "$(dirname "$results")"
}

find_plot_python
export MPLBACKEND="${MPLBACKEND:-Agg}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/mixnet_repro_pycache}"

action="${1:-saved}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$action" in
  saved)
    if [[ $# -ne 0 ]]; then
      echo "saved mode takes no additional arguments" >&2
      exit 2
    fi
    check_frozen_inputs
    plot_and_verify "$SAVED_RESULTS" "$SAVED_FIGURES"
    ;;
  full)
    if [[ $# -ne 0 ]]; then
      echo "full mode takes no additional arguments" >&2
      exit 2
    fi
    check_frozen_inputs
    check_qwen_input
    find_run_python
    "$RUN_PYTHON" "$DRIVER" \
      --study-root "$STUDY" \
      --output-dir "$LOCAL_FULL" \
      --qwen-input "$QWEN3_INPUT"
    plot_and_verify "$LOCAL_RESULTS" "$LOCAL_FIGURES"
    ;;
  plot)
    if [[ $# -ne 0 ]]; then
      echo "plot mode takes no additional arguments" >&2
      exit 2
    fi
    check_frozen_inputs
    plot_and_verify "$LOCAL_RESULTS" "$LOCAL_FIGURES"
    ;;
  verify-saved)
    if [[ $# -ne 0 ]]; then
      echo "verify-saved mode takes no additional arguments" >&2
      exit 2
    fi
    check_frozen_inputs
    "$PLOT_PYTHON" "$VERIFY" \
      --results "$SAVED_RESULTS" \
      --figure-dir "$SAVED_ROOT/figures" \
      --reference "$SAVED_RESULTS" \
      --no-et-root "$SAVED_ROOT"
    ;;
  check)
    if [[ $# -ne 0 ]]; then
      echo "check mode takes no additional arguments" >&2
      exit 2
    fi
    check_frozen_inputs
    find_run_python
    "$PLOT_PYTHON" "$PLOTTER" --help >/dev/null
    if [[ -f "$QWEN3_INPUT" ]]; then
      check_qwen_input
      echo "Frozen inputs, interpreters, and Qwen3 source matrix are ready."
    else
      echo "Frozen inputs and interpreters are ready; set QWEN3_INPUT before a full rerun."
    fi
    ;;
  *)
    echo "usage: $0 {saved|full|plot|verify-saved|check}" >&2
    exit 2
    ;;
esac
