#!/usr/bin/env bash
# Rebuild or rerun the 16/32/64-GPU full-MoE inference figure.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
PAPER="$ROOT/oric/microbench/paper_evaluation"
INFERENCE_EVAL="$PAPER/inference"
SMALL_DRIVER="$INFERENCE_EVAL/run_inference_weighted_tree_16_32.py"
LARGE_DRIVER="$INFERENCE_EVAL/run_inference_full_moe_64.py"
PLOT="$INFERENCE_EVAL/plot_inference_full_moe_16_32_64.py"
VERIFY="$HERE/verify.py"
MANIFEST="$HERE/experiment.json"
SAVED_SMALL="$HERE/results/mc1_t1000/16_32/summary.csv"
SAVED_LARGE="$HERE/results/mc1_t1000/64/summary.csv"
WEIGHTS="$ROOT/oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected"
REFERENCE="$INFERENCE_EVAL/figures/inference_full_moe_16_32_64/inference_full_moe_normalized_to_switch_by_tokens.csv"
OUTPUT="$HERE/output"
LOCAL_SMALL="$OUTPUT/full/16_32"
LOCAL_LARGE="$OUTPUT/full/64"
LOCAL_FIGURES="$OUTPUT/full/figures"
SAVED_FIGURES="$OUTPUT/saved/figures"

find_run_python() {
  if [[ -n "${RUN_PYTHON:-}" ]]; then
    if "$RUN_PYTHON" "$SMALL_DRIVER" --help >/dev/null 2>&1; then
      return
    fi
    echo "RUN_PYTHON cannot load the inference driver: $RUN_PYTHON" >&2
    exit 1
  fi
  local candidate
  for candidate in \
    "$ROOT/extern/MLSynth/mlsynth_venv/bin/python" \
    "$(command -v python3)"
  do
    if [[ -x "$candidate" ]] && "$candidate" "$SMALL_DRIVER" --help >/dev/null 2>&1; then
      RUN_PYTHON="$candidate"
      return
    fi
  done
  echo "Full mode requires a Python interpreter that can load the inference drivers." >&2
  exit 1
}

find_plot_python() {
  if [[ -n "${PLOT_PYTHON:-}" ]]; then
    if "$PLOT_PYTHON" -c "import matplotlib" >/dev/null 2>&1; then
      return
    fi
    echo "PLOT_PYTHON does not provide Matplotlib: $PLOT_PYTHON" >&2
    exit 1
  fi
  local candidate
  for candidate in "$(command -v python3)" "$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
  do
    if [[ -x "$candidate" ]] && "$candidate" -c "import matplotlib" >/dev/null 2>&1; then
      PLOT_PYTHON="$candidate"
      return
    fi
  done
  echo "Plotting requires a Python interpreter with Matplotlib." >&2
  exit 1
}

plot_and_verify() {
  local small="$1"
  local large="$2"
  local figures="$3"
  "$PLOT_PYTHON" "$PLOT" \
    --small-summary "$small" \
    --large-summary "$large" \
    --output-dir "$figures"
  "$PLOT_PYTHON" "$VERIFY" \
    --repo-root "$ROOT" \
    --manifest "$MANIFEST" \
    --small-summary "$small" \
    --large-summary "$large" \
    --figure-dir "$figures" \
    --reference-csv "$REFERENCE"
}

find_plot_python
export MPLBACKEND="${MPLBACKEND:-Agg}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/inference_repro_pycache}"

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
    plot_and_verify "$SAVED_SMALL" "$SAVED_LARGE" "$SAVED_FIGURES"
    ;;
  full)
    if [[ $# -ne 0 ]]; then
      echo "full mode takes no additional arguments" >&2
      exit 2
    fi
    find_run_python
    "$RUN_PYTHON" "$SMALL_DRIVER" \
      --stage astra \
      --sizes 16,32 \
      --tokens 64,128,256 \
      --top-k 8,10,12 \
      --seeds 0xdeadbeef,0xcafebabe,0x12345678 \
      --phases both \
      --categories switch expander_no_opt expander_weighted_tree_load_balancer \
      --weights-dir "$WEIGHTS" \
      --jobs 4 \
      --output-dir "$LOCAL_SMALL"
    "$RUN_PYTHON" "$LARGE_DRIVER" \
      --tokens 64,128,256 \
      --top-k 8,10,12 \
      --seeds 0xdeadbeef,0xcafebabe,0x12345678 \
      --categories switch expander_no_opt expander_weighted_tree_load_balancer \
      --weights-dir "$WEIGHTS" \
      --jobs 3 \
      --output-dir "$LOCAL_LARGE"
    plot_and_verify "$LOCAL_SMALL/summary.csv" "$LOCAL_LARGE/summary.csv" "$LOCAL_FIGURES"
    ;;
  plot)
    if [[ $# -ne 0 ]]; then
      echo "plot mode takes no additional arguments" >&2
      exit 2
    fi
    plot_and_verify "$LOCAL_SMALL/summary.csv" "$LOCAL_LARGE/summary.csv" "$LOCAL_FIGURES"
    ;;
  verify-saved)
    if [[ $# -ne 0 ]]; then
      echo "verify-saved mode takes no additional arguments" >&2
      exit 2
    fi
    "$PLOT_PYTHON" "$VERIFY" \
      --repo-root "$ROOT" \
      --manifest "$MANIFEST" \
      --small-summary "$SAVED_SMALL" \
      --large-summary "$SAVED_LARGE" \
      --figure-dir "$SAVED_FIGURES" \
      --reference-csv "$REFERENCE"
    ;;
  dry-run)
    if [[ $# -ne 0 ]]; then
      echo "dry-run mode takes no additional arguments" >&2
      exit 2
    fi
    find_run_python
    "$RUN_PYTHON" "$SMALL_DRIVER" \
      --stage astra \
      --sizes 16,32 \
      --tokens 64,128,256 \
      --top-k 8,10,12 \
      --seeds 0xdeadbeef,0xcafebabe,0x12345678 \
      --phases both \
      --categories switch expander_no_opt expander_weighted_tree_load_balancer \
      --weights-dir "$WEIGHTS" \
      --jobs 4 \
      --output-dir "$OUTPUT/dry-run/16_32" \
      --dry-run
    "$RUN_PYTHON" "$LARGE_DRIVER" \
      --tokens 64,128,256 \
      --top-k 8,10,12 \
      --seeds 0xdeadbeef,0xcafebabe,0x12345678 \
      --categories switch expander_no_opt expander_weighted_tree_load_balancer \
      --weights-dir "$WEIGHTS" \
      --jobs 3 \
      --output-dir "$OUTPUT/dry-run/64" \
      --dry-run
    echo "Inference ASTRA command dry run completed without launching simulations."
    ;;
  check)
    if [[ $# -ne 0 ]]; then
      echo "check mode takes no additional arguments" >&2
      exit 2
    fi
    find_run_python
    for required in \
      "$SAVED_SMALL" \
      "$SAVED_LARGE" \
      "$REFERENCE" \
      "$MANIFEST" \
      "$WEIGHTS"
    do
      if [[ ! -e "$required" ]]; then
        echo "missing required inference input: $required" >&2
        exit 1
      fi
    done
    "$PLOT_PYTHON" -m py_compile "$PLOT" "$VERIFY"
    "$PLOT_PYTHON" "$PLOT" --help >/dev/null
    "$PLOT_PYTHON" "$VERIFY" \
      --repo-root "$ROOT" \
      --manifest "$MANIFEST" \
      --small-summary "$SAVED_SMALL" \
      --large-summary "$SAVED_LARGE" \
      --inputs-only
    echo "Inference reproduction environment and frozen inputs are ready."
    ;;
  *)
    echo "usage: $0 {saved|full|plot|verify-saved|dry-run|check}" >&2
    exit 2
    ;;
esac
