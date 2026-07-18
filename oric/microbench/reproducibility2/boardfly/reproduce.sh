#!/usr/bin/env bash
# Reproduce the Boardfly dispatch training/inference figure.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
BOARD="$ROOT/oric/microbench/boardfly"
DRIVER="$BOARD/run_inference_dispatch_evaluation.py"
PLOT="$BOARD/plot_dispatch_training_inference_panels.py"
VERIFY="$HERE/verify.py"
SAVED_TRAINING="$BOARD/results/dispatch_5k"
SAVED_INFERENCE="$BOARD/results/inference_256"
WEIGHTS="$SAVED_TRAINING"
TOPOLOGY="$BOARD/generated/boardfly_256b_32g_seedb04df17.json"
TRAFFIC="$ROOT/extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
REFERENCE="$BOARD/results/dispatch_training_inference/figures/training_inference_dispatch_side_by_side.csv"
OUTPUT="$HERE/output"
LOCAL_TRAINING="$OUTPUT/full/dispatch_5k"
LOCAL_INFERENCE="$OUTPUT/full/inference_256"
LOCAL_FIGURES="$OUTPUT/full/figures"
SAVED_FIGURES="$OUTPUT/saved/figures"

find_route_python() {
  if [[ -n "${ROUTE_PYTHON:-}" ]]; then
    if "$ROUTE_PYTHON" "$DRIVER" --help >/dev/null 2>&1; then
      return
    fi
    echo "ROUTE_PYTHON cannot load the Boardfly driver: $ROUTE_PYTHON" >&2
    exit 1
  fi
  local candidate
  for candidate in \
    "$ROOT/extern/MLSynth/mlsynth_venv/bin/python" \
    "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3" \
    "$(command -v python3)"
  do
    if [[ -x "$candidate" ]] && "$candidate" "$DRIVER" --help >/dev/null 2>&1; then
      ROUTE_PYTHON="$candidate"
      return
    fi
  done
  echo "Boardfly full mode requires a Python interpreter that can load the analytical driver." >&2
  exit 1
}

find_report_python() {
  if [[ -n "${REPORT_PYTHON:-}" ]]; then
    if "$REPORT_PYTHON" -c "import reportlab" >/dev/null 2>&1; then
      return
    fi
    echo "REPORT_PYTHON does not provide reportlab: $REPORT_PYTHON" >&2
    exit 1
  fi
  local candidate
  for candidate in \
    "$ROOT/extern/MLSynth/mlsynth_venv/bin/python" \
    "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3" \
    "$(command -v python3)"
  do
    if [[ -x "$candidate" ]] && "$candidate" -c "import reportlab" >/dev/null 2>&1; then
      REPORT_PYTHON="$candidate"
      return
    fi
  done
  echo "Boardfly plotting requires a Python interpreter with reportlab." >&2
  exit 1
}

plot_and_verify() {
  local training_dir="$1"
  local inference_dir="$2"
  local figure_dir="$3"
  "$REPORT_PYTHON" "$PLOT" \
    --training-dir "$training_dir" \
    --inference-dir "$inference_dir" \
    --output-dir "$figure_dir"
  "$REPORT_PYTHON" "$VERIFY" \
    --training-dir "$training_dir" \
    --inference-dir "$inference_dir" \
    --figure-dir "$figure_dir" \
    --reference-csv "$REFERENCE" \
    --topology "$TOPOLOGY" \
    --traffic "$TRAFFIC" \
    --weights-root "$WEIGHTS"
}

find_report_python
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/boardfly_pycache}"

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
    plot_and_verify "$SAVED_TRAINING" "$SAVED_INFERENCE" "$SAVED_FIGURES"
    ;;
  full)
    if [[ $# -ne 0 ]]; then
      echo "full mode takes no additional arguments" >&2
      exit 2
    fi
    find_route_python
    "$ROUTE_PYTHON" "$DRIVER" \
      --name training \
      --tokens-per-node 5120 \
      --weights-root "$WEIGHTS" \
      --output-dir "$LOCAL_TRAINING"
    "$ROUTE_PYTHON" "$DRIVER" \
      --name inference \
      --tokens-per-node 256 \
      --weights-root "$WEIGHTS" \
      --output-dir "$LOCAL_INFERENCE"
    plot_and_verify "$LOCAL_TRAINING" "$LOCAL_INFERENCE" "$LOCAL_FIGURES"
    ;;
  plot)
    if [[ $# -ne 0 ]]; then
      echo "plot mode takes no additional arguments" >&2
      exit 2
    fi
    plot_and_verify "$LOCAL_TRAINING" "$LOCAL_INFERENCE" "$LOCAL_FIGURES"
    ;;
  verify-saved)
    if [[ $# -ne 0 ]]; then
      echo "verify-saved mode takes no additional arguments" >&2
      exit 2
    fi
    "$REPORT_PYTHON" "$VERIFY" \
      --training-dir "$SAVED_TRAINING" \
      --inference-dir "$SAVED_INFERENCE" \
      --figure-dir "$SAVED_FIGURES" \
      --reference-csv "$REFERENCE" \
      --topology "$TOPOLOGY" \
      --traffic "$TRAFFIC" \
      --weights-root "$WEIGHTS"
    ;;
  check)
    if [[ $# -ne 0 ]]; then
      echo "check mode takes no additional arguments" >&2
      exit 2
    fi
    find_route_python
    for required in \
      "$TOPOLOGY" \
      "$TRAFFIC" \
      "$WEIGHTS/k8/weights/weighted_tree_k8.json" \
      "$WEIGHTS/k10/weights/weighted_tree_k10.json" \
      "$WEIGHTS/k12/weights/weighted_tree_k12.json"
    do
      if [[ ! -f "$required" ]]; then
        echo "missing required Boardfly input: $required" >&2
        exit 1
      fi
    done
    "$REPORT_PYTHON" "$PLOT" --help >/dev/null
    echo "Boardfly reproduction environment and frozen inputs are ready."
    ;;
  *)
    echo "usage: $0 {saved|full|plot|verify-saved|check}" >&2
    exit 2
    ;;
esac
