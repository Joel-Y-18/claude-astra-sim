#!/usr/bin/env bash
# Rebuild or rerun the ASTRA-vs-analytical correlation figures.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
PAPER="$ROOT/oric/microbench/paper_evaluation"
PLOT="$ROOT/oric/microbench/generalized_expander/paper/figures/plot_dispatch_analytical_validation.py"
VERIFY="$HERE/verify.py"
WEIGHTS="$ROOT/oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected"
SAVED="$HERE/artifacts/mc1_t1000"
OUTPUT="$HERE/output"
LOCAL="$OUTPUT/mc1_t1000"
SAVED_FIGURES="$OUTPUT/saved/figures"
LOCAL_FIGURES="$OUTPUT/full/figures"

find_run_python() {
  if [[ -n "${RUN_PYTHON:-}" ]]; then
    "$RUN_PYTHON" "$PAPER/run_16_case.py" --help >/dev/null
    return
  fi
  local candidate
  for candidate in \
    "$ROOT/extern/MLSynth/mlsynth_venv/bin/python" \
    "$(command -v python3)"
  do
    if [[ -x "$candidate" ]] && "$candidate" "$PAPER/run_16_case.py" --help >/dev/null 2>&1; then
      RUN_PYTHON="$candidate"
      return
    fi
  done
  echo "No Python interpreter can load the analytical drivers." >&2
  exit 1
}

find_plot_python() {
  if [[ -n "${PLOT_PYTHON:-}" ]]; then
    "$PLOT_PYTHON" -c "import matplotlib" >/dev/null
    return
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

run_case() {
  local size="$1"
  local driver="$PAPER/run_${size}_case.py"
  local seeds=(0xdeadbeef 0xcafebabe 0x12345678)
  local args=(
    --mode fast
    --tokens-per-rank 5120
    --top-k 8 10 12
    --training-seeds 0x0badf00d
    --categories switch expander_no_opt expander_weighted_tree_load_balancer
    --phase dispatch
    --traffic file
    --weights-dir "$WEIGHTS"
    --output-dir "$LOCAL/$size"
  )
  if [[ "$size" != 64 ]]; then
    seeds+=(0xa5a5a5a5 0xfeedface)
  else
    driver="$PAPER/run_moe_ep_routing_policy_evaluation.py"
  fi
  args+=(--seeds "${seeds[@]}")
  if [[ "$FORCE" -eq 1 ]]; then
    args+=(--force)
  fi
  "$RUN_PYTHON" "$driver" "${args[@]}"
}

run_all() {
  local pids=()
  local size
  for size in 16 32 64; do
    run_case "$size" &
    pids+=("$!")
  done
  local failed=0
  local pid
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      failed=1
    fi
  done
  if [[ "$failed" -ne 0 ]]; then
    echo "At least one analytical case failed." >&2
    exit 1
  fi
}

plot_and_verify() {
  local analytical_root="$1"
  local figure_dir="$2"
  "$PLOT_PYTHON" "$PLOT" \
    --analytical-root "$analytical_root" \
    --output-dir "$figure_dir"
  "$PLOT_PYTHON" "$VERIFY" \
    --repo-root "$ROOT" \
    --analytical-root "$analytical_root" \
    --figure-dir "$figure_dir"
}

find_plot_python
export MPLBACKEND="${MPLBACKEND:-Agg}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/astra_analytical_repro_pycache}"
FORCE=0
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
    plot_and_verify "$SAVED" "$SAVED_FIGURES"
    ;;
  full)
    if [[ "${1:-}" == "--force" ]]; then
      FORCE=1
      shift
    fi
    if [[ $# -ne 0 ]]; then
      echo "usage: $0 full [--force]" >&2
      exit 2
    fi
    find_run_python
    run_all
    plot_and_verify "$LOCAL" "$LOCAL_FIGURES"
    ;;
  plot)
    if [[ $# -ne 0 ]]; then
      echo "plot mode takes no additional arguments" >&2
      exit 2
    fi
    plot_and_verify "$LOCAL" "$LOCAL_FIGURES"
    ;;
  verify-saved)
    if [[ $# -ne 0 ]]; then
      echo "verify-saved mode takes no additional arguments" >&2
      exit 2
    fi
    "$PLOT_PYTHON" "$VERIFY" \
      --repo-root "$ROOT" \
      --analytical-root "$SAVED" \
      --figure-dir "$SAVED_FIGURES"
    ;;
  check)
    if [[ $# -ne 0 ]]; then
      echo "check mode takes no additional arguments" >&2
      exit 2
    fi
    find_run_python
    "$ROOT/oric/microbench/reproducibility2/weights/reproduce.sh" verify
    for required in \
      "$PAPER/artifacts/16_32_frontier/frontier.csv" \
      "$PAPER/artifacts/64_degree_comparison/comparison.csv" \
      "$PAPER/artifacts/training_full_forward_16_32_64_degree8/summary.csv" \
      "$PAPER/run_moe_ep_routing_policy_evaluation.py" \
      "$PLOT" \
      "$VERIFY"
    do
      if [[ ! -f "$required" ]]; then
        echo "Missing required input: $required" >&2
        exit 1
      fi
    done
    echo "ASTRA-analytical correlation environment is ready."
    ;;
  *)
    echo "usage: $0 {saved|full [--force]|plot|verify-saved|check}" >&2
    exit 2
    ;;
esac
