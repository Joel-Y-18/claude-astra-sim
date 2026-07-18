#!/usr/bin/env bash
# Rebuild or rerun the 32-GPU sampling-vs-counters full-MoE figure.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
EXPERIMENT="$ROOT/oric/microbench/generalized_expander/counterless_weight_sampling_32"
DRIVER="$EXPERIMENT/run.py"
SCIENTIFIC_DRIVER="$ROOT/oric/microbench/paper_evaluation/run_32_case.py"
PLOTTER="$EXPERIMENT/plot_results.py"
VERIFY="$HERE/verify.py"
REFERENCE="$HERE/reference.csv"
SAVED_RESULTS="$EXPERIMENT/results"
SAVED_RAW="$SAVED_RESULTS/raw_results.csv"
SAVED_SUMMARY="$SAVED_RESULTS/summary.csv"
SAVED_CONFIG="$SAVED_RESULTS/configuration.json"
CANONICAL_FIGURES="$SAVED_RESULTS/figures"
WEIGHTS="$ROOT/oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected/baton_v5_5_32d8_K8_uniform_mc1_T1000_seed0badf00d.json"
ROUTES="$ROOT/oric/expander_switch_graph/expander_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621/routes_32n_8d_diam2_circulant_1_2_8_13_swap1000000_seed20260621.json"
TRAFFIC="$ROOT/extern/MLSynth/distribution_files/traffic_matrix_32ranks_128experts_per_iteration.json"
OUTPUT="$HERE/output"
SAVED_FIGURES="$OUTPUT/saved/figures"
FULL_ROOT="$OUTPUT/full"
FULL_RUN_OUTPUT="$FULL_ROOT/run_output"
FULL_RESULTS="$FULL_ROOT/results"
FULL_FIGURES="$FULL_ROOT/figures"

find_run_python() {
  if [[ -n "${RUN_PYTHON:-}" ]]; then
    if "$RUN_PYTHON" "$SCIENTIFIC_DRIVER" --help >/dev/null 2>&1; then
      return
    fi
    echo "RUN_PYTHON cannot load the 32-GPU scientific driver: $RUN_PYTHON" >&2
    exit 1
  fi
  local candidate
  for candidate in \
    "$ROOT/extern/MLSynth/mlsynth_venv/bin/python" \
    "$(command -v python3)"
  do
    if [[ -x "$candidate" ]] && "$candidate" "$SCIENTIFIC_DRIVER" --help >/dev/null 2>&1; then
      RUN_PYTHON="$candidate"
      return
    fi
  done
  echo "Full mode requires a Python interpreter that can load the 32-GPU driver." >&2
  exit 1
}

find_report_python() {
  if [[ -n "${REPORT_PYTHON:-}" ]]; then
    if "$REPORT_PYTHON" -c "import reportlab" >/dev/null 2>&1; then
      return
    fi
    echo "REPORT_PYTHON does not provide ReportLab: $REPORT_PYTHON" >&2
    exit 1
  fi
  local candidate
  for candidate in \
    "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3" \
    "$(command -v python3)" \
    "$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
  do
    if [[ -x "$candidate" ]] && "$candidate" -c "import reportlab" >/dev/null 2>&1; then
      REPORT_PYTHON="$candidate"
      return
    fi
  done
  echo "Plotting requires a Python interpreter with ReportLab." >&2
  exit 1
}

check_frozen_inputs() {
  local required
  for required in \
    "$SAVED_RAW" \
    "$SAVED_SUMMARY" \
    "$SAVED_CONFIG" \
    "$CANONICAL_FIGURES/counter_ablation_full_moe_mean.svg" \
    "$CANONICAL_FIGURES/counter_ablation_full_moe_mean.pdf" \
    "$REFERENCE" \
    "$WEIGHTS" \
    "$ROUTES" \
    "$TRAFFIC" \
    "$ROOT/oric/microbench/configs/system/1D_32npus.json" \
    "$ROOT/oric/microbench/configs/network/1D_32npus_shared_switch.yml" \
    "$ROOT/oric/microbench/configs/network/1D_32npus_fc.yml" \
    "$ROOT/examples/remote_memory/analytical/no_memory_expansion.json" \
    "$DRIVER" \
    "$SCIENTIFIC_DRIVER" \
    "$PLOTTER" \
    "$VERIFY"
  do
    if [[ ! -f "$required" ]]; then
      echo "missing frozen sampling-vs-counters input: $required" >&2
      exit 1
    fi
  done
}

verify_result() {
  local raw="$1"
  local summary="$2"
  local configuration="$3"
  local figures="$4"
  "$REPORT_PYTHON" "$VERIFY" \
    --raw-results "$raw" \
    --summary "$summary" \
    --configuration "$configuration" \
    --figure-dir "$figures" \
    --reference "$REFERENCE" \
    --weights "$WEIGHTS"
}

plot_and_verify() {
  local raw="$1"
  local summary="$2"
  local configuration="$3"
  local figures="$4"
  "$REPORT_PYTHON" "$PLOTTER" --results "$raw" --output-dir "$figures"
  verify_result "$raw" "$summary" "$configuration" "$figures"
}

find_report_python
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/sampling_vs_counters_pycache}"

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
    plot_and_verify "$SAVED_RAW" "$SAVED_SUMMARY" "$SAVED_CONFIG" "$SAVED_FIGURES"
    ;;
  full)
    if [[ $# -ne 0 ]]; then
      echo "full mode takes no additional arguments" >&2
      exit 2
    fi
    check_frozen_inputs
    find_run_python
    "$RUN_PYTHON" "$DRIVER" \
      --jobs "${JOBS:-2}" \
      --output-dir "$FULL_RUN_OUTPUT" \
      --results-dir "$FULL_RESULTS"
    plot_and_verify \
      "$FULL_RESULTS/raw_results.csv" \
      "$FULL_RESULTS/summary.csv" \
      "$FULL_RESULTS/configuration.json" \
      "$FULL_FIGURES"
    ;;
  plot)
    if [[ $# -ne 0 ]]; then
      echo "plot mode takes no additional arguments" >&2
      exit 2
    fi
    check_frozen_inputs
    plot_and_verify \
      "$FULL_RESULTS/raw_results.csv" \
      "$FULL_RESULTS/summary.csv" \
      "$FULL_RESULTS/configuration.json" \
      "$FULL_FIGURES"
    ;;
  verify-saved)
    if [[ $# -ne 0 ]]; then
      echo "verify-saved mode takes no additional arguments" >&2
      exit 2
    fi
    check_frozen_inputs
    verify_result "$SAVED_RAW" "$SAVED_SUMMARY" "$SAVED_CONFIG" "$CANONICAL_FIGURES"
    ;;
  check)
    if [[ $# -ne 0 ]]; then
      echo "check mode takes no additional arguments" >&2
      exit 2
    fi
    check_frozen_inputs
    find_run_python
    "$RUN_PYTHON" "$DRIVER" \
      --dry-run \
      --output-dir "$OUTPUT/check/run_output" \
      --results-dir "$OUTPUT/check/results" >/dev/null
    "$REPORT_PYTHON" "$PLOTTER" --help >/dev/null
    verify_result "$SAVED_RAW" "$SAVED_SUMMARY" "$SAVED_CONFIG" "$CANONICAL_FIGURES"
    echo "Sampling-vs-counters interpreters, dry run, frozen inputs, and canonical outputs are ready."
    ;;
  *)
    echo "usage: $0 {saved|full|plot|verify-saved|check}" >&2
    exit 2
    ;;
esac
