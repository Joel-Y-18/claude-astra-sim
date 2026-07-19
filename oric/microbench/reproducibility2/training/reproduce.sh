#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
PAPER="$ROOT/oric/microbench/paper_evaluation"
PYTHON="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
PLOT_PYTHON="${PLOT_PYTHON:-/usr/bin/python3}"
WEIGHTS="$ROOT/oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected"
SAVED="$PAPER/artifacts/training_full_forward_16_32_64_degree8"
OUTPUT="$HERE/output"

check() {
  "$ROOT/oric/microbench/reproducibility2/weights/reproduce.sh" verify \
    --cases 16d8 32d8 64d8 --top-k 8 10 12
  for path in \
    "$PAPER/run_training_full_forward_16_32_64_degree8.py" \
    "$PAPER/run_moe_ep_routing_policy_evaluation.py" \
    "$SAVED/configuration.json" "$SAVED/raw_results.csv" "$SAVED/summary.csv" \
    "$HERE/rebuild.py" "$HERE/verify.py"
  do
    [[ -f "$path" ]] || { echo "Missing required input: $path" >&2; exit 1; }
  done
}

rebuild_and_verify() {
  local artifact="$1"
  local figures="$2"
  shift 2
  mkdir -p "$figures"
  MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/baton-training-repro-mpl}" \
  "$PLOT_PYTHON" "$HERE/rebuild.py" \
    --repo-root "$ROOT" --summary "$artifact/summary.csv" --output-dir "$figures"
  "$PLOT_PYTHON" "$HERE/verify.py" \
    --artifact-dir "$artifact" --figure-dir "$figures" "$@"
}

action="${1:-saved}"
shift || true
case "$action" in
  check)
    [[ $# -eq 0 ]] || { echo "usage: $0 check" >&2; exit 2; }
    check
    ;;
  saved)
    [[ $# -eq 0 ]] || { echo "usage: $0 saved" >&2; exit 2; }
    check
    rebuild_and_verify "$SAVED" "$OUTPUT/saved/figures"
    ;;
  full)
    jobs="${1:-2}"
    [[ $# -le 1 ]] || { echo "usage: $0 full [jobs]" >&2; exit 2; }
    check
    "$PYTHON" "$PAPER/run_training_full_forward_16_32_64_degree8.py" \
      --weights-dir "$WEIGHTS" \
      --output-dir "$OUTPUT/full/raw" \
      --artifact-dir "$OUTPUT/full/artifacts" \
      --jobs "$jobs"
    rebuild_and_verify "$OUTPUT/full/artifacts" "$OUTPUT/full/figures" \
      --expected-weights "$WEIGHTS"
    ;;
  verify-saved)
    [[ $# -eq 0 ]] || { echo "usage: $0 verify-saved" >&2; exit 2; }
    "$PLOT_PYTHON" "$HERE/verify.py" \
      --artifact-dir "$SAVED" --figure-dir "$OUTPUT/saved/figures"
    ;;
  *)
    echo "usage: $0 {check|saved|full [jobs]|verify-saved}" >&2
    exit 2
    ;;
esac
