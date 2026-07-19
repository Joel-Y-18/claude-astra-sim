#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
PAPER="$ROOT/oric/microbench/paper_evaluation"
PYTHON="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
PLOT_PYTHON="${PLOT_PYTHON:-/usr/bin/python3}"
SAVED="$PAPER/artifacts/training_full_forward_16_32_64_degree8"
OUTPUT="$HERE/output"

check() {
  "$ROOT/oric/microbench/reproducibility2/weights/reproduce.sh" verify \
    --cases 16d8 32d8 64d8 --top-k 8 10 12
  for path in "$SAVED/summary.csv" "$HERE/rebuild.py" "$HERE/verify.py"
  do
    [[ -f "$path" ]] || { echo "Missing required input: $path" >&2; exit 1; }
  done
}

rebuild_and_verify() {
  local summary="$1" figures="$2"
  mkdir -p "$figures"
  MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/baton-isolation-repro-mpl}" \
  "$PLOT_PYTHON" "$HERE/rebuild.py" \
    --repo-root "$ROOT" --summary "$summary" --output-dir "$figures"
  "$PLOT_PYTHON" "$HERE/verify.py" --figure-dir "$figures"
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
    rebuild_and_verify "$SAVED/summary.csv" "$OUTPUT/saved/figures"
    ;;
  full)
    jobs="${1:-2}"
    [[ $# -le 1 ]] || { echo "usage: $0 full [training-jobs]" >&2; exit 2; }
    check
    "$ROOT/oric/microbench/reproducibility2/training/reproduce.sh" full "$jobs"
    rebuild_and_verify \
      "$ROOT/oric/microbench/reproducibility2/training/output/full/artifacts/summary.csv" \
      "$OUTPUT/full/figures"
    ;;
  verify-saved)
    [[ $# -eq 0 ]] || { echo "usage: $0 verify-saved" >&2; exit 2; }
    "$PLOT_PYTHON" "$HERE/verify.py" --figure-dir "$OUTPUT/saved/figures"
    ;;
  *)
    echo "usage: $0 {check|saved|full [training-jobs]|verify-saved}" >&2
    exit 2
    ;;
esac
