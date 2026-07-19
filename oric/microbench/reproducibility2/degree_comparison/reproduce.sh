#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
PAPER="$ROOT/oric/microbench/paper_evaluation"
PYTHON="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
PLOT_PYTHON="${PLOT_PYTHON:-/usr/bin/python3}"
RUNNER="$PAPER/run_moe_ep_routing_policy_evaluation.py"
WEIGHTS="$ROOT/oric/microbench/generalized_expander/weights/v5_5_mc1_t1000/selected"
ROUTES8="$ROOT/oric/microbench/generalized_expander/generated/optimized_64n_8d_swaps50000_seed20260626/optimized_64n_8d_swaps50000_seed20260626_routes.json"
ROUTES16="$ROOT/oric/microbench/generalized_expander/generated/optimized_64n_16d_swaps50000_seed20260626/optimized_64n_16d_swaps50000_seed20260626_routes.json"
NETWORK16="$ROOT/oric/microbench/generalized_expander/configs/network/1D_64npus_expander_edges_6_25_GBps.yml"
SAVED_MAIN="$PAPER/artifacts/training_full_forward_16_32_64_degree8"
SAVED_COMPARISON="$PAPER/artifacts/64_degree_comparison/comparison.csv"
OUTPUT="$HERE/output"

check() {
  "$ROOT/oric/microbench/reproducibility2/weights/reproduce.sh" verify \
    --cases 64d8 64d16 --top-k 8 10 12
  for path in "$RUNNER" "$ROUTES8" "$ROUTES16" "$NETWORK16" \
    "$SAVED_MAIN/summary.csv" "$SAVED_COMPARISON" \
    "$HERE/assemble.py" "$HERE/rebuild.py" "$HERE/verify.py"
  do
    [[ -f "$path" ]] || { echo "Missing required input: $path" >&2; exit 1; }
  done
}

rebuild_and_verify() {
  local summary="$1" comparison="$2" figures="$3"
  mkdir -p "$figures"
  MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/baton-degree-repro-mpl}" \
  "$PLOT_PYTHON" "$HERE/rebuild.py" --repo-root "$ROOT" \
    --summary "$summary" --comparison "$comparison" --output-dir "$figures"
  "$PLOT_PYTHON" "$HERE/verify.py" --comparison "$comparison" --figure-dir "$figures"
}

run_degree() {
  local degree="$1" routes="$2" output="$3"
  local args=(
    --mode astra --tokens-per-rank 5120 --top-k 8 10 12
    --seeds 0xdeadbeef
    --categories expander_weighted_tree_load_balancer
    --phase dispatch --packet-size-kib 1000 --traffic file
    --routes-file "$routes" --weights-dir "$WEIGHTS" --output-dir "$output"
  )
  if [[ "$degree" == 16 ]]; then
    args+=(--expander-network-config "$NETWORK16")
  fi
  "$PYTHON" "$RUNNER" "${args[@]}"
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
    rebuild_and_verify "$SAVED_MAIN/summary.csv" "$SAVED_COMPARISON" "$OUTPUT/saved/figures"
    ;;
  full)
    jobs="${1:-2}"
    [[ $# -le 1 ]] || { echo "usage: $0 full [training-jobs]" >&2; exit 2; }
    check
    "$ROOT/oric/microbench/reproducibility2/training/reproduce.sh" full "$jobs"
    run_degree 8 "$ROUTES8" "$OUTPUT/full/degree8"
    run_degree 16 "$ROUTES16" "$OUTPUT/full/degree16"
    "$PYTHON" "$HERE/assemble.py" \
      --degree8 "$OUTPUT/full/degree8/results.csv" \
      --degree16 "$OUTPUT/full/degree16/results.csv" \
      --output "$OUTPUT/full/comparison.csv"
    rebuild_and_verify \
      "$ROOT/oric/microbench/reproducibility2/training/output/full/artifacts/summary.csv" \
      "$OUTPUT/full/comparison.csv" "$OUTPUT/full/figures"
    ;;
  verify-saved)
    [[ $# -eq 0 ]] || { echo "usage: $0 verify-saved" >&2; exit 2; }
    "$PLOT_PYTHON" "$HERE/verify.py" \
      --comparison "$SAVED_COMPARISON" --figure-dir "$OUTPUT/saved/figures"
    ;;
  *)
    echo "usage: $0 {check|saved|full [training-jobs]|verify-saved}" >&2
    exit 2
    ;;
esac
