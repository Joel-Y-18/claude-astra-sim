#!/usr/bin/env bash
# Full ns-3 grid for the EP-collectives microbench (K=8 dispatch).
#
# Sweeps {uniform, file} x {switch, regular, piggyback+random, 4 LP tables}
# at the restored DSv3 token count (5120). For each expander config we
# generate a tagged trace (gen_microbench.py) and run it through the ns-3
# backend (run_microbench_ns3.sh). The switch baseline is identical across
# expander configs for a given distribution, so we run it once per
# distribution (from the default-LP config dir) and reuse the number.
#
# Results accumulate in $OUT_ROOT/ns3_grid_summary.txt as they complete, so
# the run is resumable-friendly and inspectable mid-flight.
#
# Usage:
#   ./oric/microbench/run_ns3_grid.sh [tokens] [top_k]
#     tokens  default 5120
#     top_k   default 8

set -uo pipefail

TOKENS="${1:-5120}"
TOPK="${2:-8}"
SEED="0xdeadbeef"

PY=extern/MLSynth/mlsynth_venv/bin/python
GEN=oric/microbench/gen_microbench.py
RUN=oric/microbench/run_microbench_ns3.sh
OUT_ROOT=oric/microbench/output
LP_DIR=oric/microbench/routing_analysis
SUMMARY="$OUT_ROOT/ns3_grid_summary_T${TOKENS}_K${TOPK}.txt"

mkdir -p "$OUT_ROOT/_tmp_logs"
: > "$SUMMARY"
echo "ns-3 grid  tokens=$TOKENS  top_k=$TOPK  seed=$SEED  phase=dispatch" | tee -a "$SUMMARY"
echo "started: $(date -u)" | tee -a "$SUMMARY"
echo "------------------------------------------------------------------" | tee -a "$SUMMARY"
printf "%-10s %-34s %-10s %s\n" "dist" "config" "variant" "wall_ms" | tee -a "$SUMMARY"

# config label -> gen flags (expander mode + relay policy)
# LP tables: forward-only vs forward+residual, K=8 vs K_eff(expert-to-GPU deduplication).
declare -a CONFIGS=(
  "regular|--exp-dispatch-mode regular --mid-policy uniform"
  "pig_random|--exp-dispatch-mode piggyback --mid-policy uniform"
  "pig_lp_fwd_k8|--exp-dispatch-mode piggyback --mid-policy subset_lp --lp-weights-file $LP_DIR/subset_aware_lp_weights_topk8.json"
  "pig_lp_fwd_keff|--exp-dispatch-mode piggyback --mid-policy subset_lp --lp-weights-file $LP_DIR/subset_aware_lp_weights_expert_deduplicated_topk8.json"
  "pig_lp_resid_k8|--exp-dispatch-mode piggyback --mid-policy subset_lp --lp-weights-file $LP_DIR/subset_aware_lp_weights_topk8_residual_bg.json"
  "pig_lp_resid_keff_default|--exp-dispatch-mode piggyback --mid-policy subset_lp --lp-weights-file $LP_DIR/subset_aware_lp_weights_expert_deduplicated_topk8_residual_bg.json"
)

# Parse the "<variant> <wall>" lines that run_microbench_ns3.sh prints.
extract_wall () {  # $1=launcher_out  $2=variant
  python3 -c "
import re, sys
out, v = sys.argv[1], sys.argv[2]
wall='NA'
for l in open(out):
    m=re.match(r'\s*'+re.escape(v)+r'\s+([0-9.]+)\s+ms', l)
    if m: wall=m.group(1)
print(wall)
" "$1" "$2"
}

run_one () {  # $1=dist  $2=label  $3=flags  $4=run_switch(yes/no)
  local dist="$1" label="$2" flags="$3" do_switch="$4"
  local name="ns3grid_${dist}_${label}_T${TOKENS}_K${TOPK}"
  local dir="$OUT_ROOT/$name"
  local genlog="$OUT_ROOT/_tmp_logs/gen_${name}.log"
  local runlog="$OUT_ROOT/_tmp_logs/run_${name}.log"

  rm -rf "$dir"
  echo "[gen] $name" >&2
  # shellcheck disable=SC2086
  $PY $GEN --name "$name" --phase dispatch \
    --tokens-per-rank "$TOKENS" --top-k "$TOPK" \
    --token-distribution "$dist" --exp-combine-mode pbfr \
    --seed "$SEED" $flags > "$genlog" 2>&1
  if [ $? -ne 0 ]; then
    echo "[error] gen failed for $name (see $genlog)" >&2
    printf "%-10s %-34s %-10s %s\n" "$dist" "$label" "expander" "GEN_FAIL" | tee -a "$SUMMARY"
    return
  fi

  # Choose which variants to run: always expander; switch only when asked.
  local variants="expander"
  [ "$do_switch" = "yes" ] && variants="switch expander"

  echo "[run] $name  variants=[$variants]" >&2
  # shellcheck disable=SC2086
  ./"$RUN" "$dir" $variants > "$runlog" 2>&1

  if [ "$do_switch" = "yes" ]; then
    local sw; sw="$(extract_wall "$runlog" switch)"
    printf "%-10s %-34s %-10s %s\n" "$dist" "(baseline)" "switch" "$sw" | tee -a "$SUMMARY"
  fi
  local ex; ex="$(extract_wall "$runlog" expander)"
  printf "%-10s %-34s %-10s %s\n" "$dist" "$label" "expander" "$ex" | tee -a "$SUMMARY"
}

for dist in uniform file; do
  first="yes"
  for entry in "${CONFIGS[@]}"; do
    label="${entry%%|*}"
    flags="${entry#*|}"
    run_one "$dist" "$label" "$flags" "$first"
    first="no"
  done
  echo "------------------------------------------------------------------" | tee -a "$SUMMARY"
done

echo "finished: $(date -u)" | tee -a "$SUMMARY"
echo "Summary written to $SUMMARY"
