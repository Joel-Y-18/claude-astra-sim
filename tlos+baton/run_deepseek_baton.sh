#!/usr/bin/env bash
# DeepSeek-V3 b=256/512/1024, S=4k: paired BATON/switch microbench -> wait E2E.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
GEN="$ROOT/oric/microbench/generalized_expander/gen_microbench_generalized.py"
TRAIN="$ROOT/oric/microbench/generalized_expander/train_weighted_lookahead_costs.py"
ROUTES="$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
DIST="$WORK/mlsynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
WEIGHTS="$WORK/weights/baton_v5_5_deepseek_seed315_16d8_k8.json"
SEEDS=(0xdeadbeef 0xcafebabe 0xfeedface 0x12345678 0xa5a5a5a5)
TOKEN_COALESCING=8
PACKET_KIB=1000

[[ $# -eq 3 ]] || { echo "usage: $0 <microbench|profile|profile-switch|e2e|e2e-switch-wait|all> <256|512|1024> <100|200|400>" >&2; exit 2; }
ACTION="$1"; BATCH="$2"; BW="$3"
case "$BATCH" in 256|512|1024) ;; *) exit 2 ;; esac
case "$BW" in 100|200|400) ;; *) exit 2 ;; esac

tokens_per_rank=$((BATCH * 4096 * 5 / 1024))
routing_samples_per_rank=$((tokens_per_rank / TOKEN_COALESCING))
traces="$WORK/deepseek/microbench/traces"
profile="$WORK/deepseek/results/deepseek_v3_b${BATCH}_s4k_baton_wait_${BW}gbps.json"
switch_profile="$WORK/deepseek/results/deepseek_v3_b${BATCH}_s4k_switch_wait_${BW}gbps.json"

case "$BW" in
  100) EXP_NETWORK='oric/microbench/configs/network/1D_16npus_fc.yml'; SWITCH_NETWORK='oric/microbench/configs/network/1D_16npus_shared_switch.yml' ;;
  200) EXP_NETWORK='oric/microbench/configs/network/1D_16npus_fc_200gbps.yml'; SWITCH_NETWORK='oric/microbench/configs/network/1D_16npus_shared_switch_200gbps.yml' ;;
  400) EXP_NETWORK='oric/microbench/configs/network/1D_16npus_fc_400gbps.yml'; SWITCH_NETWORK='oric/microbench/configs/network/1D_16npus_shared_switch_400gbps.yml' ;;
esac

train_weights() {
  [[ -f "$WEIGHTS" ]] && return
  mkdir -p "$(dirname "$WEIGHTS")"
  PYTHONPYCACHEPREFIX=/private/tmp/tlos_baton_pycache "$PY" "$TRAIN" \
    --routes-file "$ROUTES" --distribution uniform --output "$WEIGHTS" \
    --ep-size 16 --num-experts 256 --tokens-per-rank 1000 --top-k 8 \
    --staged-path-policy source_local_weighted_edge_balance_lookahead \
    --seed 0x0badf00d --monte-carlo-samples 1 --iterations 3 --learning-rate 0.05
}

run_microbenchmark() {
  train_weights
  mkdir -p "$traces"
  for phase in dispatch combine; do
    for seed in "${SEEDS[@]}"; do
      name="deepseek_baton_b${BATCH}_s4096_seed${seed}_${phase}"
      if [[ ! -f "$traces/$name/meta.json" ]]; then
        PYTHONPYCACHEPREFIX=/private/tmp/tlos_baton_pycache "$PY" "$GEN" \
          --out-dir "$traces" --name "$name" --emit-variants switch expander \
          --phase "$phase" --experts-compute none --ep-size 16 --num-experts 256 \
          --top-k 8 --tokens-per-rank "$routing_samples_per_rank" \
          --token-coalescing-factor "$TOKEN_COALESCING" --hidden-size 7168 \
          --intermediate-size 2048 --bytes-per-val 2 --token-distribution file \
          --distribution-file "$DIST" --routes-file "$ROUTES" \
          --exp-dispatch-mode piggyback_generalized \
          --staged-path-policy source_local_weighted_edge_balance_lookahead \
          --link-costs-file "$WEIGHTS" --exp-combine-mode pbfr --seed "$seed"
      fi
      for variant in baton switch; do
        if [[ "$variant" == baton ]]; then
          trace_dir="$traces/$name/expander"; network="$EXP_NETWORK"; flags=''; container="tlos-dsv3-baton-${BATCH}-${phase}-${seed}-${BW}"
        else
          trace_dir="$traces/$name/switch"; network="$SWITCH_NETWORK"; flags='--ep-main-topo-split=true --link-random-queue=true'; container="tlos-dsv3-switch-${BATCH}-${phase}-${seed}-${BW}"
        fi
        log="$traces/$name/log/run_${variant}_${BW}gbps_pkt${PACKET_KIB}kib.log"
        # Reuse only completed simulator output. A failed/terminated Docker
        # invocation can leave a nonempty partial log behind.
        [[ -f "$log" ]] && rg -q 'Wall time:' "$log" && continue
        mkdir -p "$(dirname "$log")"
        docker run --rm --name "$container" --shm-size=2g -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
          bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
            --workload-configuration=${trace_dir#$ROOT/}/$name \
            --system-configuration=oric/microbench/configs/system/1D_16npus.json \
            --network-configuration=$network \
            --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
            --comm-group-configuration=${trace_dir#$ROOT/}/comm_groups.json \
            --no-bw-recording=true --enable-reconfiguration=false --ep-packet-size=$PACKET_KIB $flags \
            --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true --suppress-ep-network-log=true" >"$log" 2>&1
      done
    done
  done
}

make_profile() {
  local variant="$1" output="$2"
  "$PY" "$WORK/tools/make_deepseek_wait_profile.py" --traces "$traces" --output "$output" \
    --batch "$BATCH" --bandwidth "$BW" --variant "$variant" --seeds "${SEEDS[@]}"
}

run_e2e() {
  local label="$1" selected_profile="$2"
  local config="$WORK/deepseek/configs/deepseek_v3_b${BATCH}_s4k_${label}_${BW}gbps.yaml"
  local trace_name="deepseek-v3-${label//_/-}-b${BATCH}-s4k_16dp_4pp_1tp_16ep_${BATCH}B_4096S_129280V_7168d_2b_100scale"
  local trace_base="$WORK/mlsynth/output/$trace_name"
  [[ -f "$selected_profile" ]] || { echo "missing profile: $selected_profile" >&2; exit 1; }
  "$PY" "$WORK/tools/render_deepseek_wait_config.py" --batch "$BATCH" --sequence 4096 --label "$label" --profile "$selected_profile" --output "$config"
  (cd "$WORK/mlsynth" && "$PY" synthesise_workload.py -c "$config")
  PYTHON_BIN="$PY" bash "$WORK/preprocess/mlsynth_preprocess/process_moe_mlsynth_traces.sh" "$trace_base"
  mkdir -p "$WORK/deepseek/results/logs"
  if [[ "$label" == switch_wait ]]; then
    local stage="stage9_single_switch"
    local system="examples/system/native_collectives/mlsynth_roofline/1D_64npus.json"
    local network
    if [[ "$BW" == 100 ]]; then network="examples/network/analytical/1D_64npus_shared_switch.yml"; else network="examples/network/analytical/1D_64npus_shared_switch_${BW}gbps.yml"; fi
    local reconfig_flags="--enable-reconfiguration=false --ep-main-topo-split=true --link-random-queue=true"
  else
    local stage="stage8a_reconfig_after"
    local system="examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json"
    local network="examples/network/analytical/3D_dims_1_4_16_fc_${BW}gbps.yml"
    local reconfig_flags="--enable-reconfiguration=true --reconfiguration-config=examples/reconfiguration/uniform_8ms.json"
  fi
  docker run --rm --name "tlos-dsv3-e2e-${label}-b${BATCH}-${BW}" --shm-size=8g -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
    bash -c "./tlos+baton/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
      --workload-configuration=${trace_base#$ROOT/}/$stage/$trace_name \
      --system-configuration=$system \
      --network-configuration=$network \
      --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
      --comm-group-configuration=${trace_base#$ROOT/}/$stage/comm_groups.json \
      --ep-packet-size=10000 --num-queues-per-dim=2 --no-bw-recording=true \
      $reconfig_flags \
      --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true" \
    >"$WORK/deepseek/results/logs/deepseek_v3_b${BATCH}_s4k_${label}_${BW}gbps_e2e.log" 2>&1
}

case "$ACTION" in
  microbench) run_microbenchmark ;;
  profile) make_profile baton "$profile" ;;
  profile-switch) make_profile switch "$switch_profile" ;;
  e2e) run_e2e baton_wait "$profile" ;;
  e2e-switch-wait) run_e2e switch_wait "$switch_profile" ;;
  all) run_microbenchmark; make_profile baton "$profile"; make_profile switch "$switch_profile"; run_e2e baton_wait "$profile"; run_e2e switch_wait "$switch_profile" ;;
  *) exit 2 ;;
esac
