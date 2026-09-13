#!/usr/bin/env bash
# Qwen3.6-35B-A3B proxy: paired EP16 microbenchmarks and 64-GPU E2E variants.
# Assumptions are deliberately explicit: S=4k, b=1024, capacity=1.0, and
# the shared 256-expert file distribution because no Qwen3.6 router trace is available.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
GEN="$ROOT/oric/microbench/generalized_expander/gen_microbench_generalized.py"
TRAIN="$ROOT/oric/microbench/generalized_expander/train_weighted_lookahead_costs.py"
ROUTES="$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
WEIGHTS="$WORK/weights/baton_v5_5_qwen36_seed315_16d8_k8.json"
DIST="$WORK/mlsynth/distribution_files/traffic_matrix_256experts_per_iteration.json"
SEEDS=(0xdeadbeef 0xcafebabe 0xfeedface 0x12345678 0xa5a5a5a5)
TOKEN_COALESCING=8
PACKET_KIB=1000

[[ $# -eq 2 ]] || { echo "usage: $0 <microbench|profile|profile-switch|e2e-switch|e2e-legacy|e2e-baton|e2e-switch-wait|all> <100|200|400>" >&2; exit 2; }
ACTION="$1"; BW="$2"
case "$BW" in 100|200|400) ;; *) exit 2;; esac

# b/(DP*microbatches) * S * capacity = 4 * 4096 * 1.0
routing_samples_per_rank=$((1024 * 4096 / 16 / 16 / TOKEN_COALESCING))
traces="$WORK/qwen36/microbench/traces"
profile="$WORK/qwen36/results/qwen36_b1024_s4k_baton_wait_${BW}gbps.json"
switch_profile="$WORK/qwen36/results/qwen36_b1024_s4k_switch_wait_${BW}gbps.json"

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
  train_weights; mkdir -p "$traces"
  for phase in dispatch combine; do for seed in "${SEEDS[@]}"; do
    name="qwen36_b1024_s4096_seed${seed}_${phase}"
    if [[ ! -f "$traces/$name/meta.json" ]]; then
      PYTHONPYCACHEPREFIX=/private/tmp/tlos_baton_pycache "$PY" "$GEN" \
        --out-dir "$traces" --name "$name" --emit-variants switch expander \
        --phase "$phase" --experts-compute none --ep-size 16 --num-experts 256 --top-k 8 \
        --tokens-per-rank "$routing_samples_per_rank" --token-coalescing-factor "$TOKEN_COALESCING" \
        --hidden-size 2048 --intermediate-size 512 --bytes-per-val 2 --token-distribution file --distribution-file "$DIST" \
        --routes-file "$ROUTES" --exp-dispatch-mode piggyback_generalized \
        --staged-path-policy source_local_weighted_edge_balance_lookahead \
        --link-costs-file "$WEIGHTS" --exp-combine-mode pbfr --seed "$seed"
    fi
    for variant in baton switch; do
      if [[ "$variant" == baton ]]; then trace_dir="$traces/$name/expander"; network="$EXP_NETWORK"; flags=''; container="tlos-q36-baton-${phase}-${seed}-${BW}";
      else trace_dir="$traces/$name/switch"; network="$SWITCH_NETWORK"; flags='--ep-main-topo-split=true --link-random-queue=true'; container="tlos-q36-switch-${phase}-${seed}-${BW}"; fi
      log="$traces/$name/log/run_${variant}_${BW}gbps_pkt${PACKET_KIB}kib.log"
      [[ -f "$log" ]] && rg -q 'Wall time:' "$log" && continue
      mkdir -p "$(dirname "$log")"
      docker run --rm --name "$container" --shm-size=2g -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
        bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
          --workload-configuration=${trace_dir#$ROOT/}/$name \
          --system-configuration=oric/microbench/configs/system/1D_16npus.json \
          --network-configuration=$network --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
          --comm-group-configuration=${trace_dir#$ROOT/}/comm_groups.json --no-bw-recording=true \
          --enable-reconfiguration=false --ep-packet-size=$PACKET_KIB $flags \
          --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true --suppress-ep-network-log=true" >"$log" 2>&1
    done
  done; done
}

make_profile() {
  local variant="$1" output="$2"
  "$PY" "$WORK/tools/make_qwen36_wait_profile.py" --traces "$traces" --output "$output" --bandwidth "$BW" --variant "$variant" --seeds "${SEEDS[@]}"
}

run_e2e() {
  local mode="$1" selected_profile="$2" config trace_name trace_base log network flags ep_args
  config="$WORK/qwen36/configs/qwen36_b1024_s4k_${mode}_${BW}gbps.yaml"
  "$PY" "$WORK/tools/render_qwen36_config.py" --mode "$mode" --routes "$ROUTES" --profile "$selected_profile" --output "$config"
  trace_name="qwen36-${mode}-b1024-s4k_16dp_4pp_1tp_16ep_1024B_4096S_248320V_2048d_2b_100scale"
  trace_base="$WORK/mlsynth/output/$trace_name"
  (cd "$WORK/mlsynth" && "$PY" synthesise_workload.py -c "$config")
  PYTHON_BIN="$PY" bash "$WORK/preprocess/mlsynth_preprocess/process_moe_mlsynth_traces.sh" "$trace_base"
  if [[ "$mode" == switch ]]; then
    case "$BW" in
      100) network='examples/network/analytical/1D_64npus_shared_switch.yml' ;;
      200) network='examples/network/analytical/1D_64npus_shared_switch_200gbps.yml' ;;
      400) network='examples/network/analytical/1D_64npus_shared_switch_400gbps.yml' ;;
    esac
    workload_stage="stage9_single_switch"
    system="examples/system/native_collectives/mlsynth_roofline/1D_64npus.json"
    flags='--enable-reconfiguration=false'
  else
    network="examples/network/analytical/3D_dims_1_4_16_fc_${BW}gbps.yml"
    workload_stage="stage8a_reconfig_after"
    system="examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json"
    flags='--enable-reconfiguration=true --reconfiguration-config=examples/reconfiguration/uniform_8ms.json'
    ep_args=''
    if [[ "$mode" == legacy ]]; then
      case "$BW" in 100) ep_bw=12.5 ;; 200) ep_bw=25 ;; 400) ep_bw=50 ;; esac
      # ASTRA runs inside /workspace, so routes must be container-relative here.
      ep_args="--ep-bandwidth=$ep_bw --ep-routes-file=${ROUTES#$ROOT/} --link-random-queue=true"
    fi
  fi
  mkdir -p "$WORK/qwen36/results/logs"
  log="$WORK/qwen36/results/logs/qwen36_b1024_s4k_${mode}_${BW}gbps_e2e.log"
  docker run --rm --name "tlos-q36-e2e-${mode}-${BW}" --shm-size=8g -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
    bash -c "./tlos+baton/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
      --workload-configuration=${trace_base#$ROOT/}/$workload_stage/$trace_name \
      --system-configuration=$system \
      --network-configuration=$network --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
      --comm-group-configuration=${trace_base#$ROOT/}/$workload_stage/comm_groups.json \
      --ep-packet-size=$PACKET_KIB --num-queues-per-dim=2 --no-bw-recording=true $flags $ep_args \
      --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true" >"$log" 2>&1
}

case "$ACTION" in
  microbench) run_microbenchmark ;;
  profile) make_profile baton "$profile" ;;
  profile-switch) make_profile switch "$switch_profile" ;;
  e2e-switch) run_e2e switch "$profile" ;;
  e2e-legacy) run_e2e legacy "$profile" ;;
  e2e-baton) [[ -f "$profile" ]] || { echo "missing profile: $profile" >&2; exit 1; }; run_e2e baton_wait "$profile" ;;
  e2e-switch-wait) [[ -f "$switch_profile" ]] || { echo "missing profile: $switch_profile" >&2; exit 1; }; run_e2e switch_wait "$switch_profile" ;;
  all) run_microbenchmark; make_profile baton "$profile"; make_profile switch "$switch_profile"; run_e2e switch "$profile"; run_e2e legacy "$profile"; run_e2e baton_wait "$profile"; run_e2e switch_wait "$switch_profile" ;;
  *) exit 2 ;;
esac
