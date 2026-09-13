#!/usr/bin/env bash
# Qwen2-57B b=1024 BATON microbench -> empirical EP wait -> MLSynth E2E.
# All generated traces, profiles, configs, binaries, and logs stay under
# tlos+baton/.  The parent repository is read-only input to this workflow.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
GEN="$ROOT/oric/microbench/generalized_expander/gen_microbench_generalized.py"
TRAIN="$ROOT/oric/microbench/generalized_expander/train_weighted_lookahead_costs.py"
ROUTES="$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
DIST="$WORK/mlsynth/distribution_files/traffic_matrix_64experts_per_iteration.json"
WEIGHTS="$WORK/weights/baton_v5_5_qwen_seed315_16d8_k8.json"
SEEDS=(0xdeadbeef 0xcafebabe 0xfeedface 0x12345678 0xa5a5a5a5)
TOKEN_COALESCING=8
PACKET_KIB=1000

usage() {
  cat <<'EOF'
Usage: tlos+baton/run_qwen_baton.sh <train|microbench|profile|build|e2e|all> <sequence> <bandwidth>

  sequence: 4096, 8192, or 16384
  bandwidth: 100, 200, or 400 (nominal GB/s)

Examples:
  bash tlos+baton/run_qwen_baton.sh all 4096 100
  bash tlos+baton/run_qwen_baton.sh all 8192 200
EOF
}

[[ $# -eq 3 ]] || { usage >&2; exit 2; }
ACTION="$1"; SEQ="$2"; BW="$3"
case "$SEQ" in 4096|8192|16384) ;; *) usage >&2; exit 2;; esac
case "$BW" in 100|200|400) ;; *) usage >&2; exit 2;; esac
case "$SEQ" in 4096) TAG=s4k;; 8192) TAG=s8k;; 16384) TAG=s16k;; esac

tokens_per_rank=$((4 * SEQ * 5 / 4))  # B/(DP*microbatches)=4, capacity=1.25
routing_samples_per_rank=$((tokens_per_rank / TOKEN_COALESCING))
traces="$WORK/microbench/traces"
profile="$WORK/results/qwen_b1024_${TAG}_baton_wait_${BW}gbps.json"
config="$WORK/configs/qwen_b1024_${TAG}_baton_wait_${BW}gbps.yaml"
trace_name="qwen2-moe-baton-wait-b1024-${TAG}_16dp_4pp_1tp_16ep_1024B_${SEQ}S_151936V_3584d_2b_100scale"
trace_base="$WORK/mlsynth/output/$trace_name"

train_weights() {
  mkdir -p "$(dirname "$WEIGHTS")"
  [[ -f "$WEIGHTS" ]] && return
  PYTHONPYCACHEPREFIX=/private/tmp/tlos_baton_pycache "$PY" "$TRAIN" \
    --routes-file "$ROUTES" --distribution uniform --output "$WEIGHTS" \
    --ep-size 16 --num-experts 64 --tokens-per-rank 1000 --top-k 8 \
    --staged-path-policy source_local_weighted_edge_balance_lookahead \
    --seed 0x0badf00d --monte-carlo-samples 1 --iterations 3 --learning-rate 0.05
}

network_config() {
  case "$BW" in
    100) printf '%s' 'oric/microbench/configs/network/1D_16npus_fc.yml' ;;
    200) printf '%s' 'oric/microbench/configs/network/1D_16npus_fc_200gbps.yml' ;;
    400) printf '%s' 'oric/microbench/configs/network/1D_16npus_fc_400gbps.yml' ;;
  esac
}

run_microbenchmark() {
  train_weights
  mkdir -p "$traces"
  local phase seed name log network
  network="$(network_config)"
  for phase in dispatch combine; do
    for seed in "${SEEDS[@]}"; do
      name="qwen_baton_s${SEQ}_seed${seed}_${phase}"
      if [[ ! -f "$traces/$name/meta.json" ]]; then
        PYTHONPYCACHEPREFIX=/private/tmp/tlos_baton_pycache "$PY" "$GEN" \
          --out-dir "$traces" --name "$name" --emit-variants expander \
          --phase "$phase" --experts-compute none --ep-size 16 --num-experts 64 \
          --top-k 8 --tokens-per-rank "$routing_samples_per_rank" \
          --token-coalescing-factor "$TOKEN_COALESCING" --hidden-size 3584 \
          --intermediate-size 2560 --bytes-per-val 2 --token-distribution file \
          --distribution-file "$DIST" --routes-file "$ROUTES" \
          --exp-dispatch-mode piggyback_generalized \
          --staged-path-policy source_local_weighted_edge_balance_lookahead \
          --link-costs-file "$WEIGHTS" --exp-combine-mode pbfr --seed "$seed"
      fi
      log="$traces/$name/log/run_baton_${BW}gbps_pkt${PACKET_KIB}kib.log"
      if [[ ! -f "$log" ]] || ! rg -q 'Wall time:' "$log"; then
        mkdir -p "$(dirname "$log")"
        docker run --rm --name "tlos-baton-${TAG}-${phase}-${seed}-${BW}" --shm-size=2g \
          -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
          bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
            --workload-configuration=tlos+baton/microbench/traces/$name/expander/$name \
            --system-configuration=oric/microbench/configs/system/1D_16npus.json \
            --network-configuration=$network \
            --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
            --comm-group-configuration=tlos+baton/microbench/traces/$name/expander/comm_groups.json \
            --no-bw-recording=true --enable-reconfiguration=false --ep-packet-size=$PACKET_KIB \
            --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true --suppress-ep-network-log=true" \
          >"$log" 2>&1
      fi
    done
  done
}

make_profile() {
  "$PY" "$WORK/tools/make_wait_profile_from_logs.py" --output "$profile" \
    --model "Qwen2-57B-A14B" --variant baton --packet-size-kib "$PACKET_KIB" \
    --dispatch-glob "$traces/qwen_baton_s${SEQ}_seed*_dispatch/log/run_baton_${BW}gbps_pkt${PACKET_KIB}kib.log" \
    --combine-glob "$traces/qwen_baton_s${SEQ}_seed*_combine/log/run_baton_${BW}gbps_pkt${PACKET_KIB}kib.log"
}

build_overlay() {
  docker run --rm --shm-size=8g -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
    bash -lc 'cd tlos+baton/build/astra_analytical && ./build.sh -t congestion_aware'
}

run_e2e() {
  [[ -f "$profile" ]] || { echo "missing profile: $profile" >&2; exit 1; }
  "$PY" "$WORK/tools/render_qwen_wait_config.py" --sequence "$SEQ" --profile "$profile" --output "$config"
  (cd "$WORK/mlsynth" && "$PY" synthesise_workload.py -c "$config")
  PYTHON_BIN="$PY" bash "$WORK/preprocess/mlsynth_preprocess/process_moe_mlsynth_traces.sh" "$trace_base"
  mkdir -p "$WORK/results/logs"
  docker run --rm --name "tlos-qwen-e2e-${TAG}-${BW}" --shm-size=8g \
    -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
    bash -c "./tlos+baton/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
      --workload-configuration=tlos+baton/mlsynth/output/$trace_name/stage8a_reconfig_after/$trace_name \
      --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
      --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_${BW}gbps.yml \
      --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
      --comm-group-configuration=tlos+baton/mlsynth/output/$trace_name/stage8a_reconfig_after/comm_groups.json \
      --ep-packet-size=$PACKET_KIB --num-queues-per-dim=2 --no-bw-recording=true \
      --enable-reconfiguration=true --reconfiguration-config=examples/reconfiguration/uniform_8ms.json \
      --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true" \
    >"$WORK/results/logs/qwen_b1024_${TAG}_baton_wait_${BW}gbps_e2e.log" 2>&1
}

case "$ACTION" in
  train) train_weights ;;
  microbench) run_microbenchmark ;;
  profile) make_profile ;;
  build) build_overlay ;;
  e2e) run_e2e ;;
  all) run_microbenchmark; make_profile; build_overlay; run_e2e ;;
  *) usage >&2; exit 2 ;;
esac
