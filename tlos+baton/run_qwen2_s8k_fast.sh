#!/usr/bin/env bash
# One-seed Switch-versus-TLOS run for Qwen2-57B-A14B at S=8192.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
GEN="$ROOT/oric/microbench/generalized_expander/gen_microbench_generalized.py"
PROFILE_TOOL="$WORK/tools/make_wait_profile_from_logs.py"
ROUTES="$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
WEIGHTS="$WORK/weights/baton_v5_5_qwen_seed315_16d8_k8.json"
DIST="$WORK/mlsynth/distribution_files/traffic_matrix_64experts_per_iteration.json"
SEED="${2:-0xdeadbeef}"
SEED_TAG="seed${SEED}"
SEQ=8192
BW="${1:-200}"
case "$BW" in 100|200|400) ;; *) echo "usage: $0 [100|200|400] [seed]" >&2; exit 2 ;; esac
PACKET_KIB=1000
TOKEN_COALESCING=8
TOKENS_PER_RANK=$((4 * SEQ * 5 / 4))
SAMPLES_PER_RANK=$((TOKENS_PER_RANK / TOKEN_COALESCING))
BASE="$WORK/qwen2_s8k_fast"
TRACES="$BASE/microbench/traces"
RESULTS="$BASE/results"
CONFIGS="$BASE/configs"
LOGS="$RESULTS/logs"

mkdir -p "$TRACES" "$RESULTS" "$CONFIGS" "$LOGS"

for phase in dispatch combine; do
  name="qwen2_s8k_seed${SEED}_${phase}"
  if [[ ! -f "$TRACES/$name/meta.json" ]]; then
    PYTHONPYCACHEPREFIX=/private/tmp/tlos_baton_pycache "$PY" "$GEN" \
      --out-dir "$TRACES" --name "$name" --emit-variants switch expander \
      --phase "$phase" --experts-compute none --ep-size 16 --num-experts 64 --top-k 8 \
      --tokens-per-rank "$SAMPLES_PER_RANK" --token-coalescing-factor "$TOKEN_COALESCING" \
      --hidden-size 3584 --intermediate-size 2560 --bytes-per-val 2 \
      --token-distribution file --distribution-file "$DIST" \
      --routes-file "$ROUTES" --exp-dispatch-mode piggyback_generalized \
      --staged-path-policy source_local_weighted_edge_balance_lookahead \
      --link-costs-file "$WEIGHTS" --exp-combine-mode pbfr --seed "$SEED"
  fi

  for variant in switch baton; do
    if [[ "$variant" == switch ]]; then
      trace_dir="$TRACES/$name/switch"
      case "$BW" in
        100) network="oric/microbench/configs/network/1D_16npus_shared_switch.yml" ;;
        200) network="oric/microbench/configs/network/1D_16npus_shared_switch_200gbps.yml" ;;
        400) network="oric/microbench/configs/network/1D_16npus_shared_switch_400gbps.yml" ;;
      esac
      flags="--ep-main-topo-split=true --link-random-queue=true"
    else
      trace_dir="$TRACES/$name/expander"
      case "$BW" in
        100) network="oric/microbench/configs/network/1D_16npus_fc.yml" ;;
        200) network="oric/microbench/configs/network/1D_16npus_fc_200gbps.yml" ;;
        400) network="oric/microbench/configs/network/1D_16npus_fc_400gbps.yml" ;;
      esac
      flags=""
    fi
    log="$TRACES/$name/log/run_${variant}_${BW}gbps_pkt${PACKET_KIB}kib.log"
    mkdir -p "$(dirname "$log")"
    if [[ -f "$log" && "$(rg -c 'Wall time:' "$log" || true)" == 16 ]]; then
      continue
    fi
    docker run --rm --name "tlos-qwen2-s8k-${variant}-${phase}-${BW}" --shm-size=4g \
      -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
      bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
        --workload-configuration=${trace_dir#$ROOT/}/$name \
        --system-configuration=oric/microbench/configs/system/1D_16npus.json \
        --network-configuration=$network \
        --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
        --comm-group-configuration=${trace_dir#$ROOT/}/comm_groups.json \
        --no-bw-recording=true --enable-reconfiguration=false --ep-packet-size=$PACKET_KIB $flags \
        --suppress-schedule-log=true --suppress-reconfig-log=true \
        --suppress-issue-queue-log=true --suppress-ep-network-log=true" >"$log" 2>&1
  done
done

for variant in switch baton; do
  profile="$RESULTS/qwen2_b1024_s8k_${variant}_wait_${BW}gbps_${SEED_TAG}.json"
  "$PY" "$PROFILE_TOOL" --output "$profile" --model "Qwen2-57B-A14B" \
    --variant "$variant" --expected-samples 1 \
    --dispatch-glob "$TRACES/qwen2_s8k_seed${SEED}_dispatch/log/run_${variant}_${BW}gbps_pkt${PACKET_KIB}kib.log" \
    --combine-glob "$TRACES/qwen2_s8k_seed${SEED}_combine/log/run_${variant}_${BW}gbps_pkt${PACKET_KIB}kib.log"

  label="${variant}_wait"
  config="$CONFIGS/qwen2_b1024_s8k_${label}_${BW}gbps_${SEED_TAG}.yaml"
  "$PY" "$WORK/tools/render_qwen_wait_config.py" --sequence "$SEQ" --label "$label" \
    --profile "$profile" --wait-seed "$SEED" --name-suffix="-${SEED_TAG}" --output "$config"
  trace_name="qwen2-moe-${variant}-wait-b1024-s8k-${SEED_TAG}_16dp_4pp_1tp_16ep_1024B_8192S_151936V_3584d_2b_100scale"
  trace_base="$WORK/mlsynth/output/$trace_name"
  (cd "$WORK/mlsynth" && "$PY" synthesise_workload.py -c "$config")
  PYTHON_BIN="$PY" bash "$WORK/preprocess/mlsynth_preprocess/process_moe_mlsynth_traces.sh" "$trace_base"

  if [[ "$variant" == switch ]]; then
    stage="stage9_single_switch"
    system="examples/system/native_collectives/mlsynth_roofline/1D_64npus.json"
    case "$BW" in
      100) network="examples/network/analytical/1D_64npus_shared_switch.yml" ;;
      200) network="examples/network/analytical/1D_64npus_shared_switch_200gbps.yml" ;;
      400) network="examples/network/analytical/1D_64npus_shared_switch_400gbps.yml" ;;
    esac
    flags="--enable-reconfiguration=false --ep-main-topo-split=true --link-random-queue=true"
  else
    stage="stage8a_reconfig_after"
    system="examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json"
    network="examples/network/analytical/3D_dims_1_4_16_fc_${BW}gbps.yml"
    flags="--enable-reconfiguration=true --reconfiguration-config=examples/reconfiguration/uniform_8ms.json"
  fi
  log="$LOGS/qwen2_b1024_s8k_${label}_${BW}gbps_seed${SEED}_e2e.log"
  if [[ -f "$log" && "$(rg -c 'Wall time:' "$log" || true)" == 64 ]]; then
    continue
  fi
  docker run --rm --name "tlos-qwen2-s8k-${variant}-${BW}-e2e" --shm-size=8g \
    -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
    bash -c "./tlos+baton/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
      --workload-configuration=${trace_base#$ROOT/}/$stage/$trace_name \
      --system-configuration=$system --network-configuration=$network \
      --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
      --comm-group-configuration=${trace_base#$ROOT/}/$stage/comm_groups.json \
      --ep-packet-size=$PACKET_KIB --num-queues-per-dim=2 --no-bw-recording=true $flags \
      --suppress-schedule-log=true --suppress-reconfig-log=true \
      --suppress-issue-queue-log=true" >"$log" 2>&1
  [[ "$(rg -c 'Wall time:' "$log")" == 64 ]]
done
