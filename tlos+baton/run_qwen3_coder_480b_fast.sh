#!/usr/bin/env bash
# One-seed Switch-versus-TLOS run for Qwen3-Coder-480B-A35B at S=8192.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
GEN="$ROOT/oric/microbench/generalized_expander/gen_microbench_generalized.py"
TRAIN="$ROOT/oric/microbench/generalized_expander/train_weighted_lookahead_costs.py"
PROFILE_TOOL="$WORK/tools/make_wait_profile_from_logs.py"
MATERIALIZE_DIST="$WORK/tools/materialize_expert_distribution.py"
ROUTES="$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
DIST_SOURCE="$WORK/mlsynth/distribution_files/traffic_matrix_64experts_per_iteration.json"
DIST="$WORK/qwen3_coder_480b/distributions/traffic_matrix_160experts_from_64.json"
WEIGHTS="$WORK/weights/baton_v5_5_qwen3_coder_480b_filex160_seed315_16d8_e160_k8.json"
SEED="${2:-0xdeadbeef}"
SEED_TAG="seed${SEED}"
SEQ=8192
BW="${1:-200}"
case "$BW" in 100|200|400) ;; *) echo "usage: $0 [100|200|400] [seed]" >&2; exit 2 ;; esac
PACKET_KIB=1000
TOKEN_COALESCING=8
SAMPLES_PER_RANK=$((1024 * SEQ / 16 / 16 / TOKEN_COALESCING))
BASE="$WORK/qwen3_coder_480b"
TRACES="$BASE/microbench/traces"
RESULTS="$BASE/results"
CONFIGS="$BASE/configs"
LOGS="$RESULTS/logs"

mkdir -p "$TRACES" "$RESULTS" "$CONFIGS" "$LOGS" "$(dirname "$WEIGHTS")"
PYTHONPYCACHEPREFIX=/private/tmp/tlos_baton_pycache "$PY" "$MATERIALIZE_DIST" \
  --input "$DIST_SOURCE" --output "$DIST" --num-experts 160
if [[ ! -f "$WEIGHTS" ]]; then
  PYTHONPYCACHEPREFIX=/private/tmp/tlos_baton_pycache "$PY" "$TRAIN" \
    --routes-file "$ROUTES" --distribution file --distribution-file "$DIST" --output "$WEIGHTS" \
    --ep-size 16 --num-experts 160 --tokens-per-rank 1000 --top-k 8 \
    --staged-path-policy source_local_weighted_edge_balance_lookahead \
    --seed 0x0badf00d --monte-carlo-samples 1 --iterations 3 --learning-rate 0.05
fi

for phase in dispatch combine; do
  name="qwen3_coder_480b_filex160_s8k_seed${SEED}_${phase}"
  if [[ ! -f "$TRACES/$name/meta.json" ]]; then
    PYTHONPYCACHEPREFIX=/private/tmp/tlos_baton_pycache "$PY" "$GEN" \
      --out-dir "$TRACES" --name "$name" --emit-variants switch expander \
      --phase "$phase" --experts-compute none --ep-size 16 --num-experts 160 --top-k 8 \
      --tokens-per-rank "$SAMPLES_PER_RANK" --token-coalescing-factor "$TOKEN_COALESCING" \
      --hidden-size 6144 --intermediate-size 2560 --bytes-per-val 2 \
      --token-distribution file --distribution-file "$DIST" \
      --routes-file "$ROUTES" \
      --exp-dispatch-mode piggyback_generalized \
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
    docker run --rm --name "tlos-qwen3-coder-${variant}-${phase}-${BW}" --shm-size=4g \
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
  profile="$RESULTS/qwen3_coder_480b_filex160_b1024_s8k_${variant}_wait_${BW}gbps_${SEED_TAG}.json"
  "$PY" "$PROFILE_TOOL" --output "$profile" --model "Qwen3-Coder-480B-A35B" \
    --variant "$variant" --expected-samples 1 \
    --dispatch-glob "$TRACES/qwen3_coder_480b_filex160_s8k_seed${SEED}_dispatch/log/run_${variant}_${BW}gbps_pkt${PACKET_KIB}kib.log" \
    --combine-glob "$TRACES/qwen3_coder_480b_filex160_s8k_seed${SEED}_combine/log/run_${variant}_${BW}gbps_pkt${PACKET_KIB}kib.log"

  mode="${variant}_wait"
  config="$CONFIGS/qwen3_coder_480b_filex160_b1024_s8k_${mode}_${BW}gbps_${SEED_TAG}.yaml"
  "$PY" "$WORK/tools/render_qwen3_coder_480b_config.py" --mode "$mode" \
    --profile "$profile" --wait-seed "$SEED" --name-suffix="-${SEED_TAG}" --output "$config"
  trace_name="qwen3-coder-480b-filex160-${mode}-b1024-s8k-${SEED_TAG}_16dp_4pp_1tp_16ep_1024B_8192S_151936V_6144d_2b_100scale"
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
  log="$LOGS/qwen3_coder_480b_filex160_b1024_s8k_${mode}_${BW}gbps_seed${SEED}_e2e.log"
  if [[ -f "$log" && "$(rg -c 'Wall time:' "$log" || true)" == 64 ]]; then
    continue
  fi
  docker run --rm --name "tlos-qwen3-coder-${variant}-${BW}-e2e" --shm-size=10g \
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
