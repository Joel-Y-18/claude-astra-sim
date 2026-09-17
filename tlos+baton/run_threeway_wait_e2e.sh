#!/usr/bin/env bash
# Run Switch/legacy-min-hop/BATON empirical-wait E2E at S=4k.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
PROFILE_TOOL="$WORK/tools/make_wait_profile_from_logs.py"

[[ $# -ge 2 && $# -le 3 ]] || { echo "usage: $0 <qwen2|qwen36|deepseek> <switch|baton|legacy-minhop> [100|200|400]" >&2; exit 2; }
MODEL="$1"; VARIANT="$2"; BW_GBPS="${3:-100}"
WAIT_SEED="${TLOS2_WAIT_SEED:-0xBA70}"
RESULT_SUFFIX="${TLOS2_RESULT_SUFFIX:-}"
SWITCH_FABRIC="${TLOS2_SWITCH_FABRIC:-shared}"
RECONFIG_CONFIG="${TLOS2_RECONFIG_CONFIG:-examples/reconfiguration/uniform_8ms.json}"
case "$SWITCH_FABRIC" in shared|tlos) ;; *) echo "TLOS2_SWITCH_FABRIC must be shared or tlos" >&2; exit 2 ;; esac
case "$BW_GBPS" in 100|200|400) ;; *) echo "bandwidth must be 100, 200, or 400 GB/s" >&2; exit 2 ;; esac
case "$VARIANT" in
  switch) LABEL="switch_wait" ;;
  baton) LABEL="baton_wait" ;;
  legacy-minhop) LABEL="legacy_minhop_wait" ;;
  *) exit 2 ;;
esac

case "$MODEL" in
  qwen2)
    RESULT_DIR="$WORK/results"; CONFIG_DIR="$WORK/configs"; LOG_DIR="$WORK/results/logs"
    TRACE_PREFIX="qwen2-moe"; TRACE_TAIL="b1024-s4k_16dp_4pp_1tp_16ep_1024B_4096S_151936V_3584d_2b_100scale"
    if [[ "$VARIANT" == switch ]]; then BASE="$WORK/microbench/switch_traces/qwen_switch_s4096_seed*"; LOG="run_switch_${BW_GBPS}gbps_pkt1000kib.log"
    elif [[ "$VARIANT" == baton ]]; then BASE="$WORK/microbench/traces/qwen_baton_s4096_seed*"; LOG="run_baton_${BW_GBPS}gbps_pkt1000kib.log"
    else BASE="$WORK/microbench/legacy_minhop_traces/qwen_legacy_s4096_seed*"; LOG="run_legacy_minhop_${BW_GBPS}gbps_pkt1000kib.log"; fi
    PROFILE="$RESULT_DIR/qwen_b1024_s4k_${LABEL}_${BW_GBPS}gbps.json"
    CONFIG="$CONFIG_DIR/qwen_b1024_s4k_${LABEL}_${BW_GBPS}gbps${RESULT_SUFFIX}.yaml"
    TRACE_NAME="${TRACE_PREFIX}-${LABEL//_/-}-${TRACE_TAIL}"
    "$PY" "$PROFILE_TOOL" --output "$PROFILE" --model "Qwen2-57B-A14B" --variant "$VARIANT" \
      --dispatch-glob "$BASE"_dispatch/log/"$LOG" --combine-glob "$BASE"_combine/log/"$LOG"
    "$PY" "$WORK/tools/render_qwen_wait_config.py" --sequence 4096 --label "$LABEL" --profile "$PROFILE" --wait-seed "$WAIT_SEED" --output "$CONFIG"
    ;;
  qwen36)
    RESULT_DIR="$WORK/qwen36/results"; CONFIG_DIR="$WORK/qwen36/configs"; LOG_DIR="$WORK/qwen36/results/logs"
    TRACE_PREFIX="qwen36"; TRACE_TAIL="b1024-s4k_16dp_4pp_1tp_16ep_1024B_4096S_248320V_2048d_2b_100scale"
    if [[ "$VARIANT" == legacy-minhop ]]; then BASE="$WORK/qwen36/microbench/legacy_minhop_traces/qwen36_legacy_b1024_s4096_seed*"; LOG="run_legacy_minhop_${BW_GBPS}gbps_pkt1000kib.log"
    else BASE="$WORK/qwen36/microbench/traces/qwen36_b1024_s4096_seed*"; LOG="run_${VARIANT}_${BW_GBPS}gbps_pkt1000kib.log"; fi
    PROFILE="$RESULT_DIR/qwen36_b1024_s4k_${LABEL}_${BW_GBPS}gbps.json"
    CONFIG="$CONFIG_DIR/qwen36_b1024_s4k_${LABEL}_${BW_GBPS}gbps${RESULT_SUFFIX}.yaml"
    TRACE_NAME="${TRACE_PREFIX}-${LABEL}-${TRACE_TAIL}"
    "$PY" "$PROFILE_TOOL" --output "$PROFILE" --model "Qwen3.6-35B-A3B" --variant "$VARIANT" \
      --dispatch-glob "$BASE"_dispatch/log/"$LOG" --combine-glob "$BASE"_combine/log/"$LOG"
    "$PY" "$WORK/tools/render_qwen36_config.py" --mode "$LABEL" --profile "$PROFILE" --wait-seed "$WAIT_SEED" --routes "$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json" --output "$CONFIG"
    ;;
  deepseek)
    RESULT_DIR="$WORK/deepseek/results"; CONFIG_DIR="$WORK/deepseek/configs"; LOG_DIR="$WORK/deepseek/results/logs"
    TRACE_PREFIX="deepseek-v3"; TRACE_TAIL="b1024-s4k_16dp_4pp_1tp_16ep_1024B_4096S_129280V_7168d_2b_100scale"
    if [[ "$VARIANT" == legacy-minhop ]]; then BASE="$WORK/deepseek/microbench/legacy_minhop_traces/deepseek_legacy_b1024_s4096_seed*"; LOG="run_legacy_minhop_${BW_GBPS}gbps_pkt1000kib.log"
    else BASE="$WORK/deepseek/microbench/traces/deepseek_baton_b1024_s4096_seed*"; LOG="run_${VARIANT}_${BW_GBPS}gbps_pkt1000kib.log"; fi
    PROFILE="$RESULT_DIR/deepseek_v3_b1024_s4k_${LABEL}_${BW_GBPS}gbps.json"
    CONFIG="$CONFIG_DIR/deepseek_v3_b1024_s4k_${LABEL}_${BW_GBPS}gbps${RESULT_SUFFIX}.yaml"
    TRACE_NAME="${TRACE_PREFIX}-${LABEL//_/-}-${TRACE_TAIL}"
    "$PY" "$PROFILE_TOOL" --output "$PROFILE" --model "DeepSeek-V3" --variant "$VARIANT" \
      --dispatch-glob "$BASE"_dispatch/log/"$LOG" --combine-glob "$BASE"_combine/log/"$LOG"
    "$PY" "$WORK/tools/render_deepseek_wait_config.py" --batch 1024 --sequence 4096 --label "$LABEL" --profile "$PROFILE" --wait-seed "$WAIT_SEED" --output "$CONFIG"
    ;;
  *) exit 2 ;;
esac

case "$MODEL" in
  qwen2) RESULT_LOG="$LOG_DIR/qwen2_s4k_${LABEL}_${BW_GBPS}gbps${RESULT_SUFFIX}_e2e.log" ;;
  qwen36)
    if [[ "$VARIANT" == "legacy-minhop" ]]; then
      RESULT_LOG="$LOG_DIR/qwen36_s4k_${LABEL}_${BW_GBPS}gbps${RESULT_SUFFIX}_e2e.log"
    else
      RESULT_LOG="$LOG_DIR/qwen36_b1024_s4k_${LABEL}_${BW_GBPS}gbps${RESULT_SUFFIX}_e2e.log"
    fi
    ;;
  deepseek) RESULT_LOG="$LOG_DIR/deepseek_b1024_s4k_${LABEL}_${BW_GBPS}gbps${RESULT_SUFFIX}_e2e.log" ;;
esac
if [[ "${TLOS2_FORCE:-0}" != "1" && -f "$RESULT_LOG" ]]; then
  completed_ranks="$(rg -c 'Wall time:' "$RESULT_LOG" || true)"
  if [[ "$completed_ranks" == 64 ]]; then
    echo "already complete: $RESULT_LOG"
    exit 0
  fi
fi

TRACE_BASE="$WORK/mlsynth/output/$TRACE_NAME"
(cd "$WORK/mlsynth" && "$PY" synthesise_workload.py -c "$CONFIG")
PYTHON_BIN="$PY" bash "$WORK/preprocess/mlsynth_preprocess/process_moe_mlsynth_traces.sh" "$TRACE_BASE"
mkdir -p "$LOG_DIR"
if [[ "$VARIANT" == switch && "$SWITCH_FABRIC" == shared ]]; then
  STAGE="stage9_single_switch"
  SYSTEM="examples/system/native_collectives/mlsynth_roofline/1D_64npus.json"
  if [[ "$BW_GBPS" == 100 ]]; then
    NETWORK="examples/network/analytical/1D_64npus_shared_switch.yml"
  else
    NETWORK="examples/network/analytical/1D_64npus_shared_switch_${BW_GBPS}gbps.yml"
  fi
  RECONFIG_FLAGS="--enable-reconfiguration=false --ep-main-topo-split=true --link-random-queue=true"
else
  STAGE="stage8a_reconfig_after"
  SYSTEM="examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json"
  NETWORK="examples/network/analytical/3D_dims_1_4_16_fc_${BW_GBPS}gbps.yml"
  RECONFIG_FLAGS="--enable-reconfiguration=true --reconfiguration-config=$RECONFIG_CONFIG"
fi
docker run --rm --name "tlos-${MODEL}-${LABEL}-${BW_GBPS}gbps${RESULT_SUFFIX//_/-}-e2e" --shm-size=8g -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
  bash -c "./tlos+baton/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=${TRACE_BASE#$ROOT/}/$STAGE/$TRACE_NAME \
    --system-configuration=$SYSTEM \
    --network-configuration=$NETWORK \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=${TRACE_BASE#$ROOT/}/$STAGE/comm_groups.json \
    --ep-packet-size=1000 --num-queues-per-dim=2 --no-bw-recording=true \
    $RECONFIG_FLAGS \
    --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true" \
  >"$RESULT_LOG" 2>&1

completed_ranks="$(rg -c 'Wall time:' "$RESULT_LOG" || true)"
[[ "$completed_ranks" == 64 ]] || {
  echo "simulation did not report 64 rank wall times; see $RESULT_LOG" >&2
  exit 1
}
