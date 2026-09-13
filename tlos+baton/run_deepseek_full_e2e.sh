#!/usr/bin/env bash
# DeepSeek-V3 S=4k full packet-level E2E: Switch, legacy min-hop, BATON.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
ROUTES="$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
WEIGHTS="$WORK/weights/baton_v5_5_deepseek_seed315_16d8_k8.json"

[[ $# -ge 1 && $# -le 5 ]] || { echo "usage: $0 <switch|legacy-minhop|baton|baton-exact> [8|0.1] [1000|10000] [100|200|400] [256|512|1024]" >&2; exit 2; }
VARIANT="$1"
case "$VARIANT" in switch|legacy-minhop|baton|baton-exact) ;; *) exit 2 ;; esac
RECONFIG_MS="${2:-8}"
case "$RECONFIG_MS" in 8|0.1) ;; *) echo "reconfiguration delay must be 8 or 0.1 ms" >&2; exit 2 ;; esac
RECONFIG_CONFIG="examples/reconfiguration/uniform_${RECONFIG_MS}ms.json"
RUN_TAG="${RECONFIG_MS}ms"
PACKET_KIB="${3:-10000}"
case "$PACKET_KIB" in 1000|10000) ;; *) echo "EP packet size must be 1000 or 10000 KiB" >&2; exit 2 ;; esac
BW_GBPS="${4:-100}"
case "$BW_GBPS" in 100|200|400) ;; *) echo "bandwidth must be 100, 200, or 400 GB/s" >&2; exit 2 ;; esac
case "$BW_GBPS" in
  100) EP_BANDWIDTH_GBPS=12.5 ;;
  200) EP_BANDWIDTH_GBPS=25 ;;
  400) EP_BANDWIDTH_GBPS=50 ;;
esac
BATCH="${5:-1024}"
case "$BATCH" in 256|512|1024) ;; *) echo "batch must be 256, 512, or 1024" >&2; exit 2 ;; esac
SEQ_LEN=4096
EXACT_COALESCING=8
if [[ "$VARIANT" == "baton-exact" ]]; then
  SEQ_LEN="${TLOS_BATON_EXACT_SEQUENCE:-4096}"
  EXACT_COALESCING="${TLOS_BATON_EXACT_COALESCING:-8}"
  case "$SEQ_LEN" in 4080|4096) ;; *) echo "exact BATON sequence must be 4080 or 4096" >&2; exit 2 ;; esac
  [[ "$EXACT_COALESCING" =~ ^[1-9][0-9]*$ ]] || { echo "exact BATON coalescing must be a positive integer" >&2; exit 2; }
fi
if [[ "$SEQ_LEN" == "4096" ]]; then SEQ_TAG="s4k"; else SEQ_TAG="s${SEQ_LEN}"; fi
if [[ "${TLOS_BATON_ROUTE_DEBUG:-0}" == "1" ]]; then
  DEBUG_STAMP="$(date +%Y%m%d_%H%M%S)"
  export TLOS_BATON_ROUTE_DEBUG_PATH="$WORK/deepseek/full_e2e/debug/deepseek_v3_full_${VARIANT}_b${BATCH}_${SEQ_TAG}_c${EXACT_COALESCING}_${BW_GBPS}gbps_${RUN_TAG}_pkt${PACKET_KIB}kib_${DEBUG_STAMP}.jsonl"
  echo "[BATON_ROUTE_DEBUG] writing route accounting to $TLOS_BATON_ROUTE_DEBUG_PATH"
fi

if [[ "$VARIANT" == "baton-exact" ]]; then
  CONFIG="$WORK/deepseek/full_e2e/configs/deepseek_v3_full_${VARIANT}_b${BATCH}_${SEQ_TAG}_c${EXACT_COALESCING}.yaml"
else
  CONFIG="$WORK/deepseek/full_e2e/configs/deepseek_v3_full_${VARIANT}_b${BATCH}_s4k.yaml"
fi
LOG_DIR="$WORK/deepseek/full_e2e/logs"
"$PY" "$WORK/tools/render_deepseek_full_e2e_config.py" --batch "$BATCH" --sequence "$SEQ_LEN" \
  --baton-exact-token-coalescing "$EXACT_COALESCING" --variant "$VARIANT" \
  --routes "$ROUTES" --weights "$WEIGHTS" --output "$CONFIG"

case "$VARIANT" in
  switch)
    TRACE_NAME="deepseek-v3-full-switch-b${BATCH}-${SEQ_TAG}_16dp_4pp_1tp_16ep_${BATCH}B_${SEQ_LEN}S_129280V_7168d_2b_100scale"
    STAGE="stage9_single_switch"
    SYSTEM="examples/system/native_collectives/mlsynth_roofline/1D_64npus.json"
    if [[ "$BW_GBPS" == 100 ]]; then NETWORK="examples/network/analytical/1D_64npus_shared_switch.yml"; else NETWORK="examples/network/analytical/1D_64npus_shared_switch_${BW_GBPS}gbps.yml"; fi
    FLAGS="--enable-reconfiguration=false --ep-main-topo-split=true --link-random-queue=true"
    ;;
  legacy-minhop|baton)
    TRACE_NAME="deepseek-v3-full-${VARIANT}-b${BATCH}-s4k_16dp_4pp_1tp_16ep_${BATCH}B_4096S_129280V_7168d_2b_100scale"
    STAGE="stage8a_reconfig_after"
    SYSTEM="examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json"
    NETWORK="examples/network/analytical/3D_dims_1_4_16_fc_${BW_GBPS}gbps.yml"
    FLAGS="--enable-reconfiguration=true --reconfiguration-config=$RECONFIG_CONFIG --ep-bandwidth=$EP_BANDWIDTH_GBPS --ep-routes-file=${ROUTES#$ROOT/} --link-random-queue=true"
    ;;
  baton-exact)
    TRACE_NAME="deepseek-v3-full-${VARIANT}-b${BATCH}-${SEQ_TAG}-c${EXACT_COALESCING}_16dp_4pp_1tp_16ep_${BATCH}B_${SEQ_LEN}S_129280V_7168d_2b_100scale"
    STAGE="stage8a_reconfig_after"
    SYSTEM="examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json"
    NETWORK="examples/network/analytical/3D_dims_1_4_16_fc_${BW_GBPS}gbps.yml"
    FLAGS="--enable-reconfiguration=true --reconfiguration-config=$RECONFIG_CONFIG --ep-bandwidth=$EP_BANDWIDTH_GBPS --ep-routes-file=${ROUTES#$ROOT/} --link-random-queue=true"
    ;;
esac

TRACE_BASE="$WORK/mlsynth/output/$TRACE_NAME"
if [[ ! -f "$TRACE_BASE/$STAGE/comm_groups.json" ]]; then
  (cd "$WORK/mlsynth" && "$PY" synthesise_workload.py -c "$CONFIG")
  if [[ "$VARIANT" == "baton-exact" ]]; then
    PYTHON_BIN="$PY" bash "$WORK/preprocess/mlsynth_preprocess/process_moe_mlsynth_traces_mega_compact.sh" "$TRACE_BASE"
  else
    PYTHON_BIN="$PY" bash "$WORK/preprocess/mlsynth_preprocess/process_moe_mlsynth_traces.sh" "$TRACE_BASE"
  fi
fi
mkdir -p "$LOG_DIR"
if [[ "$VARIANT" == "baton-exact" ]]; then
  RESULT_LOG="$LOG_DIR/deepseek_v3_full_${VARIANT}_b${BATCH}_${SEQ_TAG}_c${EXACT_COALESCING}_${BW_GBPS}gbps_${RUN_TAG}_pkt${PACKET_KIB}kib_e2e.log"
else
  RESULT_LOG="$LOG_DIR/deepseek_v3_full_${VARIANT}_b${BATCH}_s4k_${BW_GBPS}gbps_${RUN_TAG}_pkt${PACKET_KIB}kib_e2e.log"
fi
docker run --rm --name "tlos-dsv3-full-${VARIANT}" --shm-size=12g -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
  bash -c "./tlos+baton/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=${TRACE_BASE#$ROOT/}/$STAGE/$TRACE_NAME \
    --system-configuration=$SYSTEM --network-configuration=$NETWORK \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=${TRACE_BASE#$ROOT/}/$STAGE/comm_groups.json \
    --ep-packet-size=$PACKET_KIB --num-queues-per-dim=2 --no-bw-recording=true $FLAGS \
    --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true" \
  >"$RESULT_LOG" 2>&1

rank_count="$(rg -c 'Wall time:' "$RESULT_LOG" || true)"
[[ "$rank_count" == 64 ]] || {
  echo "simulation did not report 64 rank wall times; see $RESULT_LOG" >&2
  exit 1
}
max_ns="$(rg -o 'Wall time: [0-9]+' "$RESULT_LOG" | sed -E 's/.*: //' | sort -n | tail -1)"
awk -v value="$max_ns" -v log="$RESULT_LOG" \
  'BEGIN { printf "complete: %.6f s max over 64 ranks (%s)\n", value / 1e9, log }'
