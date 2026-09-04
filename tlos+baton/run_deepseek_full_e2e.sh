#!/usr/bin/env bash
# DeepSeek-V3 b=256/S=4k full packet-level E2E: Switch, legacy min-hop, BATON.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
ROUTES="$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
WEIGHTS="$WORK/weights/baton_v5_5_deepseek_seed315_16d8_k8.json"

[[ $# -ge 1 && $# -le 3 ]] || { echo "usage: $0 <switch|legacy-minhop|baton|baton-exact> [8|0.1] [1000|10000]" >&2; exit 2; }
VARIANT="$1"
case "$VARIANT" in switch|legacy-minhop|baton|baton-exact) ;; *) exit 2 ;; esac
RECONFIG_MS="${2:-8}"
case "$RECONFIG_MS" in 8|0.1) ;; *) echo "reconfiguration delay must be 8 or 0.1 ms" >&2; exit 2 ;; esac
RECONFIG_CONFIG="examples/reconfiguration/uniform_${RECONFIG_MS}ms.json"
RUN_TAG="${RECONFIG_MS}ms"
PACKET_KIB="${3:-10000}"
case "$PACKET_KIB" in 1000|10000) ;; *) echo "EP packet size must be 1000 or 10000 KiB" >&2; exit 2 ;; esac
if [[ "${TLOS_BATON_ROUTE_DEBUG:-0}" == "1" ]]; then
  DEBUG_STAMP="$(date +%Y%m%d_%H%M%S)"
  export TLOS_BATON_ROUTE_DEBUG_PATH="$WORK/deepseek/full_e2e/debug/deepseek_v3_full_${VARIANT}_b256_s4k_100gbps_${RUN_TAG}_pkt${PACKET_KIB}kib_${DEBUG_STAMP}.jsonl"
  echo "[BATON_ROUTE_DEBUG] writing route accounting to $TLOS_BATON_ROUTE_DEBUG_PATH"
fi

CONFIG="$WORK/deepseek/full_e2e/configs/deepseek_v3_full_${VARIANT}_b256_s4k.yaml"
LOG_DIR="$WORK/deepseek/full_e2e/logs"
"$PY" "$WORK/tools/render_deepseek_full_e2e_config.py" --variant "$VARIANT" --routes "$ROUTES" --weights "$WEIGHTS" --output "$CONFIG"

case "$VARIANT" in
  switch)
    TRACE_NAME="deepseek-v3-full-switch-b256-s4k_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale"
    STAGE="stage9_single_switch"
    SYSTEM="examples/system/native_collectives/mlsynth_roofline/1D_64npus.json"
    NETWORK="examples/network/analytical/1D_64npus_shared_switch.yml"
    FLAGS="--enable-reconfiguration=false --ep-main-topo-split=true --link-random-queue=true"
    ;;
  legacy-minhop|baton|baton-exact)
    TRACE_NAME="deepseek-v3-full-${VARIANT}-b256-s4k_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale"
    STAGE="stage8a_reconfig_after"
    SYSTEM="examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json"
    NETWORK="examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml"
    FLAGS="--enable-reconfiguration=true --reconfiguration-config=$RECONFIG_CONFIG --ep-bandwidth=12.5 --ep-routes-file=${ROUTES#$ROOT/} --link-random-queue=true"
    ;;
esac

TRACE_BASE="$WORK/mlsynth/output/$TRACE_NAME"
(cd "$WORK/mlsynth" && "$PY" synthesise_workload.py -c "$CONFIG")
if [[ "$VARIANT" == "baton-exact" ]]; then
  PYTHON_BIN="$PY" bash "$WORK/preprocess/mlsynth_preprocess/process_moe_mlsynth_traces_mega_compact.sh" "$TRACE_BASE"
else
  PYTHON_BIN="$PY" bash "$WORK/preprocess/mlsynth_preprocess/process_moe_mlsynth_traces.sh" "$TRACE_BASE"
fi
mkdir -p "$LOG_DIR"
docker run --rm --name "tlos-dsv3-full-${VARIANT}" --shm-size=12g -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
  bash -c "./tlos+baton/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=${TRACE_BASE#$ROOT/}/$STAGE/$TRACE_NAME \
    --system-configuration=$SYSTEM --network-configuration=$NETWORK \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=${TRACE_BASE#$ROOT/}/$STAGE/comm_groups.json \
    --ep-packet-size=$PACKET_KIB --num-queues-per-dim=2 --no-bw-recording=true $FLAGS \
    --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true" \
  >"$LOG_DIR/deepseek_v3_full_${VARIANT}_b256_s4k_100gbps_${RUN_TAG}_pkt${PACKET_KIB}kib_e2e.log" 2>&1
