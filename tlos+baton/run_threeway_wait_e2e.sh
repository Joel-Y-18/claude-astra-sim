#!/usr/bin/env bash
# Run symmetric Switch/legacy-min-hop/BATON empirical-wait E2E at S=4k, 100 GB/s.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
PROFILE_TOOL="$WORK/tools/make_wait_profile_from_logs.py"

[[ $# -eq 2 ]] || { echo "usage: $0 <qwen2|qwen36|deepseek> <switch|baton|legacy-minhop>" >&2; exit 2; }
MODEL="$1"; VARIANT="$2"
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
    if [[ "$VARIANT" == switch ]]; then BASE="$WORK/microbench/switch_traces/qwen_switch_s4096_seed*"; LOG="run_switch_100gbps_pkt1000kib.log"
    elif [[ "$VARIANT" == baton ]]; then BASE="$WORK/microbench/traces/qwen_baton_s4096_seed*"; LOG="run_baton_100gbps_pkt1000kib.log"
    else BASE="$WORK/microbench/legacy_minhop_traces/qwen_legacy_s4096_seed*"; LOG="run_legacy_minhop_100gbps_pkt1000kib.log"; fi
    PROFILE="$RESULT_DIR/qwen_b1024_s4k_${LABEL}_100gbps.json"
    CONFIG="$CONFIG_DIR/qwen_b1024_s4k_${LABEL}_100gbps.yaml"
    TRACE_NAME="${TRACE_PREFIX}-${LABEL//_/-}-${TRACE_TAIL}"
    "$PY" "$PROFILE_TOOL" --output "$PROFILE" --model "Qwen2-57B-A14B" --variant "$VARIANT" \
      --dispatch-glob "$BASE"_dispatch/log/"$LOG" --combine-glob "$BASE"_combine/log/"$LOG"
    "$PY" "$WORK/tools/render_qwen_wait_config.py" --sequence 4096 --label "$LABEL" --profile "$PROFILE" --output "$CONFIG"
    ;;
  qwen36)
    RESULT_DIR="$WORK/qwen36/results"; CONFIG_DIR="$WORK/qwen36/configs"; LOG_DIR="$WORK/qwen36/results/logs"
    TRACE_PREFIX="qwen36"; TRACE_TAIL="b1024-s4k_16dp_4pp_1tp_16ep_1024B_4096S_248320V_2048d_2b_100scale"
    if [[ "$VARIANT" == legacy-minhop ]]; then BASE="$WORK/qwen36/microbench/legacy_minhop_traces/qwen36_legacy_b1024_s4096_seed*"; LOG="run_legacy_minhop_100gbps_pkt1000kib.log"
    else BASE="$WORK/qwen36/microbench/traces/qwen36_b1024_s4096_seed*"; LOG="run_${VARIANT}_100gbps_pkt1000kib.log"; fi
    PROFILE="$RESULT_DIR/qwen36_b1024_s4k_${LABEL}_100gbps.json"
    CONFIG="$CONFIG_DIR/qwen36_b1024_s4k_${LABEL}_100gbps.yaml"
    TRACE_NAME="${TRACE_PREFIX}-${LABEL}-${TRACE_TAIL}"
    "$PY" "$PROFILE_TOOL" --output "$PROFILE" --model "Qwen3.6-35B-A3B" --variant "$VARIANT" \
      --dispatch-glob "$BASE"_dispatch/log/"$LOG" --combine-glob "$BASE"_combine/log/"$LOG"
    "$PY" "$WORK/tools/render_qwen36_config.py" --mode "$LABEL" --profile "$PROFILE" --routes "$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json" --output "$CONFIG"
    ;;
  deepseek)
    RESULT_DIR="$WORK/deepseek/results"; CONFIG_DIR="$WORK/deepseek/configs"; LOG_DIR="$WORK/deepseek/results/logs"
    TRACE_PREFIX="deepseek-v3"; TRACE_TAIL="b256-s4k_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale"
    if [[ "$VARIANT" == legacy-minhop ]]; then BASE="$WORK/deepseek/microbench/legacy_minhop_traces/deepseek_legacy_b256_s4096_seed*"; LOG="run_legacy_minhop_100gbps_pkt1000kib.log"
    else BASE="$WORK/deepseek/microbench/traces/deepseek_baton_b256_s4096_seed*"; LOG="run_${VARIANT}_100gbps_pkt1000kib.log"; fi
    PROFILE="$RESULT_DIR/deepseek_v3_b256_s4k_${LABEL}_100gbps.json"
    CONFIG="$CONFIG_DIR/deepseek_v3_b256_s4k_${LABEL}_100gbps.yaml"
    TRACE_NAME="${TRACE_PREFIX}-${LABEL//_/-}-${TRACE_TAIL}"
    "$PY" "$PROFILE_TOOL" --output "$PROFILE" --model "DeepSeek-V3" --variant "$VARIANT" \
      --dispatch-glob "$BASE"_dispatch/log/"$LOG" --combine-glob "$BASE"_combine/log/"$LOG"
    "$PY" "$WORK/tools/render_deepseek_wait_config.py" --batch 256 --sequence 4096 --label "$LABEL" --profile "$PROFILE" --output "$CONFIG"
    ;;
  *) exit 2 ;;
esac

TRACE_BASE="$WORK/mlsynth/output/$TRACE_NAME"
(cd "$WORK/mlsynth" && "$PY" synthesise_workload.py -c "$CONFIG")
PYTHON_BIN="$PY" bash "$WORK/preprocess/mlsynth_preprocess/process_moe_mlsynth_traces.sh" "$TRACE_BASE"
mkdir -p "$LOG_DIR"
docker run --rm --name "tlos-${MODEL}-${LABEL}-e2e" --shm-size=8g -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
  bash -c "./tlos+baton/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=${TRACE_BASE#$ROOT/}/stage8a_reconfig_after/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=${TRACE_BASE#$ROOT/}/stage8a_reconfig_after/comm_groups.json \
    --ep-packet-size=1000 --num-queues-per-dim=2 --no-bw-recording=true \
    --enable-reconfiguration=true --reconfiguration-config=examples/reconfiguration/uniform_8ms.json \
    --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true" \
  >"$LOG_DIR/${MODEL}_s4k_${LABEL}_100gbps_e2e.log" 2>&1
