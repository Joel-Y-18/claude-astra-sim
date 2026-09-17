#!/usr/bin/env bash
# Run the physical 4x4x4-torus E2E baseline for the completed Qwen2, Qwen3.6,
# and DeepSeek-V3 workloads. All use their direct EP trace: EP traffic is routed
# by the torus itself, never by an expander route overlay.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
ROUTES="$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"

[[ $# -eq 2 || $# -eq 3 ]] || {
  echo "usage: $0 <qwen2|qwen2-s8k|qwen3-coder|qwen36|deepseek> <100|200|400> [seed]" >&2
  exit 2
}

MODEL="$1"
BW_GBPS="$2"
SEED="${3:-}"
SEED_SUFFIX="${SEED:+-rseed${SEED}}"
case "$MODEL" in qwen2|qwen2-s8k|qwen3-coder|qwen36|deepseek) ;; *) exit 2 ;; esac
case "$BW_GBPS" in 100|200|400) ;; *) exit 2 ;; esac

case "$BW_GBPS" in
  100) TORUS_PER_DIM_GBPS=34 ;;
  200) TORUS_PER_DIM_GBPS=67 ;;
  400) TORUS_PER_DIM_GBPS=134 ;;
esac

case "$MODEL" in
  qwen2)
    TRACE_NAME="qwen2-moe-ep16-p2p-file-dist-b1024-s4k_16dp_4pp_1tp_16ep_1024B_4096S_151936V_3584d_2b_100scale"
    TRACE_BASE="$ROOT/extern/MLSynth/output/$TRACE_NAME"
    PACKET_KIB=1000
    ;;
  qwen2-s8k)
    if [[ -n "$SEED" ]]; then
      TRACE_NAME="qwen2-moe-direct-b1024-s8k${SEED_SUFFIX}_16dp_4pp_1tp_16ep_1024B_8192S_151936V_3584d_2b_100scale"
      TRACE_BASE="$WORK/mlsynth/output/$TRACE_NAME"
    else
      TRACE_NAME="qwen2-moe-ep16-p2p-file-dist-b1024-s8k_16dp_4pp_1tp_16ep_1024B_8192S_151936V_3584d_2b_100scale"
      TRACE_BASE="$ROOT/extern/MLSynth/output/$TRACE_NAME"
    fi
    PACKET_KIB=1000
    ;;
  qwen3-coder)
    TRACE_NAME="qwen3-coder-480b-filex160-direct-b1024-s8k${SEED_SUFFIX}_16dp_4pp_1tp_16ep_1024B_8192S_151936V_6144d_2b_100scale"
    TRACE_BASE="$WORK/mlsynth/output/$TRACE_NAME"
    PACKET_KIB=1000
    ;;
  qwen36)
    TRACE_NAME="qwen36-switch-b1024-s4k_16dp_4pp_1tp_16ep_1024B_4096S_248320V_2048d_2b_100scale"
    TRACE_BASE="$WORK/mlsynth/output/$TRACE_NAME"
    PACKET_KIB=1000
    ;;
  deepseek)
    TRACE_NAME="deepseek-v3-full-switch-b1024-s4k${SEED_SUFFIX}_16dp_4pp_1tp_16ep_1024B_4096S_129280V_7168d_2b_100scale"
    TRACE_BASE="$WORK/mlsynth/output/$TRACE_NAME"
    PACKET_KIB=1000
    ;;
esac

STAGE="stage4.1_numeric_pg"
TRACE_PATH="$TRACE_BASE/$STAGE/$TRACE_NAME"
COMM_GROUPS="$TRACE_BASE/$STAGE/comm_groups.json"

if [[ ! -d "$TRACE_BASE/$STAGE" || ! -f "$COMM_GROUPS" ]]; then
  if [[ ! -d "$TRACE_BASE/et" ]]; then
    case "$MODEL" in
      qwen2)
        CONFIG="$ROOT/extern/MLSynth/configs/qwen2_57b_moe_64gpu_ep16_p2p_file_dist_b1024_s4k.yaml"
        SYNTH_DIR="$ROOT/extern/MLSynth"
        ;;
      qwen2-s8k)
        if [[ -n "$SEED" ]]; then
          CONFIG="$WORK/qwen2_s8k_fast/configs/qwen2_b1024_s8k_direct_seed${SEED}.yaml"
          "$PY" "$WORK/tools/render_qwen2_direct_config.py" --name-suffix="$SEED_SUFFIX" --routing-seed "$SEED" --output "$CONFIG"
        else
          CONFIG="$WORK/mlsynth/configs/qwen2_57b_moe_64gpu_ep16_p2p_file_dist_b1024_s8k.yaml"
        fi
        SYNTH_DIR="$WORK/mlsynth"
        ;;
      qwen3-coder)
        CONFIG="$WORK/qwen3_coder_480b/configs/qwen3_coder_480b_filex160_b1024_s8k_direct${SEED_SUFFIX}.yaml"
        "$PY" "$WORK/tools/render_qwen3_coder_480b_config.py" --mode direct --name-suffix="$SEED_SUFFIX" --routing-seed "$SEED" --output "$CONFIG"
        SYNTH_DIR="$WORK/mlsynth"
        ;;
      qwen36)
        CONFIG="$WORK/qwen36/configs/qwen36_b1024_s4k_switch_${BW_GBPS}gbps.yaml"
        "$PY" "$WORK/tools/render_qwen36_config.py" --mode switch --routes "$ROUTES" --output "$CONFIG"
        SYNTH_DIR="$WORK/mlsynth"
        ;;
      deepseek)
        CONFIG="$WORK/deepseek/full_e2e/configs/deepseek_v3_full_switch_b1024_s4k${SEED_SUFFIX}.yaml"
        if [[ -n "$SEED" ]]; then
          "$PY" "$WORK/tools/render_deepseek_full_e2e_config.py" --batch 1024 --variant switch --routes "$ROUTES" --name-suffix="$SEED_SUFFIX" --routing-seed "$SEED" --output "$CONFIG"
        else
          "$PY" "$WORK/tools/render_deepseek_full_e2e_config.py" --batch 1024 --variant switch --routes "$ROUTES" --output "$CONFIG"
        fi
        SYNTH_DIR="$WORK/mlsynth"
        ;;
    esac
    [[ -f "$CONFIG" ]] || { echo "missing model config: $CONFIG" >&2; exit 1; }
    (cd "$SYNTH_DIR" && "$PY" synthesise_workload.py -c "$CONFIG")
  fi
  PYTHON_BIN="$PY" bash "$WORK/preprocess/mlsynth_preprocess/process_moe_mlsynth_traces.sh" "$TRACE_BASE"
fi

[[ -d "$TRACE_BASE/$STAGE" && -f "$COMM_GROUPS" ]] || {
  echo "failed to materialize direct trace: $TRACE_BASE/$STAGE" >&2
  exit 1
}

OUT_DIR="$WORK/torus/results"
mkdir -p "$OUT_DIR"
if [[ "$MODEL" == deepseek ]]; then
  LOG="$OUT_DIR/${MODEL}_b1024_s4k_torus_${BW_GBPS}gbps${SEED_SUFFIX}_e2e.log"
elif [[ "$MODEL" == qwen2-s8k ]]; then
  LOG="$OUT_DIR/qwen2_s8k_torus_${BW_GBPS}gbps${SEED_SUFFIX}_e2e.log"
elif [[ "$MODEL" == qwen3-coder ]]; then
  LOG="$OUT_DIR/qwen3_coder_480b_filex160_s8k_torus_${BW_GBPS}gbps${SEED_SUFFIX}_e2e.log"
else
  LOG="$OUT_DIR/${MODEL}_s4k_torus_${BW_GBPS}gbps_e2e.log"
fi

if [[ "${TLOS2_FORCE:-0}" != "1" && -f "$LOG" && "$(rg -c 'Wall time:' "$LOG" || true)" == 64 ]]; then
  echo "already complete: $LOG"
  exit 0
fi

docker run --rm --name "tlos-${MODEL}-torus-${BW_GBPS}" --shm-size=12g \
  -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
  bash -c "./tlos+baton/build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \\
    --workload-configuration=${TRACE_PATH#$ROOT/} \\
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \\
    --network-configuration=examples/network/analytical/3D_dims_4_4_4_torus_${TORUS_PER_DIM_GBPS}gbps.yml \\
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \\
    --comm-group-configuration=${COMM_GROUPS#$ROOT/} \\
    --ep-packet-size=$PACKET_KIB --num-queues-per-dim=2 --no-bw-recording=true \\
    --enable-reconfiguration=false \\
    --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true" \
  >"$LOG" 2>&1

wall_times="$(rg -o 'sys\[[0-9]+\], Wall time: [0-9]+' "$LOG" | sed -E 's/.*: //' | sort -n)"
rank_count="$(printf '%s\n' "$wall_times" | sed '/^$/d' | wc -l | tr -d ' ')"
max_ns="$(printf '%s\n' "$wall_times" | sed '/^$/d' | tail -1)"
[[ "$rank_count" == 64 && -n "$max_ns" ]] || {
  echo "simulation did not report 64 rank wall times; see $LOG" >&2
  exit 1
}
awk -v value="$max_ns" -v model="$MODEL" -v bw="$BW_GBPS" -v dim="$TORUS_PER_DIM_GBPS" \
  'BEGIN { printf "%s torus %s GB/s nominal (%s GB/s/dim): %.6f s max over 64 ranks\n", model, bw, dim, value / 1e9 }'
