#!/usr/bin/env bash
#
# Mixtral 8k batch-size sweep: switch vs expander (8ms reconfig)
# Models: 8x7B, 22B   Batch: 1024, 4096   BW: 1x, 2x, 4x
# EP packet size scaled with batch (base: 10000 KB at batch=256)
#
# Flags (set to "true" or "false" before running):
RUN_8x7B=true
RUN_22B=true
RUN_B1024=true
RUN_B4096=true
RUN_1x=true
RUN_2x=false
RUN_4x=false
RUN_SWITCH=true
RUN_EXPANDER=true
#
# Hot-path simulator stdout (~millions of [NODE]/[PP_COMPLETE]/... lines). Default: quiet → smaller logs
# and faster wall-clock. Set to "true" to restore legacy verbose traces.
SIM_HOTPATH_VERBOSE=false
#
set -euo pipefail

WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"
ROUTES_FILE="oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json"

if $SIM_HOTPATH_VERBOSE; then
    SUPPRESS_HOTPATH_FLAGS=""
else
    SUPPRESS_HOTPATH_FLAGS="--suppress-schedule-log --suppress-reconfig-log --suppress-issue-queue-log --suppress-ep-network-log"
fi

# Build trace list based on flags
TRACES=()
if $RUN_8x7B && $RUN_B1024; then TRACES+=("mixtral-8x7b-moe_16dp_4pp_1tp_8ep_1024B_8192S_32000V_4096d_2b_100scale"); fi
if $RUN_8x7B && $RUN_B4096; then TRACES+=("mixtral-8x7b-moe_16dp_4pp_1tp_8ep_4096B_8192S_32000V_4096d_2b_100scale"); fi
if $RUN_22B  && $RUN_B1024; then TRACES+=("mixtral-22b-moe_16dp_4pp_1tp_8ep_1024B_8192S_32000V_5120d_2b_100scale"); fi
if $RUN_22B  && $RUN_B4096; then TRACES+=("mixtral-22b-moe_16dp_4pp_1tp_8ep_4096B_8192S_32000V_5120d_2b_100scale"); fi

BWS=()
if $RUN_1x; then BWS+=(1x); fi
if $RUN_2x; then BWS+=(2x); fi
if $RUN_4x; then BWS+=(4x); fi

echo "Traces: ${#TRACES[@]}  BWs: ${BWS[*]}"
echo "Topologies: switch=$RUN_SWITCH  expander=$RUN_EXPANDER"
echo "Simulator hot-path stdout: SIM_HOTPATH_VERBOSE=${SIM_HOTPATH_VERBOSE}"
if [[ -n "${SUPPRESS_HOTPATH_FLAGS}" ]]; then
    echo "  suppress flags: ${SUPPRESS_HOTPATH_FLAGS}"
fi
echo ""

for TRACE in "${TRACES[@]}"; do
    TRACE_DIR="${WORKSPACE}/extern/MLSynth/output/${TRACE}"
    if [[ ! -d "${TRACE_DIR}/stage9_single_switch" ]]; then
        echo "ERROR: Trace not found or not preprocessed: ${TRACE}"
        echo "  Run gen_mixtral_8k_batchsweep.sh first."
        exit 1
    fi

    # Extract batch size and compute scaled EP packet size
    BATCH_TAG=$(echo "${TRACE}" | grep -o '[0-9]*B_8192S' | sed 's/_8192S//' | sed 's/B//')
    case "${BATCH_TAG}" in
        1024) EP_PKT=40000 ;;
        4096) EP_PKT=160000 ;;
        *)    EP_PKT=10000 ;;
    esac
    echo "--- ${TRACE}: batch=${BATCH_TAG}, ep-packet-size=${EP_PKT} KB ---"

    for BW in "${BWS[@]}"; do
        case "$BW" in
            1x) SW_NET="examples/network/analytical/1D_64npus_shared_switch.yml"
                EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml"
                EP_BW="14.3" ;;
            2x) SW_NET="examples/network/analytical/1D_64npus_shared_switch_200gbps.yml"
                EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_200gbps.yml"
                EP_BW="28.6" ;;
            4x) SW_NET="examples/network/analytical/1D_64npus_shared_switch_400gbps.yml"
                EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_400gbps.yml"
                EP_BW="57.1" ;;
        esac

        LOG_DIR="extern/MLSynth/output/${TRACE}/log"
        mkdir -p "${WORKSPACE}/${LOG_DIR}"
        TAG=$(echo "$TRACE" | tr -cd '[:alnum:]' | tail -c 20)

        # --- Switch ---
        if $RUN_SWITCH; then
            echo "=== SWITCH ${TRACE} ${BW} ==="
            START=$(date +%s)
            docker run --rm -t \
                --name "astra-sw-bs-${BW}-${TAG}" \
                --shm-size=8g \
                -v "${WORKSPACE}:/workspace" -w /workspace \
                astra-sim:latest \
                bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
                    --workload-configuration=extern/MLSynth/output/${TRACE}/stage9_single_switch/${TRACE} \
                    --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
                    --network-configuration=${SW_NET} \
                    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
                    --comm-group-configuration=extern/MLSynth/output/${TRACE}/stage9_single_switch/comm_groups.json \
                    --no-bw-recording=true \
                    --enable-reconfiguration=false \
                    --ep-main-topo-split=true \
                    --ep-packet-size=${EP_PKT} \
                    --num-queues-per-dim=2 \
                    --link-random-queue=true \
                    ${SUPPRESS_HOTPATH_FLAGS}" \
                > "${WORKSPACE}/${LOG_DIR}/run_switch_${BW}.log" 2>&1
            END=$(date +%s)
            echo "  wall-clock: $(( END - START ))s -> ${LOG_DIR}/run_switch_${BW}.log"
        fi

        # --- Expander with 8ms reconfiguration ---
        if $RUN_EXPANDER; then
            echo "=== EXPANDER-RECONF ${TRACE} ${BW} ==="
            START=$(date +%s)
            docker run --rm -t \
                --name "astra-ex-bs-${BW}-${TAG}" \
                --shm-size=8g \
                -v "${WORKSPACE}:/workspace" -w /workspace \
                astra-sim:latest \
                bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
                    --workload-configuration=extern/MLSynth/output/${TRACE}/stage8a_reconfig_after/${TRACE} \
                    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
                    --network-configuration=${EX_NET} \
                    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
                    --comm-group-configuration=extern/MLSynth/output/${TRACE}/stage8a_reconfig_after/comm_groups.json \
                    --ep-bandwidth=${EP_BW} \
                    --ep-routes-file=${ROUTES_FILE} \
                    --ep-packet-size=${EP_PKT} \
                    --num-queues-per-dim=2 \
                    --no-bw-recording=true \
                    --enable-reconfiguration=true \
                    --reconfiguration-config=examples/reconfiguration/uniform_8ms.json \
                    ${SUPPRESS_HOTPATH_FLAGS}" \
                > "${WORKSPACE}/${LOG_DIR}/run_expander_${BW}_reconfig8ms.log" 2>&1
            END=$(date +%s)
            echo "  wall-clock: $(( END - START ))s -> ${LOG_DIR}/run_expander_${BW}_reconfig8ms.log"
        fi
    done
done

echo ""
echo "=============================================="
echo "Results (batch-size sweep)"
echo "=============================================="
python3 - "${WORKSPACE}" <<'PY'
import re, sys, pathlib
ws = sys.argv[1]
traces = {
    "8x7B b1024": "mixtral-8x7b-moe_16dp_4pp_1tp_8ep_1024B_8192S_32000V_4096d_2b_100scale",
    "8x7B b4096": "mixtral-8x7b-moe_16dp_4pp_1tp_8ep_4096B_8192S_32000V_4096d_2b_100scale",
    "22B  b1024": "mixtral-22b-moe_16dp_4pp_1tp_8ep_1024B_8192S_32000V_5120d_2b_100scale",
    "22B  b4096": "mixtral-22b-moe_16dp_4pp_1tp_8ep_4096B_8192S_32000V_5120d_2b_100scale",
}
for label, trace in traces.items():
    base = pathlib.Path(ws) / "extern/MLSynth/output" / trace / "log"
    has_any = any((base / f).exists() for f in ["run_switch_1x.log","run_expander_1x_reconfig8ms.log"])
    if not has_any:
        continue
    print(f"\n{label}:")
    print(f"  {'BW':>4s}  {'Switch':>10s}  {'Expander':>10s}  {'Slowdown':>12s}")
    for bw in ("1x", "2x", "4x"):
        vals = {}
        for mode, pat in [("switch", f"run_switch_{bw}.log"),
                          ("expander", f"run_expander_{bw}_reconfig8ms.log")]:
            p = base / pat
            if not p.exists():
                vals[mode] = None; continue
            walls = [int(m.group(1)) for line in p.open(errors='ignore')
                     for m in [re.search(r'Wall time: (\d+)', line)] if m]
            vals[mode] = max(walls)/1e6 if walls else None
        sw, ex = vals.get("switch"), vals.get("expander")
        if sw and ex:
            delta = ex - sw
            pct = delta / sw * 100
            print(f"  {bw:>4s}  {sw:10.1f}  {ex:10.1f}  {delta:+8.1f} ({pct:+.1f}%)")
        elif sw:
            print(f"  {bw:>4s}  {sw:10.1f}  {'N/A':>10s}")
        elif ex:
            print(f"  {bw:>4s}  {'N/A':>10s}  {ex:10.1f}")
        else:
            pass
PY
