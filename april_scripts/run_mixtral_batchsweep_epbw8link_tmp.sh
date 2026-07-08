#!/usr/bin/env bash
#
# TEMPORARY: Mixtral batch-sweep expander runs with 8-link EP bandwidth (12.5/25/50)
# instead of the standard 7-link (14.3/28.6/57.1).
# Switch results are reused from existing logs; this script only runs expander.
#
set -euo pipefail

WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"
ROUTES_FILE="oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json"
SUPPRESS_HOTPATH_FLAGS="--suppress-schedule-log --suppress-reconfig-log --suppress-issue-queue-log --suppress-ep-network-log"

TRACES=(
    "mixtral-8x7b-moe_16dp_4pp_1tp_8ep_1024B_8192S_32000V_4096d_2b_100scale"
    "mixtral-8x7b-moe_16dp_4pp_1tp_8ep_4096B_8192S_32000V_4096d_2b_100scale"
    "mixtral-22b-moe_16dp_4pp_1tp_8ep_1024B_8192S_32000V_5120d_2b_100scale"
    "mixtral-22b-moe_16dp_4pp_1tp_8ep_4096B_8192S_32000V_5120d_2b_100scale"
)

for TRACE in "${TRACES[@]}"; do
    BATCH_TAG=$(echo "${TRACE}" | grep -o '[0-9]*B_8192S' | sed 's/_8192S//' | sed 's/B//')
    case "${BATCH_TAG}" in
        1024) EP_PKT=40000 ;;
        4096) EP_PKT=160000 ;;
        *)    EP_PKT=10000 ;;
    esac

    LOG_DIR="extern/MLSynth/output/${TRACE}/log"
    mkdir -p "${WORKSPACE}/${LOG_DIR}"
    TAG=$(echo "$TRACE" | tr -cd '[:alnum:]' | tail -c 20)

    for BW in 1x 2x 4x; do
        case "$BW" in
            1x) EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml"
                EP_BW="12.5" ;;
            2x) EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_200gbps.yml"
                EP_BW="25.0" ;;
            4x) EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_400gbps.yml"
                EP_BW="50.0" ;;
        esac

        LOG_FILE="${LOG_DIR}/run_expander_${BW}_ep8link_reconfig8ms.log"
        echo "=== EXPANDER-8LINK ${TRACE} ${BW} ep-bw=${EP_BW} ==="
        START=$(date +%s)
        docker run --rm -t \
            --name "astra-ex8-${BW}-${TAG}" \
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
            > "${WORKSPACE}/${LOG_FILE}" 2>&1
        END=$(date +%s)
        echo "  wall-clock: $(( END - START ))s -> ${LOG_FILE}"
    done
done

echo ""
echo "=============================================="
echo "Results: switch vs expander-7link vs expander-8link"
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
def get_wall(path):
    if not path.exists():
        return None
    walls = [int(m.group(1)) for line in path.open(errors='ignore')
             for m in [re.search(r'Wall time: (\d+)', line)] if m]
    return max(walls)/1e6 if walls else None

for label, trace in traces.items():
    base = pathlib.Path(ws) / "extern/MLSynth/output" / trace / "log"
    print(f"\n{label}:")
    print(f"  {'BW':>4s}  {'Switch':>10s}  {'Exp-7link':>10s}  {'Exp-8link':>10s}  {'7link vs SW':>12s}  {'8link vs SW':>12s}  {'8link vs 7link':>14s}")
    for bw in ("1x", "2x", "4x"):
        sw  = get_wall(base / f"run_switch_{bw}.log")
        e7  = get_wall(base / f"run_expander_{bw}_reconfig8ms.log")
        e8  = get_wall(base / f"run_expander_{bw}_ep8link_reconfig8ms.log")
        cols = []
        cols.append(f"{bw:>4s}")
        cols.append(f"{sw:10.1f}" if sw else f"{'N/A':>10s}")
        cols.append(f"{e7:10.1f}" if e7 else f"{'N/A':>10s}")
        cols.append(f"{e8:10.1f}" if e8 else f"{'N/A':>10s}")
        if sw and e7:
            d = e7-sw; p = d/sw*100
            cols.append(f"{d:+8.1f} ({p:+.1f}%)")
        else:
            cols.append(f"{'':>12s}")
        if sw and e8:
            d = e8-sw; p = d/sw*100
            cols.append(f"{d:+8.1f} ({p:+.1f}%)")
        else:
            cols.append(f"{'':>12s}")
        if e7 and e8:
            d = e8-e7; p = d/e7*100
            cols.append(f"{d:+8.1f} ({p:+.1f}%)")
        else:
            cols.append(f"{'':>14s}")
        print("  " + "  ".join(cols))
PY
