#!/usr/bin/env bash
#
# Mixtral 8k sweep: switch vs expander (8ms reconfig)
# Models: 8x7B, 22B   BW: 1x, 2x, 4x   EP-packet-size: 10000 KB (10 MB)
#
set -euo pipefail

WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"
EP_PKT=10000

TRACES=(
    "mixtral-8x7b-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale"
    "mixtral-22b-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_5120d_2b_100scale"
)

for TRACE in "${TRACES[@]}"; do
    for BW in 1x 2x 4x; do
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
        echo "=== SWITCH ${TRACE##*-moe_} ${BW} ep=${EP_PKT} ==="
        docker run --rm -t \
            --name "astra-sw-ep${EP_PKT}-${BW}-${TAG}" \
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
                --link-random-queue=true" \
            > "${WORKSPACE}/${LOG_DIR}/run_switch_${BW}_ep${EP_PKT}.log" 2>&1
        echo "  done -> ${LOG_DIR}/run_switch_${BW}_ep${EP_PKT}.log"

        # --- Expander with 8ms reconfiguration ---
        echo "=== EXPANDER-RECONF ${TRACE##*-moe_} ${BW} ep=${EP_PKT} ==="
        docker run --rm -t \
            --name "astra-ex-r8-ep${EP_PKT}-${BW}-${TAG}" \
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
                --ep-routes-file=oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json \
                --ep-packet-size=${EP_PKT} \
                --num-queues-per-dim=2 \
                --no-bw-recording=true \
                --enable-reconfiguration=true \
                --reconfiguration-config=examples/reconfiguration/uniform_8ms.json" \
            > "${WORKSPACE}/${LOG_DIR}/run_expander_${BW}_ep${EP_PKT}_reconfig8ms.log" 2>&1
        echo "  done -> ${LOG_DIR}/run_expander_${BW}_ep${EP_PKT}_reconfig8ms.log"
    done
done

echo ""
echo "=============================================="
echo "Results (ep-packet-size=${EP_PKT})"
echo "=============================================="
python3 - "${WORKSPACE}" "${EP_PKT}" <<'PY'
import re, sys, pathlib
ws, pkt = sys.argv[1], sys.argv[2]
traces = {
    "8x7B 8k": "mixtral-8x7b-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale",
    "22B  8k": "mixtral-22b-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_5120d_2b_100scale",
}
for label, trace in traces.items():
    print(f"\n{label}:")
    print(f"  {'BW':>4s}  {'Switch':>10s}  {'Expander':>10s}  {'Slowdown':>12s}")
    for bw in ("1x", "2x", "4x"):
        vals = {}
        for mode, pat in [("switch", f"run_switch_{bw}_ep{pkt}.log"),
                          ("expander", f"run_expander_{bw}_ep{pkt}_reconfig8ms.log")]:
            p = pathlib.Path(ws) / "extern/MLSynth/output" / trace / "log" / pat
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
        else:
            print(f"  {bw:>4s}  {'N/A':>10s}  {'N/A':>10s}")
PY
