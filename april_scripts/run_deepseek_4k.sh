#!/usr/bin/env bash
#
# DeepSeek-V3 4k sweep: switch baseline vs bp+fr (piggyback + FWD-combine
# reduce), 8ms reconfiguration on the bp+fr expander runs. Mirrors the
# `run_mixtral_8k.sh` pattern.
#
# Modes:
#   - switch: 1D 64-NPU shared switch (no reconfig — switch has no
#     parallelism dims to reconfigure).
#   - bp+fr (with 8ms reconfig): 16-node 8-degree expander with min-hops
#     routes, dispatch piggyback + FWD-combine in-network reduce.
#
# DSv3 uses --ep-bandwidth = nominal / 8 (16-node 8-degree expander has
# 8 outgoing direct edges per rank), i.e. 12.5 / 25 / 50 — NOT the
# Mixtral 14.3 / 28.6 / 57.1 (those are for 8-node fully-connected =
# 7 outgoing edges per rank, /7 instead of /8).
#
# Flags (set to "true" or "false" before running):
RUN_1x=true
RUN_2x=false
RUN_4x=false
RUN_SWITCH=true
RUN_BPFR=true
EP_PKT=10000
#
set -euo pipefail

WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"
ROUTES_FILE="oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"

SWITCH_TRACE="deepseek-v3-ep16-p2p-file-dist-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale"
BPFR_TRACE="deepseek-v3-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale"

# Build BW list based on flags
BWS=()
if $RUN_1x; then BWS+=(1x); fi
if $RUN_2x; then BWS+=(2x); fi
if $RUN_4x; then BWS+=(4x); fi

echo "BWs: ${BWS[*]}  Topologies: switch=$RUN_SWITCH  bp+fr=$RUN_BPFR  ep-pkt=${EP_PKT}"
echo ""

# Sanity-check that requested traces are preprocessed
if $RUN_SWITCH; then
    if [[ ! -d "${WORKSPACE}/extern/MLSynth/output/${SWITCH_TRACE}/stage9_single_switch" ]]; then
        echo "ERROR: Switch trace not preprocessed: ${SWITCH_TRACE}"
        echo "  Run gen_deepseek_traces.sh first."
        exit 1
    fi
fi
if $RUN_BPFR; then
    if [[ ! -d "${WORKSPACE}/extern/MLSynth/output/${BPFR_TRACE}/stage8a_reconfig_after" ]]; then
        echo "ERROR: BP+FR trace not preprocessed: ${BPFR_TRACE}"
        echo "  Run gen_deepseek_traces.sh first."
        exit 1
    fi
fi

LOG_DIR_SWITCH="extern/MLSynth/output/${SWITCH_TRACE}/log"
LOG_DIR_BPFR="extern/MLSynth/output/${BPFR_TRACE}/log"
mkdir -p "${WORKSPACE}/${LOG_DIR_SWITCH}" "${WORKSPACE}/${LOG_DIR_BPFR}"

for BW in "${BWS[@]}"; do
    case "$BW" in
        1x) SW_NET="examples/network/analytical/1D_64npus_shared_switch.yml"
            EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml"
            EP_BW="12.5" ;;
        2x) SW_NET="examples/network/analytical/1D_64npus_shared_switch_200gbps.yml"
            EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_200gbps.yml"
            EP_BW="25" ;;
        4x) SW_NET="examples/network/analytical/1D_64npus_shared_switch_400gbps.yml"
            EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_400gbps.yml"
            EP_BW="50" ;;
    esac

    # --- Switch ---
    if $RUN_SWITCH; then
        echo "=== SWITCH dsv3-4k ${BW} ep=${EP_PKT} ==="
        docker rm -f "astra-dsv3-sw-${BW}" >/dev/null 2>&1 || true
        docker run --rm -t \
            --name "astra-dsv3-sw-ep${EP_PKT}-${BW}" \
            --shm-size=8g \
            -v "${WORKSPACE}:/workspace" -w /workspace \
            astra-sim:latest \
            bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
                --workload-configuration=extern/MLSynth/output/${SWITCH_TRACE}/stage9_single_switch/${SWITCH_TRACE} \
                --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
                --network-configuration=${SW_NET} \
                --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
                --comm-group-configuration=extern/MLSynth/output/${SWITCH_TRACE}/stage9_single_switch/comm_groups.json \
                --no-bw-recording=true \
                --enable-reconfiguration=false \
                --ep-main-topo-split=true \
                --ep-packet-size=${EP_PKT} \
                --num-queues-per-dim=2 \
                --link-random-queue=true" \
            > "${WORKSPACE}/${LOG_DIR_SWITCH}/run_switch_${BW}_ep${EP_PKT}.log" 2>&1
        echo "  done -> ${LOG_DIR_SWITCH}/run_switch_${BW}_ep${EP_PKT}.log"
    fi

    # --- bp+fr expander with 8ms reconfiguration ---
    if $RUN_BPFR; then
        echo "=== BPFR-RECONF dsv3-4k ${BW} ep=${EP_PKT} ==="
        docker rm -f "astra-dsv3-bpfr-r8-${BW}" >/dev/null 2>&1 || true
        docker run --rm -t \
            --name "astra-dsv3-bpfr-r8-ep${EP_PKT}-${BW}" \
            --shm-size=8g \
            -v "${WORKSPACE}:/workspace" -w /workspace \
            astra-sim:latest \
            bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
                --workload-configuration=extern/MLSynth/output/${BPFR_TRACE}/stage8a_reconfig_after/${BPFR_TRACE} \
                --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
                --network-configuration=${EX_NET} \
                --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
                --comm-group-configuration=extern/MLSynth/output/${BPFR_TRACE}/stage8a_reconfig_after/comm_groups.json \
                --ep-bandwidth=${EP_BW} \
                --ep-routes-file=${ROUTES_FILE} \
                --ep-packet-size=${EP_PKT} \
                --num-queues-per-dim=2 \
                --no-bw-recording=true \
                --enable-reconfiguration=true \
                --reconfiguration-config=examples/reconfiguration/uniform_8ms.json" \
            > "${WORKSPACE}/${LOG_DIR_BPFR}/run_bpfr_${BW}_ep${EP_PKT}_reconfig8ms.log" 2>&1
        echo "  done -> ${LOG_DIR_BPFR}/run_bpfr_${BW}_ep${EP_PKT}_reconfig8ms.log"
    fi
done

echo ""
echo "=============================================="
echo "Results (DeepSeek-V3 4k, ep-packet-size=${EP_PKT})"
echo "=============================================="
python3 - "${WORKSPACE}" "${EP_PKT}" "${SWITCH_TRACE}" "${BPFR_TRACE}" <<'PY'
import re, sys, pathlib
ws, pkt, sw_trace, bpfr_trace = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

def wall_ms(path: pathlib.Path):
    if not path.exists():
        return None
    walls = [int(m.group(1)) for line in path.open(errors='ignore')
             for m in [re.search(r'Wall time: (\d+)', line)] if m]
    return max(walls) / 1e6 if walls else None

print(f"\nDSv3 4k:")
print(f"  {'BW':>4s}  {'Switch':>10s}  {'BP+FR (r8)':>12s}  {'Slowdown':>14s}")
for bw in ("1x", "2x", "4x"):
    sw = wall_ms(pathlib.Path(ws) / "extern/MLSynth/output" / sw_trace / "log" / f"run_switch_{bw}_ep{pkt}.log")
    ex = wall_ms(pathlib.Path(ws) / "extern/MLSynth/output" / bpfr_trace / "log" / f"run_bpfr_{bw}_ep{pkt}_reconfig8ms.log")
    if sw and ex:
        delta = ex - sw
        pct = delta / sw * 100
        print(f"  {bw:>4s}  {sw:10.1f}  {ex:12.1f}  {delta:+8.1f} ({pct:+.1f}%)")
    elif sw:
        print(f"  {bw:>4s}  {sw:10.1f}  {'N/A':>12s}")
    elif ex:
        print(f"  {bw:>4s}  {'N/A':>10s}  {ex:12.1f}")
PY
