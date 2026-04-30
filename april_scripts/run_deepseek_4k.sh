#!/usr/bin/env bash
#
# DeepSeek-V3 4k sweep: switch baseline vs bp+fr (piggyback + FWD-combine
# reduce), 8ms reconfiguration on the bp+fr expander runs. Mirrors the
# `run_mixtral_b256_multiseq.sh` / `run_qwen_b1024_seqsweep.sh` patterns.
#
# Modes:
#   - switch: 1D 64-NPU shared switch (no reconfig — switch has no
#     parallelism dims to reconfigure).
#   - bp+fr (with 8ms reconfig): 16-node 8-degree expander with min-hops
#     routes, dispatch piggyback + FWD-combine in-network reduce.
#
# Batch sweep: b=256 baseline + b=512 (2x). num_microbatches=16 in both;
# 2x just adds more samples per microbatch (per-DP-rank batch 1 -> 2).
# EP-packet-size scales with batch to keep packets-per-dispatch comparable
# (b=256 -> 10000 KB; b=512 -> 20000 KB; mirrors Qwen2 b=1024 -> 40000 KB).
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
RUN_B256=true
RUN_B512=false
#
set -euo pipefail

WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"
ROUTES_FILE="oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"

# (batch_label : EP_PKT : switch_trace : bpfr_trace)
SWITCH_TRACE_B256="deepseek-v3-ep16-p2p-file-dist-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale"
BPFR_TRACE_B256="deepseek-v3-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale"
EP_PKT_B256=10000

SWITCH_TRACE_B512="deepseek-v3-ep16-p2p-file-dist-tp1-dp16-b512_16dp_4pp_1tp_16ep_512B_4096S_129280V_7168d_2b_100scale"
BPFR_TRACE_B512="deepseek-v3-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16-b512_16dp_4pp_1tp_16ep_512B_4096S_129280V_7168d_2b_100scale"
EP_PKT_B512=20000

# Build batch list based on flags
BATCHES=()
if $RUN_B256; then BATCHES+=(b256); fi
if $RUN_B512; then BATCHES+=(b512); fi

# Build BW list based on flags
BWS=()
if $RUN_1x; then BWS+=(1x); fi
if $RUN_2x; then BWS+=(2x); fi
if $RUN_4x; then BWS+=(4x); fi

if [[ ${#BATCHES[@]} -eq 0 || ${#BWS[@]} -eq 0 ]]; then
    echo "Nothing to do: batches=(${BATCHES[*]:-none}), bws=(${BWS[*]:-none})"
    exit 0
fi

echo "Batches: ${BATCHES[*]}  BWs: ${BWS[*]}  Topologies: switch=$RUN_SWITCH  bp+fr=$RUN_BPFR"
echo ""

# Helper: resolve per-batch knobs
resolve_batch() {
    case "$1" in
        b256)  echo "$SWITCH_TRACE_B256 $BPFR_TRACE_B256 $EP_PKT_B256" ;;
        b512)  echo "$SWITCH_TRACE_B512 $BPFR_TRACE_B512 $EP_PKT_B512" ;;
        *)     echo "ERROR: unknown batch '$1'" >&2; exit 1 ;;
    esac
}

# Sanity-check that requested traces are preprocessed
for B in "${BATCHES[@]}"; do
    read -r SW_T BP_T EP_PKT <<<"$(resolve_batch "$B")"
    if $RUN_SWITCH; then
        if [[ ! -d "${WORKSPACE}/extern/MLSynth/output/${SW_T}/stage9_single_switch" ]]; then
            echo "ERROR: switch trace not preprocessed (${B}): ${SW_T}"
            echo "  Run gen_deepseek_traces.sh first."
            exit 1
        fi
    fi
    if $RUN_BPFR; then
        if [[ ! -d "${WORKSPACE}/extern/MLSynth/output/${BP_T}/stage8a_reconfig_after" ]]; then
            echo "ERROR: bp+fr trace not preprocessed (${B}): ${BP_T}"
            echo "  Run gen_deepseek_traces.sh first."
            exit 1
        fi
    fi
done

run_switch() {
    local batch="$1" trace="$2" bw="$3" sw_net="$4" ep_pkt="$5"
    local log_dir="extern/MLSynth/output/${trace}/log"
    mkdir -p "${WORKSPACE}/${log_dir}"

    echo "=== SWITCH dsv3-4k ${batch} ${bw} ep=${ep_pkt} ==="
    docker rm -f "astra-dsv3-sw-${batch}-${bw}" >/dev/null 2>&1 || true
    docker run --rm -t \
        --name "astra-dsv3-sw-${batch}-ep${ep_pkt}-${bw}" \
        --shm-size=8g \
        -v "${WORKSPACE}:/workspace" -w /workspace \
        astra-sim:latest \
        bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
            --workload-configuration=extern/MLSynth/output/${trace}/stage9_single_switch/${trace} \
            --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
            --network-configuration=${sw_net} \
            --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
            --comm-group-configuration=extern/MLSynth/output/${trace}/stage9_single_switch/comm_groups.json \
            --no-bw-recording=true \
            --enable-reconfiguration=false \
            --ep-main-topo-split=true \
            --ep-packet-size=${ep_pkt} \
            --num-queues-per-dim=2 \
            --link-random-queue=true" \
        > "${WORKSPACE}/${log_dir}/run_switch_${bw}_ep${ep_pkt}.log" 2>&1
    echo "  done -> ${log_dir}/run_switch_${bw}_ep${ep_pkt}.log"
}

run_bpfr_reconfig() {
    local batch="$1" trace="$2" bw="$3" ex_net="$4" ep_bw="$5" ep_pkt="$6"
    local log_dir="extern/MLSynth/output/${trace}/log"
    mkdir -p "${WORKSPACE}/${log_dir}"

    echo "=== BPFR-RECONF dsv3-4k ${batch} ${bw} ep=${ep_pkt} ==="
    docker rm -f "astra-dsv3-bpfr-r8-${batch}-${bw}" >/dev/null 2>&1 || true
    docker run --rm -t \
        --name "astra-dsv3-bpfr-r8-${batch}-ep${ep_pkt}-${bw}" \
        --shm-size=8g \
        -v "${WORKSPACE}:/workspace" -w /workspace \
        astra-sim:latest \
        bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
            --workload-configuration=extern/MLSynth/output/${trace}/stage8a_reconfig_after/${trace} \
            --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
            --network-configuration=${ex_net} \
            --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
            --comm-group-configuration=extern/MLSynth/output/${trace}/stage8a_reconfig_after/comm_groups.json \
            --ep-bandwidth=${ep_bw} \
            --ep-routes-file=${ROUTES_FILE} \
            --ep-packet-size=${ep_pkt} \
            --num-queues-per-dim=2 \
            --no-bw-recording=true \
            --enable-reconfiguration=true \
            --reconfiguration-config=examples/reconfiguration/uniform_8ms.json" \
        > "${WORKSPACE}/${log_dir}/run_bpfr_${bw}_ep${ep_pkt}_reconfig8ms.log" 2>&1
    echo "  done -> ${log_dir}/run_bpfr_${bw}_ep${ep_pkt}_reconfig8ms.log"
}

for B in "${BATCHES[@]}"; do
    read -r SW_T BP_T EP_PKT <<<"$(resolve_batch "$B")"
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

        if $RUN_SWITCH; then
            run_switch "$B" "$SW_T" "$BW" "$SW_NET" "$EP_PKT"
        fi
        if $RUN_BPFR; then
            run_bpfr_reconfig "$B" "$BP_T" "$BW" "$EX_NET" "$EP_BW" "$EP_PKT"
        fi
    done
done

echo ""
echo "=============================================="
echo "Results (DeepSeek-V3 4k batch sweep)"
echo "=============================================="
python3 - "${WORKSPACE}" \
    "${BATCHES[*]}" "${BWS[*]}" "${RUN_SWITCH}" "${RUN_BPFR}" \
    "${SWITCH_TRACE_B256}" "${BPFR_TRACE_B256}" "${EP_PKT_B256}" \
    "${SWITCH_TRACE_B512}" "${BPFR_TRACE_B512}" "${EP_PKT_B512}" <<'PY'
import re, sys, pathlib
ws       = sys.argv[1]
batches  = sys.argv[2].split()
bws      = sys.argv[3].split()
do_sw    = sys.argv[4] == "true"
do_bp    = sys.argv[5] == "true"
batch_traces = {
    "b256": (sys.argv[6],  sys.argv[7],  sys.argv[8]),
    "b512": (sys.argv[9], sys.argv[10], sys.argv[11]),
}

def wall_ms(path: pathlib.Path):
    if not path.exists():
        return None
    walls = [int(m.group(1)) for line in path.open(errors='ignore')
             for m in [re.search(r'Wall time: (\d+)', line)] if m]
    return max(walls) / 1e6 if walls else None

for B in batches:
    sw_t, bp_t, pkt = batch_traces[B]
    print(f"\nDSv3 4k {B} (ep-packet-size={pkt}):")
    print(f"  {'BW':>4s}  {'Switch':>10s}  {'BP+FR (r8)':>12s}  {'Slowdown':>20s}")
    for bw in bws:
        sw = wall_ms(pathlib.Path(ws) / "extern/MLSynth/output" / sw_t / "log" / f"run_switch_{bw}_ep{pkt}.log") if do_sw else None
        ex = wall_ms(pathlib.Path(ws) / "extern/MLSynth/output" / bp_t / "log" / f"run_bpfr_{bw}_ep{pkt}_reconfig8ms.log") if do_bp else None
        sw_s = f"{sw:>7.0f} ms" if sw is not None else "        -  "
        ex_s = f"{ex:>9.0f} ms" if ex is not None else "          -  "
        if sw is not None and ex is not None:
            d = ex - sw; pct = d / sw * 100
            sd = f"{d:+8.0f} ms ({pct:+5.1f}%)"
        else:
            sd = "                   -"
        print(f"  {bw:>4s}  {sw_s}  {ex_s}  {sd}")
PY
