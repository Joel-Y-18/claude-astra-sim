#!/usr/bin/env bash
#
# Qwen2-57B b=1024 sequence-sweep: switch vs bp+fr (expander piggyback +
# FWD-combine in-network reduction, with 8ms reconfiguration).
# Seq:  4k, 8k, 16k     BW:  1x, 2x, 4x     EP-packet-size: 10000 KB
#
# 18 runs total: switch / bp+fr  x  4k / 8k / 16k  x  1x / 2x / 4x.
#
# Modeled on april_scripts/run_mixtral_8k.sh: switch goes through the 1D
# shared switch (no reconfig — there are no parallelism-dim boundaries to
# reconfigure on a 1D topology); bp+fr goes through the 3D ring expander
# with uniform 8ms reconfiguration.
#
set -euo pipefail

# ============================================================================
# Run-selection flags (override via env, e.g. `BWS="1x 2x" SEQ_LENS="s4k" ...`)
# ============================================================================
# Which modes to run.   Options: "switch", "bpfr", or "switch bpfr"
MODES="${MODES:-switch bpfr}"
# Which seq-lens to run. Options: subset of "s4k s8k s16k"
SEQ_LENS="${SEQ_LENS:-s4k s8k s16k}"
# Which bandwidth scales. Options: subset of "1x 2x 4x"
BWS="${BWS:-1x}"
# ============================================================================

WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"
# ep-packet-size scaled with batch: b=256 used 10000 KB; b=1024 (4x) -> 40000 KB.
# This keeps packets-per-dispatch comparable to the b=256 baseline so the bp+fr
# fusion granularity isn't diluted by extra packetization.
EP_PKT=40000
ROUTES_FILE="oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"

echo "Run plan: MODES='${MODES}' SEQ_LENS='${SEQ_LENS}' BWS='${BWS}' EP_PKT=${EP_PKT}"

contains() {
    # contains "needle" "list of words"
    local needle="$1" hay=" $2 "
    [[ "${hay}" == *" ${needle} "* ]]
}

# (mode_label, trace_name)
SWITCH_TRACES=(
    "s4k:qwen2-moe-ep16-p2p-file-dist-b1024-s4k_16dp_4pp_1tp_16ep_1024B_4096S_151936V_3584d_2b_100scale"
    "s8k:qwen2-moe-ep16-p2p-file-dist-b1024-s8k_16dp_4pp_1tp_16ep_1024B_8192S_151936V_3584d_2b_100scale"
    "s16k:qwen2-moe-ep16-p2p-file-dist-b1024-s16k_16dp_4pp_1tp_16ep_1024B_16384S_151936V_3584d_2b_100scale"
)
BPFR_TRACES=(
    "s4k:qwen2-moe-ep16-p2p-expander-piggyback-fwdreduce-b1024-s4k_16dp_4pp_1tp_16ep_1024B_4096S_151936V_3584d_2b_100scale"
    "s8k:qwen2-moe-ep16-p2p-expander-piggyback-fwdreduce-b1024-s8k_16dp_4pp_1tp_16ep_1024B_8192S_151936V_3584d_2b_100scale"
    "s16k:qwen2-moe-ep16-p2p-expander-piggyback-fwdreduce-b1024-s16k_16dp_4pp_1tp_16ep_1024B_16384S_151936V_3584d_2b_100scale"
)

run_switch() {
    local seq="$1" trace="$2" bw="$3" sw_net="$4"
    local log_dir="extern/MLSynth/output/${trace}/log"
    mkdir -p "${WORKSPACE}/${log_dir}"

    echo "=== SWITCH ${seq} ${bw} ==="
    docker rm -f "astra-qwen-sw-${seq}-${bw}" >/dev/null 2>&1 || true
    docker run --rm -t \
        --name "astra-qwen-sw-${seq}-${bw}" \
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
            --ep-packet-size=${EP_PKT} \
            --num-queues-per-dim=2 \
            --link-random-queue=true" \
        > "${WORKSPACE}/${log_dir}/run_switch_${bw}.log" 2>&1
    echo "  done -> ${log_dir}/run_switch_${bw}.log"
}

run_bpfr_reconfig() {
    local seq="$1" trace="$2" bw="$3" ex_net="$4" ep_bw="$5"
    local log_dir="extern/MLSynth/output/${trace}/log"
    mkdir -p "${WORKSPACE}/${log_dir}"

    echo "=== BP+FR-RECONF ${seq} ${bw} ==="
    docker rm -f "astra-qwen-bpfr-${seq}-${bw}" >/dev/null 2>&1 || true
    docker run --rm -t \
        --name "astra-qwen-bpfr-${seq}-${bw}" \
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
            --ep-packet-size=${EP_PKT} \
            --num-queues-per-dim=2 \
            --no-bw-recording=true \
            --enable-reconfiguration=true \
            --reconfiguration-config=examples/reconfiguration/uniform_8ms.json \
            --link-random-queue=true" \
        > "${WORKSPACE}/${log_dir}/run_bpfr_${bw}_reconfig8ms.log" 2>&1
    echo "  done -> ${log_dir}/run_bpfr_${bw}_reconfig8ms.log"
}

if contains "switch" "${MODES}"; then
    for entry in "${SWITCH_TRACES[@]}"; do
        seq_label="${entry%%:*}"
        trace="${entry#*:}"
        contains "${seq_label}" "${SEQ_LENS}" || continue
        if [[ ! -d "${WORKSPACE}/extern/MLSynth/output/${trace}/stage9_single_switch" ]]; then
            echo "ERROR: switch trace not preprocessed: ${trace}"; exit 1
        fi
    done
fi
if contains "bpfr" "${MODES}"; then
    for entry in "${BPFR_TRACES[@]}"; do
        seq_label="${entry%%:*}"
        trace="${entry#*:}"
        contains "${seq_label}" "${SEQ_LENS}" || continue
        if [[ ! -d "${WORKSPACE}/extern/MLSynth/output/${trace}/stage8a_reconfig_after" ]]; then
            echo "ERROR: bpfr trace not preprocessed: ${trace}"; exit 1
        fi
    done
fi

if contains "switch" "${MODES}"; then
    for entry in "${SWITCH_TRACES[@]}"; do
        seq_label="${entry%%:*}"
        trace="${entry#*:}"
        contains "${seq_label}" "${SEQ_LENS}" || continue
        for BW in ${BWS}; do
            case "$BW" in
                1x) SW_NET="examples/network/analytical/1D_64npus_shared_switch.yml" ;;
                2x) SW_NET="examples/network/analytical/1D_64npus_shared_switch_200gbps.yml" ;;
                4x) SW_NET="examples/network/analytical/1D_64npus_shared_switch_400gbps.yml" ;;
                *)  echo "skip unknown BW=${BW}"; continue ;;
            esac
            run_switch "${seq_label}" "${trace}" "${BW}" "${SW_NET}"
        done
    done
fi

if contains "bpfr" "${MODES}"; then
    for entry in "${BPFR_TRACES[@]}"; do
        seq_label="${entry%%:*}"
        trace="${entry#*:}"
        contains "${seq_label}" "${SEQ_LENS}" || continue
        for BW in ${BWS}; do
            case "$BW" in
                1x) EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml"; EP_BW="12.5" ;;
                2x) EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_200gbps.yml"; EP_BW="25"   ;;
                4x) EX_NET="examples/network/analytical/3D_dims_1_4_16_fc_400gbps.yml"; EP_BW="50"   ;;
                *)  echo "skip unknown BW=${BW}"; continue ;;
            esac
            run_bpfr_reconfig "${seq_label}" "${trace}" "${BW}" "${EX_NET}" "${EP_BW}"
        done
    done
fi

echo ""
echo "=============================================="
echo "Results (Qwen b=1024 seq-sweep, ep-packet-size=${EP_PKT}, reconfig=8ms on bp+fr)"
echo "=============================================="
python3 - "${WORKSPACE}" "${MODES}" "${SEQ_LENS}" "${BWS}" <<'PY'
import re, sys, pathlib
ws, modes, seq_lens, bws = sys.argv[1], sys.argv[2].split(), sys.argv[3].split(), sys.argv[4].split()
seq_traces = {
    "s4k":  ("qwen2-moe-ep16-p2p-file-dist-b1024-s4k_16dp_4pp_1tp_16ep_1024B_4096S_151936V_3584d_2b_100scale",
             "qwen2-moe-ep16-p2p-expander-piggyback-fwdreduce-b1024-s4k_16dp_4pp_1tp_16ep_1024B_4096S_151936V_3584d_2b_100scale"),
    "s8k":  ("qwen2-moe-ep16-p2p-file-dist-b1024-s8k_16dp_4pp_1tp_16ep_1024B_8192S_151936V_3584d_2b_100scale",
             "qwen2-moe-ep16-p2p-expander-piggyback-fwdreduce-b1024-s8k_16dp_4pp_1tp_16ep_1024B_8192S_151936V_3584d_2b_100scale"),
    "s16k": ("qwen2-moe-ep16-p2p-file-dist-b1024-s16k_16dp_4pp_1tp_16ep_1024B_16384S_151936V_3584d_2b_100scale",
             "qwen2-moe-ep16-p2p-expander-piggyback-fwdreduce-b1024-s16k_16dp_4pp_1tp_16ep_1024B_16384S_151936V_3584d_2b_100scale"),
}
def wall(p):
    if not p.exists(): return None
    walls=[int(m.group(1)) for line in p.open(errors='ignore') for m in [re.search(r'Wall time: (\d+)', line)] if m]
    return max(walls)/1e6 if walls else None

for seq_label,(sw_t,fr_t) in seq_traces.items():
    if seq_label not in seq_lens: continue
    print(f"\n{seq_label}:")
    print(f"  {'BW':>4}  {'Switch':>10}  {'BP+FR (rc8)':>14}  {'Slowdown':>14}")
    for bw in bws:
        sw = wall(pathlib.Path(ws)/"extern/MLSynth/output"/sw_t/"log"/f"run_switch_{bw}.log") if "switch" in modes else None
        fr = wall(pathlib.Path(ws)/"extern/MLSynth/output"/fr_t/"log"/f"run_bpfr_{bw}_reconfig8ms.log") if "bpfr" in modes else None
        sw_s = f"{sw:>7.0f} ms" if sw else "      -   "
        fr_s = f"{fr:>11.0f} ms" if fr else "          -   "
        if sw and fr:
            d = fr - sw; pct = d/sw*100
            sd = f"{d:+8.0f} ms ({pct:+5.1f}%)"
        else:
            sd = "             -"
        print(f"  {bw:>4}  {sw_s}  {fr_s}  {sd}")
PY
