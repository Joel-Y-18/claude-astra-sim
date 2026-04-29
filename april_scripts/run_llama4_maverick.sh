#!/usr/bin/env bash
#
# Llama4 Maverick (1024 GPU) topology comparison:
#   - switch baseline (1D shared switch)
#   - expander (32-node 8-degree, multi-hop trace)
#
# Batch sizes: 1024 (default) and optional 4096 (4x).
#
# Flags (set to "true" or "false" before running):
# Defaults can be overridden from the environment, e.g.:
#   RUN_B1024=false RUN_B4096=true RUN_1x=true bash april_scripts/run_llama4_maverick.sh
: "${RUN_B1024:=true}"
: "${RUN_B4096:=false}"
: "${RUN_1x:=true}"
: "${RUN_2x:=false}"
: "${RUN_4x:=false}"
: "${RUN_SWITCH:=true}"
: "${RUN_EXPANDER:=true}"
: "${RUN_EXPANDER_RECONFIG:=false}"
: "${EP_PKT:=10000}"
#
set -euo pipefail

WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"
ROUTES_FILE="oric/expander_switch_graph/expander_32n_8d_seed315/routes_32n_8d_min_hops_seed315.json"
EXP_SYS_CFG="examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_8_8_16_bidir.json"

latest_trace_name_for_batch() {
    local prefix="$1"
    local batch="$2"
    local latest
    latest=$(ls -td "${WORKSPACE}/extern/MLSynth/output/${prefix}"*_"${batch}"B_* 2>/dev/null | head -1 || true)
    if [[ -z "${latest}" ]]; then
        return 1
    fi
    basename "${latest%/}"
}

BATCHES=()
if $RUN_B1024; then BATCHES+=(1024); fi
if $RUN_B4096; then BATCHES+=(4096); fi
if [[ ${#BATCHES[@]} -eq 0 ]]; then
    echo "ERROR: no batch selected. Enable at least one of RUN_B1024/RUN_B4096."
    exit 1
fi

BWS=()
if $RUN_1x; then BWS+=(1x); fi
if $RUN_2x; then BWS+=(2x); fi
if $RUN_4x; then BWS+=(4x); fi
if [[ ${#BWS[@]} -eq 0 ]]; then
    echo "ERROR: no bandwidth selected. Enable at least one of RUN_1x/RUN_2x/RUN_4x."
    exit 1
fi

REQUIRED_FILES=(
    "${WORKSPACE}/examples/network/analytical/3D_dims_8_8_16_fc_100gbps.yml"
    "${WORKSPACE}/${EXP_SYS_CFG}"
    "${WORKSPACE}/${ROUTES_FILE}"
)
for f in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "${f}" ]]; then
        echo "ERROR: missing required file: ${f}"
        exit 1
    fi
done

TRACE_PAIRS=()
for batch in "${BATCHES[@]}"; do
    switch_trace_var="SWITCH_TRACE_B${batch}"
    exp_trace_var="EXP_TRACE_B${batch}"

    switch_trace="${!switch_trace_var:-}"
    exp_trace="${!exp_trace_var:-}"

    if [[ -z "${switch_trace}" ]]; then
        switch_trace="$(latest_trace_name_for_batch "llama4-maverick-file-dist_" "${batch}" || true)"
    fi
    if [[ -z "${exp_trace}" ]]; then
        exp_trace="$(latest_trace_name_for_batch "llama4-maverick-expander_" "${batch}" || true)"
    fi

    if $RUN_SWITCH; then
        if [[ -z "${switch_trace}" ]]; then
            echo "ERROR: could not resolve switch trace for b${batch}."
            echo "       Run april_scripts/gen_llama4_maverick_traces.sh first."
            exit 1
        fi
        if [[ ! -d "${WORKSPACE}/extern/MLSynth/output/${switch_trace}/stage9_single_switch" ]]; then
            echo "ERROR: switch trace not preprocessed for b${batch}: ${switch_trace}"
            exit 1
        fi
    fi

    if $RUN_EXPANDER || $RUN_EXPANDER_RECONFIG; then
        if [[ -z "${exp_trace}" ]]; then
            echo "ERROR: could not resolve expander trace for b${batch}."
            echo "       Run april_scripts/gen_llama4_maverick_traces.sh first."
            exit 1
        fi
        if [[ ! -d "${WORKSPACE}/extern/MLSynth/output/${exp_trace}/stage4.1_numeric_pg" ]]; then
            echo "ERROR: expander trace not preprocessed for b${batch}: ${exp_trace}"
            exit 1
        fi
        if $RUN_EXPANDER_RECONFIG && [[ ! -d "${WORKSPACE}/extern/MLSynth/output/${exp_trace}/stage8a_reconfig_after" ]]; then
            echo "ERROR: expander reconfig stage missing for b${batch}: ${exp_trace}/stage8a_reconfig_after"
            exit 1
        fi
    fi

    TRACE_PAIRS+=("${batch}:${switch_trace}:${exp_trace}")
done

echo "Run plan:"
echo "  batches=${BATCHES[*]} bw=${BWS[*]} ep-packet-size=${EP_PKT}"
echo "  switch=${RUN_SWITCH} expander=${RUN_EXPANDER} expander_reconfig=${RUN_EXPANDER_RECONFIG}"
for pair in "${TRACE_PAIRS[@]}"; do
    batch="${pair%%:*}"
    rem="${pair#*:}"
    switch_trace="${rem%%:*}"
    exp_trace="${pair##*:}"
    echo "  b${batch}: switch=${switch_trace:-N/A} expander=${exp_trace:-N/A}"
done
echo ""

run_switch() {
    local batch="$1"
    local bw="$2"
    local sw_net="$3"
    local switch_trace="$4"
    local log_dir="extern/MLSynth/output/${switch_trace}/log"
    mkdir -p "${WORKSPACE}/${log_dir}"

    echo "=== SWITCH llama4-maverick b${batch} ${bw} ==="
    docker rm -f "astra-llama4-sw-b${batch}-${bw}" >/dev/null 2>&1 || true
    docker run --rm -t \
        --name "astra-llama4-sw-b${batch}-${bw}" \
        --shm-size=8g \
        -v "${WORKSPACE}:/workspace" -w /workspace \
        astra-sim:latest \
        bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
            --workload-configuration=extern/MLSynth/output/${switch_trace}/stage9_single_switch/${switch_trace} \
            --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_1024npus.json \
            --network-configuration=${sw_net} \
            --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
            --comm-group-configuration=extern/MLSynth/output/${switch_trace}/stage9_single_switch/comm_groups.json \
            --no-bw-recording=true \
            --enable-reconfiguration=false \
            --ep-main-topo-split=true \
            --ep-packet-size=${EP_PKT} \
            --num-queues-per-dim=2 \
            --link-random-queue=true" \
        > "${WORKSPACE}/${log_dir}/run_switch_${bw}.log" 2>&1
    echo "  done -> ${log_dir}/run_switch_${bw}.log"
}

run_expander() {
    local batch="$1"
    local bw="$2"
    local ex_net="$3"
    local ep_bw="$4"
    local exp_trace="$5"
    local log_dir="extern/MLSynth/output/${exp_trace}/log"
    mkdir -p "${WORKSPACE}/${log_dir}"

    echo "=== EXPANDER llama4-maverick b${batch} ${bw} ==="
    docker rm -f "astra-llama4-exp-b${batch}-${bw}" >/dev/null 2>&1 || true
    docker run --rm -t \
        --name "astra-llama4-exp-b${batch}-${bw}" \
        --shm-size=8g \
        -v "${WORKSPACE}:/workspace" -w /workspace \
        astra-sim:latest \
        bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
            --workload-configuration=extern/MLSynth/output/${exp_trace}/stage4.1_numeric_pg/${exp_trace} \
            --system-configuration=${EXP_SYS_CFG} \
            --network-configuration=${ex_net} \
            --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
            --comm-group-configuration=extern/MLSynth/output/${exp_trace}/stage4.1_numeric_pg/comm_groups.json \
            --ep-bandwidth=${ep_bw} \
            --ep-routes-file=${ROUTES_FILE} \
            --ep-packet-size=${EP_PKT} \
            --num-queues-per-dim=2 \
            --no-bw-recording=true \
            --enable-reconfiguration=false" \
        > "${WORKSPACE}/${log_dir}/run_expander_${bw}.log" 2>&1
    echo "  done -> ${log_dir}/run_expander_${bw}.log"
}

run_expander_reconfig() {
    local batch="$1"
    local bw="$2"
    local ex_net="$3"
    local ep_bw="$4"
    local exp_trace="$5"
    local log_dir="extern/MLSynth/output/${exp_trace}/log"
    mkdir -p "${WORKSPACE}/${log_dir}"

    echo "=== EXPANDER-RECONFIG llama4-maverick b${batch} ${bw} ==="
    docker rm -f "astra-llama4-exp-r8-b${batch}-${bw}" >/dev/null 2>&1 || true
    docker run --rm -t \
        --name "astra-llama4-exp-r8-b${batch}-${bw}" \
        --shm-size=8g \
        -v "${WORKSPACE}:/workspace" -w /workspace \
        astra-sim:latest \
        bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
            --workload-configuration=extern/MLSynth/output/${exp_trace}/stage8a_reconfig_after/${exp_trace} \
            --system-configuration=${EXP_SYS_CFG} \
            --network-configuration=${ex_net} \
            --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
            --comm-group-configuration=extern/MLSynth/output/${exp_trace}/stage8a_reconfig_after/comm_groups.json \
            --ep-bandwidth=${ep_bw} \
            --ep-routes-file=${ROUTES_FILE} \
            --ep-packet-size=${EP_PKT} \
            --num-queues-per-dim=2 \
            --no-bw-recording=true \
            --enable-reconfiguration=true \
            --reconfiguration-config=examples/reconfiguration/uniform_8ms.json" \
        > "${WORKSPACE}/${log_dir}/run_expander_${bw}_reconfig8ms.log" 2>&1
    echo "  done -> ${log_dir}/run_expander_${bw}_reconfig8ms.log"
}

for pair in "${TRACE_PAIRS[@]}"; do
    batch="${pair%%:*}"
    rem="${pair#*:}"
    switch_trace="${rem%%:*}"
    exp_trace="${pair##*:}"

    for bw in "${BWS[@]}"; do
        case "${bw}" in
            1x)
                SWITCH_NET="examples/network/analytical/1D_1024npus_shared_switch.yml"
                EXP_NET="examples/network/analytical/3D_dims_8_8_16_fc_100gbps.yml"
                EP_BW="12.5"
                ;;
            2x)
                SWITCH_NET="examples/network/analytical/1D_1024npus_shared_switch_200gbps.yml"
                EXP_NET="examples/network/analytical/3D_dims_8_8_16_fc_200gbps.yml"
                EP_BW="25"
                ;;
            4x)
                SWITCH_NET="examples/network/analytical/1D_1024npus_shared_switch_400gbps.yml"
                EXP_NET="examples/network/analytical/3D_dims_8_8_16_fc_400gbps.yml"
                EP_BW="50"
                ;;
            *)
                echo "WARNING: skipping unknown BW tag: ${bw}"
                continue
                ;;
        esac

        if $RUN_SWITCH; then
            run_switch "${batch}" "${bw}" "${SWITCH_NET}" "${switch_trace}"
        fi
        if $RUN_EXPANDER; then
            run_expander "${batch}" "${bw}" "${EXP_NET}" "${EP_BW}" "${exp_trace}"
        fi
        if $RUN_EXPANDER_RECONFIG; then
            run_expander_reconfig "${batch}" "${bw}" "${EXP_NET}" "${EP_BW}" "${exp_trace}"
        fi
    done
done

echo ""
echo "=============================================="
echo "Results (Llama4 Maverick 1024 GPU, max wall over 1024 ranks)"
echo "=============================================="

for pair in "${TRACE_PAIRS[@]}"; do
    batch="${pair%%:*}"
    rem="${pair#*:}"
    switch_trace="${rem%%:*}"
    exp_trace="${pair##*:}"

    python3 - "${WORKSPACE}" "${switch_trace}" "${exp_trace}" "${RUN_SWITCH}" "${RUN_EXPANDER}" "${RUN_EXPANDER_RECONFIG}" "${BWS[*]}" "${batch}" <<'PY'
import re
import sys
from pathlib import Path

ws = Path(sys.argv[1])
switch_trace = sys.argv[2]
exp_trace = sys.argv[3]
run_switch = sys.argv[4] == "true"
run_expander = sys.argv[5] == "true"
run_expander_reconfig = sys.argv[6] == "true"
bws = sys.argv[7].split()
batch = sys.argv[8]

def wall_ms(path: Path):
    if not path.exists():
        return None
    walls = []
    with path.open(errors="ignore") as f:
        for line in f:
            m = re.search(r"Wall time: (\d+)", line)
            if m:
                walls.append(int(m.group(1)))
    return (max(walls) / 1e6) if walls else None

print()
print(f"b{batch}:")
if run_switch or run_expander:
    print(f"{'BW':>4s}  {'Switch':>12s}  {'Expander':>12s}  {'Slowdown':>14s}")
    for bw in bws:
        sw = wall_ms(ws / "extern/MLSynth/output" / switch_trace / "log" / f"run_switch_{bw}.log") if run_switch else None
        ex = wall_ms(ws / "extern/MLSynth/output" / exp_trace / "log" / f"run_expander_{bw}.log") if run_expander else None
        sw_s = f"{sw:10.1f} ms" if sw is not None else "        N/A"
        ex_s = f"{ex:10.1f} ms" if ex is not None else "        N/A"
        if sw is not None and ex is not None:
            d = ex - sw
            p = (d / sw) * 100 if sw else 0.0
            sd = f"{d:+8.1f} ({p:+5.1f}%)"
        else:
            sd = "           N/A"
        print(f"{bw:>4s}  {sw_s:>12s}  {ex_s:>12s}  {sd:>14s}")

if run_expander_reconfig:
    print("Reconfig (uniform_8ms):")
    print(f"{'BW':>4s}  {'Expander rc8':>14s}")
    for bw in bws:
        exr = wall_ms(ws / "extern/MLSynth/output" / exp_trace / "log" / f"run_expander_{bw}_reconfig8ms.log")
        exr_s = f"{exr:10.1f} ms" if exr is not None else "        N/A"
        print(f"{bw:>4s}  {exr_s:>14s}")
PY
done
