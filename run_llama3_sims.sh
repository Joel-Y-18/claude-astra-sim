#!/bin/zsh
# Run Llama 3 (8B + 70B) simulations across switch, ring, and torus topologies
#
# Total: 18 runs (2 models × 3 BWs × 3 topologies)
#
# 1. Switch (1D, active-chunks=64): 100, 200, 400 GB/s
# 2. 3D Ring (4x4x4, 8ms reconfig): 100, 200, 400 GB/s
# 3. 3D Torus (4x4x4): 34, 67, 134 GB/s

set -e

WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"
BIN="./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
REMOTE_MEM="examples/remote_memory/analytical/no_memory_expansion.json"
RECONFIG_8MS="examples/reconfiguration/uniform_8ms.json"

# Model configs
TRACE_8B="llama3_4dp_4pp_4tp_256B_8192S_128000V_4096d_2b_100scale"
TRACE_70B="llama3-70b_4dp_4pp_4tp_256B_8192S_128000V_8192d_2b_100scale"

run_sim() {
    local NAME="$1"
    local TRACE="$2"
    local STAGE="$3"
    local SYS_CFG="$4"
    local NET_CFG="$5"
    local RECONFIG="$6"
    local RECONFIG_CFG="$7"
    local LOG_FILE="$8"

    echo "[$(date '+%H:%M:%S')] Starting: ${NAME}"
    mkdir -p "$(dirname "${LOG_FILE}")"

    local RECONFIG_ARGS=""
    if [ "${RECONFIG}" = "true" ]; then
        RECONFIG_ARGS="--enable-reconfiguration=true --reconfiguration-config=${RECONFIG_CFG}"
    else
        RECONFIG_ARGS="--enable-reconfiguration=false"
    fi

    docker rm -f "astra-${NAME}" 2>/dev/null
    docker run --rm -t \
        --name "astra-${NAME}" \
        --shm-size=8g \
        -v "${WORKSPACE}:/workspace" \
        -w /workspace \
        astra-sim:latest \
        bash -c "${BIN} \
            --workload-configuration=extern/MLSynth/output/${TRACE}/${STAGE}/${TRACE} \
            --system-configuration=${SYS_CFG} \
            --network-configuration=${NET_CFG} \
            --remote-memory-configuration=${REMOTE_MEM} \
            --comm-group-configuration=extern/MLSynth/output/${TRACE}/${STAGE}/comm_groups.json \
            --no-bw-recording=true \
            ${RECONFIG_ARGS}" \
        > "${LOG_FILE}" 2>&1

    # Extract wall time (strip ANSI color codes first)
    local WALL_TIME=$(sed 's/\x1b\[[0-9;]*m//g' "${LOG_FILE}" | grep "sys\[0\], Wall time:" | tail -1 | grep -o '[0-9]*$')
    local WALL_SEC=$(echo "scale=1; ${WALL_TIME:-0} / 1000000000" | bc 2>/dev/null || echo "N/A")
    echo "[$(date '+%H:%M:%S')] Completed: ${NAME} -> Wall time: ${WALL_SEC}s"
    echo ""
}

cd "${WORKSPACE}"

echo "============================================================"
echo "Llama 3 Simulation Suite (8B + 70B)"
echo "============================================================"
echo ""

# ============================================================
# SWITCH (1D, active-chunks=64) - 100, 200, 400 GB/s
# ============================================================
echo "=== SWITCH TOPOLOGY ==="

for MODEL in "8B" "70B"; do
    if [ "${MODEL}" = "8B" ]; then
        TRACE="${TRACE_8B}"
    else
        TRACE="${TRACE_70B}"
    fi
    LOG_DIR="extern/MLSynth/output/${TRACE}/log"

    for BW in 100 200 400; do
        case ${BW} in
            100) NET_CFG="examples/network/analytical/1D_64npus_shared_switch.yml" ;;
            200) NET_CFG="examples/network/analytical/1D_64npus_shared_switch_200gbps.yml" ;;
            400) NET_CFG="examples/network/analytical/1D_64npus_shared_switch_400gbps.yml" ;;
        esac

        run_sim "llama3-${MODEL}-switch-${BW}gb" \
            "${TRACE}" \
            "stage9_single_switch" \
            "examples/system/native_collectives/mlsynth_roofline/1D_64npus.json" \
            "${NET_CFG}" \
            "false" "" \
            "${LOG_DIR}/switch_${BW}gb.log"
    done
done

# ============================================================
# 3D RING (4x4x4, 8ms reconfig) - 100, 200, 400 GB/s
# ============================================================
echo "=== 3D RING TOPOLOGY (8ms reconfig) ==="

for MODEL in "8B" "70B"; do
    if [ "${MODEL}" = "8B" ]; then
        TRACE="${TRACE_8B}"
    else
        TRACE="${TRACE_70B}"
    fi
    LOG_DIR="extern/MLSynth/output/${TRACE}/log"

    for BW in 100 200 400; do
        case ${BW} in
            100) NET_CFG="examples/network/analytical/3D_dims_4_4_4.yml" ;;
            200) NET_CFG="examples/network/analytical/3D_dims_4_4_4_200gbps.yml" ;;
            400) NET_CFG="examples/network/analytical/3D_dims_4_4_4_400gbps.yml" ;;
        esac

        run_sim "llama3-${MODEL}-ring-${BW}gb" \
            "${TRACE}" \
            "stage8a_reconfig_after" \
            "examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json" \
            "${NET_CFG}" \
            "true" "${RECONFIG_8MS}" \
            "${LOG_DIR}/ring_${BW}gb_8ms.log"
    done
done

# ============================================================
# 3D TORUS (4x4x4) - 34, 67, 134 GB/s
# ============================================================
echo "=== 3D TORUS TOPOLOGY ==="

for MODEL in "8B" "70B"; do
    if [ "${MODEL}" = "8B" ]; then
        TRACE="${TRACE_8B}"
    else
        TRACE="${TRACE_70B}"
    fi
    LOG_DIR="extern/MLSynth/output/${TRACE}/log"

    for BW in 34 67 134; do
        NET_CFG="examples/network/analytical/3D_dims_4_4_4_torus_${BW}gbps.yml"

        run_sim "llama3-${MODEL}-torus-${BW}gb" \
            "${TRACE}" \
            "stage4.1_numeric_pg" \
            "examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json" \
            "${NET_CFG}" \
            "false" "" \
            "${LOG_DIR}/torus_${BW}gb.log"
    done
done

# ============================================================
# SUMMARY
# ============================================================
echo "============================================================"
echo "ALL SIMULATIONS COMPLETE"
echo "============================================================"
echo ""
echo "Results summary:"
echo ""

for MODEL in "8B" "70B"; do
    if [ "${MODEL}" = "8B" ]; then
        TRACE="${TRACE_8B}"
    else
        TRACE="${TRACE_70B}"
    fi
    LOG_DIR="extern/MLSynth/output/${TRACE}/log"

    echo "--- Llama 3 ${MODEL} ---"
    printf "%-30s %15s %15s %15s\n" "Topology" "Wall (sec)" "Comm (sec)" "GPU (sec)"

    for LOG in "${LOG_DIR}/switch_"*gb.log "${LOG_DIR}/ring_"*gb*.log "${LOG_DIR}/torus_"*gb.log; do
        if [ -f "${LOG}" ]; then
            LABEL=$(basename "${LOG}" .log)
            WALL=$(sed 's/\x1b\[[0-9;]*m//g' "${LOG}" | grep "sys\[0\], Wall time:" | tail -1 | grep -o '[0-9]*$')
            COMM=$(sed 's/\x1b\[[0-9;]*m//g' "${LOG}" | grep "sys\[0\], Comm time:" | tail -1 | grep -o '[0-9]*$')
            GPU=$(sed 's/\x1b\[[0-9;]*m//g' "${LOG}" | grep "sys\[0\], GPU time:" | tail -1 | grep -o '[0-9]*$')
            WALL_S=$(echo "scale=1; ${WALL:-0} / 1000000000" | bc 2>/dev/null || echo "N/A")
            COMM_S=$(echo "scale=1; ${COMM:-0} / 1000000000" | bc 2>/dev/null || echo "N/A")
            GPU_S=$(echo "scale=1; ${GPU:-0} / 1000000000" | bc 2>/dev/null || echo "N/A")
            printf "%-30s %15s %15s %15s\n" "${LABEL}" "${WALL_S}" "${COMM_S}" "${GPU_S}"
        fi
    done
    echo ""
done
