#!/bin/bash
# Run Mixtral MoE simulations for different sequence lengths
# Models: 8x7B and 22B
# Sequence lengths: 4k, 16k (8k already done in run_all_simulations.sh)
# Topologies: Expander (8ms delay), Switch (100/200/400 GB/s)

set -e

WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"

# Model configurations
# 8x7B: hidden_size=4096
# 22B: hidden_size=5120

# Trace names (without associative arrays for bash 3.x compatibility)
TRACE_8x7B_4k="mixtral-moe_16dp_4pp_1tp_8ep_256B_4096S_32000V_4096d_2b_100scale"
TRACE_8x7B_16k="mixtral-moe_16dp_4pp_1tp_8ep_256B_16384S_32000V_4096d_2b_100scale"

TRACE_22B_4k="mixtral-22b-moe_16dp_4pp_1tp_8ep_256B_4096S_32000V_5120d_2b_100scale"
TRACE_22B_16k="mixtral-22b-moe_16dp_4pp_1tp_8ep_256B_16384S_32000V_5120d_2b_100scale"

echo "=============================================="
echo "Mixtral MoE Sequence Length Simulations"
echo "=============================================="
echo ""

# ============================================
# EXPANDER TOPOLOGY - 8ms delay, all bandwidths
# ============================================
echo "=== EXPANDER TOPOLOGY (8ms reconfig) ==="

#for SEQ in 4k 16k; do
#    # Get trace names based on sequence length
#    if [ "$SEQ" = "4k" ]; then
#        TRACE_8x7B="$TRACE_8x7B_4k"
#        TRACE_22B="$TRACE_22B_4k"
#    else
#        TRACE_8x7B="$TRACE_8x7B_16k"
#        TRACE_22B="$TRACE_22B_16k"
#    fi
#
#    #for NET_BW in 100 200 400; do
#    for NET_BW in 100; do
#        # Map network BW to EP BW
#        case $NET_BW in
#            100) EP_BW="14.3" ;;
#            200) EP_BW="28.6" ;;
#            400) EP_BW="57.1" ;;
#        esac
#
#        # 8x7B Model
#        LOG_DIR="extern/MLSynth/output/${TRACE_8x7B}/log"
#        mkdir -p "${LOG_DIR}"
#
#        echo "[8x7B] Running seq=${SEQ}, BW=${NET_BW}GB/s..."
#        docker run --rm -t \
#            --name "astra-sim-8x7b-${SEQ}-${NET_BW}gb" \
#            --shm-size=8g \
#            -v "${WORKSPACE}:/workspace" \
#            -w /workspace \
#            astra-sim:latest \
#            bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
#                --workload-configuration=extern/MLSynth/output/${TRACE_8x7B}/stage8a_reconfig_after/${TRACE_8x7B} \
#                --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
#                --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_${NET_BW}gbps.yml \
#                --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
#                --comm-group-configuration=extern/MLSynth/output/${TRACE_8x7B}/stage8a_reconfig_after/comm_groups.json \
#                --ep-bandwidth=${EP_BW} \
#                --ep-packet-size=10000 \
#                --ep-routes-file=oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json \
#                --no-bw-recording=true \
#                --enable-reconfiguration=true \
#                --reconfiguration-config=examples/reconfiguration/uniform_8ms.json \
#                --link-random-queue=true" \
#            2>&1 > "${LOG_DIR}/expander_${NET_BW}gb_8ms.log"
#        echo "[8x7B] ${SEQ} ${NET_BW}GB/s complete -> ${LOG_DIR}/expander_${NET_BW}gb_8ms.log"
#
#        # 22B Model
#        LOG_DIR="extern/MLSynth/output/${TRACE_22B}/log"
#        mkdir -p "${LOG_DIR}"
#
#        echo "[22B] Running seq=${SEQ}, BW=${NET_BW}GB/s..."
#        docker run --rm -t \
#            --name "astra-sim-22b-${SEQ}-${NET_BW}gb" \
#            --shm-size=8g \
#            -v "${WORKSPACE}:/workspace" \
#            -w /workspace \
#            astra-sim:latest \
#            bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
#                --workload-configuration=extern/MLSynth/output/${TRACE_22B}/stage8a_reconfig_after/${TRACE_22B} \
#                --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
#                --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_${NET_BW}gbps.yml \
#                --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
#                --comm-group-configuration=extern/MLSynth/output/${TRACE_22B}/stage8a_reconfig_after/comm_groups.json \
#                --ep-bandwidth=${EP_BW} \
#                --ep-packet-size=10000 \
#                --ep-routes-file=oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json \
#                --no-bw-recording=true \
#                --enable-reconfiguration=true \
#                --reconfiguration-config=examples/reconfiguration/uniform_8ms.json \
#                --link-random-queue=true" \
#            2>&1 > "${LOG_DIR}/expander_${NET_BW}gb_8ms.log"
#        echo "[22B] ${SEQ} ${NET_BW}GB/s complete -> ${LOG_DIR}/expander_${NET_BW}gb_8ms.log"
#    done
#done

echo ""
echo "=== SWITCH TOPOLOGY ==="

# ============================================
# SWITCH TOPOLOGY - all bandwidths
# ============================================
#for SEQ in 4k 16k; do
#    # Get trace names based on sequence length
#    if [ "$SEQ" = "4k" ]; then
#        TRACE_8x7B="$TRACE_8x7B_4k"
#        TRACE_22B="$TRACE_22B_4k"
#    else
#        TRACE_8x7B="$TRACE_8x7B_16k"
#        TRACE_22B="$TRACE_22B_16k"
#    fi
#
#    #for NET_BW in 100 200 400; do
#    for NET_BW in 200 400; do
#        # Map network BW to config file
#        case $NET_BW in
#            100) SWITCH_CONFIG="1D_64npus_shared_switch.yml" ;;
#            200) SWITCH_CONFIG="1D_64npus_shared_switch_200gbps.yml" ;;
#            400) SWITCH_CONFIG="1D_64npus_shared_switch_400gbps.yml" ;;
#        esac
#
#        # 8x7B Model
#        LOG_DIR="extern/MLSynth/output/${TRACE_8x7B}/log"
#        mkdir -p "${LOG_DIR}"
#
#        echo "[8x7B] Running switch seq=${SEQ}, BW=${NET_BW}GB/s..."
#        docker run --rm -t \
#            --name "astra-sim-8x7b-switch-${SEQ}-${NET_BW}gb" \
#            --shm-size=8g \
#            -v "${WORKSPACE}:/workspace" \
#            -w /workspace \
#            astra-sim:latest \
#            bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
#                --workload-configuration=extern/MLSynth/output/${TRACE_8x7B}/stage9_single_switch/${TRACE_8x7B} \
#                --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
#                --network-configuration=examples/network/analytical/${SWITCH_CONFIG} \
#                --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
#                --comm-group-configuration=extern/MLSynth/output/${TRACE_8x7B}/stage9_single_switch/comm_groups.json \
#                --no-bw-recording=true \
#                --enable-reconfiguration=false \
#                --ep-main-topo-split=true \
#                --ep-packet-size=10000 \
#                --link-random-queue=true" \
#            > "${LOG_DIR}/switch_${NET_BW}gb.log" 2>&1
#        echo "[8x7B] switch ${SEQ} ${NET_BW}GB/s complete -> ${LOG_DIR}/switch_${NET_BW}gb.log"
#
#        # 22B Model
#        LOG_DIR="extern/MLSynth/output/${TRACE_22B}/log"
#        mkdir -p "${LOG_DIR}"
#
#        echo "[22B] Running switch seq=${SEQ}, BW=${NET_BW}GB/s..."
#        docker run --rm -t \
#            --name "astra-sim-22b-switch-${SEQ}-${NET_BW}gb" \
#            --shm-size=8g \
#            -v "${WORKSPACE}:/workspace" \
#            -w /workspace \
#            astra-sim:latest \
#            bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
#                --workload-configuration=extern/MLSynth/output/${TRACE_22B}/stage9_single_switch/${TRACE_22B} \
#                --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
#                --network-configuration=examples/network/analytical/${SWITCH_CONFIG} \
#                --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
#                --comm-group-configuration=extern/MLSynth/output/${TRACE_22B}/stage9_single_switch/comm_groups.json \
#                --no-bw-recording=true \
#                --enable-reconfiguration=false \
#                --ep-main-topo-split=true \
#                --ep-packet-size=10000 \
#                --link-random-queue=true" \
#            > "${LOG_DIR}/switch_${NET_BW}gb.log" 2>&1
#        echo "[22B] switch ${SEQ} ${NET_BW}GB/s complete -> ${LOG_DIR}/switch_${NET_BW}gb.log"
#    done
#done

echo ""
echo "=== TORUS TOPOLOGY ==="

# ============================================
# TORUS TOPOLOGY - 34, 67, 134 GB/s
# ============================================
for SEQ in 4k 16k; do
    # Get trace names based on sequence length
    if [ "$SEQ" = "4k" ]; then
        TRACE_8x7B="$TRACE_8x7B_4k"
        TRACE_22B="$TRACE_22B_4k"
    else
        TRACE_8x7B="$TRACE_8x7B_16k"
        TRACE_22B="$TRACE_22B_16k"
    fi

    for TORUS_BW in 34 67 134; do
        # 8x7B Model
        LOG_DIR="extern/MLSynth/output/${TRACE_8x7B}/log"
        mkdir -p "${LOG_DIR}"

        echo "[8x7B] Running torus seq=${SEQ}, BW=${TORUS_BW}GB/s..."
        docker run --rm -t \
            --name "astra-sim-8x7b-torus-${SEQ}-${TORUS_BW}gb" \
            --shm-size=8g \
            -v "${WORKSPACE}:/workspace" \
            -w /workspace \
            astra-sim:latest \
            bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
                --workload-configuration=extern/MLSynth/output/${TRACE_8x7B}/stage4.1_numeric_pg/${TRACE_8x7B} \
                --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
                --network-configuration=examples/network/analytical/3D_dims_4_4_4_torus_${TORUS_BW}gbps.yml \
                --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
                --comm-group-configuration=extern/MLSynth/output/${TRACE_8x7B}/stage4.1_numeric_pg/comm_groups.json \
                --no-bw-recording=true \
                --enable-reconfiguration=false \
                --ep-main-topo-split=true \
                --ep-packet-size=10000 \
                --link-random-queue=true" \
            > "${LOG_DIR}/torus_${TORUS_BW}gb.log" 2>&1
        echo "[8x7B] torus ${SEQ} ${TORUS_BW}GB/s complete -> ${LOG_DIR}/torus_${TORUS_BW}gb.log"

        # 22B Model
        LOG_DIR="extern/MLSynth/output/${TRACE_22B}/log"
        mkdir -p "${LOG_DIR}"

        echo "[22B] Running torus seq=${SEQ}, BW=${TORUS_BW}GB/s..."
        docker run --rm -t \
            --name "astra-sim-22b-torus-${SEQ}-${TORUS_BW}gb" \
            --shm-size=8g \
            -v "${WORKSPACE}:/workspace" \
            -w /workspace \
            astra-sim:latest \
            bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
                --workload-configuration=extern/MLSynth/output/${TRACE_22B}/stage4.1_numeric_pg/${TRACE_22B} \
                --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
                --network-configuration=examples/network/analytical/3D_dims_4_4_4_torus_${TORUS_BW}gbps.yml \
                --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
                --comm-group-configuration=extern/MLSynth/output/${TRACE_22B}/stage4.1_numeric_pg/comm_groups.json \
                --no-bw-recording=true \
                --enable-reconfiguration=false \
                --ep-main-topo-split=true \
                --ep-packet-size=10000 \
                --link-random-queue=true" \
            > "${LOG_DIR}/torus_${TORUS_BW}gb.log" 2>&1
        echo "[22B] torus ${SEQ} ${TORUS_BW}GB/s complete -> ${LOG_DIR}/torus_${TORUS_BW}gb.log"
    done
done

echo ""
echo "=============================================="
echo "ALL SIMULATIONS COMPLETE"
echo "=============================================="
echo ""
echo "Summary:"
echo "  - Expander 8ms: 2 models x 2 seq lengths x 3 BWs = 12 runs"
echo "  - Switch: 2 models x 2 seq lengths x 3 BWs = 12 runs"
echo "  - Torus: 2 models x 2 seq lengths x 3 BWs = 12 runs"
echo "  - Total: 36 simulations"
echo ""
echo "Log locations:"
echo "  8x7B 4k:  extern/MLSynth/output/$TRACE_8x7B_4k/log/"
echo "  8x7B 16k: extern/MLSynth/output/$TRACE_8x7B_16k/log/"
echo "  22B 4k:   extern/MLSynth/output/$TRACE_22B_4k/log/"
echo "  22B 16k:  extern/MLSynth/output/$TRACE_22B_16k/log/"
