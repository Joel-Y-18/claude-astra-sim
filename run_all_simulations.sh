#!/bin/bash
# Run all Mixtral MoE simulations across topologies and bandwidths
# 24 runs total (12 per model):
#   - Switch: 3 BWs (no reconfig)
#   - Torus: 3 BWs (no reconfig)
#   - Expander: 3 BWs × 2 reconfig settings (8ms, 0.1ms)

set -e

TRACE_NAME="mixtral-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale"
LOG_DIR="extern/MLSynth/output/${TRACE_NAME}/log"
WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"

# Create log directory
mkdir -p "${LOG_DIR}"

echo "=============================================="
echo "Running Mixtral 8x7B MoE Simulations"
echo "Log directory: ${LOG_DIR}"
echo "=============================================="

# ============================================
# SINGLE SWITCH - 3 bandwidths (no reconfig)
# ============================================
#docker run --rm -t \
#    --name "astra-sim-8x7b-switch-100gb" \
#    --shm-size=8g \
#    -v "${WORKSPACE}:/workspace" \
#    -w /workspace \
#    astra-sim:latest \
#    bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
#        --workload-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/${TRACE_NAME} \
#        --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
#        --network-configuration=examples/network/analytical/1D_64npus_shared_switch.yml \
#        --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
#        --comm-group-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/comm_groups.json \
#        --no-bw-recording=true \
#        --enable-reconfiguration=false \
#        --ep-packet-size=5000 \
#        --ep-main-topo-split=true \
#        --link-random-queue=true" \
#    2>&1 > "${LOG_DIR}/switch_100gb_active_chunks_64.log"
#
#docker run --rm -t \
#    --name "astra-sim-8x7b-switch-200gb" \
#    --shm-size=8g \
#    -v "${WORKSPACE}:/workspace" \
#    -w /workspace \
#    astra-sim:latest \
#    bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
#        --workload-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/${TRACE_NAME} \
#        --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
#        --network-configuration=examples/network/analytical/1D_64npus_shared_switch_200gbps.yml \
#        --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
#        --comm-group-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/comm_groups.json \
#        --no-bw-recording=true \
#        --enable-reconfiguration=false \
#        --ep-main-topo-split=true \
#        --ep-packet-size=5000 \
#        --link-random-queue=true" \
#    2>&1 > "${LOG_DIR}/switch_200gb_active_chunks_64.log"
#
#docker run --rm -t \
#    --name "astra-sim-8x7b-switch-400gb" \
#    --shm-size=8g \
#    -v "${WORKSPACE}:/workspace" \
#    -w /workspace \
#    astra-sim:latest \
#    bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
#        --workload-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/${TRACE_NAME} \
#        --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
#        --network-configuration=examples/network/analytical/1D_64npus_shared_switch_400gbps.yml \
#        --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
#        --comm-group-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/comm_groups.json \
#        --no-bw-recording=true \
#        --enable-reconfiguration=false \
#        --ep-main-topo-split=true \
#        --ep-packet-size=5000 \
#        --link-random-queue=true" \
#    2>&1 > "${LOG_DIR}/switch_400gb_active_chunks_64.log"
# ============================================
# 3D TORUS - 3 bandwidths (no reconfig)
# ============================================
#echo ""
#echo "=== 3D TORUS TOPOLOGY ==="
#
#for BW in 34 67 134; do
#    echo "[Torus] Running with ${BW} GB/s..."
#
#    docker run --rm -t \
#        --name "astra-sim-torus-${BW}gb" \
#        --shm-size=8g \
#        -v "${WORKSPACE}:/workspace" \
#        -w /workspace \
#        astra-sim:latest \
#        bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
#            --workload-configuration=extern/MLSynth/output/${TRACE_NAME}/stage4.1_numeric_pg/${TRACE_NAME} \
#            --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
#            --network-configuration=examples/network/analytical/3D_dims_4_4_4_torus_${BW}gbps.yml \
#            --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
#            --comm-group-configuration=extern/MLSynth/output/${TRACE_NAME}/stage4.1_numeric_pg/comm_groups.json \
#            --no-bw-recording=true \
#            --enable-reconfiguration=false \
#            --ep-main-topo-split=true \
#            --ep-packet-size=10000 \
#            --link-random-queue=true" \
#        2>&1 > "${LOG_DIR}/torus_${BW}gb.log"
#
#    echo "[Torus] ${BW} GB/s complete -> ${LOG_DIR}/torus_${BW}gb.log"
#done

# ============================================
# FULLY CONNECTED EXPANDER - 3 BWs × 2 reconfig
# ============================================
echo ""
echo "=== FULLY CONNECTED EXPANDER TOPOLOGY ==="

# Bandwidth in GB/s for network config and EP bandwidth
# Network configs: 100, 200, 400 GB/s
# EP bandwidth: 14.3, 28.6, 57.1 GB/s (100, 200, 400 Gbps links)

#for NET_BW in 100 200 400; do
#    # Map network BW to EP BW
#    case $NET_BW in
#        100) EP_BW="14.3" ;;
#        200) EP_BW="28.6" ;;
#        400) EP_BW="57.1" ;;
#    esac
#
#    for RECONFIG in "8ms" "0.1ms"; do
#        # Map reconfig to config file
#        case $RECONFIG in
#            "8ms")   RECONFIG_FILE="examples/reconfiguration/uniform_8ms.json" ;;
#            "0.1ms") RECONFIG_FILE="examples/reconfiguration/uniform_0.1ms.json" ;;
#        esac
#
#        echo "[Expander] Running ${NET_BW} GB/s network (EP=${EP_BW} GB/s) with ${RECONFIG} reconfig..."
#
#        docker run --rm -t \
#            --name "astra-sim-expander-${NET_BW}gb-${RECONFIG}" \
#            --shm-size=8g \
#            -v "${WORKSPACE}:/workspace" \
#            -w /workspace \
#            astra-sim:latest \
#            bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
#                --workload-configuration=extern/MLSynth/output/${TRACE_NAME}/stage8a_reconfig_after/${TRACE_NAME} \
#                --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
#                --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_${NET_BW}gbps.yml \
#                --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
#                --comm-group-configuration=extern/MLSynth/output/${TRACE_NAME}/stage8a_reconfig_after/comm_groups.json \
#                --ep-bandwidth=${EP_BW} \
#                --ep-packet-size=10000 \
#                --ep-routes-file=oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json \
#                --no-bw-recording=true \
#                --enable-reconfiguration=true \
#                --reconfiguration-config=${RECONFIG_FILE} \
#                --link-random-queue=true" \
#            2>&1 > "${LOG_DIR}/expander_${NET_BW}gb_${RECONFIG}.log"
#
#        echo "[Expander] ${NET_BW} GB/s ${RECONFIG} complete -> ${LOG_DIR}/expander_${NET_BW}gb_${RECONFIG}.log"
#    done
#done

echo ""
echo "=============================================="
echo "ALL 12 SIMULATIONS COMPLETE"
echo "=============================================="
echo ""

TRACE_NAME="mixtral-22b-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_5120d_2b_100scale"
LOG_DIR="extern/MLSynth/output/${TRACE_NAME}/log"
WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"

# Create log directory
mkdir -p "${LOG_DIR}"

echo "=============================================="
echo "Running Mixtral 22B MoE Simulations"
echo "Log directory: ${LOG_DIR}"
echo "=============================================="

# ============================================
# SINGLE SWITCH - 3 bandwidths (no reconfig)
# ============================================
docker run --rm -t \
    --name "astra-sim-22b-switch-100gb" \
    --shm-size=8g \
    -v "${WORKSPACE}:/workspace" \
    -w /workspace \
    astra-sim:latest \
    bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
        --workload-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/${TRACE_NAME} \
        --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
        --network-configuration=examples/network/analytical/1D_64npus_shared_switch.yml \
        --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
        --comm-group-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/comm_groups.json \
        --no-bw-recording=true \
        --enable-reconfiguration=false \
        --ep-packet-size=5000 \
        --ep-main-topo-split=true \
        --link-random-queue=true" \
    2>&1 > "${LOG_DIR}/switch_100gb_active_chunks_64.log"

docker run --rm -t \
    --name "astra-sim-22b-switch-200gb" \
    --shm-size=8g \
    -v "${WORKSPACE}:/workspace" \
    -w /workspace \
    astra-sim:latest \
    bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
        --workload-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/${TRACE_NAME} \
        --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
        --network-configuration=examples/network/analytical/1D_64npus_shared_switch_200gbps.yml \
        --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
        --comm-group-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/comm_groups.json \
        --no-bw-recording=true \
        --enable-reconfiguration=false \
        --ep-packet-size=5000 \
        --ep-main-topo-split=true \
        --link-random-queue=true" \
    2>&1 > "${LOG_DIR}/switch_200gb_active_chunks_64.log"

docker run --rm -t \
    --name "astra-sim-22b-switch-400gb" \
    --shm-size=8g \
    -v "${WORKSPACE}:/workspace" \
    -w /workspace \
    astra-sim:latest \
    bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
        --workload-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/${TRACE_NAME} \
        --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
        --network-configuration=examples/network/analytical/1D_64npus_shared_switch_400gbps.yml \
        --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
        --comm-group-configuration=extern/MLSynth/output/${TRACE_NAME}/stage9_single_switch/comm_groups.json \
        --no-bw-recording=true \
        --enable-reconfiguration=false \
        --ep-packet-size=5000 \
        --ep-main-topo-split=true \
        --link-random-queue=true" \
    2>&1 > "${LOG_DIR}/switch_400gb_active_chunks_64.log"
# ============================================
# 3D TORUS - 3 bandwidths (no reconfig)
# ============================================
echo ""
echo "=== 3D TORUS TOPOLOGY ==="

for BW in 34 67 134; do
    echo "[Torus] Running with ${BW} GB/s..."

    docker run --rm -t \
        --name "astra-sim-torus-${BW}gb" \
        --shm-size=8g \
        -v "${WORKSPACE}:/workspace" \
        -w /workspace \
        astra-sim:latest \
        bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
            --workload-configuration=extern/MLSynth/output/${TRACE_NAME}/stage4.1_numeric_pg/${TRACE_NAME} \
            --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
            --network-configuration=examples/network/analytical/3D_dims_4_4_4_torus_${BW}gbps.yml \
            --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
            --comm-group-configuration=extern/MLSynth/output/${TRACE_NAME}/stage4.1_numeric_pg/comm_groups.json \
            --no-bw-recording=true \
            --enable-reconfiguration=false \
            --ep-main-topo-split=true \
            --ep-packet-size=10000 \
            --link-random-queue=true" \
        2>&1 > "${LOG_DIR}/torus_${BW}gb.log"

    echo "[Torus] ${BW} GB/s complete -> ${LOG_DIR}/torus_${BW}gb.log"
done

# ============================================
# FULLY CONNECTED EXPANDER - 3 BWs × 2 reconfig
# ============================================
#echo ""
#echo "=== FULLY CONNECTED EXPANDER TOPOLOGY ==="
#
# #Bandwidth in GB/s for network config and EP bandwidth
# #Network configs: 100, 200, 400 GB/s
# #EP bandwidth: 14.3, 28.6, 57.1 GB/s (100, 200, 400 Gbps links)
#
#for NET_BW in 100 200 400; do
#    # Map network BW to EP BW
#    case $NET_BW in
#        100) EP_BW="14.3" ;;
#        200) EP_BW="28.6" ;;
#        400) EP_BW="57.1" ;;
#    esac
#
#    for RECONFIG in "8ms" "0.1ms"; do
#        # Map reconfig to config file
#        case $RECONFIG in
#            "8ms")   RECONFIG_FILE="examples/reconfiguration/uniform_8ms.json" ;;
#            "0.1ms") RECONFIG_FILE="examples/reconfiguration/uniform_0.1ms.json" ;;
#        esac
#
#        echo "[Expander] Running ${NET_BW} GB/s network (EP=${EP_BW} GB/s) with ${RECONFIG} reconfig..."
#
#        docker run --rm -t \
#            --name "astra-sim-expander-${NET_BW}gb-${RECONFIG}" \
#            --shm-size=8g \
#            -v "${WORKSPACE}:/workspace" \
#            -w /workspace \
#            astra-sim:latest \
#            bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
#                --workload-configuration=extern/MLSynth/output/${TRACE_NAME}/stage8a_reconfig_after/${TRACE_NAME} \
#                --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
#                --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_${NET_BW}gbps.yml \
#                --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
#                --comm-group-configuration=extern/MLSynth/output/${TRACE_NAME}/stage8a_reconfig_after/comm_groups.json \
#                --ep-bandwidth=${EP_BW} \
#                --ep-packet-size=10000 \
#                --ep-routes-file=oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json \
#                --no-bw-recording=true \
#                --enable-reconfiguration=true \
#                --reconfiguration-config=${RECONFIG_FILE} \
#                --link-random-queue=true" \
#            2>&1 > "${LOG_DIR}/expander_${NET_BW}gb_${RECONFIG}.log"
#
#        echo "[Expander] ${NET_BW} GB/s ${RECONFIG} complete -> ${LOG_DIR}/expander_${NET_BW}gb_${RECONFIG}.log"
#    done
#done

echo ""
echo "=============================================="
echo "ALL 24 SIMULATIONS COMPLETE"
echo "=============================================="
echo ""