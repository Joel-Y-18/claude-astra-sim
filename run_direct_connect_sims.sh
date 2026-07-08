#!/bin/bash
# Run Direct Connect simulations for 4K, 8K, 16K

WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"
SYSTEM_CONFIG="examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json"
NET_CONFIG="examples/network/analytical/3D_dims_1_4_16_fc.yml"
REMOTE_MEM="examples/remote_memory/analytical/no_memory_expansion.json"
EP_ROUTES="oric/expander_switch_graph/expander_32n_8d/routes_16n_direct_connect.json"
RECONFIG="examples/reconfiguration/uniform_8ms.json"
EP_BW="6.667"

# Trace names
TRACE_4K="qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"
TRACE_8K="qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch-seq8k_16dp_4pp_1tp_16ep_256B_8192S_151936V_3584d_2b_100scale"
TRACE_16K="qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch-seq16k_16dp_4pp_1tp_16ep_256B_16384S_151936V_3584d_2b_100scale"

run_sim() {
    local NAME="$1"
    local TRACE="$2"
    local PACKET_SIZE="$3"
    local LOG_FILE="$4"

    echo "[$(date '+%H:%M:%S')] Starting: $NAME"
    docker rm -f "$NAME" 2>/dev/null || true

    docker run --rm -t \
        --name "$NAME" \
        --shm-size=8g \
        -v "${WORKSPACE}:/workspace" \
        -w /workspace \
        astra-sim:latest \
        bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
            --workload-configuration=extern/MLSynth/output/${TRACE}/stage8a_reconfig_after/${TRACE} \
            --system-configuration=${SYSTEM_CONFIG} \
            --network-configuration=${NET_CONFIG} \
            --remote-memory-configuration=${REMOTE_MEM} \
            --comm-group-configuration=extern/MLSynth/output/${TRACE}/stage8a_reconfig_after/comm_groups.json \
            --ep-bandwidth=${EP_BW} \
            --ep-routes-file=${EP_ROUTES} \
            --ep-packet-size=${PACKET_SIZE} \
            --no-bw-recording=true \
            --enable-reconfiguration=true \
            --reconfiguration-config=${RECONFIG}" 2>&1 | tee "$LOG_FILE"

    echo "[$(date '+%H:%M:%S')] Completed: $NAME"
}

# Run simulations
echo "=== Direct Connect Simulations ==="

# 4K (packet size 5000)
run_sim "astra-direct-4k" "$TRACE_4K" "5000" "extern/MLSynth/output/${TRACE_4K}/log/direct_connect_4k.log"

# 8K (packet size 10000)
run_sim "astra-direct-8k" "$TRACE_8K" "10000" "extern/MLSynth/output/${TRACE_8K}/log/direct_connect_8k.log"

# 16K (packet size 20000)
run_sim "astra-direct-16k" "$TRACE_16K" "20000" "extern/MLSynth/output/${TRACE_16K}/log/direct_connect_16k.log"

echo "=== All Direct Connect simulations complete ==="

# Print results
echo ""
echo "=== Results ==="
for TRACE in "$TRACE_4K" "$TRACE_8K" "$TRACE_16K"; do
    LOG="extern/MLSynth/output/${TRACE}/log/direct_connect_*.log"
    echo "--- ${TRACE} ---"
    tail -20 $LOG 2>/dev/null | grep -E "Wall time:|finished"
done
