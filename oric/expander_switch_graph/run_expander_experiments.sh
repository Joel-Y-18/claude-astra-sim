#!/bin/bash
# Run expander experiments: 10 expanders × 3 runs each = 30 simulations

TRACE_NAME="qwen2-moe-ep16-p2p-file-dist_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale"
LOG_DIR="/home/ori.cohen/astra-sim-pytorch/extern/MLSynth/output/${TRACE_NAME}/log/expander_experiments"
mkdir -p "$LOG_DIR"

# Define all 10 expanders (5 dirs × 2 groups A/B)
EXPANDERS=(
    "expander_32n_8d:routes_16n_8d_min_hops_a.json:original_a"
    "expander_32n_8d:routes_16n_8d_min_hops_b.json:original_b"
    "expander_32n_8d_seed74:routes_16n_8d_min_hops_seed74_a.json:seed74_a"
    "expander_32n_8d_seed74:routes_16n_8d_min_hops_seed74_b.json:seed74_b"
    "expander_32n_8d_seed315:routes_16n_8d_min_hops_seed315_a.json:seed315_a"
    "expander_32n_8d_seed315:routes_16n_8d_min_hops_seed315_b.json:seed315_b"
    "expander_32n_8d_seed320:routes_16n_8d_min_hops_seed320_a.json:seed320_a"
    "expander_32n_8d_seed320:routes_16n_8d_min_hops_seed320_b.json:seed320_b"
    "expander_32n_8d_seed380:routes_16n_8d_min_hops_seed380_a.json:seed380_a"
    "expander_32n_8d_seed380:routes_16n_8d_min_hops_seed380_b.json:seed380_b"
)

START_RUN=${1:-1}
END_RUN=${2:-3}
NUM_RUNS=$((END_RUN - START_RUN + 1))

echo "Starting expander experiments: ${#EXPANDERS[@]} expanders × runs ${START_RUN}-${END_RUN} = $((${#EXPANDERS[@]} * NUM_RUNS)) total"
echo "Log directory: $LOG_DIR"
echo ""

# Launch all simulations in parallel
for exp_info in "${EXPANDERS[@]}"; do
    IFS=':' read -r exp_dir routes_file exp_name <<< "$exp_info"
    routes_path="oric/expander_switch_graph/${exp_dir}/${routes_file}"
    
    for run in $(seq $START_RUN $END_RUN); do
        container_name="astra-exp-${exp_name}-run${run}"
        log_file="${LOG_DIR}/${exp_name}_run${run}.log"
        
        echo "Launching: $container_name"
        
        docker rm -f "$container_name" 2>/dev/null
        
        nohup docker run --rm -t \
            --name "$container_name" \
            --shm-size=8g \
            -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
            -w /workspace \
            astra-sim:latest \
            bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
                --workload-configuration=extern/MLSynth/output/${TRACE_NAME}/stage4.1_numeric_pg/${TRACE_NAME} \
                --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
                --network-configuration=examples/network/analytical/3D_dims_4_4_4_fc.yml \
                --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
                --comm-group-configuration=extern/MLSynth/output/${TRACE_NAME}/stage4.1_numeric_pg/comm_groups.json \
                --ep-bandwidth=12.5 \
                --ep-routes-file=${routes_path} \
                --no-bw-recording=true \
                --enable-reconfiguration=false" > "$log_file" 2>&1 &
        
        # Small delay to avoid docker name conflicts
        sleep 0.5
    done
done

echo ""
echo "All $((${#EXPANDERS[@]} * NUM_RUNS)) simulations launched!"
echo "Monitor with: docker ps | grep astra-exp"
echo "Check logs in: $LOG_DIR"
