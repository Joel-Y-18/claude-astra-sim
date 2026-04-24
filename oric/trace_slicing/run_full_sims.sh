#!/bin/bash
# Run three full Qwen2-57B MoE 64-GPU sims (no slicing):
#   switch : plain-direct trace + stage9_single_switch + 1D_64npus shared switch
#   nonpb  : plain-direct trace + stage4.1_numeric_pg + 3D_ring_dims_1_4_16 + min-hops routes
#   bp     : piggyback trace   + stage4.1_numeric_pg + 3D_ring_dims_1_4_16 + min-hops routes
#
# Run sequentially so CPU contention doesn't skew wall-time numbers.

set -euo pipefail

WS=/Users/oric/assignments/astra-sim-pytorch
cd "$WS"

SW_BASE="extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"
SW_NAME="qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"

EXP_BASE="extern/MLSynth/output/qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"
EXP_NAME="qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"

ROUTES_MULTI="oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"

mkdir -p "$SW_BASE/log" "$EXP_BASE/log"

BIN="./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"

run_docker() {
  local name="$1" log="$2"; shift 2
  docker rm -f "$name" >/dev/null 2>&1 || true
  echo ">>> [$name] -> $log"
  docker run --rm --name "$name" --shm-size=8g \
    -v "$WS:/workspace" -w /workspace astra-sim:latest \
    bash -c "$BIN $*" > "$log" 2>&1
  echo "    done: $(grep -c 'Wall time' "$log") wall-time lines"
}

# ---- switch ----
run_docker "astra-qwen-full-switch" "$SW_BASE/log/run_full_switch.log" \
  "--workload-configuration=$SW_BASE/stage9_single_switch/$SW_NAME" \
  "--system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json" \
  "--network-configuration=examples/network/analytical/1D_64npus_shared_switch.yml" \
  "--remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json" \
  "--comm-group-configuration=$SW_BASE/stage9_single_switch/comm_groups.json" \
  "--no-bw-recording=true --enable-reconfiguration=false" \
  "--ep-main-topo-split=true --ep-packet-size=10000 --link-random-queue=true"

# ---- nonpb (expander, no MLSynth-side piggyback, simulator does multi-hop) ----
run_docker "astra-qwen-full-nonpb" "$SW_BASE/log/run_full_nonpb.log" \
  "--workload-configuration=$SW_BASE/stage4.1_numeric_pg/$SW_NAME" \
  "--system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json" \
  "--network-configuration=examples/network/analytical/3D_dims_1_4_16_fc.yml" \
  "--remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json" \
  "--comm-group-configuration=$SW_BASE/stage4.1_numeric_pg/comm_groups.json" \
  "--num-queues-per-dim=2" \
  "--no-bw-recording=true --enable-reconfiguration=false" \
  "--ep-bandwidth=12.5 --ep-routes-file=$ROUTES_MULTI --ep-packet-size=10000 --link-random-queue=true"

# ---- bp (expander + asymmetric MLSynth piggyback) ----
run_docker "astra-qwen-full-bp" "$EXP_BASE/log/run_full_bp.log" \
  "--workload-configuration=$EXP_BASE/stage4.1_numeric_pg/$EXP_NAME" \
  "--system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json" \
  "--network-configuration=examples/network/analytical/3D_dims_1_4_16_fc.yml" \
  "--remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json" \
  "--comm-group-configuration=$EXP_BASE/stage4.1_numeric_pg/comm_groups.json" \
  "--num-queues-per-dim=2" \
  "--no-bw-recording=true --enable-reconfiguration=false" \
  "--ep-bandwidth=12.5 --ep-routes-file=$ROUTES_MULTI --ep-packet-size=10000 --link-random-queue=true"

echo "=== all 3 full sims done ==="
