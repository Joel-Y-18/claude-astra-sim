#!/bin/bash
# Same as run_full_sims_bw_sweep_eppkt1000.sh but with reconfiguration enabled
# (uniform 8 ms transition) for the three expander modes. Switch is omitted
# (1D shared switch has no parallelism-dim boundaries to reconfigure between).
# Reuse the switch numbers from the corresponding no-reconfig sweep as the
# apples-to-apples baseline.
#
# 9 runs total: nonpb / bp / bp+fr x 1x / 2x / 4x.
#
# All other knobs match the no-reconfig baseline (no pp_pipeline_packets,
# 4k seq len, original Qwen2-57B traces). The two changes vs the standard
# bp + reconfig 8ms recipe are:
#   * --ep-packet-size=1000 (1 MB)  instead of 10000 (10 MB)
#   * --enable-reconfiguration=true + --reconfiguration-config=uniform_8ms.json

set -euo pipefail

WS=/Users/oric/assignments/astra-sim-pytorch
cd "$WS"

SW_BASE="extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"
SW_NAME="qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"

EXP_BASE="extern/MLSynth/output/qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"
EXP_NAME="qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"

FR_BASE="extern/MLSynth/output/qwen2-moe-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"
FR_NAME="qwen2-moe-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"

ROUTES_MULTI="oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
RECONFIG="examples/reconfiguration/uniform_8ms.json"

EP_PKT=1000  # KB

mkdir -p "$SW_BASE/log" "$EXP_BASE/log" "$FR_BASE/log"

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

run_sweep_step() {
  local tag="$1" fc_net="$2" ep_bw="$3"
  echo "=== sweep (ep-pkt=${EP_PKT}KB + reconfig 8ms): $tag (fc=$fc_net  ep-bw=$ep_bw) ==="

  run_docker "astra-qwen-pkt1k-rc8-nonpb-$tag" "$SW_BASE/log/run_full_nonpb_${tag}_eppkt1000_reconfig8ms.log" \
    "--workload-configuration=$SW_BASE/stage8a_reconfig_after/$SW_NAME" \
    "--system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json" \
    "--network-configuration=$fc_net" \
    "--remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json" \
    "--comm-group-configuration=$SW_BASE/stage8a_reconfig_after/comm_groups.json" \
    "--num-queues-per-dim=2" \
    "--no-bw-recording=true" \
    "--enable-reconfiguration=true --reconfiguration-config=$RECONFIG" \
    "--ep-bandwidth=$ep_bw --ep-routes-file=$ROUTES_MULTI --ep-packet-size=${EP_PKT} --link-random-queue=true"

  run_docker "astra-qwen-pkt1k-rc8-bp-$tag" "$EXP_BASE/log/run_full_bp_${tag}_eppkt1000_reconfig8ms.log" \
    "--workload-configuration=$EXP_BASE/stage8a_reconfig_after/$EXP_NAME" \
    "--system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json" \
    "--network-configuration=$fc_net" \
    "--remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json" \
    "--comm-group-configuration=$EXP_BASE/stage8a_reconfig_after/comm_groups.json" \
    "--num-queues-per-dim=2" \
    "--no-bw-recording=true" \
    "--enable-reconfiguration=true --reconfiguration-config=$RECONFIG" \
    "--ep-bandwidth=$ep_bw --ep-routes-file=$ROUTES_MULTI --ep-packet-size=${EP_PKT} --link-random-queue=true"

  run_docker "astra-qwen-pkt1k-rc8-bpfr-$tag" "$FR_BASE/log/run_full_bpfr_${tag}_eppkt1000_reconfig8ms.log" \
    "--workload-configuration=$FR_BASE/stage8a_reconfig_after/$FR_NAME" \
    "--system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json" \
    "--network-configuration=$fc_net" \
    "--remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json" \
    "--comm-group-configuration=$FR_BASE/stage8a_reconfig_after/comm_groups.json" \
    "--num-queues-per-dim=2" \
    "--no-bw-recording=true" \
    "--enable-reconfiguration=true --reconfiguration-config=$RECONFIG" \
    "--ep-bandwidth=$ep_bw --ep-routes-file=$ROUTES_MULTI --ep-packet-size=${EP_PKT} --link-random-queue=true"
}

run_sweep_step "1x" \
  "examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml" \
  "12.5"

run_sweep_step "2x" \
  "examples/network/analytical/3D_dims_1_4_16_fc_200gbps.yml" \
  "25"

run_sweep_step "4x" \
  "examples/network/analytical/3D_dims_1_4_16_fc_400gbps.yml" \
  "50"

echo "=== sweep (ep-pkt=${EP_PKT}KB + reconfig 8ms) complete ==="
