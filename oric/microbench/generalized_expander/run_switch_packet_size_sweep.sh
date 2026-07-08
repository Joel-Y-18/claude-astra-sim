#!/usr/bin/env bash
set -euo pipefail

# Compare switch packetization while holding the top-k 8 dispatch workload,
# switch bandwidth, and ASTRA-sim model fixed across EP sizes.

WORKSPACE="$(cd "$(dirname "$0")/../../.." && pwd)"
OUTPUT_ROOT=oric/microbench/generalized_expander/switch_packet_size_sweep
REMOTE_MEMORY_CONFIG=examples/remote_memory/analytical/no_memory_expansion.json
GPU_SIZES="${GPU_SIZES:-16 32 64}"
PACKET_SIZES_KIB="${PACKET_SIZES_KIB:-14 50 100}"

case_args() {
  case "$1" in
    16)
      TRACE_ROOT=oric/microbench/output/epmb_dispatch_disppb_ep16_T5120_K8_h7168_file_uniform_seeddeadbeef
      SYSTEM_CONFIG=oric/microbench/configs/system/1D_16npus.json
      NETWORK_CONFIG=oric/microbench/configs/network/1D_16npus_shared_switch.yml
      ;;
    32)
      TRACE_ROOT=oric/microbench/output_32_astra_eval_tmp/g32_k8_staged_mid_weighted
      SYSTEM_CONFIG=oric/microbench/configs/system/1D_32npus.json
      NETWORK_CONFIG=oric/microbench/configs/network/1D_32npus_shared_switch.yml
      ;;
    64)
      TRACE_ROOT=oric/microbench/generalized_expander/astra_sim_traces/optimized_64_topk8_complete_path_round_robin
      SYSTEM_CONFIG=oric/microbench/generalized_expander/configs/system/1D_64npus.json
      NETWORK_CONFIG=oric/microbench/generalized_expander/configs/network/1D_64npus_shared_switch_100_GBps.yml
      ;;
    *)
      echo "Unsupported EP size: $1" >&2
      exit 1
      ;;
  esac
  TRACE_NAME="$(basename "$TRACE_ROOT")"
}

mkdir -p "$OUTPUT_ROOT"
if [ ! -f "$OUTPUT_ROOT/results.csv" ]; then
  printf 'gpus,packet_size_kib,wall_time_ms\n' >"$OUTPUT_ROOT/results.csv"
fi

for gpus in $GPU_SIZES; do
  case_args "$gpus"
  for packet_size_kib in $PACKET_SIZES_KIB; do
    log="$OUTPUT_ROOT/switch_${gpus}gpus_packet_${packet_size_kib}kib.log"
    container="astra-switch-packet-${gpus}-${packet_size_kib}"
    echo "Running ${gpus} GPUs with ${packet_size_kib} KiB packets"

    docker rm -f "$container" >/dev/null 2>&1 || true
    docker run --rm --name "$container" --shm-size=2g \
      -v "$WORKSPACE:/workspace" -w /workspace astra-sim:latest \
      bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
        --workload-configuration=$TRACE_ROOT/switch/$TRACE_NAME \
        --system-configuration=$SYSTEM_CONFIG \
        --network-configuration=$NETWORK_CONFIG \
        --remote-memory-configuration=$REMOTE_MEMORY_CONFIG \
        --comm-group-configuration=$TRACE_ROOT/switch/comm_groups.json \
        --no-bw-recording=true --enable-reconfiguration=false \
        --ep-main-topo-split=true --link-random-queue=true \
        --ep-packet-size=$packet_size_kib" >"$log" 2>&1

    wall_ms="$(python3 -c '
import re, sys
walls = [
    int(match.group(1))
    for line in open(sys.argv[1], encoding="utf-8", errors="replace")
    for match in [re.search(r"Wall time: ([0-9]+)", line)]
    if match
]
if not walls:
    raise SystemExit("No ASTRA-sim wall time found")
print(f"{max(walls) / 1e6:.6f}")
' "$log")"
    printf '%s,%s,%s\n' "$gpus" "$packet_size_kib" "$wall_ms" \
      >>"$OUTPUT_ROOT/results.csv"
    echo "  ${wall_ms} ms"
  done
done
