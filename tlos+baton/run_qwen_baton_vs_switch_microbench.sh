#!/usr/bin/env bash
# Paper-matched, isolated Qwen EP comparison: BATON expander vs shared switch.
# The two sides consume identical seed/phase routing inputs already generated
# under microbench/{traces,switch_traces}; only the topology differs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
SEEDS=(0xdeadbeef 0xcafebabe 0xfeedface 0x12345678 0xa5a5a5a5)

[[ $# -eq 3 ]] || { echo "usage: $0 <4096|8192|16384> <100|200|400> <packet-kib>" >&2; exit 2; }
SEQ="$1"
BW="$2"
PACKET_KIB="$3"
case "$SEQ" in 4096|8192|16384) ;; *) exit 2 ;; esac
case "$BW" in 100|200|400) ;; *) exit 2 ;; esac
[[ "$PACKET_KIB" =~ ^[1-9][0-9]*$ ]] || exit 2

case "$BW" in
  100)
    EXP_NETWORK='oric/microbench/configs/network/1D_16npus_fc.yml'
    SWITCH_NETWORK='oric/microbench/configs/network/1D_16npus_shared_switch.yml' ;;
  200)
    EXP_NETWORK='oric/microbench/configs/network/1D_16npus_fc_200gbps.yml'
    SWITCH_NETWORK='oric/microbench/configs/network/1D_16npus_shared_switch_200gbps.yml' ;;
  400)
    EXP_NETWORK='oric/microbench/configs/network/1D_16npus_fc_400gbps.yml'
    SWITCH_NETWORK='oric/microbench/configs/network/1D_16npus_shared_switch_400gbps.yml' ;;
esac

run_variant() {
  local variant="$1" phase="$2" seed="$3" name trace_root network log flags container
  if [[ "$variant" == baton ]]; then
    name="qwen_baton_s${SEQ}_seed${seed}_${phase}"
    trace_root="$WORK/microbench/traces/$name/expander"
    network="$EXP_NETWORK"
    flags=''
    container="tlos-baton-pkt${PACKET_KIB}-s${SEQ}-${phase}-${seed}-${BW}"
  else
    name="qwen_switch_s${SEQ}_seed${seed}_${phase}"
    trace_root="$WORK/microbench/switch_traces/$name/switch"
    network="$SWITCH_NETWORK"
    flags='--ep-main-topo-split=true --link-random-queue=true'
    container="tlos-switch-pkt${PACKET_KIB}-s${SEQ}-${phase}-${seed}-${BW}"
  fi
  [[ -f "$trace_root/$name.0.et" ]] || { echo "missing trace: $trace_root" >&2; exit 1; }
  log="$(dirname "$trace_root")/log/run_${variant}_${BW}gbps_pkt${PACKET_KIB}kib.log"
  [[ -f "$log" ]] && rg -q 'Wall time:' "$log" && return
  mkdir -p "$(dirname "$log")"
  docker run --rm --name "$container" --shm-size=2g \
    -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
    bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
      --workload-configuration=${trace_root#$ROOT/}/$name \
      --system-configuration=oric/microbench/configs/system/1D_16npus.json \
      --network-configuration=$network \
      --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
      --comm-group-configuration=${trace_root#$ROOT/}/comm_groups.json \
      --no-bw-recording=true --enable-reconfiguration=false --ep-packet-size=$PACKET_KIB \
      $flags --suppress-schedule-log=true --suppress-reconfig-log=true \
      --suppress-issue-queue-log=true --suppress-ep-network-log=true" >"$log" 2>&1
}

for phase in dispatch combine; do
  for seed in "${SEEDS[@]}"; do
    run_variant baton "$phase" "$seed"
    run_variant switch "$phase" "$seed"
  done
done
