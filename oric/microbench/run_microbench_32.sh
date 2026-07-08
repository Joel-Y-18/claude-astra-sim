#!/usr/bin/env bash
set -euo pipefail

DOCKER_BIN="${DOCKER_BIN:-$(command -v docker || true)}"
if [ -z "$DOCKER_BIN" ] && [ -x /opt/homebrew/bin/docker ]; then
  DOCKER_BIN=/opt/homebrew/bin/docker
fi
if [ -z "$DOCKER_BIN" ]; then
  echo "Error: docker CLI not found" >&2
  exit 127
fi

if [ $# -lt 1 ]; then
  echo "Usage: $0 <microbench_out_root> [bw_gbps] [variants...]" >&2
  exit 1
fi

ROOT="$1"; shift
BW_GBPS="${1:-100}"; shift || true
VARIANTS=("$@")

if [ ! -d "$ROOT" ]; then
  echo "Error: $ROOT does not exist (run gen_microbench.py first)." >&2
  exit 1
fi

META="$ROOT/meta.json"
PHASE="both"
if [ -f "$META" ]; then
  PHASE="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('phase','both'))" "$META")"
  if [ ${#VARIANTS[@]} -eq 0 ]; then
    VARIANTS_NEWLINES="$(python3 -c "
import json, sys
m = json.load(open(sys.argv[1]))
for v in m.get('variants', ['switch', 'expander']):
    print(v)
" "$META")"
    VARIANTS=()
    while IFS= read -r line; do
      [ -n "$line" ] && VARIANTS+=("$line")
    done <<< "$VARIANTS_NEWLINES"
  fi
elif [ ${#VARIANTS[@]} -eq 0 ]; then
  VARIANTS=(switch expander)
fi

NAME="$(basename "$ROOT")"
WORKSPACE="$(cd "$(dirname "$0")"/../.. && pwd)"

CFG_DIR=oric/microbench/configs
case "$BW_GBPS" in
  100) SWITCH_NET=$CFG_DIR/network/1D_32npus_shared_switch.yml
       EXP_NET=$CFG_DIR/network/1D_32npus_fc.yml ;;
  *)   echo "[warn] BW=$BW_GBPS not in {100}, defaulting to 100 GB/s configs" >&2
       SWITCH_NET=$CFG_DIR/network/1D_32npus_shared_switch.yml
       EXP_NET=$CFG_DIR/network/1D_32npus_fc.yml ;;
esac

SYS_CFG=$CFG_DIR/system/1D_32npus.json
RM_CFG=examples/remote_memory/analytical/no_memory_expansion.json
LOG_DIR="$ROOT/log"
mkdir -p "$LOG_DIR"

run_variant () {
  local v="$1"
  local trace_dir="$ROOT/$v"
  local log="$LOG_DIR/run_${v}_${BW_GBPS}gbps.log"
  if [ ! -d "$trace_dir" ]; then
    echo "[skip] $v: no trace dir at $trace_dir" >&2
    return 0
  fi

  local net_cfg extra_flags="" packet_size_kb=10000
  if [ "$v" = "switch" ]; then
    net_cfg="$SWITCH_NET"
    # One BF16 hidden-7168 token vector is exactly 14 KiB. ASTRA expects KiB.
    packet_size_kb=14
    extra_flags="--ep-main-topo-split=true --link-random-queue=true"
  else
    net_cfg="$EXP_NET"
  fi
  if [ -n "${EP_PACKET_SIZE_KIB:-}" ]; then
    packet_size_kb="$EP_PACKET_SIZE_KIB"
  fi

  echo "== $v @ ${BW_GBPS} GB/s =="
  echo "  trace:   $trace_dir"
  echo "  network: $net_cfg"
  echo "  log:     $log"

  "$DOCKER_BIN" rm -f "astra-mb32-$v" >/dev/null 2>&1 || true
  set +e
  "$DOCKER_BIN" run --rm --name "astra-mb32-$v" --shm-size=2g \
    -v "$WORKSPACE:/workspace" -w /workspace astra-sim:latest \
    bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
      --workload-configuration=$trace_dir/$NAME \
      --system-configuration=$SYS_CFG \
      --network-configuration=$net_cfg \
      --remote-memory-configuration=$RM_CFG \
      --comm-group-configuration=$trace_dir/comm_groups.json \
      --no-bw-recording=true --enable-reconfiguration=false \
      --ep-packet-size=$packet_size_kb \
      $extra_flags" \
    > "$log" 2>&1
  local rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    echo "  [warn] $v exited rc=$rc; see $log" >&2
  fi
}

WALL_LINES=()
for v in "${VARIANTS[@]}"; do
  run_variant "$v"
  log="$LOG_DIR/run_${v}_${BW_GBPS}gbps.log"
  if [ -s "$log" ]; then
    wall="$(python3 -c "
import re,sys
walls=[int(m.group(1)) for l in open(sys.argv[1]) for m in [re.search(r'Wall time: (\d+)',l)] if m]
print(f'{max(walls)/1e6:.2f}' if walls else 'NA')
" "$log")"
  else
    wall="NA"
  fi
  WALL_LINES+=("$v $wall")
done

echo
echo "================ Microbench wall-time summary @ ${BW_GBPS} GB/s, phase=${PHASE} ================"
echo "$(basename "$ROOT")"
for line in "${WALL_LINES[@]}"; do
  v=${line% *}
  wall=${line#* }
  printf "  %-10s  %s ms (max wall across 32 ranks)\n" "$v" "$wall"
done
