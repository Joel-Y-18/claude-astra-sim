#!/usr/bin/env bash
# Run the EP-collectives microbench (switch + expander) through ASTRA-sim and
# print a wall-time summary plus the analytical bytes-on-the-wire breakdown
# from meta.json.
#
# Usage:
#   ./oric/microbench/run_microbench.sh <microbench_out_root> [bw_gbps] [variants...]
#
#   <microbench_out_root>  directory created by gen_microbench.py
#                          (i.e. .../<name>/, containing switch/, expander/).
#                          The script reads meta.json to learn the variants
#                          that were emitted and the phase (dispatch / combine
#                          / both).
#   [bw_gbps]              link bandwidth at 1x (default 100); supported: 100,
#                          200, 400. Anything else falls back to 100 GB/s.
#   [variants...]          subset of {switch, expander}; default = whatever
#                          the trace root emitted (read from meta.json).
#
# Examples:
#   # Dispatch-only sim (switch vs expander/piggyback, the defaults):
#   extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py \
#       --phase dispatch
#   ./oric/microbench/run_microbench.sh \
#       oric/microbench/output/epmb_dispatch_disppb_ep16_T5120_K8_h7168_file_uniform_seeddeadbeef
#
#   # Combine-only sim (switch vs expander/pbfr):
#   extern/MLSynth/mlsynth_venv/bin/python oric/microbench/gen_microbench.py \
#       --phase combine
#   ./oric/microbench/run_microbench.sh \
#       oric/microbench/output/epmb_combine_combpbfr_ep16_T5120_K8_h7168_file_uniform_seeddeadbeef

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

# Pull phase + emitted variant list from meta.json so the runner matches what
# the generator actually wrote. Falls back to (switch, expander) if meta.json
# is absent (e.g. user constructed the dirs manually).
META="$ROOT/meta.json"
if [ -f "$META" ]; then
  PHASE="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('phase','both'))" "$META")"
  if [ ${#VARIANTS[@]} -eq 0 ]; then
    # bash 3.2-compatible (no mapfile / readarray on macOS default shell).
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
else
  PHASE="both"
  if [ ${#VARIANTS[@]} -eq 0 ]; then
    VARIANTS=(switch expander)
  fi
fi

NAME="$(basename "$ROOT")"
WORKSPACE="$(cd "$(dirname "$0")"/../.. && pwd)"

CFG_DIR=oric/microbench/configs

case "$BW_GBPS" in
  100) SWITCH_NET=$CFG_DIR/network/1D_16npus_shared_switch.yml
       EXP_NET=$CFG_DIR/network/1D_16npus_fc.yml ;;
  200) SWITCH_NET=$CFG_DIR/network/1D_16npus_shared_switch_200gbps.yml
       EXP_NET=$CFG_DIR/network/1D_16npus_fc_200gbps.yml ;;
  400) SWITCH_NET=$CFG_DIR/network/1D_16npus_shared_switch_400gbps.yml
       EXP_NET=$CFG_DIR/network/1D_16npus_fc_400gbps.yml ;;
  *)   echo "[warn] BW=$BW_GBPS not in {100,200,400}, defaulting to 100 GB/s configs" >&2
       SWITCH_NET=$CFG_DIR/network/1D_16npus_shared_switch.yml
       EXP_NET=$CFG_DIR/network/1D_16npus_fc.yml ;;
esac

SYS_CFG=$CFG_DIR/system/1D_16npus.json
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

  local extra_flags=""
  local net_cfg
  local packet_size_kb=10000
  if [ "$v" = "switch" ]; then
    net_cfg="$SWITCH_NET"
    # One BF16 hidden-7168 token vector is exactly 14 KiB. Keep the switch
    # packetized at token granularity; ASTRA's CLI unit is KiB, not bytes.
    packet_size_kb=14
    # Mirror the switch baseline flags from .cursor/skills/run-workload.
    extra_flags="--ep-main-topo-split=true --link-random-queue=true"
  else
    # Expander variants: the trace itself encodes the expander topology
    # (every send is a direct expander-neighbour 1-hop link), so we run on a
    # plain 1D fully-connected network with per-link BW = per-expander-edge BW.
    # No --ep-routes-file / --ep-bandwidth overlay needed.
    net_cfg="$EXP_NET"
  fi
  if [ -n "${EP_PACKET_SIZE_KIB:-}" ]; then
    packet_size_kb="$EP_PACKET_SIZE_KIB"
  fi

  echo "== $v @ ${BW_GBPS} GB/s =="
  echo "  trace:   $trace_dir"
  echo "  network: $net_cfg"
  echo "  log:     $log"

  "$DOCKER_BIN" rm -f "astra-mb-$v" >/dev/null 2>&1 || true
  # Don't let a single variant failure abort the whole suite; the per-variant
  # exit code is captured in the wall-time parser below (failure -> NA).
  set +e
  "$DOCKER_BIN" run --rm --name "astra-mb-$v" --shm-size=2g \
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

# Run all variants and collect wall-time strings (bash 3.2 compatible -- no
# associative arrays).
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
  printf "  %-10s  %s ms (max wall across 16 ranks)\n" "$v" "$wall"
done

# Analytical wire-byte breakdown from meta.json (per variant per collective).
if [ -f "$ROOT/meta.json" ]; then
  echo
  echo "Analytical bytes on the wire (from meta.json):"
  python3 -c "
import json, sys
m = json.load(open(sys.argv[1]))
b = m.get('bytes', {})
for v in m.get('variants', sorted(b.keys())):
    for coll in ('dispatch', 'combine'):
        e = b.get(v, {}).get(coll)
        if not e:
            continue
        tag = f'  (mode={e[\"mode\"]})' if v == 'expander' else ''
        print(f'  {v:9s} / {coll:8s}  {e[\"total\"]/1e9:7.2f} GB{tag}')
" "$ROOT/meta.json"
fi
