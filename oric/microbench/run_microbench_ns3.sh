#!/usr/bin/env bash
# Run the EP-collectives microbench through the ASTRA-sim ns-3 backend.
#
# Mirrors run_microbench.sh's interface: pass a trace root that contains
# switch/ and expander/ subdirs (created by gen_microbench.py). For each
# variant the script:
#   - picks the matching ns-3 physical topology (single-switch or expander)
#   - materialises a per-run config.txt (DCQCN profile from
#     configs/network/ns3/config_microbench_template.txt)
#   - writes flow.txt and trace.txt sentinels (ns-3 opens them for read)
#   - invokes the ns-3 frontend in docker (mounting astra-sim:latest)
#   - extracts the max per-NPU finish time from the ns-3 stdout
#
# Usage:
#   ./oric/microbench/run_microbench_ns3.sh <microbench_out_root> [variants...]
#
# Wall is reported as "max finish across 16 ranks". Output logs and per-run
# config copies go to <root>/log_ns3/.

set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <microbench_out_root> [variants...]" >&2
  exit 1
fi

ROOT="$1"; shift
VARIANTS=("$@")

if [ ! -d "$ROOT" ]; then
  echo "Error: $ROOT does not exist (run gen_microbench.py first)." >&2
  exit 1
fi

META="$ROOT/meta.json"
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
else
  PHASE="both"
  if [ ${#VARIANTS[@]} -eq 0 ]; then
    VARIANTS=(switch expander)
  fi
fi

NAME="$(basename "$ROOT")"
WORKSPACE="$(cd "$(dirname "$0")"/../.. && pwd)"

NS3_DIR=extern/network_backend/ns-3
NS3_BIN_NAME="${NS3_BIN_NAME:-ns3.42-AstraSimNetwork-optimized}"
NS3_BIN_REL="${NS3_DIR}/build/scratch/${NS3_BIN_NAME}"
if [ ! -x "${WORKSPACE}/${NS3_BIN_REL}" ]; then
  echo "Error: ns-3 binary not found at ${NS3_BIN_REL}; run build/astra_ns3/build.sh first." >&2
  exit 1
fi

CFG_DIR=oric/microbench/configs
SYS_CFG=$CFG_DIR/system/1D_16npus.json
RM_CFG=examples/remote_memory/analytical/no_memory_expansion.json
LOGICAL_TOPO=examples/network/ns3/sample_16nodes_1D.json
COMM_GROUP_PER_VARIANT=true   # comm_groups.json lives inside each variant subdir
TEMPLATE=$CFG_DIR/network/ns3/config_microbench_template.txt

LOG_DIR="$ROOT/log_ns3"
mkdir -p "$LOG_DIR"

run_variant () {
  local v="$1"
  local trace_dir="$ROOT/$v"
  if [ ! -d "$trace_dir" ]; then
    echo "[skip] $v: no trace dir at $trace_dir" >&2
    return 0
  fi

  local topo_rel
  if [ "$v" = "switch" ]; then
    topo_rel="${CFG_DIR}/network/ns3/topo_16npus_shared_switch.txt"
  else
    topo_rel="${CFG_DIR}/network/ns3/topo_16npus_expander.txt"
  fi

  # Materialise the per-run config.txt with absolute paths (interpreted
  # inside the docker container where the workspace is mounted at
  # /workspace).
  local run_dir="$LOG_DIR/$v"
  mkdir -p "$run_dir"
  local cfg="$run_dir/config.txt"
  sed -e "s|@TOPOLOGY_FILE@|/workspace/${topo_rel}|" \
      -e "s|@OUT_DIR@|/workspace/${run_dir}|" \
      "$TEMPLATE" > "$cfg"
  # ns-3 reads `trace_num` from the first line and `flow_num` from the first
  # line of these files; a truly-empty file leaves the variable uninitialized
  # and causes a multi-billion-iteration loop. Always write a 0-flow / 0-trace
  # header.
  printf "0\n" > "$run_dir/flow.txt"
  printf "0\n" > "$run_dir/trace.txt"

  echo "== $v (ns-3) =="
  echo "  trace:   $trace_dir"
  echo "  topo:    $topo_rel"
  echo "  cfg:     $cfg"
  echo "  log:     $LOG_DIR/run_${v}.log"

  docker rm -f "astra-mb-ns3-$v" >/dev/null 2>&1 || true
  set +e
  docker run --rm --name "astra-mb-ns3-$v" --shm-size=2g \
    -v "$WORKSPACE:/workspace" -w /workspace astra-sim:latest \
    bash -c "cd /workspace/${NS3_DIR}/build/scratch && \
      LD_LIBRARY_PATH=/workspace/${NS3_DIR}/build/lib:\${LD_LIBRARY_PATH:-} \
      ./${NS3_BIN_NAME} \
        --workload-configuration=/workspace/$trace_dir/$NAME \
        --system-configuration=/workspace/$SYS_CFG \
        --network-configuration=/workspace/${run_dir}/config.txt \
        --remote-memory-configuration=/workspace/$RM_CFG \
        --logical-topology-configuration=/workspace/$LOGICAL_TOPO \
        --comm-group-configuration=/workspace/$trace_dir/comm_groups.json" \
    > "$LOG_DIR/run_${v}.log" 2>&1
  local rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    echo "  [warn] $v exited rc=$rc; see $LOG_DIR/run_${v}.log" >&2
  fi
}

WALL_LINES=()
for v in "${VARIANTS[@]}"; do
  run_variant "$v"
  log="$LOG_DIR/run_${v}.log"
  if [ -s "$log" ]; then
    wall="$(python3 -c "
import re, sys
walls=[int(m.group(1)) for l in open(sys.argv[1]) for m in [re.search(r'Wall time: (\d+)', l)] if m]
print(f'{max(walls)/1e6:.2f}' if walls else 'NA')
" "$log")"
  else
    wall="NA"
  fi
  WALL_LINES+=("$v $wall")
done

echo
echo "================ Microbench ns-3 wall-time summary, phase=${PHASE} ================"
echo "$(basename "$ROOT")"
for line in "${WALL_LINES[@]}"; do
  v=${line% *}
  wall=${line#* }
  printf "  %-10s  %s ms (max finish across 16 ranks)\n" "$v" "$wall"
done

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
