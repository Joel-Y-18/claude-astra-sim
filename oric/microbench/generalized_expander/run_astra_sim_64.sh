#!/usr/bin/env bash
# Run one generated 64-node generalized-expander trace through ASTRA-sim.
# Usage: run_astra_sim_64.sh <trace-root> <switch|expander>

set -euo pipefail

DOCKER_BIN="${DOCKER_BIN:-$(command -v docker || true)}"
if [ -z "$DOCKER_BIN" ] && [ -x /opt/homebrew/bin/docker ]; then
  DOCKER_BIN=/opt/homebrew/bin/docker
fi
if [ -z "$DOCKER_BIN" ]; then
  echo "Error: docker CLI not found" >&2
  exit 127
fi

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <trace-root> <switch|expander>" >&2
  exit 1
fi

ROOT="$1"
VARIANT="$2"
if [ "$VARIANT" != "switch" ] && [ "$VARIANT" != "expander" ]; then
  echo "Variant must be switch or expander" >&2
  exit 1
fi
if [ ! -f "$ROOT/meta.json" ] || [ ! -d "$ROOT/$VARIANT" ]; then
  echo "Trace root or variant is missing: $ROOT/$VARIANT" >&2
  exit 1
fi

NAME="$(basename "$ROOT")"
WORKSPACE="$(cd "$(dirname "$0")/../../.." && pwd)"
CONFIG_ROOT=oric/microbench/generalized_expander/configs
SYSTEM_CONFIG=$CONFIG_ROOT/system/1D_64npus.json
REMOTE_MEMORY_CONFIG=examples/remote_memory/analytical/no_memory_expansion.json
if [ "$VARIANT" = "switch" ]; then
  NETWORK_CONFIG=$CONFIG_ROOT/network/1D_64npus_shared_switch_100_GBps.yml
  PACKET_SIZE_KIB=14
  EXTRA_FLAGS="--ep-main-topo-split=true --link-random-queue=true"
else
  NETWORK_CONFIG=$CONFIG_ROOT/network/1D_64npus_expander_edges_12_5_GBps.yml
  PACKET_SIZE_KIB=10000
  EXTRA_FLAGS=""
fi
# Per-event schedule/network diagnostics can produce gigabytes of text for an
# exact token tree and materially slow the host process.  These switches only
# suppress stdout tracing; they do not alter scheduling or network behavior.
EXTRA_FLAGS="$EXTRA_FLAGS --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true --suppress-ep-network-log=true"
if [ -n "${EP_PACKET_SIZE_KIB:-}" ]; then
  PACKET_SIZE_KIB="$EP_PACKET_SIZE_KIB"
fi

LOG_DIR="$ROOT/log"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run_${VARIANT}_100_GBps.log"
CONTAINER="astra-generalized-64-${VARIANT}-${NAME}"

"$DOCKER_BIN" rm -f "$CONTAINER" >/dev/null 2>&1 || true
"$DOCKER_BIN" run --rm --name "$CONTAINER" --shm-size=2g \
  -v "$WORKSPACE:/workspace" -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$ROOT/$VARIANT/$NAME \
    --system-configuration=$SYSTEM_CONFIG \
    --network-configuration=$NETWORK_CONFIG \
    --remote-memory-configuration=$REMOTE_MEMORY_CONFIG \
    --comm-group-configuration=$ROOT/$VARIANT/comm_groups.json \
    --no-bw-recording=true --enable-reconfiguration=false \
    --ep-packet-size=$PACKET_SIZE_KIB $EXTRA_FLAGS" >"$LOG" 2>&1

python3 -c "
import re, sys
walls = [
    int(match.group(1))
    for line in open(sys.argv[1], encoding='utf-8', errors='replace')
    for match in [re.search(r'Wall time: ([0-9]+)', line)]
    if match
]
if not walls:
    raise SystemExit('No ASTRA-sim wall time found in ' + sys.argv[1])
print(f'{sys.argv[2]} {max(walls) / 1e6:.6f} ms')
" "$LOG" "$VARIANT"
