#!/usr/bin/env bash
# Run one generated 16-, 32-, or 64-GPU paper-evaluation trace through ASTRA-sim.

set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <16|32|64> <trace-root> <switch|expander>" >&2
  exit 1
fi

EP_SIZE="$1"
ROOT="$2"
VARIANT="$3"
if [ "$EP_SIZE" != 16 ] && [ "$EP_SIZE" != 32 ] && [ "$EP_SIZE" != 64 ]; then
  echo "EP size must be 16, 32, or 64" >&2
  exit 1
fi
if [ "$VARIANT" != switch ] && [ "$VARIANT" != expander ]; then
  echo "Variant must be switch or expander" >&2
  exit 1
fi
if [ ! -f "$ROOT/meta.json" ] || [ ! -d "$ROOT/$VARIANT" ]; then
  echo "Trace root or variant is missing: $ROOT/$VARIANT" >&2
  exit 1
fi

DOCKER_BIN="${DOCKER_BIN:-$(command -v docker || true)}"
if [ -z "$DOCKER_BIN" ] && [ -x /opt/homebrew/bin/docker ]; then
  DOCKER_BIN=/opt/homebrew/bin/docker
fi
if [ -z "$DOCKER_BIN" ]; then
  echo "Error: docker CLI not found" >&2
  exit 127
fi

NAME="$(basename "$ROOT")"
ROOT_TAG="$(printf '%s' "$ROOT" | cksum | awk '{print $1}')"
WORKSPACE="$(cd "$(dirname "$0")/../../.." && pwd)"
REMOTE_MEMORY_CONFIG=examples/remote_memory/analytical/no_memory_expansion.json
if [ "$EP_SIZE" = 16 ]; then
  SYSTEM_CONFIG=oric/microbench/configs/system/1D_16npus.json
  SWITCH_CONFIG=oric/microbench/configs/network/1D_16npus_shared_switch.yml
  EXPANDER_CONFIG=oric/microbench/configs/network/1D_16npus_fc.yml
elif [ "$EP_SIZE" = 32 ]; then
  SYSTEM_CONFIG=oric/microbench/configs/system/1D_32npus.json
  SWITCH_CONFIG=oric/microbench/configs/network/1D_32npus_shared_switch.yml
  EXPANDER_CONFIG=oric/microbench/configs/network/1D_32npus_fc.yml
else
  SYSTEM_CONFIG=oric/microbench/generalized_expander/configs/system/1D_64npus.json
  SWITCH_CONFIG=oric/microbench/generalized_expander/configs/network/1D_64npus_shared_switch_100_GBps.yml
  EXPANDER_CONFIG="${EXPANDER_NETWORK_CONFIG:-oric/microbench/generalized_expander/configs/network/1D_64npus_expander_edges_12_5_GBps.yml}"
fi

if [ "$VARIANT" = switch ]; then
  NETWORK_CONFIG="$SWITCH_CONFIG"
  EXTRA_FLAGS="--ep-main-topo-split=true --link-random-queue=true"
else
  NETWORK_CONFIG="$EXPANDER_CONFIG"
  EXTRA_FLAGS=""
fi
PACKET_SIZE_KIB="${EP_PACKET_SIZE_KIB:-1000}"
EXTRA_FLAGS="$EXTRA_FLAGS --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true --suppress-ep-network-log=true"

LOG_DIR="$ROOT/log"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run_${VARIANT}_100_GBps.log"
CONTAINER="astra-paper-${EP_SIZE}-${VARIANT}-${NAME}-${ROOT_TAG}"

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

python3 -c '
import re, sys
walls = [
    int(match.group(1))
    for line in open(sys.argv[1], encoding="utf-8", errors="replace")
    for match in [re.search(r"Wall time: ([0-9]+)", line)]
    if match
]
expected = int(sys.argv[2])
if len(walls) != expected:
    raise SystemExit(f"Expected {expected} wall times, found {len(walls)} in {sys.argv[1]}")
print(f"{sys.argv[3]} {max(walls) / 1e6:.6f} ms")
' "$LOG" "$EP_SIZE" "$VARIANT"
