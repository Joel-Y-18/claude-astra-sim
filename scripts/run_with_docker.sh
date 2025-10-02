#!/bin/bash
set -euo pipefail

# Wrapper to run run_inside_docker.sh inside Docker with configurable memory and shm
# Usage:
#   scripts/run_with_docker.sh [mode] [options]
# Modes:
#   native    - Run native 3D parallelism example
#   moe       - Run MoE8x13B workload
#   analyze   - Fast analysis with no-comm flag (skip network simulation)
# Options:
#   --memory 16g      - Set memory limit (default: unlimited)
#   --shm 16g        - Set shared memory size (default: 32g)
#   --image name     - Docker image (default: astra-sim:latest)
#   --dp N --pp N --tp N - Parallelism dimensions

MODE=${1:-test}
shift || true

MEMORY="0"   # unlimited by default
SHM="32g"
IMAGE="astra-sim:latest"
DP=""
PP=""
TP=""
EP=""
CONTAINER_NAME=""
LOG_FILE=""

while (("$#")); do
  case "$1" in
    --memory)
      MEMORY="$2"; shift 2;;
    --shm)
      SHM="$2"; shift 2;;
    --image)
      IMAGE="$2"; shift 2;;
    --dp)
      DP="$2"; shift 2;;
    --pp)
      PP="$2"; shift 2;;
    --tp)
      TP="$2"; shift 2;;
    --ep)
      EP="$2"; shift 2;;
    --name)
      CONTAINER_NAME="$2"; shift 2;;
    --log)
      LOG_FILE="$2"; shift 2;;
    *)
      echo "Unknown arg: $1" >&2; exit 1;;
  esac
done

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)

# Set defaults based on mode
case "$MODE" in
  native)
    DP=${DP:-2}
    PP=${PP:-2}
    TP=${TP:-4}
    EP=${EP:-1}
    CONTAINER_NAME=${CONTAINER_NAME:-"astra-sim-native"}
    LOG_FILE=${LOG_FILE:-"3d_parallelism_DP${DP}_PP${PP}_TP${TP}.log"}
    ;;
  moe | moe8x13b)
    DP=${DP:-8}
    PP=${PP:-4}
    TP=${TP:-4}
    EP=${EP:-4}
    CONTAINER_NAME=${CONTAINER_NAME:-"astra-sim-moe"}
    LOG_FILE=${LOG_FILE:-"moe8x13b_TP${TP}_PP${PP}_DP${DP}_EP${EP}.log"}
    ;;
  analyze)
    DP=${DP:-8}
    PP=${PP:-4}
    TP=${TP:-4}
    EP=${EP:-1}
    CONTAINER_NAME=${CONTAINER_NAME:-"astra-sim-analyze"}
    LOG_FILE=${LOG_FILE:-"analyze_nocomm_DP${DP}_PP${PP}_TP${TP}_EP${EP}.log"}
    ;;
  *)
    echo "Unknown mode: $MODE"
    echo "Available modes: native, moe, analyze"
    exit 1
    ;;
esac

echo "=========================================="
echo "Running mode: $MODE"
echo "Docker image: $IMAGE"
echo "Memory limit: ${MEMORY} (0=unlimited)"
echo "Shared memory: $SHM"
if [ -n "$DP" ]; then
  echo "Parallelism: DP=$DP PP=$PP TP=$TP EP=$EP"
fi
echo "Container name: $CONTAINER_NAME"
echo "Log file: log/$LOG_FILE"
echo "=========================================="

# Build Docker run flags
MEM_FLAG=()
if [ "$MEMORY" != "0" ]; then
  MEM_FLAG=("--memory" "$MEMORY")
fi

SHMEM_FLAG=()
if [ "$SHM" != "0" ]; then
  SHMEM_FLAG=("--shm-size" "$SHM")
fi

NAME_FLAG=()
if [ -n "$CONTAINER_NAME" ]; then
  NAME_FLAG=("--name" "$CONTAINER_NAME")
fi

# Set environment variables for the container
ENV_FLAGS=""
if [ -n "$DP" ]; then
  ENV_FLAGS="export DP=$DP PP=$PP TP=$TP EP=$EP;"
fi

# Ensure log directory exists
mkdir -p "$ROOT_DIR/log"

# Run the Docker container
EXTRA_MOUNT=()
if [ -d "/mnt/bigdisk/ori.cohen" ]; then
  EXTRA_MOUNT=("-v" "/mnt/bigdisk/ori.cohen:/mnt/bigdisk/ori.cohen")
fi

docker run --rm -t "${NAME_FLAG[@]}" "${MEM_FLAG[@]}" "${SHMEM_FLAG[@]}" \
  -v "$ROOT_DIR:/workspace/astra-sim" "${EXTRA_MOUNT[@]}" \
  -w /workspace/astra-sim "$IMAGE" bash -lc "
    $ENV_FLAGS
    ./scripts/run_inside_docker.sh $MODE 2>&1 | tee /workspace/astra-sim/log/$LOG_FILE
  "
