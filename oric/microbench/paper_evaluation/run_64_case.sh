#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PYTHON="$REPO_ROOT/extern/MLSynth/mlsynth_venv/bin/python"

if [ ! -x "$PYTHON" ]; then
  echo "Missing MLSynth virtual-environment Python: $PYTHON" >&2
  exit 1
fi

exec "$PYTHON" "$SCRIPT_DIR/run_moe_ep_routing_policy_evaluation.py" "$@"
