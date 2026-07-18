#!/usr/bin/env bash
# Reproduce canonical V5.5 BATON link-cost tables.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
DRIVER="$HERE/train.py"

find_python() {
  if [[ -n "${RUN_PYTHON:-}" ]]; then
    if "$RUN_PYTHON" "$DRIVER" --help >/dev/null 2>&1; then
      return
    fi
    echo "RUN_PYTHON cannot load the V5.5 weight driver: $RUN_PYTHON" >&2
    exit 1
  fi
  local candidate
  for candidate in \
    "$ROOT/extern/MLSynth/mlsynth_venv/bin/python" \
    "$(command -v python3)"
  do
    if [[ -x "$candidate" ]] && "$candidate" "$DRIVER" --help >/dev/null 2>&1; then
      RUN_PYTHON="$candidate"
      return
    fi
  done
  echo "No Python interpreter can load the V5.5 weight driver." >&2
  exit 1
}

find_python
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/baton_weight_repro_pycache}"

action="${1:-check}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "$action" in
  check|train|verify)
    "$RUN_PYTHON" "$DRIVER" "$action" "$@"
    ;;
  *)
    echo "usage: $0 {check|train|verify} [driver options]" >&2
    exit 2
    ;;
esac
