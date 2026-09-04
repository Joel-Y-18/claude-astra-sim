#!/bin/bash
# Compact preprocessing for a token-level mega Chakra trace.
#
# Unlike the standard pipeline, this edits the generated et/ traces in place
# and renames that directory to stage8a_reconfig_after at the end.  It keeps
# one complete trace set on disk instead of five copies.
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
[[ $# -eq 1 ]] || { echo "usage: $0 <mlsynth-output-dir>" >&2; exit 2; }

TRACE_DIR="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ET_DIR="$TRACE_DIR/et"
FINAL_DIR="$TRACE_DIR/stage8a_reconfig_after"

[[ -d "$ET_DIR" ]] || { echo "missing generated et directory: $ET_DIR" >&2; exit 1; }
[[ ! -e "$FINAL_DIR" ]] || { echo "refusing to overwrite existing final trace: $FINAL_DIR" >&2; exit 1; }

if [[ -f "$TRACE_DIR/comm_groups.json" ]]; then
  cp "$TRACE_DIR/comm_groups.json" "$ET_DIR/comm_groups.json"
fi

"$PYTHON_BIN" "$SCRIPT_DIR/moe/add_involved_dim_4d.py" "$ET_DIR"
"$PYTHON_BIN" "$SCRIPT_DIR/convert_pg_names.py" "$ET_DIR"
"$PYTHON_BIN" "$SCRIPT_DIR/mark_reconfig_after_last.py" "$ET_DIR" "$ET_DIR"
mv "$ET_DIR" "$FINAL_DIR"

echo "mega trace ready: $FINAL_DIR"
