#!/bin/bash
#
# Process MLSynth-generated traces for ASTRA-sim compatibility.
#
# This script processes MLSynth output through the required stages:
#   Stage 4:   Add involved_dim attribute (maps pg_name to [DP, PP, TP])
#   Stage 4.1: Convert string pg_names to numeric IDs for ASTRA-sim
#   Stage 8a:  Mark reconfiguration points after last comm (latency hiding)
#   Stage 8b:  Mark reconfiguration points before next comm (no hiding)
#   Stage 9:   Set all traffic to dimension 0 (single switch mode)
#
# Usage:
#   ./process_mlsynth_traces.sh <mlsynth_output_dir>
#
# Example:
#   ./process_mlsynth_traces.sh /path/to/extern/MLSynth/output/transformer_4dp_4pp_4tp_256B_8096S_128000V_14336d_2b_100scale
#
# Input structure:
#   mlsynth_output_dir/
#   ├── et/
#   │   ├── trace_name.0.et
#   │   ├── trace_name.1.et
#   │   └── ...
#   └── comm_groups.json
#
# Output structure:
#   mlsynth_output_dir/
#   ├── et/                            (original, unchanged)
#   ├── comm_groups.json               (original, unchanged)
#   ├── stage4_involved_dim/           (after add_involved_dim.py)
#   ├── stage4.1_numeric_pg/           (after convert_pg_names.py)
#   ├── stage8a_reconfig_after/        (latency hiding - FINAL for hiding tests)
#   ├── stage8b_reconfig_before/       (no hiding - FINAL for no-hiding tests)
#   └── stage9_single_switch/          (single switch mode - all traffic dim 0)
#

set -e

if [ $# -eq 0 ]; then
    echo "Usage: $0 <mlsynth_output_dir>"
    echo ""
    echo "Example:"
    echo "  $0 /path/to/MLSynth/output/transformer_4dp_4pp_4tp_256B_8096S_128000V_14336d_2b_100scale"
    echo ""
    echo "This will create stage directories inside the output directory:"
    echo "  - stage4_involved_dim"
    echo "  - stage4.1_numeric_pg"
    echo "  - stage8a_reconfig_after (latency hiding)"
    echo "  - stage8b_reconfig_before (no hiding)"
    echo "  - stage9_single_switch (single switch mode)"
    exit 1
fi

MLSYNTH_DIR="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -d "${MLSYNTH_DIR}" ]; then
    echo "Error: Directory not found: ${MLSYNTH_DIR}"
    exit 1
fi

# Verify MLSynth output structure
if [ ! -d "${MLSYNTH_DIR}/et" ]; then
    echo "Error: No 'et/' subdirectory found in ${MLSYNTH_DIR}"
    echo "Expected MLSynth output structure with et/ containing .et files"
    exit 1
fi

if [ ! -f "${MLSYNTH_DIR}/comm_groups.json" ]; then
    echo "Warning: No comm_groups.json found in ${MLSYNTH_DIR}"
fi

# Get absolute path
MLSYNTH_DIR="$(cd "${MLSYNTH_DIR}" && pwd)"
TRACE_NAME="$(basename "${MLSYNTH_DIR}")"

echo "================================================================================"
echo "Processing MLSynth traces for ASTRA-sim"
echo "================================================================================"
echo "Input:       ${MLSYNTH_DIR}"
echo "Trace name:  ${TRACE_NAME}"
echo ""

# Create stage directories
STAGE4="${MLSYNTH_DIR}/stage4_involved_dim"
STAGE4_1="${MLSYNTH_DIR}/stage4.1_numeric_pg"
STAGE8A="${MLSYNTH_DIR}/stage8a_reconfig_after"
STAGE8B="${MLSYNTH_DIR}/stage8b_reconfig_before"
STAGE9="${MLSYNTH_DIR}/stage9_single_switch"

mkdir -p "${STAGE4}" "${STAGE4_1}" "${STAGE8A}" "${STAGE8B}" "${STAGE9}"

# Activate venv if available
if [ -f "${SCRIPT_DIR}/../../.venv_megatron/bin/activate" ]; then
    source "${SCRIPT_DIR}/../../.venv_megatron/bin/activate"
    echo "✓ Activated .venv_megatron"
elif [ -f "${SCRIPT_DIR}/../../.venv/bin/activate" ]; then
    source "${SCRIPT_DIR}/../../.venv/bin/activate"
    echo "✓ Activated .venv"
else
    echo "Warning: No venv found, using system Python"
fi

echo ""
echo "================================================================================"
echo "STAGE 4: Adding involved_dim attribute"
echo "================================================================================"

# Copy original .et files and comm_groups.json to stage4
cp "${MLSYNTH_DIR}"/et/*.et "${STAGE4}/"
if [ -f "${MLSYNTH_DIR}/comm_groups.json" ]; then
    cp "${MLSYNTH_DIR}/comm_groups.json" "${STAGE4}/"
fi

# Run add_involved_dim.py
cd "${SCRIPT_DIR}"
python3 add_involved_dim.py "${STAGE4}"
echo "✓ Stage 4 complete: ${STAGE4}"

echo ""
echo "================================================================================"
echo "STAGE 4.1: Converting pg_names to numeric IDs"
echo "================================================================================"

# Copy from stage4 to stage4.1
cp "${STAGE4}"/*.et "${STAGE4_1}/"
if [ -f "${STAGE4}/comm_groups.json" ]; then
    cp "${STAGE4}/comm_groups.json" "${STAGE4_1}/"
fi

# Run convert_pg_names.py
python3 convert_pg_names.py "${STAGE4_1}"
echo "✓ Stage 4.1 complete: ${STAGE4_1}"

echo ""
echo "================================================================================"
echo "STAGE 8a: Marking reconfiguration points (after last - latency hiding)"
echo "================================================================================"
python3 mark_reconfig_after_last.py "${STAGE4_1}" "${STAGE8A}"
echo "✓ Stage 8a complete: ${STAGE8A}"

echo ""
echo "================================================================================"
echo "STAGE 8b: Marking reconfiguration points (before next - no hiding)"
echo "================================================================================"
python3 mark_reconfig_before_next.py "${STAGE4_1}" "${STAGE8B}"
echo "✓ Stage 8b complete: ${STAGE8B}"

echo ""
echo "================================================================================"
echo "STAGE 9: Setting single switch mode (all traffic -> dimension 0)"
echo "================================================================================"
# Copy from stage8a to stage9
cp "${STAGE8A}"/*.et "${STAGE9}/"
if [ -f "${STAGE8A}/comm_groups.json" ]; then
    cp "${STAGE8A}/comm_groups.json" "${STAGE9}/"
fi
python3 set_single_switch.py "${STAGE9}"
echo "✓ Stage 9 complete: ${STAGE9}"

echo ""
echo "================================================================================"
echo "✓ All stages complete!"
echo "================================================================================"
echo ""
echo "Stage outputs:"
echo "  Stage 4 (involved_dim):        ${STAGE4}"
echo "  Stage 4.1 (numeric pg_names):  ${STAGE4_1}"
echo "  Stage 8a (reconfig after):     ${STAGE8A}"
echo "  Stage 8b (reconfig before):    ${STAGE8B}"
echo "  Stage 9 (single switch):      ${STAGE9}"
echo ""
echo "Final traces for ASTRA-sim:"
echo ""
echo "  Latency hiding (reconfig after last comm):"
ls -lh "${STAGE8A}"/*.et 2>/dev/null | head -5
if [ $(ls "${STAGE8A}"/*.et 2>/dev/null | wc -l) -gt 5 ]; then
    echo "  ... and $(($(ls "${STAGE8A}"/*.et | wc -l) - 5)) more files"
fi
echo ""
echo "  No hiding (reconfig before next comm):"
ls -lh "${STAGE8B}"/*.et 2>/dev/null | head -5
if [ $(ls "${STAGE8B}"/*.et 2>/dev/null | wc -l) -gt 5 ]; then
    echo "  ... and $(($(ls "${STAGE8B}"/*.et | wc -l) - 5)) more files"
fi
echo ""
echo "  Single switch mode (all traffic -> dimension 0):"
ls -lh "${STAGE9}"/*.et 2>/dev/null | head -5
if [ $(ls "${STAGE9}"/*.et 2>/dev/null | wc -l) -gt 5 ]; then
    echo "  ... and $(($(ls "${STAGE9}"/*.et | wc -l) - 5)) more files"
fi
echo ""
echo "Comm groups:"
if [ -f "${STAGE8A}/comm_groups.json" ]; then
    echo "  $(cat "${STAGE8A}/comm_groups.json" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(f"{len(d)} groups")')"
else
    echo "  (no comm_groups.json found)"
fi
