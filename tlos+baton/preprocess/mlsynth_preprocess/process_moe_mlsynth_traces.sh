#!/bin/bash
#
# Process MoE MLSynth-generated traces for ASTRA-sim compatibility (4D).
#
# This script processes MoE MLSynth output through the required stages:
#   Stage 4:   Add 4D involved_dim attribute [DP, PP, TP, EP] (detects EP from node names)
#   Stage 4.1: Convert string pg_names to numeric IDs for ASTRA-sim
#   Stage 8a:  Mark reconfiguration points after last comm (latency hiding)
#   Stage 9:   Set all traffic to dimension 0 (single switch mode)
#
# Usage:
#   ./process_moe_mlsynth_traces.sh <mlsynth_output_dir>
#
# Example:
#   ./process_moe_mlsynth_traces.sh /path/to/extern/MLSynth/output/moe-transformer_4dp_4pp_4tp_4ep_32B_512S_32000V_1024d_2b_100scale
#

set -e

# The standalone overlay does not duplicate MLSynth's virtual environment.
# Callers may provide its interpreter explicitly; fall back to python3.
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ $# -eq 0 ]; then
    echo "Usage: $0 <mlsynth_output_dir>"
    echo ""
    echo "Example:"
    echo "  $0 /path/to/MLSynth/output/moe-transformer_4dp_4pp_4tp_4ep_32B_512S_32000V_1024d_2b_100scale"
    echo ""
    echo "This will create stage directories inside the output directory:"
    echo "  - stage4_involved_dim_4d"
    echo "  - stage4.1_numeric_pg"
    echo "  - stage8a_reconfig_after (latency hiding + single switch mode)"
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
echo "Processing MoE MLSynth traces for ASTRA-sim (4D)"
echo "================================================================================"
echo "Input:       ${MLSYNTH_DIR}"
echo "Trace name:  ${TRACE_NAME}"
echo ""

# Create stage directories
STAGE4="${MLSYNTH_DIR}/stage4_involved_dim_4d"
STAGE4_1="${MLSYNTH_DIR}/stage4.1_numeric_pg"
STAGE8A="${MLSYNTH_DIR}/stage8a_reconfig_after"
STAGE9="${MLSYNTH_DIR}/stage9_single_switch"

mkdir -p "${STAGE4}" "${STAGE4_1}" "${STAGE8A}" "${STAGE9}"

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
echo "STAGE 4: Adding 4D involved_dim attribute [DP, PP, TP, EP]"
echo "================================================================================"

# Copy original .et files and comm_groups.json to stage4
cp "${MLSYNTH_DIR}"/et/*.et "${STAGE4}/"
if [ -f "${MLSYNTH_DIR}/comm_groups.json" ]; then
    cp "${MLSYNTH_DIR}/comm_groups.json" "${STAGE4}/"
fi

# Run moe/add_involved_dim_4d.py (4D version that detects EP from node names)
cd "${SCRIPT_DIR}"
"${PYTHON_BIN}" moe/add_involved_dim_4d.py "${STAGE4}"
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
"${PYTHON_BIN}" convert_pg_names.py "${STAGE4_1}"
echo "✓ Stage 4.1 complete: ${STAGE4_1}"

echo ""
echo "================================================================================"
echo "STAGE 8a: Marking reconfiguration points (after last - latency hiding)"
echo "================================================================================"
"${PYTHON_BIN}" mark_reconfig_after_last.py "${STAGE4_1}" "${STAGE8A}"
echo "✓ Stage 8a complete: ${STAGE8A}"

echo ""
echo "================================================================================"
echo "STAGE 9: Setting single switch mode (all traffic -> dimension 0)"
echo "================================================================================"
# Copy from stage8a to stage9
cp "${STAGE8A}"/*.et "${STAGE9}/"
if [ -f "${STAGE8A}/comm_groups.json" ]; then
    cp "${STAGE8A}/comm_groups.json" "${STAGE9}/"
fi
"${PYTHON_BIN}" set_single_switch.py "${STAGE9}"
echo "✓ Stage 9 complete: ${STAGE9}"

echo ""
echo "================================================================================"
echo "✓ All stages complete!"
echo "================================================================================"
echo ""
echo "Stage outputs:"
echo "  Stage 4 (4D involved_dim):     ${STAGE4}"
echo "  Stage 4.1 (numeric pg_names):  ${STAGE4_1}"
echo "  Stage 8a (reconfig after):     ${STAGE8A}"
echo "  Stage 9 (single switch):       ${STAGE9}"
echo ""
echo "Final traces for ASTRA-sim:"
echo ""
echo "  With reconfiguration (use stage8a_reconfig_after/):"
ls -lh "${STAGE8A}"/*.et 2>/dev/null | head -3
if [ $(ls "${STAGE8A}"/*.et 2>/dev/null | wc -l) -gt 3 ]; then
    echo "  ... and $(($(ls "${STAGE8A}"/*.et | wc -l) - 3)) more files"
fi
echo ""
echo "  Single switch mode (use stage9_single_switch/):"
ls -lh "${STAGE9}"/*.et 2>/dev/null | head -3
if [ $(ls "${STAGE9}"/*.et 2>/dev/null | wc -l) -gt 3 ]; then
    echo "  ... and $(($(ls "${STAGE9}"/*.et | wc -l) - 3)) more files"
fi
echo ""
echo "Comm groups:"
if [ -f "${STAGE9}/comm_groups.json" ]; then
    echo "  $(cat "${STAGE9}/comm_groups.json" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(f"{len(d)} groups")')"
else
    echo "  (no comm_groups.json found)"
fi
