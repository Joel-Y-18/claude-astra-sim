#!/usr/bin/env bash
#
# Generate and preprocess Mixtral traces for ASTRA-sim.
# Models: 8x7B, 8x22B   Seq lengths: 4k, 8k, 16k
#
# Requires: extern/MLSynth/mlsynth_venv (with chakra installed)
#
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLSYNTH="${WORKSPACE}/extern/MLSynth"
DIST_FILE="${MLSYNTH}/distribution_files/traffic_matrix_8experts_per_iteration.json"

# --- Ensure the 8-expert traffic matrix exists ---
if [[ ! -f "${DIST_FILE}" ]]; then
    echo "Distribution file missing, copying from mixtral branch..."
    git -C "${MLSYNTH}" show mixtral:distribution_files/traffic_matrix_8experts_per_iteration.json \
        > "${DIST_FILE}"
    echo "  -> ${DIST_FILE}"
fi

CONFIGS=(
    "configs/mixtral_8x7b_moe_64gpu_4k.yaml"
    "configs/mixtral_8x7b_moe_64gpu_8k.yaml"
    "configs/mixtral_8x7b_moe_64gpu_16k.yaml"
    "configs/mixtral_22b_moe_64gpu_4k.yaml"
    "configs/mixtral_22b_moe_64gpu_8k.yaml"
    "configs/mixtral_22b_moe_64gpu_16k.yaml"
)

for cfg in "${CONFIGS[@]}"; do
    if [[ ! -f "${MLSYNTH}/${cfg}" ]]; then
        echo "WARNING: config not found, skipping: ${cfg}"
        continue
    fi

    echo ""
    echo "=============================================="
    echo "Generating: ${cfg}"
    echo "=============================================="

    # Phase 1: Generate trace
    cd "${MLSYNTH}"
    mlsynth_venv/bin/python synthesise_workload.py -c "${cfg}"
    cd "${WORKSPACE}"

    # Determine the output directory name from the generated trace
    # MLSynth creates a directory under output/ whose name is derived from the config
    TRACE_DIR=$(ls -td "${MLSYNTH}/output/"*/ 2>/dev/null | head -1)
    TRACE_NAME=$(basename "${TRACE_DIR}")

    if [[ ! -d "${TRACE_DIR}/et" ]]; then
        echo "ERROR: No et/ directory found in ${TRACE_DIR}"
        exit 1
    fi

    echo "  Trace: ${TRACE_NAME}"

    # Phase 2: Preprocess
    echo "  Preprocessing..."
    bash "${WORKSPACE}/oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh" \
        "${TRACE_DIR}"

    echo "  Done: ${TRACE_NAME}"
done

echo ""
echo "=============================================="
echo "All Mixtral traces generated and preprocessed."
echo "=============================================="
echo ""
echo "Output directories:"
for cfg in "${CONFIGS[@]}"; do
    dir=$(ls -d "${MLSYNTH}/output/mixtral"*/ 2>/dev/null | grep "$(basename "${cfg}" .yaml | sed 's/_moe_64gpu_//' | sed 's/8x7b/8x7b-moe/' | sed 's/22b/22b-moe/')" | head -1 || true)
    if [[ -n "${dir}" ]]; then
        echo "  $(basename "${dir}")"
    fi
done
