#!/usr/bin/env bash
#
# Generate and preprocess Mixtral 8k traces for batch-size sweep.
# Models: 8x7B, 8x22B   Batch sizes: 1024, 4096
#
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLSYNTH="${WORKSPACE}/extern/MLSynth"

CONFIGS=(
    "configs/mixtral_8x7b_moe_64gpu_8k_b1024.yaml"
    "configs/mixtral_8x7b_moe_64gpu_8k_b4096.yaml"
    "configs/mixtral_22b_moe_64gpu_8k_b1024.yaml"
    "configs/mixtral_22b_moe_64gpu_8k_b4096.yaml"
)

for cfg in "${CONFIGS[@]}"; do
    if [[ ! -f "${MLSYNTH}/${cfg}" ]]; then
        echo "ERROR: config not found: ${cfg}"
        exit 1
    fi

    echo ""
    echo "=============================================="
    echo "Generating: ${cfg}"
    echo "=============================================="

    cd "${MLSYNTH}"
    mlsynth_venv/bin/python synthesise_workload.py -c "${cfg}"
    cd "${WORKSPACE}"

    TRACE_DIR=$(ls -td "${MLSYNTH}/output/"*/ 2>/dev/null | head -1)
    TRACE_NAME=$(basename "${TRACE_DIR}")

    echo "  Trace: ${TRACE_NAME}"
    echo "  Preprocessing..."
    bash "${WORKSPACE}/oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh" \
        "${TRACE_DIR}"
    echo "  Done: ${TRACE_NAME}"
done

echo ""
echo "=============================================="
echo "All batch-sweep traces generated."
echo "=============================================="
