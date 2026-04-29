#!/usr/bin/env bash
#
# Generate and preprocess Llama4 Maverick 1024-GPU traces for topology comparison.
# Batch sizes: 1024 (default) and optional 4096 (4x).
#
# Flags (set to "true" or "false" before running):
# Defaults can be overridden from the environment, e.g.:
#   RUN_B1024=false RUN_B4096=true bash april_scripts/gen_llama4_maverick_traces.sh
: "${RUN_B1024:=true}"
: "${RUN_B4096:=false}"
#
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLSYNTH="${WORKSPACE}/extern/MLSynth"
PREPROCESS="${WORKSPACE}/oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh"

CONFIGS=()
if $RUN_B1024; then
    CONFIGS+=("configs/llama4_maverick_1024gpu_file_dist.yaml:llama4-maverick-file-dist_:1024")
    CONFIGS+=("configs/llama4_maverick_1024gpu_expander.yaml:llama4-maverick-expander_:1024")
fi
if $RUN_B4096; then
    CONFIGS+=("configs/llama4_maverick_1024gpu_file_dist_b4096.yaml:llama4-maverick-file-dist_:4096")
    CONFIGS+=("configs/llama4_maverick_1024gpu_expander_b4096.yaml:llama4-maverick-expander_:4096")
fi

if [[ ${#CONFIGS[@]} -eq 0 ]]; then
    echo "ERROR: no batch selected. Enable at least one of RUN_B1024/RUN_B4096."
    exit 1
fi

REQUIRED_ASSETS=(
    "${WORKSPACE}/examples/network/analytical/3D_dims_8_8_16_fc_100gbps.yml"
    "${WORKSPACE}/examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_8_8_16_bidir.json"
)

for asset in "${REQUIRED_ASSETS[@]}"; do
    if [[ ! -f "${asset}" ]]; then
        echo "ERROR: required asset missing: ${asset}"
        exit 1
    fi
done

echo "Batch plan: b1024=${RUN_B1024} b4096=${RUN_B4096}"

for entry in "${CONFIGS[@]}"; do
    cfg="${entry%%:*}"
    rem="${entry#*:}"
    prefix="${rem%%:*}"
    batch="${entry##*:}"

    if [[ ! -f "${MLSYNTH}/${cfg}" ]]; then
        echo "ERROR: config not found: ${MLSYNTH}/${cfg}"
        exit 1
    fi

    echo ""
    echo "=============================================="
    echo "Generating: ${cfg} (batch=${batch})"
    echo "=============================================="

    # Phase 1: Generate trace
    cd "${MLSYNTH}"
    mlsynth_venv/bin/python synthesise_workload.py -c "${cfg}"
    cd "${WORKSPACE}"

    # Resolve trace directory by model-name prefix + batch tag.
    TRACE_DIR=$(ls -td "${MLSYNTH}/output/${prefix}"*_"${batch}"B_* 2>/dev/null | head -1 || true)
    if [[ -z "${TRACE_DIR}" ]]; then
        echo "ERROR: unable to locate output directory for prefix=${prefix}, batch=${batch}"
        exit 1
    fi
    TRACE_NAME=$(basename "${TRACE_DIR}")

    if [[ ! -d "${TRACE_DIR}/et" ]]; then
        echo "ERROR: no et/ directory found in ${TRACE_DIR}"
        exit 1
    fi

    echo "  Trace: ${TRACE_NAME}"

    # Phase 2: Preprocess
    echo "  Preprocessing..."
    bash "${PREPROCESS}" "${TRACE_DIR}"
    echo "  Done: ${TRACE_NAME}"
done

echo ""
echo "=============================================="
echo "Llama4 Maverick traces generated and preprocessed."
echo "=============================================="
echo ""
echo "Latest traces by batch:"
for batch in 1024 4096; do
    if [[ "${batch}" == "1024" && "${RUN_B1024}" != "true" ]]; then
        continue
    fi
    if [[ "${batch}" == "4096" && "${RUN_B4096}" != "true" ]]; then
        continue
    fi
    for prefix in "llama4-maverick-file-dist_" "llama4-maverick-expander_"; do
        d=$(ls -td "${MLSYNTH}/output/${prefix}"*_"${batch}"B_* 2>/dev/null | head -1 || true)
        if [[ -n "${d}" ]]; then
            echo "  b${batch}: $(basename "${d}")"
        fi
    done
done
